"""Bounded F0_v2 search session with Trace logging and LimitV3 adaptive_v3 gate."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import time

from . import choice_v3 as cv3
from . import guard
from .chem import bucket, equivalent, key
from .forms import Expansion, Species, frozen_policy
from .localize import check_source, safe_path
from .terminal import Endpoint


@dataclass(frozen=True)
class Limits:
    max_depth: int = 10
    max_expansions: int = 10
    seconds: float = 90.0
    capacity: int = 128
    batches_per_node: int = 2
    proof_moves: int = 256
    max_forms: int = 256

    def __post_init__(self):
        for k, v in vars(self).items():
            if k == "seconds":
                if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                    raise ValueError(k)
            elif type(v) is not int or v < (0 if k in ("max_depth", "proof_moves") else 1):
                raise ValueError(k)
        if self.capacity > 128 or self.batches_per_node > 16:
            raise ValueError("unsupported pool or sampling budget")


@dataclass
class Node:
    id: int
    parent: int | None
    depth: int
    expansion: Expansion
    match: object
    closed: str | None = None

    @property
    def species(self) -> Species:
        return self.expansion.species


class ReusedExpansion(Expansion):
    """Share exact-input proposal sets while keeping path-specific ancestry checks."""

    def draw(self, model, stalled: bool = False, expired=None):
        if self.rounds or not self.enabled:
            return super().draw(model, stalled, expired)
        src = max(self.species.forms, key=lambda x: self.species.forms[x].score)
        cached = self.memo.get(src)
        if cached is None:
            new = super().draw(model, stalled, expired)
            pairs = tuple(
                (f.graph, arrival)
                for v in self.children.groups.values()
                for f in v.forms.values()
                for arrival in f.arrivals
            )
            self.memo[src] = (pairs, self.rounds[0].copy(), frozenset(self.previous), self.children.rejected.copy())
            return new
        if expired and expired():
            raise TimeoutError("time budget")
        records, first, previous, rejected = cached
        if self.species.choose() != src:
            raise RuntimeError("inconsistent representative")
        self.previous.update(previous)
        self.children.rejected.update(rejected)
        new = []
        for graph, arrival in records:
            group, created = self.children.add(graph, arrival, expired)
            if created:
                new.append(group)
        self.rounds.append(dict(first, ms=0.0, encoded=0, new=len(new), reuse=True))
        return new


class SearchSession:
    """Combines F0_v2 Session.expand + SharedSession + Trace + adaptive_v3 LimitV3."""

    def __init__(
        self, initial, goal, *, limits: Limits = Limits(), seed: int = 4242,
        extra_cap: int = 2, clock=time.monotonic, policy76=None, calls_log=None,
    ):
        self.policy = frozen_policy()
        self.control = policy76
        self.limits = limits
        self.seed = seed
        self.extra_cap = extra_cap
        self.clock = clock
        self.calls_log = calls_log if calls_log is not None else []
        self.initial = initial.canonical()
        check_source(self.initial)
        self.target = Endpoint(self.initial, goal, "free", budget=limits.proof_moves)
        self.memo = {}
        self.visits = {}
        self.aliases = []
        self.routes = []
        self.pools710 = []
        self.routes710 = []
        self.competing = None
        self.started = clock()
        self.nodes = {}
        self.paths = []
        self.events = []
        self.counts = Counter()
        self._expanded = set()
        self._stop = None
        self._insert(Species(self.initial), None)

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started

    def expired(self) -> bool:
        return self.elapsed >= self.limits.seconds

    def _budget(self):
        if self._stop:
            return self._stop
        if self.expired():
            self._stop = "time"
        elif self.counts["expansions"] >= self.limits.max_expansions:
            self._stop = "expansions"
        elif self.counts["stored_forms"] >= self.limits.max_forms:
            self._stop = "storage"
        return self._stop

    @property
    def frontier(self) -> list[int]:
        return [k for k, n in self.nodes.items() if n.closed is None]

    def _insert(self, species: Species, parent: int | None) -> int:
        depth = 0 if parent is None else self.nodes[parent].depth + 1
        idx = len(self.nodes)
        ex = ReusedExpansion(
            species, self.seed + idx * 10007, self.limits.capacity,
            self.limits.proof_moves, self.limits.batches_per_node,
            self.policy, calls_log=self.calls_log, run_seed=self.seed,
        )
        ex.memo = self.memo
        ex.enabled = True if self.control is None else self.control.reuse
        match = self.target.match(species.graph, self.expired)
        node = Node(idx, parent, depth, ex, match)
        self.nodes[idx] = node
        self.counts["stored_forms"] += len(species.forms)
        if match.status in ("unconfirmed", "uncomparable"):
            self.counts["goal_" + match.status] += 1
        if match.ok:
            node.closed = "goal"
            self._save_path(node)
        elif depth >= self.limits.max_depth:
            node.closed = "depth"
            self.counts["depth"] += 1
        if ex.enabled and node.closed is None:
            self.visits[species.anchor] = idx
        return idx

    def lineage(self, node_id: int):
        while node_id is not None:
            node = self.nodes[node_id]
            yield node
            node_id = node.parent

    def _loop(self, parent: int, g) -> bool:
        inv = bucket(g)
        for node in self.lineage(parent):
            if key(g) in node.species.forms:
                return True
            if bucket(node.species.graph) == inv:
                proof = equivalent(node.species.graph, g, self.limits.proof_moves, self.expired)
                if proof.ok:
                    return True
                if proof.status == "unconfirmed":
                    self.counts["loop_unconfirmed"] += 1
        return False

    def _save_path(self, node: Node) -> None:
        route = tuple(reversed([n.species.graph for n in self.lineage(node.id)]))
        for old in self.routes:
            if len(old) == len(route) and all(
                equivalent(x, y, self.limits.proof_moves, self.expired).ok
                for x, y in zip(old, route)
            ):
                self.counts["route_duplicates"] += 1
                return
        steps = []
        for child in self.lineage(node.id):
            if child.parent is None:
                break
            parent = self.nodes[child.parent]
            e = child.species.forms[child.species.anchor].arrivals[0]
            switch = parent.species.forms[e.source].switch
            steps.append(dict(**asdict(e), switch=switch, destination=child.species.anchor))
        path = dict(
            initial=key(self.initial),
            goal=key(self.target.goal),
            mode="free",
            steps=steps[::-1],
            depth=node.depth,
            match=asdict(node.match),
            expansions=self.counts["expansions"],
            elapsed=self.elapsed,
        )
        safe_path(self.initial, self.target.goal, path)
        self.paths.append(path)
        self.routes.append(route)
        self.routes710.append([v.id for v in self.lineage(node.id) if v.parent is not None][::-1])

    def expand(self, node_id: int, model, *, resume: bool = False, stalled: bool = False) -> dict:
        n_before = len(self.events)
        node = self.nodes[node_id]
        ex = node.expansion
        stopped = self._budget()
        if stopped or node.closed:
            return dict(new=[], reason=stopped or node.closed)
        if ex.pause and not (resume or stalled):
            return dict(new=[], reason=ex.pause)
        if self.counts["stored_forms"] + 16 > self.limits.max_forms:
            self._stop = "storage"
            return dict(new=[], reason=self._stop)
        before = len(ex.children.exact)
        old = len(ex.children.audit)
        guard.safe()
        if self._budget():
            return dict(new=[], reason=self._stop)
        started = self.elapsed
        try:
            new = ex.draw(model, stalled, self.expired)
        except TimeoutError:
            self._stop = "time"
            return dict(new=[], reason=self._stop)
        self.counts["expansions"] += 1
        self.counts["draws"] += ex.rounds[-1]["draws"]
        if node_id in self._expanded:
            self.counts["additional_batches"] += 1
        self._expanded.add(node_id)
        self.counts["stored_forms"] += len(ex.children.exact) - before
        for _, _, status, _, moves in ex.children.audit[old:]:
            self.counts["merge_" + status] += 1
            self.counts["proof_moves"] += moves
        kept = []
        for group in new:
            species = ex.children.groups[group]
            if self._loop(node_id, species.graph):
                self.counts["loops"] += 1
                if bucket(node.species.graph) == bucket(species.graph):
                    for form in species.forms.values():
                        if key(form.graph) in node.species.forms:
                            continue
                        proof = node.species.attach(form.graph, None, self.limits.proof_moves, self.expired)
                        if proof.ok:
                            self.counts["stored_forms"] += 1
                            self.counts["self_resonance_forms"] += 1
                continue
            self.counts["stored_forms"] -= len(species.forms)
            kept.append(self._insert(species, node_id))
        matched = {self.nodes[i].species.anchor for i in kept if self.nodes[i].match.ok}
        for sig in list(ex.children.exact)[before:]:
            group = ex.children.exact[sig]
            if sig == group or group in matched:
                continue
            form = ex.children.groups[group].forms[sig]
            if not self.target.match(form.graph, self.expired).ok:
                continue
            terminal = Species(form.graph, form.arrivals[0])
            self.counts["stored_forms"] -= 1
            kept.append(self._insert(terminal, node_id))
            if self.nodes[kept[-1]].match.ok:
                matched.add(group)
                self.counts["merged_form_goals"] += 1
        if ex.pause in ("capacity", "budget"):
            node.closed = ex.pause
        self.events.append(
            dict(
                node=node_id, depth=node.depth, **ex.rounds[-1],
                child_ids=kept, reason=ex.pause, elapsed=self.elapsed,
                cost=self.elapsed - started,
            )
        )
        # Trace pool capture
        ev = self.events[-1]
        children = []
        for i in ev["child_ids"]:
            child = self.nodes[i]
            sp = child.species
            children.append(
                dict(
                    id=i, anchor=sp.anchor, forms=sorted(sp.forms),
                    score=max(f.score for f in sp.forms.values()),
                    status=child.match.status, closed=child.closed,
                )
            )
        groups = node.expansion.children
        rows = sorted(
            [a.row, anchor, k]
            for anchor, sp in groups.groups.items()
            for k, f in sp.forms.items()
            for a in f.arrivals
            if a.batch == ev["batch"]
        )
        self.pools710.append(
            dict(
                parent=node_id, batch=ev["batch"], source=ev["source"],
                seed=ev["seed"], children=children, accepted=rows,
                reject_total=dict(groups.rejected), hits=len(self.paths),
            )
        )

        # LimitV3 adaptive_v3 gate
        if self.paths and self.competing is None:
            k = self.paths[0]["expansions"]
            if k >= 1:
                pool0 = self.pools710[k - 1]
                pg = self.nodes[pool0["parent"]].species.graph
                id_uk = {
                    ch["id"]: cv3.unmapped_state_key(self.nodes[ch["id"]].species.graph, fallback_key=key)
                    for ch in pool0["children"]
                }
                id_g = {ch["id"]: self.nodes[ch["id"]].species.graph for ch in pool0["children"]}
                self.competing = cv3.competing_children_v3(pool0, id_uk, parent_graph=pg, id_to_graph=id_g)
            else:
                self.competing = []
        if self.paths and len(self.events) > n_before and not self._budget():
            after = len(self.events) - self.paths[0]["expansions"]
            comp = self.competing or []
            if after == 0:
                if not comp:
                    self._stop = "gate_closed_v3"
            else:
                if self.events[-1]["node"] in comp:
                    self._stop = "adaptive_v3_expanded"
                elif after >= self.extra_cap:
                    self._stop = "extra_limit"
        return dict(new=kept, reason=self._budget() or ex.pause)

    def report(self) -> dict:
        reason = self._budget()
        if self.nodes[0].match.ok:
            reason = "initial_goal"
        elif not reason and not self.frontier:
            reason = "frontier_exhausted"
        rejected = Counter()
        for node in self.nodes.values():
            rejected.update(node.expansion.children.rejected)
        assert len(self.events) == len(self.pools710) and len(self.routes710) == len(self.paths)
        return dict(
            reached=bool(self.paths),
            initial_satisfied=self.nodes[0].match.ok,
            recommended=0 if self.paths else None,
            recommendation="first_replayed" if self.paths else None,
            paths=self.paths,
            reason=reason or "open",
            elapsed=self.elapsed,
            limits=asdict(self.limits),
            costs=dict(self.counts),
            unique_expanded=len(self._expanded),
            nodes=len(self.nodes),
            switches=sum(n.expansion.switches for n in self.nodes.values()),
            frontier=self.frontier,
            rejected=dict(rejected),
            events=self.events,
            trace710=dict(
                pools=self.pools710,
                routes=self.routes710,
                final=[
                    dict(id=v.id, parent=v.parent, anchor=v.species.anchor, closed=v.closed, depth=v.depth)
                    for v in self.nodes.values()
                ],
            ),
        )
