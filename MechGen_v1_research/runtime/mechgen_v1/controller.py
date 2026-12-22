"""Generator-only GuardedAgenda scheduler for MechGen v1.0 (free unmapped mode, F0_v2 + adaptive_v3).

No ranker dependency. Preserves exact GuardedAgenda priority & retry schedule.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
import time

from . import guard
from .session import Limits, SearchSession


@dataclass(frozen=True)
class Policy:
    strategy: str = "generator"
    epsilon: float = 1e-5
    max_correction: float = 4.0
    beam_width: int = 2
    protect: bool = True
    retries: bool = True
    reuse: bool = True
    diversity: bool = True

    def __post_init__(self):
        if self.strategy != "generator":
            raise ValueError("MechGen v1.0 standalone runtime supports strategy='generator' only")
        if type(self.beam_width) is not int or self.beam_width < 1:
            raise ValueError("invalid beam width")
        for x in (self.epsilon, self.max_correction):
            if not math.isfinite(x) or x < 0:
                raise ValueError("invalid score bound")


def stable_order(values: dict, secondary: dict, epsilon: float):
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("nonfinite priority")
    pending = sorted(values, key=lambda i: (-values[i], secondary[i]))
    order = []
    tied = []
    j = 0
    while j < len(pending):
        k = j + 1
        while k < len(pending) and values[pending[j]] - values[pending[k]] <= epsilon:
            k += 1
        band = sorted(pending[j:k], key=secondary.get)
        order.extend(band)
        if len(band) > 1:
            tied.append(band)
        j = k
    return order, tied


def combine(lp: dict, signatures: dict, policy: Policy):
    if not lp:
        raise ValueError("empty alternatives")
    base, _ = stable_order(lp, signatures, 0.0)
    values = dict(lp)
    order, ties = stable_order(values, {i: j for j, i in enumerate(base)}, policy.epsilon)
    return order, base, ties, values, False


@dataclass
class Action:
    node: int
    cost: float
    kind: str
    born: int
    due: int | None = None


class GuardedAgenda:
    def __init__(self, s: SearchSession, policy: Policy):
        self.s, self.policy = s, policy
        self.todo = {0: Action(0, 0.0, "root", 0)}
        self.records = []
        self.history = []
        self.cost = 0.0
        self.counts = Counter()

    def pick(self) -> Action:
        step = len(self.history) + 1

        def priority(x: Action):
            return (round(x.cost, 6), x.born, x.node)

        overdue = [x for x in self.todo.values() if x.due is not None and x.due <= step]
        action = min(overdue, key=lambda x: (x.due, priority(x))) if overdue else min(self.todo.values(), key=priority)
        self.todo.pop(action.node)
        return action

    def priorities(self, parent, ids):
        states = {i: self.s.nodes[i].species for i in ids}
        lp = {i: max(f.score for f in sp.forms.values()) for i, sp in states.items()}
        sig = {i: sp.anchor for i, sp in states.items()}
        order, base, ties, values, backed_off = combine(lp, sig, self.policy)
        self.counts["ties"] += int(bool(ties))
        self.counts["fallback"] += int(backed_off)
        self.counts["disagree"] += int(order[0] != base[0])
        self.records.append(
            dict(parent=parent.id, order=order, base=base, bands=ties,
                 values=[values[i] for i in order], fallback=backed_off)
        )
        return order, base, lp, values

    def enqueue(self, action: Action, ids: list[int]) -> None:
        step = len(self.history)
        node = self.s.nodes[action.node]
        ids = [i for i in ids if self.s.nodes[i].closed is None]
        weak = False
        if ids:
            order, base, lp, values = self.priorities(node, ids)
            weak = len(ids) >= 4 and lp[base[0]] < -2.5
            top = order[0]

            def center(i):
                child = self.s.nodes[i].species
                arrival = child.forms[child.anchor].arrivals[0]
                return frozenset(k for a, b, _, _ in arrival.ops for k in (a, b))

            diverse = None
            if self.policy.diversity and weak:
                diverse = next((i for i in order[1:] if i != base[0] and center(i) != center(top)), None)
            for j, i in enumerate(order):
                gap = max(0.0, values[top] - values[i])
                kind = "lead" if not j else "other"
                penalty = 0.0 if not j else 0.38 + 0.14 * (j - 1) + 0.035 * min(gap, 8.0)
                due = None
                if j and self.policy.protect and i == base[0]:
                    penalty = 0.065
                    due = step + 2
                    kind = "generator_backup"
                elif j == 1 and gap <= self.policy.epsilon:
                    penalty = 0.64
                    kind = "tie_backup"
                elif i == diverse:
                    penalty = 0.39
                    kind = "different_center"
                cost = action.cost + 0.08 + penalty
                self.todo[i] = Action(i, cost, kind, step, due)
        if node.closed is None:
            if not self.policy.retries:
                node.closed = "single_pass"
            else:
                available = any(not node.species.attempted[k] for k in node.species.forms)
                n = len(node.expansion.rounds)
                if not ids:
                    wait = 0.12
                elif available:
                    wait = 0.27
                elif weak:
                    wait = 0.23
                else:
                    wait = 0.73
                kind = "switch" if available else "resample"
                self.todo[node.id] = Action(node.id, action.cost + wait + 0.12 * (n - 1), kind, step)

        # GuardedAgenda adjustment
        fresh = [x for x in self.todo.values() if x.born == step]
        viable = any(x.kind == "lead" for x in fresh)
        pending = any(x.due is not None and x.born < step for x in self.todo.values())
        recent = any(x["kind"] == "generator_backup" for x in self.history[-5:])
        for x in fresh:
            if x.kind == "lead":
                continue
            if x.kind == "generator_backup" and not (pending or recent):
                continue
            x.due = None
            if x.kind in ("resample", "switch"):
                extra = 0.83 if x.kind == "switch" else 0.95
                x.cost = action.cost + (extra if viable else 0.02)
            else:
                x.cost += 0.48

    def run(self, gen) -> dict:
        s = self.s
        while self.todo and not s._budget():
            guard.safe()
            action = self.pick()
            node = s.nodes[action.node]
            if node.closed:
                continue
            before = len(s.events)
            result = s.expand(node.id, gen, resume=True, stalled=bool(node.expansion.rounds))
            if len(s.events) == before:
                if not s._budget():
                    raise RuntimeError("open action made no progress")
                break
            self.history.append(asdict(action))
            self.counts[action.kind] += 1
            if s.events[-1].get("reuse"):
                self.counts["reused_batches"] += 1
            if s._budget():
                break
            start = time.monotonic()
            self.enqueue(action, result["new"])
            self.cost += time.monotonic() - start
        r = s.report()
        if r["reason"] == "open" and not self.todo:
            raise RuntimeError("missing frontier entries")
        r.update(
            controller=asdict(self.policy),
            weight=0.0,
            actions=self.history,
            priorities=self.records,
            dispatch=dict(self.counts),
            aliases=s.aliases,
            scheduling_seconds=self.cost,
            first_only=False,
            revision="guarded",
        )
        return r


def guarded_search(generator, initial, goal, *, limits: Limits = Limits(), seed: int = 4242, extra_cap: int = 2, calls_log=None):
    policy = Policy(strategy="generator", protect=True)
    session = SearchSession(initial, goal, limits=limits, seed=seed, extra_cap=extra_cap, policy76=policy, calls_log=calls_log)
    rep = GuardedAgenda(session, policy).run(generator)
    return rep, list(session.competing or [])
