"""Node candidate pools and F0_v2 representation selection.

Embeds the frozen expansion policy constants (no external freeze.json dependency).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math

from . import guard
from .chem import C, bucket, equivalent, key, replay, validate
from .sampler import BATCH, ColdStream, identify

FROZEN_EXPANSION_POLICY = {
    "schedule": ["base", "warm", "warm", "warm"],
    "ranker": "mass",
    "capacity": 128,
    "min_batches": 2,
    "patience": 1,
    "max_new": 1,
}


def frozen_policy() -> dict:
    return dict(FROZEN_EXPANSION_POLICY, schedule=list(FROZEN_EXPANSION_POLICY["schedule"]))


@dataclass(frozen=True)
class Arrival:
    source: str
    ops: tuple
    score: float
    batch: int
    row: int
    seed: int
    mode: str


@dataclass
class Form:
    graph: C.Graph
    switch: tuple = ()
    arrivals: list = field(default_factory=list)

    @property
    def score(self) -> float:
        return max((e.score for e in self.arrivals), default=0.0)


class Species:
    """The anchor is immutable in the path. Switching carries a replayable proof."""

    def __init__(self, g, arrival=None):
        validate(g)
        self.anchor = key(g)
        self.forms = {self.anchor: Form(g.canonical(), (), [arrival] if arrival else [])}
        self.attempted = Counter()
        self.active = None

    @property
    def graph(self):
        return self.forms[self.anchor].graph

    def attach(self, g, arrival, budget: int, expired=None):
        proof = equivalent(self.graph, g, budget, expired)
        if proof.ok:
            form = self.forms.setdefault(key(g), Form(g.canonical(), proof.witness))
            if arrival is not None:
                form.arrivals.append(arrival)
        return proof

    def choose(self, stalled: bool = False):
        """F0_v2 stalled minimum-charge tiebreak over unattempted resonance forms."""
        ordered = sorted(self.forms, key=lambda k: self.forms[k].score, reverse=True)
        if self.active is None:
            self.active = ordered[0]
        elif stalled:
            unattempted = [k for k in ordered if not self.attempted[k]]
            if len(unattempted) > 1:
                unattempted.sort(
                    key=lambda k: (
                        sum(abs(x.charge) for x in self.forms[k].graph.atoms.values()),
                        -self.forms[k].score,
                    )
                )
            self.active = unattempted[0] if unattempted else self.active
        self.attempted[self.active] += 1
        return self.active


class Children:
    def __init__(self, limit: int = 128, budget: int = 256):
        if type(limit) is not int or not 1 <= limit <= 128:
            raise ValueError("capacity must be 1..128")
        self.limit, self.budget = limit, budget
        self.groups = {}
        self.exact = {}
        self.by_bucket = defaultdict(list)
        self.audit = []
        self.rejected = Counter()

    def add(self, g, arrival, expired=None):
        sig = key(g)
        if sig in self.exact:
            group = self.exact[sig]
            self.groups[group].forms[sig].arrivals.append(arrival)
            return group, False
        inv = bucket(g)
        for group in self.by_bucket[inv]:
            proof = self.groups[group].attach(g, arrival, self.budget, expired)
            self.audit.append((group, sig, proof.status, proof.reason, proof.explored))
            if proof.ok:
                self.exact[sig] = group
                return group, False
        if len(self.groups) >= self.limit:
            self.rejected["capacity"] += 1
            return None, False
        self.groups[sig] = Species(g, arrival)
        self.by_bucket[inv].append(sig)
        self.exact[sig] = sig
        return sig, True

    def ingest(self, source, batch: dict, expired=None) -> list:
        src = key(source)
        new = []
        for i, r in sorted(enumerate(batch["rows"]), key=lambda x: x[1]["model_lp"], reverse=True):
            if r["reject"]:
                self.rejected[r["reject"]] += 1
                continue
            e = Arrival(
                src, tuple(map(tuple, r["ops"])), r["model_lp"], batch["round"],
                i, batch["seed"], batch["mode"],
            )
            if not math.isfinite(e.score):
                raise ValueError("non-finite probability")
            try:
                g = replay(source, e.ops)
            except ValueError:
                self.rejected["illegal_replay"] += 1
                continue
            if identify(g) != (r["state"], r["exact"]):
                raise ValueError("replay and sampler disagree")
            group, created = self.add(g, e, expired)
            if created:
                new.append(group)
        return new


class Expansion:
    def __init__(self, species: Species, seed: int, limit: int = 128, budget: int = 256, max_batches: int = 8, policy=None, calls_log=None, run_seed: int | None = None):
        self.species, self.seed = species, seed
        self.run_seed = seed if run_seed is None else run_seed
        self.children = Children(limit, budget)
        self.policy = policy or frozen_policy()
        self.max_batches = max_batches
        self.rounds = []
        self.previous = set()
        self.switches = 0
        self._calls_log = calls_log if calls_log is not None else []

    @property
    def pause(self):
        n = len(self.rounds)
        if len(self.children.groups) >= self.children.limit:
            return "capacity"
        if n >= self.max_batches:
            return "budget"
        if n >= len(self.policy["schedule"]):
            return "reserve"
        if n >= self.policy["min_batches"] and self.children.groups:
            tail = self.rounds[-self.policy["patience"]:]
            if len(tail) == self.policy["patience"] and all(r["new"] <= self.policy["max_new"] for r in tail):
                return "low_yield"
        return None

    def draw(self, model, stalled: bool = False, expired=None):
        if self.pause in ("capacity", "budget"):
            raise ValueError("node exhausted")
        guard.safe()
        if expired and expired():
            raise TimeoutError("time budget")
        previous = self.species.active
        sig = self.species.choose(stalled)
        form = self.species.forms[sig]
        j = len(self.rounds)
        schedule = self.policy["schedule"]
        mode = schedule[j] if j < len(schedule) else ("base", "explore")[(j - len(schedule)) % 2]
        stream = ColdStream(model, form.graph, self.run_seed, self._calls_log)
        stream.round = j
        stream.previous = self.previous
        b = stream.next(mode)
        del stream
        new = self.children.ingest(form.graph, b, expired)
        self.switches += int(previous is not None and sig != previous)
        self.rounds.append(
            dict(
                source=sig, batch=j, seed=b["seed"], mode=mode, draws=BATCH,
                new=len(new), ms=b["ms"], encoded=b["encoded"],
            )
        )
        return new
