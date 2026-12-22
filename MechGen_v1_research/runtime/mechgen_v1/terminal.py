"""Full-system endpoint proofs. Zero torch, no model or reference-state access."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from .chem import C, apply_switch, components, equivalent, fixed, key, sc, validate


class Unsupported(ValueError):
    pass


def check(g) -> None:
    if (
        g.stereo_bonds or g.stereo_atoms or g.bond_dirs
        or any(a.chiral or a.radicals for a in g.atoms.values())
    ):
        raise Unsupported("stereo or open-shell input")
    if len(g.atoms) > 192:
        raise Unsupported("atom limit")
    validate(g)


def decode(data: dict):
    """Read the compact JSON graph format. Reject duplicate keys before using dicts."""
    if set(data) != {"atoms", "bonds", "stereo"}:
        raise ValueError("unknown or missing graph field")
    atoms = {k: C.Atom(e, q, r, h, m, i, c) for k, e, q, r, h, m, i, c in data["atoms"]}
    bonds = {tuple(sorted((i, j))): n for i, j, n in data["bonds"]}
    if len(atoms) != len(data["atoms"]) or len(bonds) != len(data["bonds"]):
        raise ValueError("duplicate atom or edge")
    if data["stereo"]:
        raise Unsupported("bond stereo")
    g = C.Graph(atoms, bonds)
    check(g)
    return g


def encode(g) -> dict:
    check(g)
    return dict(
        atoms=[[k, a.elem, a.charge, a.radicals, a.n_h, a.map_id, a.isotope, a.chiral]
               for k, a in sorted(g.atoms.items())],
        bonds=[[i, j, n] for (i, j), n in sorted(g.bonds.items())],
        stereo=[],
    )


def remap(g, p: dict):
    """Rename a graph, retaining the chemistry. Caller supplies a full bijection."""
    if g.stereo_bonds or g.stereo_atoms or g.bond_dirs or any(a.chiral for a in g.atoms.values()):
        raise Unsupported("stereo renumbering")
    if p.keys() != g.atoms.keys() or len(set(p.values())) != len(p):
        raise ValueError("not a bijection")
    return C.Graph(
        {p[i]: replace(a, map_id=int(p[i][1:])) for i, a in g.atoms.items()},
        {(p[i], p[j]): n for (i, j), n in g.bonds.items()},
    )


def independent(g, *, target: bool = False):
    """Assign ID space 1..192 or 1001..1192."""
    if not g.atoms or any(type(i) is not str for i in g.atoms):
        raise ValueError("expected local string handles")
    if any(i not in g.atoms or j not in g.atoms for i, j in g.bonds):
        raise ValueError("missing endpoint")
    if len(g.atoms) > 192:
        raise Unsupported("atom limit")
    adj = sc.graph_index(g)[0]
    order = sorted(
        g.atoms,
        key=lambda i: (fixed(g.atoms[i]), g.atoms[i].charge,
                       sorted((o, g.atoms[j].elem) for j, o in adj[i])),
    )
    p = {i: f"m{j}" for j, i in enumerate(order, 1001 if target else 1)}
    out = remap(g, p)
    check(out)
    return out, p


def pairs(seq, src, dst, full: bool = False) -> dict:
    p, used = {}, set()
    for i, j in seq:
        if i not in src.atoms or j not in dst.atoms or i in p or j in used:
            raise ValueError("unknown or repeated atom in constraints")
        p[i] = j
        used.add(j)
    if full and (len(p) != len(src.atoms) or len(p) != len(dst.atoms)):
        raise ValueError("incomplete mapping")
    return p


@dataclass(frozen=True)
class Proof:
    status: str
    reason: str
    mapping: tuple = ()
    witness: tuple = ()
    explored: int = 0
    branches: int = 0
    mappings: int = 0

    @property
    def ok(self) -> bool:
        return self.status in ("exact", "resonance")


class Cut(Exception):
    pass


class Work:
    def __init__(self, limit: int, expired):
        self.limit, self.expired = limit, expired
        self.branches = self.moves = self.maps = 0

    def poll(self):
        if self.expired and self.expired():
            raise Cut("time")

    def branch(self):
        self.poll()
        if self.branches >= self.limit:
            raise Cut("branch_budget")
        self.branches += 1

    def result(self, status, why, p=None, moves=()):
        return Proof(
            status, why, tuple(sorted((p or {}).items())), tuple(moves),
            self.moves, self.branches, self.maps,
        )


def layer(g, initial, pins, skeleton):
    charge = {}
    for component in components(g):
        q = sum(g.atoms[i].charge for i in component)
        for i in component:
            charge[i] = (len(component), q)
    labels, adj = {}, {i: {} for i in g.atoms}
    for i, a in g.atoms.items():
        prior = (fixed(initial.atoms[i]), initial.atoms[i].charge) if initial else ()
        labels[i] = (fixed(a), charge[i], None if skeleton else a.charge, prior, pins.get(i))
    old = initial.bonds if initial else {}
    for i, j in g.bonds.keys() | old.keys():
        bond = g.bonds.get((i, j), 0)
        adj[i][j] = adj[j][i] = (int(bool(bond)) if skeleton else bond, old.get((i, j), 0))
    return labels, adj


def correspondences(v, t, s, st, locks, skeleton, work):
    """Paired color refinement followed by bounded, lazy backtracking."""
    left, la = layer(v, s, {i: i for i in locks}, skeleton)
    right, ra = layer(t, st, {j: i for i, j in locks.items()}, skeleton)
    if Counter(left.values()) != Counter(right.values()):
        return
    table = {}
    left, right = [
        {i: table.setdefault(x, len(table)) for i, x in row.items()}
        for row in (left, right)
    ]
    for _ in range(len(left)):
        work.poll()
        ids = {}

        def refine(colors, adj):
            result = {}
            for i in sorted(colors):
                desc = (colors[i], tuple(sorted((e, colors[j]) for j, e in adj[i].items())))
                result[i] = ids.setdefault(desc, len(ids))
            return result

        old_count = len(set(left.values()))
        left, right = refine(left, la), refine(right, ra)
        if Counter(left.values()) != Counter(right.values()):
            return
        if len(ids) == old_count:
            break

    domain = defaultdict(list)
    for j in sorted(right):
        domain[right[j]].append(j)
    twins = {
        j: (t.atoms[j].charge, tuple(sorted((k, e, t.bonds.get(tuple(sorted((j, k))), 0)) for k, e in ra[j].items())))
        for j in right
    }
    order = []
    remaining = set(left)
    while remaining:
        work.poll()
        i = min(
            remaining,
            key=lambda x: (len(domain[left[x]]), -sum(k not in remaining for k in la[x]), -len(la[x]), x),
        )
        order.append(i)
        remaining.remove(i)
    p, used = {}, set()

    def visit(n):
        if n == len(order):
            yield p.copy()
            return
        i = order[n]
        tried = set()
        for j in domain[left[i]]:
            if j in used or twins[j] in tried:
                continue
            tried.add(twins[j])
            work.branch()
            if any(ra[j].get(p[k]) != edge for k, edge in la[i].items() if k in p):
                continue
            p[i] = j
            used.add(j)
            yield from visit(n + 1)
            used.remove(j)
            del p[i]

    yield from visit(0)


class Endpoint:
    """Reference is allowed only in strict and symmetric diagnostics."""

    def __init__(
        self, initial, goal, mode: str = "free", *,
        reference=(), locks=(), budget: int = 256, branches: int = 8192, resonance: bool = True,
    ):
        check(initial)
        check(goal)
        if mode not in ("free", "strict", "symmetric", "locked"):
            raise ValueError("unknown endpoint mode")
        if any(type(n) is not int or n < 0 for n in (budget, branches)):
            raise ValueError("invalid budget")
        if type(resonance) is not bool:
            raise ValueError("invalid resonance flag")
        self.initial, self.goal = initial.canonical(), goal.canonical()
        self.mode, self.budget, self.branches, self.resonance = mode, budget, branches, resonance
        if (reference and mode not in ("strict", "symmetric")) or (locks and mode != "locked"):
            raise ValueError("unexpected constraints in this mode")
        self.locks = pairs(locks, initial, goal)
        self.ref = pairs(reference, initial, goal, True) if mode in ("strict", "symmetric") else {}
        self.prior = remap(initial, self.ref) if mode == "symmetric" else None

    def _identities(self, v) -> bool:
        return (
            self.initial.atoms.keys() == v.atoms.keys()
            and all((a.elem, a.isotope) == (v.atoms[i].elem, v.atoms[i].isotope)
                    for i, a in self.initial.atoms.items())
        )

    def _aligned(self, p):
        if self.mode == "strict" and p != self.ref:
            raise ValueError("reference mismatch")
        if not self.locks.items() <= p.items():
            raise ValueError("lock mismatch")
        if self.prior and sc.state_key(remap(self.initial, p)) != sc.state_key(self.prior):
            raise ValueError("not an initial symmetry")
        return remap(self.goal, {j: i for i, j in p.items()})

    def verify(self, v, proof: Proof) -> None:
        check(v)
        if not self._identities(v):
            raise ValueError("identity mismatch")
        if proof.status not in ("exact", "resonance") or bool(proof.witness) != (proof.status == "resonance"):
            raise ValueError("invalid proof status")
        if len(proof.witness) > min(self.budget, sc.RESONANCE_MAX_DEPTH) or (proof.witness and not self.resonance):
            raise ValueError("proof outside budget")
        t = self._aligned(pairs(proof.mapping, v, self.goal, True))
        if any(v.atoms[i].elem == "H" or v.atoms[j].elem == "H" for i, j, _, _ in proof.witness):
            raise ValueError("hydrogen resonance")
        if sc.state_key(apply_switch(v, proof.witness)) != sc.state_key(t):
            raise ValueError("wrong terminal graph")

    def match(self, v, expired=None) -> Proof:
        w = Work(self.branches, expired)
        try:
            check(v)
        except (ValueError, TypeError) as e:
            return w.result("uncomparable", str(e))
        if not self._identities(v):
            return w.result("uncomparable", "identity")
        t = self.goal
        if (
            len(v.atoms) != len(t.atoms) or len(v.bonds) != len(t.bonds)
            or C.total_charge(v) != C.total_charge(t)
            or Counter(map(fixed, v.atoms.values())) != Counter(map(fixed, t.atoms.values()))
        ):
            return w.result("different", "inventory_connectivity_or_charge")
        pending = None
        try:
            w.poll()
            for skeleton in ([False, True] if self.resonance else [False]):
                if self.mode == "strict":
                    candidates = [self.ref]
                else:
                    candidates = correspondences(
                        v, t, self.initial if self.prior else None,
                        self.prior, self.locks, skeleton, w,
                    )
                for p in candidates:
                    w.poll()
                    w.maps += 1
                    aligned = self._aligned(p)
                    if not skeleton:
                        if sc.state_key(v) == sc.state_key(aligned):
                            return w.result("exact", "verified_bijection", p)
                        continue
                    result = equivalent(v, aligned, self.budget - w.moves, expired)
                    w.moves += result.explored
                    if result.ok:
                        proof = w.result(result.status, result.reason, p, result.witness)
                        self.verify(v, proof)
                        return proof
                    if result.status in ("unconfirmed", "uncomparable"):
                        pending = result.reason
                        if w.moves >= self.budget:
                            break
            if pending:
                return w.result("unconfirmed", pending)
            return w.result("different", "no_equivalence")
        except Cut as e:
            return w.result("unconfirmed", str(e))
