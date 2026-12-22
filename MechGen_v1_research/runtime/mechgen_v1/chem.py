"""Mapped graph validation and bounded, witness-producing resonance checks (F0_v2 bucket).

Zero torch import.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import sys

from . import core as C
from . import guard
from . import state_comparator as sc
from .op_decomposer import _atom_ok, _atom_state

# Match runtime 118-element recognition (element recognition != model support).
_ALL_SYMBOLS = frozenset("""
H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn
Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce
Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn
Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og
""".split())
assert len(_ALL_SYMBOLS) == 118 and C.ELEMENTS_OK <= _ALL_SYMBOLS
C.ELEMENTS_OK = _ALL_SYMBOLS


def key(g) -> str:
    return hashlib.sha256(g.signature().encode()).hexdigest()


def bucket(g) -> str:
    """F0_v2 sound resonance bucket invariant (fixed atoms, sigma-skeleton, stereo, per-component charge)."""
    atoms = tuple(sorted((k, fixed(a)) for k, a in g.atoms.items()))
    bonds = tuple(sorted(g.bonds.keys()))
    sb = tuple(sorted(g.stereo_bonds.items()))
    sa = tuple(sorted(g.stereo_atoms.items()))
    comp_q = tuple(sorted((min(c), sum(g.atoms[k].charge for k in c)) for c in components(g)))
    return hashlib.sha256(repr((atoms, bonds, sb, sa, comp_q)).encode()).hexdigest()


def validate(g) -> None:
    if not g.atoms:
        raise ValueError("empty graph")
    for k, a in g.atoms.items():
        if type(a.map_id) is not int or a.map_id <= 0 or k != f"m{a.map_id}":
            raise ValueError("positive unique m{map_id} keys required")
        if any(type(v) is not int for v in (a.charge, a.radicals, a.n_h, a.isotope, a.chiral)):
            raise ValueError("non-integer atom fields")
        if a.radicals:
            raise ValueError("radicals outside closed-shell scope")
    if any(type(o) is not int for o in g.bonds.values()):
        raise ValueError("non-integer bond")
    errors = sc.malformed_problems(g) + C.check_atom_fields(g)
    if errors:
        raise ValueError(errors[:3])
    idx = sc.graph_index(g)
    for k, a in g.atoms.items():
        if a.elem == "H":
            electrons, order = _atom_state(g, k, idx)
            if electrons not in (0, 2) or order > electrons // 2:
                raise ValueError("unsupported hydrogen endpoint")


def fixed(a):
    return (a.elem, a.isotope, a.radicals, a.n_h, a.chiral)


def replay(g, ops):
    """Apply a single reaction edge, validating each operation independently."""
    if not 1 <= len(ops) <= 24:
        raise ValueError("expected 1..24 edits")
    charge = C.total_charge(g)
    for i, j, kind, which in ops:
        if i >= j:
            raise ValueError("noncanonical endpoints")
        g = sc.apply_op(g, i, j, kind, which)
        if g is None:
            raise ValueError("illegal edit")
        idx = sc.graph_index(g)
        for k in (i, j):
            state = _atom_state(g, k, idx)
            if state is not None and not _atom_ok(g.atoms[k].elem, *state):
                raise ValueError("electron constraint")
    validate(g)
    if C.total_charge(g) != charge:
        raise ValueError("charge changed")
    return g


@dataclass(frozen=True)
class Match:
    status: str
    reason: str
    witness: tuple = ()
    explored: int = 0

    @property
    def ok(self) -> bool:
        return self.status in ("exact", "resonance")


def apply_switch(g, moves):
    for move in moves:
        i, j, kind, which = move
        if tuple(move) not in sc._resonance_moves(g, {(i, j)}) or (i, j) in g.stereo_bonds:
            raise ValueError("unverified resonance move")
        g = sc._apply_move(g, move)
        validate(g)
    return g


def equivalent(a, b, budget: int = 256, expired=None) -> Match:
    """Bounded, witness-producing legal-move resonance equivalence proof."""
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid verification budget")
    try:
        validate(a)
        validate(b)
    except ValueError as exc:
        return Match("uncomparable", str(exc))
    if a.atoms.keys() != b.atoms.keys() or any(fixed(v) != fixed(b.atoms[k]) for k, v in a.atoms.items()):
        return Match("different", "atom_fields")
    if a.bonds.keys() != b.bonds.keys():
        return Match("different", "connectivity")
    if a.stereo_bonds != b.stereo_bonds or a.stereo_atoms != b.stereo_atoms:
        return Match("different", "stereo")
    if C.total_charge(a) != C.total_charge(b):
        return Match("different", "charge")
    if sc.state_key(a) == sc.state_key(b):
        return Match("exact", "state_key")
    if not budget:
        return Match("unconfirmed", "move_budget")
    for comp in components(a):
        if sum(a.atoms[k].charge - b.atoms[k].charge for k in comp):
            return Match("different", "component_charge")
    region, _, _ = sc._diff_region(a, b)
    edges = {
        p for p in a.bonds
        if p[0] in region and p not in a.stereo_bonds
        and all(a.atoms[k].elem != "H" for k in p)
    }
    goal = sc.state_key(b)
    seen = {key(a): 0}
    explored = 0
    cut = False

    def visit(g, path):
        nonlocal explored, cut
        if len(path) >= sc.RESONANCE_MAX_DEPTH:
            cut = True
            return None
        if expired and expired():
            return Match("unconfirmed", "time", explored=explored)

        def priority(m):
            i, j, kind, w = m
            d = 1 if kind == "FORM" else -1
            z = j if w == i else i
            delta = b.bonds[i, j] - g.bonds[i, j]
            dw = b.atoms[w].charge - g.atoms[w].charge
            dz = b.atoms[z].charge - g.atoms[z].charge
            return (abs(delta - d) - abs(delta), abs(dw - d) + abs(dz + d) - abs(dw) - abs(dz), m)

        for move in sorted(sc._resonance_moves(g, edges), key=priority):
            if explored >= budget or (expired and expired()):
                return Match("unconfirmed", "move_budget" if explored >= budget else "time", explored=explored)
            explored += 1
            nxt = sc._apply_move(g, move)
            if C.check_atom_fields(nxt):
                continue
            new_path = path + (move,)
            if sc.state_key(nxt) == goal:
                return Match("resonance", "verified_moves", new_path, explored)
            s = key(nxt)
            if seen.get(s, sys.maxsize) <= len(new_path):
                continue
            seen[s] = len(new_path)
            result = visit(nxt, new_path)
            if result is not None:
                return result
        return None

    result = visit(a, ())
    if result:
        return result
    if cut:
        return Match("unconfirmed", "depth", explored=explored)
    return Match("different", "unreachable", explored=explored)


def components(g):
    adj, _ = sc.graph_index(g)
    left = set(g.atoms)
    while left:
        queue = [min(left)]
        found = set()
        while queue:
            v = queue.pop()
            if v in found:
                continue
            found.add(v)
            queue.extend(w for w, _ in adj[v] if w not in found)
        left -= found
        yield frozenset(found)


def select(g, keys):
    """Select a union of whole components, never a connected substructure."""
    keys = set(keys)
    if not keys or not keys <= g.atoms.keys():
        raise ValueError("missing product atoms")
    if any((a in keys) != (b in keys) for a, b in g.bonds):
        raise ValueError("product still attached")

    def subset(table):
        return {p: v for p, v in table.items() if p[0] in keys}

    return C.Graph(
        {k: v for k, v in g.atoms.items() if k in keys},
        subset(g.bonds),
        subset(g.stereo_bonds),
        subset(g.stereo_atoms),
        subset(g.bond_dirs),
    )


class Target:
    def __init__(self, initial, goal, mode: str = "full", budget: int = 256):
        if mode not in ("full", "products"):
            raise ValueError("expected full or products")
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid verification budget")
        validate(initial)
        validate(goal)
        self.mode, self.budget = mode, budget
        self.goal = goal.canonical()
        self.inventory = {k: (a.elem, a.isotope) for k, a in initial.atoms.items()}
        self.charge = C.total_charge(initial)
        if not goal.atoms.keys() <= initial.atoms.keys():
            raise ValueError("target references unknown maps")
        for k, a in goal.atoms.items():
            if (a.elem, a.isotope) != self.inventory[k]:
                raise ValueError("mapped element or isotope mismatch")
        if mode == "full" and initial.atoms.keys() != goal.atoms.keys():
            raise ValueError("incomplete full target")
        if initial.atoms.keys() == goal.atoms.keys() and C.total_charge(goal) != self.charge:
            raise ValueError("total charge mismatch")

    def match(self, g, expired=None) -> Match:
        try:
            validate(g)
        except ValueError as exc:
            return Match("uncomparable", str(exc))
        if (
            {k: (a.elem, a.isotope) for k, a in g.atoms.items()} != self.inventory
            or C.total_charge(g) != self.charge
        ):
            return Match("uncomparable", "inventory_or_charge")
        if self.mode == "products":
            try:
                g = select(g, self.goal.atoms)
            except ValueError:
                return Match("different", "attached")
        return equivalent(g, self.goal, self.budget, expired)
