"""Regression tests for external review defects B, C, and D (zero torch).

Covers:
  B. state_comparator.resonance_invariant_key preserves pi-atom identity
     (elem, radicals, n_h, isotope, chiral) so different species cannot collide.
  C. state_comparator.resonance_equivalent uses BFS + sorted move enumeration
     (0 false negatives on Kekule A<->B, all 650 ordered pairs across the 26
     |q|-sum <= 2 Kekule A/B forms, and all depth<=3 |q|<=1 benzene forms,
     invariant to bond dict insertion order).
  D. core.check_valence rejects out-of-table charges on strict-table elements
     (e.g. N(2+) with 5 bonds) while leaving uncovered metals untouched;
     core.resonance_equivalent rejects pure charge transfers with no bond change
     and cross-component charge transfers.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from mechgen_v1 import chem  # noqa: E402
from mechgen_v1 import core as C  # noqa: E402
from mechgen_v1 import state_comparator as sc  # noqa: E402

assert "torch" not in sys.modules, "review regression test must remain zero-torch"


def _graph(atoms, bonds):
    atom_map = {}
    for idx, item in enumerate(atoms, 1):
        key, elem, charge = item[0], item[1], item[2]
        n_h = item[3] if len(item) > 3 else 0
        mid = int(key[1:]) if key.startswith("m") and key[1:].isdigit() else idx
        atom_map[key] = C.Atom(
            elem=elem, charge=charge, radicals=0, n_h=n_h,
            map_id=mid, isotope=0, chiral=0,
        )
    bond_map = {tuple(sorted((u, v))): o for u, v, o in bonds}
    return C.Graph(atoms=atom_map, bonds=bond_map)


def _reverse_bonds(g: C.Graph) -> C.Graph:
    return C.Graph(
        atoms=dict(g.atoms),
        bonds=dict(reversed(list(g.bonds.items()))),
        stereo_bonds=dict(g.stereo_bonds),
        stereo_atoms=dict(g.stereo_atoms),
        bond_dirs=dict(g.bond_dirs),
    )


def _benzene_kekule(shift: int) -> C.Graph:
    atoms = [(f"m{i}", "C", 0) for i in range(1, 7)] + [(f"m{i}", "H", 0) for i in range(7, 13)]
    bonds = []
    for i in range(6):
        u, v = f"m{i + 1}", f"m{(i + 1) % 6 + 1}"
        order = 2 if (i % 2 == shift) else 1
        bonds.append((u, v, order))
        bonds.append((u, f"m{i + 7}", 1))
    return _graph(atoms, bonds)


def test_defect_b() -> None:
    # CH3OH vs N2H4 (implicit H): different elements/H counts must NOT collide
    ch3oh = _graph([("m1", "C", 0, 3), ("m2", "O", 0, 1)], [("m1", "m2", 1)])
    n2h4 = _graph([("m1", "N", 0, 2), ("m2", "N", 0, 2)], [("m1", "m2", 1)])
    v1, _ = sc.compare_invariant(ch3oh, n2h4)
    assert v1 is sc.Verdict.NOT_EQUAL, f"CH3OH vs N2H4 collided: {v1}"

    # CO ([C-]#[O+]) vs N2 (N#N): identical sigma skeleton & total pi+lp electrons (12)
    co = _graph([("m1", "C", -1, 0), ("m2", "O", 1, 0)], [("m1", "m2", 3)])
    n2 = _graph([("m1", "N", 0, 0), ("m2", "N", 0, 0)], [("m1", "m2", 3)])
    v2, _ = sc.compare_invariant(co, n2)
    assert v2 is sc.Verdict.NOT_EQUAL, f"CO vs N2 collided: {v2}"

    # Valid resonance pairs must remain EQUAL
    bz_a, bz_b = _benzene_kekule(0), _benzene_kekule(1)
    v3, _ = sc.compare_invariant(bz_a, bz_b)
    assert v3 is sc.Verdict.EQUAL, f"Benzene Kekule should be EQUAL, got {v3}"

    carb_a = _graph(
        [("m1", "C", 0, 1), ("m2", "C", 0, 0), ("m3", "O", 0, 0), ("m4", "O", -1, 0)],
        [("m1", "m2", 1), ("m2", "m3", 2), ("m2", "m4", 1)],
    )
    carb_b = _graph(
        [("m1", "C", 0, 1), ("m2", "C", 0, 0), ("m3", "O", -1, 0), ("m4", "O", 0, 0)],
        [("m1", "m2", 1), ("m2", "m3", 1), ("m2", "m4", 2)],
    )
    v4, _ = sc.compare_invariant(carb_a, carb_b)
    assert v4 is sc.Verdict.EQUAL, f"Carboxylate resonance should be EQUAL, got {v4}"
    print("DEFECT_B_OK")


def test_defect_c() -> None:
    bz_a, bz_b = _benzene_kekule(0), _benzene_kekule(1)

    # 1. Exact Kekule A <-> B (6-step move sequence) matches chem.equivalent and bond order reversal
    ok_k, info_k = sc.resonance_equivalent(bz_a, bz_b)
    ok_k_rev, _ = sc.resonance_equivalent(_reverse_bonds(bz_a), _reverse_bonds(bz_b))
    match_k = chem.equivalent(bz_a, bz_b)
    assert ok_k and ok_k_rev and match_k.ok, (ok_k, ok_k_rev, match_k, info_k)

    # 2. All ordered pairs across both Kekule seeds + |q| sum <= 2 (26 states, 650 pairs)
    #    must return True with 0 false negatives and 0 bond-dict-order flips.
    seen_q2 = {}
    for seed in (bz_a, bz_b):
        seen_q2[sc.state_key(seed)] = seed
        q = deque([(seed, 0)])
        while q:
            cur, d = q.popleft()
            if d >= 2:
                continue
            for mv in sc._resonance_moves(cur, None):
                nxt = sc._apply_move(cur, mv)
                if sum(abs(a.charge) for a in nxt.atoms.values()) > 2:
                    continue
                k = sc.state_key(nxt)
                if k not in seen_q2:
                    seen_q2[k] = nxt
                    q.append((nxt, d + 1))
    forms_q2 = list(seen_q2.values())
    false_neg = 0
    order_flips = 0
    for i, fa in enumerate(forms_q2):
        for j, fb in enumerate(forms_q2):
            if i == j:
                continue
            ok_sc, _ = sc.resonance_equivalent(fa, fb)
            if not ok_sc:
                false_neg += 1
            if i == 0 or (j - i) % 11 == 0:
                ok_rev, _ = sc.resonance_equivalent(_reverse_bonds(fa), _reverse_bonds(fb))
                if ok_sc != ok_rev:
                    order_flips += 1
    assert false_neg == 0, f"resonance_equivalent had {false_neg} false negatives on {len(forms_q2)} states"
    assert order_flips == 0, f"resonance_equivalent depended on bond dict order in {order_flips} cases"

    # 3. Every state within 3 moves of Kekule A (|q| <= 1, 63 states) must be reachable from A
    #    via BFS (old DFS falsely returned not_reachable on depth-3 states).
    seen_d3 = {sc.state_key(bz_a): bz_a}
    q = deque([(bz_a, 0)])
    while q:
        cur, d = q.popleft()
        if d >= 3:
            continue
        for mv in sc._resonance_moves(cur, None):
            nxt = sc._apply_move(cur, mv)
            if any(abs(a.charge) > 1 for a in nxt.atoms.values()):
                continue
            k = sc.state_key(nxt)
            if k not in seen_d3:
                seen_d3[k] = nxt
                q.append((nxt, d + 1))
    d3_fail = 0
    d3_flip = 0
    for fb in seen_d3.values():
        if sc.state_key(fb) == sc.state_key(bz_a):
            continue
        ok_sc, _ = sc.resonance_equivalent(bz_a, fb)
        ok_rev, _ = sc.resonance_equivalent(_reverse_bonds(bz_a), _reverse_bonds(fb))
        if not ok_sc:
            d3_fail += 1
        if ok_sc != ok_rev:
            d3_flip += 1
    assert d3_fail == 0, f"depth<=3 reachability had {d3_fail} false negatives"
    assert d3_flip == 0, f"depth<=3 reachability flipped on bond reversal {d3_flip} times"

    print(f"DEFECT_C_OK q2_forms={len(forms_q2)} q2_pairs={len(forms_q2) * (len(forms_q2) - 1)} d3_forms={len(seen_d3)}")


def test_defect_d() -> None:
    # Out-of-table charge on strict-table element N(2+) with 5 single bonds
    n2p = _graph(
        [("m1", "N", 2)] + [(f"m{i}", "H", 0) for i in range(2, 7)],
        [("m1", f"m{i}", 1) for i in range(2, 7)],
    )
    bad_n = C.check_valence(n2p)
    assert bad_n and "严格价态表" in bad_n[0], f"N(2+) 5-bond should fail strict valence check: {bad_n}"

    # Uncovered metal atom remains accepted
    na = _graph([("m1", "Na", 0), ("m2", "O", 0), ("m3", "H", 0)], [("m1", "m2", 1), ("m2", "m3", 1)])
    assert C.check_valence(na) == [], f"Metal atom should remain exempt: {C.check_valence(na)}"

    # Pure charge transfer without bond changes: S(2-)+S(2+) vs S+S
    s_ion = _graph([("m1", "S", -2), ("m2", "S", 2)], [])
    s_neu = _graph([("m1", "S", 0), ("m2", "S", 0)], [])
    ok_redox, why_redox = C.resonance_equivalent(s_ion, s_neu)
    assert not ok_redox, f"S(2-)+S(2+) vs S+S must NOT be resonance: {why_redox}"

    # Cross-component charge transfer combined with valid ring Kekule flip
    cc_a = _graph(
        [("m1", "C", 0), ("m2", "C", 0), ("m3", "C", 0), ("m4", "N", -1), ("m5", "C", 0), ("m6", "C", 0), ("m7", "O", 0)],
        [("m1", "m2", 2), ("m2", "m3", 1), ("m3", "m4", 2), ("m4", "m5", 1), ("m5", "m6", 2), ("m6", "m1", 1)],
    )
    cc_b = _graph(
        [("m1", "C", 0), ("m2", "C", 0), ("m3", "C", 0), ("m4", "N", 0), ("m5", "C", 0), ("m6", "C", 0), ("m7", "O", -1)],
        [("m1", "m2", 1), ("m2", "m3", 2), ("m3", "m4", 1), ("m4", "m5", 2), ("m5", "m6", 1), ("m6", "m1", 2)],
    )
    ok_cc, why_cc = C.resonance_equivalent(cc_a, cc_b)
    assert not ok_cc, f"Cross-component charge transfer must NOT be resonance: {why_cc}"

    # Valid intra-ring resonance remains True: C1=CC=[N-]C=C1 vs [C-]1=CC=NC=C1
    pyr_a = _graph(
        [("m1", "C", 0), ("m2", "C", 0), ("m3", "C", 0), ("m4", "N", -1), ("m5", "C", 0), ("m6", "C", 0)],
        [("m1", "m2", 2), ("m2", "m3", 1), ("m3", "m4", 2), ("m4", "m5", 1), ("m5", "m6", 2), ("m6", "m1", 1)],
    )
    pyr_b = _graph(
        [("m1", "C", -1), ("m2", "C", 0), ("m3", "C", 0), ("m4", "N", 0), ("m5", "C", 0), ("m6", "C", 0)],
        [("m1", "m2", 1), ("m2", "m3", 2), ("m3", "m4", 1), ("m4", "m5", 2), ("m5", "m6", 1), ("m6", "m1", 2)],
    )
    ok_pyr, why_pyr = C.resonance_equivalent(pyr_a, pyr_b)
    assert ok_pyr, f"Valid ring resonance should be True: {why_pyr}"
    print("DEFECT_D_OK")


def main() -> None:
    test_defect_b()
    test_defect_c()
    test_defect_d()
    print("REVIEW_REGRESSIONS_OK")


if __name__ == "__main__":
    main()
