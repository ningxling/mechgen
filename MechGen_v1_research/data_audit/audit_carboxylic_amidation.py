"""Zero-torch reproducible training data audit for carboxylic acid amidation
and hydrazide/hydrazine subsets in MechGen G2.6 (FlowER_clean v3).

Strictly read-only against:
  - D:\\机理生成\\MechGen_G26\\runs\\g26_flower_v3_m2\\plan.json
  - D:\\机理生成\\MechGen_G26_data\\flower_clean\\*

NEVER imports torch. NEVER reads holdout/val/test/reserve.
Enforces Windows 2,048 MiB Job Object memory guard via common_clean.guard.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DATA_DIR = Path(r"D:\机理生成\MechGen_G26_data")
FLOWER_DIR = DATA_DIR / "flower_clean"
PLAN_PATH = Path(r"D:\机理生成\MechGen_G26\runs\g26_flower_v3_m2\plan.json")
OUT_DIR = Path(__file__).resolve().parent

for _p in (str(DATA_DIR),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_clean as CC  # installs _RejectTorch + 2048 MiB guard
import numpy as np
from chem import C, replay
from rdkit import Chem

CC.assert_no_torch()
guard = CC.guard

C_IDX = CC.ELEM2IDX["C"]
N_IDX = CC.ELEM2IDX["N"]
O_IDX = CC.ELEM2IDX["O"]
H_IDX = CC.ELEM2IDX["H"]

# ---------------------------------------------------------------------------
# Reagent / activator / additive / solvent SMARTS (matched on whole fragments
# that do NOT contain the tracked substrate reaction atoms c_key or n_key).
# ---------------------------------------------------------------------------
ACTIVATOR_SMARTS: List[Tuple[str, str, object]] = [
    ("carbodiimide", "DCC/EDC/DIC", Chem.MolFromSmarts("[#7]=[#6]=[#7]")),
    ("carbodiimide", "carbodiimide_prot", Chem.MolFromSmarts("[#7+]=[#6]=[#7]")),
    ("uronium_aminium", "HATU/HBTU/TBTU/etc", Chem.MolFromSmarts("[#6](=[#7+;!R])([#7])[#8][#7]")),
    ("uronium_aminium", "COMU/oxime_uronium", Chem.MolFromSmarts("[#6](=[#7+;!R])([#7])[#8][#7]=[#6]")),
    ("uronium_aminium", "TCFH/chlorouronium", Chem.MolFromSmarts("[#6](=[#7+;!R])([#7])[Cl]")),
    ("phosphonium_phosphoric", "BOP/PyBOP/PyAOP", Chem.MolFromSmarts("[P+]([#7])([#7])[#7]")),
    ("phosphonium_phosphoric", "T3P_like", Chem.MolFromSmarts("O=P1OP(=O)OP(=O)O1")),
    ("phosphonium_phosphoric", "DPPA", Chem.MolFromSmarts("[N-]=[N+]=NP(=O)")),
    ("phosphonium_phosphoric", "DEPC_or_phosphorocyanidate", Chem.MolFromSmarts("O=P(O)(O)C#N")),
    ("phosphonium_phosphoric", "PPh3_or_phosphine", Chem.MolFromSmarts("[PX3]([#6])([#6])[#6]")),
    ("phosphonium_phosphoric", "polyphosphate_or_phosphoryl_Cl", Chem.MolFromSmarts("[P](=O)([Cl])")),
    ("phosphonium_phosphoric", "PCl3", Chem.MolFromSmarts("ClP(Cl)Cl")),
    ("CDI", "CDI/CDT", Chem.MolFromSmarts("O=C(n1ccnc1)n1ccnc1")),
    ("CDI", "CDI_triazole", Chem.MolFromSmarts("O=C(n1cncn1)n1cncn1")),
    ("acyl_sulfonyl_anhydride", "SOCl2", Chem.MolFromSmarts("O=S(Cl)Cl")),
    ("acyl_sulfonyl_anhydride", "oxalyl_Cl", Chem.MolFromSmarts("O=C(Cl)C(=O)Cl")),
    ("acyl_sulfonyl_anhydride", "sulfonyl_Cl", Chem.MolFromSmarts("S(=O)(=O)Cl")),
    ("acyl_sulfonyl_anhydride", "sulfonic_anhydride_Tf2O", Chem.MolFromSmarts("S(=O)(=O)OS(=O)(=O)")),
    ("acyl_sulfonyl_anhydride", "chloroformate", Chem.MolFromSmarts("O=C(Cl)[#8]")),
    ("acyl_sulfonyl_anhydride", "acid_anhydride_Boc2O_etc", Chem.MolFromSmarts("O=C([#6,#8])OC(=O)[#6,#8]")),
    ("acyl_sulfonyl_anhydride", "acyl_Cl", Chem.MolFromSmarts("[#6](=O)Cl")),
    ("triazine", "CDMT/DMTMM", Chem.MolFromSmarts("c1nc([Cl,#7+])nc([#8])n1")),
    ("EEDQ_IIDQ", "EEDQ/IIDQ", Chem.MolFromSmarts("O=C(O)OC1C=CC=CN1")),
    ("boronic_acid_cat", "boronic_acid", Chem.MolFromSmarts("[BX3]([OH])[OH]")),
]

ADDITIVE_SMARTS: List[Tuple[str, object]] = [
    ("HOBt", Chem.MolFromSmarts("On1nnc2ccccc21")),
    ("HOAt", Chem.MolFromSmarts("On1nnc2cccnc21")),
    ("HOAt_Cl_or_OBt_analogue", Chem.MolFromSmarts("[#8][n]1nnc2[c,n][c,n][c,n][c,n]c12")),
    ("NHS", Chem.MolFromSmarts("O=C1CCC(=O)N1O")),
    ("HONB", Chem.MolFromSmarts("O=C1C2C3C=CC(C3)C2C(=O)N1O")),
    ("Oxyma", Chem.MolFromSmarts("C(=O)C(=NO)C#N")),
    ("DMAP", Chem.MolFromSmarts("CN(C)c1ccncc1")),
    ("PFP", Chem.MolFromSmarts("Oc1c(F)c(F)c(F)c(F)c1F")),
]

ACID_CAT_SMILES: Set[str] = {
    "Cl", "Br", "I", "F", "O=C(O)C(F)(F)F", "CS(=O)(=O)O", "Cc1ccc(S(=O)(=O)O)cc1",
    "O=S(=O)(O)O", "O=P(O)(O)O", "CC(=O)O", "O=CO",
}

COMMON_SOLVENTS_BASES_IONS: Set[str] = {
    # solvents
    "O", "CN(C)C=O", "ClCCl", "C1CCOC1", "CCOC(C)=O", "CC#N", "CO", "CCO",
    "CS(C)=O", "C1COCCO1", "Cc1ccccc1", "CCOCC", "CC(C)O", "CC(C)=O",
    "ClC(Cl)Cl", "CN1CCCC1=O", "c1ccccc1", "CCCCC", "CCCCCC", "CCCCCCC",
    "CC(C)(C)OC", "COCCOC", "CN(C)C(=O)N(C)C", "CC(=O)N(C)C", "CCCCO",
    # organic bases
    "CCN(CC)CC", "CCN(C(C)C)C(C)C", "c1ccncc1", "CN1CCOCC1", "Cc1cccc(C)n1",
    "Cc1ccncc1", "C1CCN2CCCCC2=N1", "C1CCC2=NCCCN2CC1", "CN(C)C", "CCN",
    "N", "CC(C)NC(C)C", "C1CCNCC1", "C1COCCN1", "c1cc[nH]c1", "c1cnccn1",
    "c1c[nH]cn1", "CN1CCN(C)CC1", "CN1CCCC1", "C1=CN=C[NH]1", "c1cnc[nH]1",
    # inorganic ions & counterions & small byproducts
    "[Cl-]", "[Br-]", "[I-]", "[F-]", "[OH-]", "[O-2]", "O=C([O-])[O-]",
    "O=C([O-])O", "O=C(O)O", "[Na+]", "[K+]", "[Li+]", "[Cs+]", "[Ca+2]",
    "[Mg+2]", "[Zn+2]", "[NH4+]", "F[P-](F)(F)(F)(F)F", "F[B-](F)(F)F",
    "O=S(=O)([O-])O", "O=S(=O)([O-])[O-]", "O=S(=O)([O-])C(F)(F)F",
    "O=P([O-])([O-])[O-]", "O=P([O-])([O-])O", "O=P([O-])(O)O",
    "O=C([O-])C(F)(F)F", "CC(=O)[O-]", "[Cl-].[Na+]", "O=C=O",
    "O=S=O", "O=[N+]([O-])[O-]", "O=Cl(=O)(=O)[O-]", "Cl[Al](Cl)Cl",
}

INORG_METAL_ELEMS = {"Li", "Na", "K", "Rb", "Cs", "Mg", "Ca", "Sr", "Ba", "Zn", "Cu", "Fe", "Pd", "Pt", "Ni", "Al", "B", "Ti", "Sn", "Si"}


def _group_blocks_np(reader: CC.NpzCacheReader) -> List[Tuple[int, int]]:
    """Exact match to train_g26.py:TrainCache.group_block_ids / clean_flower.py:group_blocks."""
    n = reader.n
    if n == 0:
        return []
    blocks: List[Tuple[int, int]] = []
    start = 0
    a0, a1 = int(reader.atom_off[0]), int(reader.atom_off[1])
    prev_n = a1 - a0
    prev_key = reader.key[a0:a1]
    prev_elem = reader.elem[a0:a1]
    for s in range(1, n):
        b0, b1 = int(reader.atom_off[s]), int(reader.atom_off[s + 1])
        cur_n = b1 - b0
        cur_key = reader.key[b0:b1]
        cur_elem = reader.elem[b0:b1]
        if (
            cur_n != prev_n
            or not np.array_equal(cur_key, prev_key)
            or not np.array_equal(cur_elem, prev_elem)
        ):
            blocks.append((start, s))
            start = s
            prev_n = cur_n
            prev_key = cur_key
            prev_elem = cur_elem
    blocks.append((start, n))
    return blocks


def _reproduce_monitor_split(readers: List[CC.NpzCacheReader], blocks_per_shard: List[List[Tuple[int, int]]], val_count: int = 2048, seed: int = 712626):
    """Exact zero-torch reproduction of train_g26.py:build_block_monitor_split."""
    rng = random.Random(seed)
    ge4_blocks = []
    small_blocks = []
    total_primary_blocks = 0
    for ci, (r, blks) in enumerate(zip(readers, blocks_per_shard)):
        total_primary_blocks += len(blks)
        for bi, (b0, b1) in enumerate(blks):
            ge4_rows = [s for s in range(b0, b1) if int(r.n_ops[s]) >= 4]
            if ge4_rows:
                ge4_blocks.append((ci, bi, b0, b1, ge4_rows))
            else:
                small_blocks.append((ci, bi, b0, b1, list(range(b0, b1))))

    rng.shuffle(ge4_blocks)
    rng.shuffle(small_blocks)

    target_ge4 = val_count // 2
    target_small = val_count - target_ge4
    mon_ge4 = 0
    mon_small = 0
    mon_blocks: Set[Tuple[int, int]] = set()
    n_excluded_rows = 0

    for ci, bi, b0, b1, ge4_rows in ge4_blocks:
        if mon_ge4 >= target_ge4:
            break
        k = min(2, len(ge4_rows), target_ge4 - mon_ge4)
        picked = rng.sample(ge4_rows, k) if len(ge4_rows) > k else list(ge4_rows)
        mon_ge4 += len(picked)
        mon_blocks.add((ci, bi))
        n_excluded_rows += (b1 - b0)

    for ci, bi, b0, b1, rows in small_blocks:
        if mon_small >= target_small:
            break
        k = min(2, len(rows), target_small - mon_small)
        picked = rng.sample(rows, k) if len(rows) > k else list(rows)
        mon_small += len(picked)
        mon_blocks.add((ci, bi))
        n_excluded_rows += (b1 - b0)

    return mon_blocks, dict(
        total_primary_blocks=total_primary_blocks,
        n_mon_blocks=len(mon_blocks),
        n_mon_small=mon_small,
        n_mon_ge4=mon_ge4,
        n_excluded_train_rows=n_excluded_rows,
    )


def _adj_map(g: C.Graph) -> Dict[str, List[Tuple[str, int]]]:
    adj: Dict[str, List[Tuple[str, int]]] = {k: [] for k in g.atoms}
    for (u, v), o in g.bonds.items():
        adj[u].append((v, o))
        adj[v].append((u, o))
    return adj


def _components_keys(g: C.Graph, adj: Dict[str, List[Tuple[str, int]]]) -> List[Set[str]]:
    seen: Set[str] = set()
    comps: List[Set[str]] = []
    for k in g.atoms:
        if k in seen:
            continue
        stack = [k]
        comp: Set[str] = set()
        seen.add(k)
        while stack:
            u = stack.pop()
            comp.add(u)
            for v, _ in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        comps.append(comp)
    return comps


def _frag_can_smi(g: C.Graph, comp: Set[str]) -> Optional[str]:
    """Canonical unmapped no-H SMILES for a connected component of g."""
    sub_atoms = {k: g.atoms[k] for k in comp}
    sub_bonds = {pair: o for pair, o in g.bonds.items() if pair[0] in comp and pair[1] in comp}
    sub = C.Graph(atoms=sub_atoms, bonds=sub_bonds)
    try:
        m = C.to_rdkit(sub)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        m_noh = Chem.RemoveHs(m, sanitize=True)
        return Chem.MolToSmiles(m_noh, canonical=True, isomericSmiles=False)
    except Exception:
        try:
            m = C.to_rdkit(sub)
            if m is None:
                return None
            for a in m.GetAtoms():
                a.SetAtomMapNum(0)
            m_noh = Chem.RemoveHs(m, sanitize=False)
            return Chem.MolToSmiles(m_noh, canonical=True, isomericSmiles=False)
        except Exception:
            return None


def _full_can_smi(g: C.Graph) -> Optional[str]:
    try:
        m = C.to_rdkit(g)
        if m is None:
            return None
        for a in m.GetAtoms():
            a.SetAtomMapNum(0)
        return Chem.MolToSmiles(Chem.RemoveHs(m, sanitize=True), canonical=True, isomericSmiles=False)
    except Exception:
        return CC.can_smi_no_h(g, remove_stereo=True)


def _numpy_block_has_cn_form(reader: CC.NpzCacheReader, b0: int, b1: int) -> bool:
    for s in range(b0, b1):
        o0, o1 = int(reader.op_off[s]), int(reader.op_off[s + 1])
        a0 = int(reader.atom_off[s])
        for o in range(o0, o1):
            if int(reader.op_kind[o]) != 0:  # 0 == FORM
                continue
            ei = int(reader.elem[a0 + int(reader.op_i[o])])
            ej = int(reader.elem[a0 + int(reader.op_j[o])])
            if (ei == C_IDX and ej == N_IDX) or (ei == N_IDX and ej == C_IDX):
                return True
    return False


def _numpy_block_has_coo_cn_candidate(reader: CC.NpzCacheReader, b0: int, b1: int) -> bool:
    """Lossless fast check: some C involved in FORM(C, N) has >= 2 O neighbors (orders 2 and 1) in some row of the block."""
    cn_c_keys: Set[int] = set()
    for s in range(b0, b1):
        o0, o1 = int(reader.op_off[s]), int(reader.op_off[s + 1])
        a0 = int(reader.atom_off[s])
        for o in range(o0, o1):
            if int(reader.op_kind[o]) != 0:
                continue
            i = int(reader.op_i[o])
            j = int(reader.op_j[o])
            ei = int(reader.elem[a0 + i])
            ej = int(reader.elem[a0 + j])
            if ei == C_IDX and ej == N_IDX:
                cn_c_keys.add(int(reader.key[a0 + i]))
            elif ei == N_IDX and ej == C_IDX:
                cn_c_keys.add(int(reader.key[a0 + j]))
    if not cn_c_keys:
        return False
    # Check across rows in block whether any candidate C ever has one O=2 and one O=1 bond.
    for s in range(b0, b1):
        a0 = int(reader.atom_off[s])
        a1 = int(reader.atom_off[s + 1])
        e0, e1 = int(reader.edge_off[s]), int(reader.edge_off[s + 1])
        key_arr = reader.key[a0:a1]
        elem_arr = reader.elem[a0:a1]
        o_dbl: Set[int] = set()
        o_sgl: Set[int] = set()
        for e in range(e0, e1):
            li = int(reader.edge_i[e])
            lj = int(reader.edge_j[e])
            eo = int(reader.edge_o[e])
            if eo not in (1, 2):
                continue
            ki, kj = int(key_arr[li]), int(key_arr[lj])
            ei, ej = int(elem_arr[li]), int(elem_arr[lj])
            if ki in cn_c_keys and ej == O_IDX:
                (o_dbl if eo == 2 else o_sgl).add(ki)
            elif kj in cn_c_keys and ei == O_IDX:
                (o_dbl if eo == 2 else o_sgl).add(kj)
        if o_dbl & o_sgl:
            return True
    return False


def _is_carboxylic_carbon(g: C.Graph, adj: Dict[str, List[Tuple[str, int]]], c_key: str) -> Optional[dict]:
    a = g.atoms[c_key]
    if a.elem != "C":
        return None
    nbrs = adj[c_key]
    heavy_nbrs = [(v, o) for v, o in nbrs if g.atoms[v].elem != "H"]
    h_nbrs = [(v, o) for v, o in nbrs if g.atoms[v].elem == "H"]
    o_dbl = [v for v, o in heavy_nbrs if g.atoms[v].elem == "O" and o == 2]
    o_sgl = [v for v, o in heavy_nbrs if g.atoms[v].elem == "O" and o == 1]
    others = [(v, o) for v, o in heavy_nbrs if g.atoms[v].elem != "O"]
    if len(o_dbl) != 1 or len(o_sgl) != 1 or len(others) > 1:
        return None
    if len(others) == 1:
        ov, oo = others[0]
        if g.atoms[ov].elem != "C" or oo != 1:
            return None
        if len(h_nbrs) != 0:
            return None
    else:
        # Formic acid: H-C(=O)OH or H-C(=O)O-
        if len(h_nbrs) != 1:
            return None
    od = o_dbl[0]
    os_ = o_sgl[0]
    # Check o_dbl has no heavy neighbors besides c_key (rules out esters? already single O)
    od_heavy = [v for v, _ in adj[od] if g.atoms[v].elem != "H" and v != c_key]
    if od_heavy:
        return None
    os_heavy = [v for v, _ in adj[os_] if g.atoms[v].elem != "H" and v != c_key]
    if os_heavy:
        return None
    os_hs = [v for v, _ in adj[os_] if g.atoms[v].elem == "H"]
    if g.atoms[os_].charge == 0 and len(os_hs) == 1:
        acid_form = "free_COOH"
    elif g.atoms[os_].charge == -1 and len(os_hs) == 0:
        acid_form = "carboxylate_COO-"
    elif g.atoms[os_].charge == 1 and len(os_hs) == 2:
        acid_form = "protonated_COOH2+"
    else:
        acid_form = "other_O_state"
    return dict(c_key=c_key, o_dbl=od, o_sgl=os_, acid_form=acid_form)


def _classify_nucleophile(g: C.Graph, adj: Dict[str, List[Tuple[str, int]]], n_key: str) -> dict:
    heavy_n = [(v, o) for v, o in adj[n_key] if g.atoms[v].elem != "H"]
    nn_sgl = [v for v, o in heavy_n if g.atoms[v].elem == "N" and o == 1]
    if nn_sgl:
        # Hydrazine / hydrazide family
        n2 = nn_sgl[0]
        def _n_env(nk: str) -> str:
            nbrs = [(v, o) for v, o in adj[nk] if g.atoms[v].elem != "H" and v not in (n_key, n2)]
            for v, o in nbrs:
                if g.atoms[v].elem == "C" and o == 1:
                    cnbrs = [(u, co) for u, co in adj[v] if g.atoms[u].elem != "H" and u != nk]
                    has_co = any(g.atoms[u].elem == "O" and co == 2 for u, co in cnbrs)
                    if has_co:
                        has_o_sgl = any(g.atoms[u].elem == "O" and co == 1 for u, co in cnbrs)
                        return "carbamate_O_CO" if has_o_sgl else "acyl_CO"
                if g.atoms[v].elem == "S" and o == 1:
                    so2 = sum(1 for u, co in adj[v] if g.atoms[u].elem == "O" and co == 2)
                    if so2 >= 2:
                        return "sulfonyl"
            if any(o >= 2 for _, o in nbrs):
                return "unsat"
            if nbrs:
                return "alkyl_aryl"
            return "free_NH2"

        e_att = _n_env(n_key)
        e_n2 = _n_env(n2)
        envs = {e_att, e_n2}
        if "carbamate_O_CO" in envs:
            sub = "carbazate"
        elif "acyl_CO" in envs:
            sub = "acyl_hydrazide"
        elif "sulfonyl" in envs:
            sub = "sulfonyl_hydrazide"
        elif "unsat" in envs:
            sub = "other_N_N"
        else:
            sub = "alkyl_aryl_or_parent_hydrazine"
        att_role = "terminal_N" if e_att == "free_NH2" else f"substituted_N({e_att})"
        return dict(is_hydrazine=True, sub_class=sub, att_role=att_role, n2_key=n2)

    # Non-hydrazine N
    if any(g.atoms[v].elem == "C" and o == 1 and any(g.atoms[u].elem == "O" and co == 2 for u, co in adj[v]) for v, o in heavy_n):
        sub = "amide_or_carbamate"
    elif any(g.atoms[v].elem == "S" and o == 1 for v, o in heavy_n):
        sub = "sulfonamide"
    elif any(o >= 2 for _, o in heavy_n):
        sub = "imine_or_heteroarom_N"
    elif heavy_n:
        sub = "amine"
    else:
        sub = "ammonia_NH3"
    return dict(is_hydrazine=False, sub_class=sub, att_role="N", n2_key=None)


def _classify_fragment_reagent(g: C.Graph, comp: Set[str], smi: Optional[str]) -> dict:
    """Classify a non-substrate molecular fragment in G_root."""
    sub_atoms = {k: g.atoms[k] for k in comp}
    sub_bonds = {pair: o for pair, o in g.bonds.items() if pair[0] in comp and pair[1] in comp}
    sub = C.Graph(atoms=sub_atoms, bonds=sub_bonds)
    # Exact formula checks for common small molecules
    elems = Counter(a.elem for a in sub_atoms.values())
    if smi in COMMON_SOLVENTS_BASES_IONS:
        return dict(role="solvent_base_ion", cat="solvent_base_ion", detail=smi)
    if smi in ACID_CAT_SMILES:
        return dict(role="acid_cat", cat="acid_cat", detail=smi)
    try:
        m = C.to_rdkit(sub)
    except Exception:
        m = None
    if m is not None:
        try:
            m_noh = Chem.RemoveHs(m, sanitize=True)
        except Exception:
            m_noh = Chem.RemoveHs(m, sanitize=False)
            m_noh.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(m_noh)
            try:
                Chem.SetAromaticity(m_noh)
            except Exception:
                pass
        for cat, detail, pat in ACTIVATOR_SMARTS:
            if pat is not None and m_noh.HasSubstructMatch(pat):
                return dict(role="stoich_activator", cat=cat, detail=detail)
        for detail, pat in ADDITIVE_SMARTS:
            if pat is not None and m_noh.HasSubstructMatch(pat):
                return dict(role="additive", cat="additive", detail=detail)
    # Inorganic / simple metal salt or single-atom counterion
    if len([k for k in comp if g.atoms[k].elem != "H"]) == 1:
        el = next(g.atoms[k].elem for k in comp if g.atoms[k].elem != "H")
        if el in INORG_METAL_ELEMS or el in {"Cl", "Br", "I", "F", "O", "S", "N"}:
            return dict(role="solvent_base_ion", cat="single_atom_ion", detail=el)
    if any(el in INORG_METAL_ELEMS for el in elems) and len([k for k in comp if g.atoms[k].elem != "H"]) <= 8:
        return dict(role="inorg_or_metal", cat="inorg_or_metal", detail=smi or "metal_frag")
    return dict(role="unrecognized_extra_frag", cat="unrecognized_extra_frag", detail=smi or "unknown")


def _find_dag_path(root_sig: str, sink_sig: str, adj_dag: Dict[str, List[Tuple[str, int]]]) -> Optional[List[int]]:
    """BFS shortest directed path (list of row indices) from root_sig to sink_sig."""
    from collections import deque
    q = deque([(root_sig, [])])
    seen = {root_sig}
    while q:
        cur, path = q.popleft()
        if cur == sink_sig:
            return path
        for nxt, s_idx in adj_dag.get(cur, ()):
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [s_idx]))
    return None


def _find_attack_paths(root_sig: str, sink_sig: str, adj_dag: Dict[str, List[Tuple[str, int]]], rows_info: Dict[int, dict], c_key: str, n_key: str) -> Optional[List[int]]:
    """Prefer a path from root_sig to sink_sig that actually contains FORM(c_key, n_key)."""
    from collections import deque
    pair_key = (c_key, n_key) if c_key < n_key else (n_key, c_key)
    q = deque([(root_sig, [], False)])
    seen: Set[Tuple[str, bool]] = {(root_sig, False)}
    fallback = None
    while q:
        cur, path, hit = q.popleft()
        if cur == sink_sig:
            if hit:
                return path
            if fallback is None:
                fallback = path
            continue
        for nxt, s_idx in adj_dag.get(cur, ()):
            step_hit = hit or any((u, v) == pair_key and k == "FORM" for u, v, k, _ in rows_info[s_idx]["ops"])
            st = (nxt, step_hit)
            if st not in seen:
                seen.add(st)
                q.append((nxt, path + [s_idx], step_hit))
    return fallback


def _describe_step(g: C.Graph, ops: Sequence[Tuple[str, str, str, str]]) -> str:
    parts = []
    for u, v, k, w in ops:
        parts.append(f"{k}({g.atoms[u].elem}{u[1:]}-{g.atoms[v].elem}{v[1:]},owner={g.atoms[w].elem}{w[1:]})")
    return "; ".join(parts)


def _activation_kind(atom_role_map: Dict[str, dict], bound_heavy_keys: Set[str], g_step: C.Graph) -> str:
    cats = {atom_role_map[k]["cat"] for k in bound_heavy_keys if k in atom_role_map}
    details = {atom_role_map[k]["detail"] for k in bound_heavy_keys if k in atom_role_map}
    elems = {g_step.atoms[k].elem for k in bound_heavy_keys}
    if "carbodiimide" in cats:
        return "O_acylisourea_carbodiimide"
    if "additive" in cats:
        return "active_ester_" + "_".join(sorted(details))
    if "CDI" in cats:
        return "acyl_imidazole_CDI"
    if "uronium_aminium" in cats:
        return "uronium_activated"
    if "phosphonium_phosphoric" in cats:
        return "phosphoryl_phosphonium_activated"
    if "acyl_sulfonyl_anhydride" in cats:
        if "SOCl2" in details or "oxalyl_Cl" in details or "acyl_Cl" in details or "Cl" in elems:
            return "acyl_chloride_or_mixed_anhydride"
        return "anhydride_or_sulfonyl_activated"
    if "triazine" in cats:
        return "triazine_active_ester"
    if "EEDQ_IIDQ" in cats:
        return "mixed_carbonic_anhydride_EEDQ"
    if "boronic_acid_cat" in cats:
        return "boronic_activated"
    if "unrecognized_extra_frag" in cats:
        return "other_unrecognized_reagent_bound"
    if "acid_cat" in cats:
        return "acid_bound_intermediate"
    return "other_non_substrate_bound"


def _analyze_block(
    shard_idx: int,
    bi: int,
    b0: int,
    b1: int,
    reader: CC.NpzCacheReader,
    is_mon: bool,
    clean_tag: str,
) -> Tuple[str, Optional[dict]]:
    """Return (status, record_or_None)."""
    rows_info: Dict[int, dict] = {}
    in_deg: Counter = Counter()
    out_deg: Counter = Counter()
    states_by_sig: Dict[str, C.Graph] = {}
    adj_dag: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    form_cn_pairs: Set[Tuple[str, str]] = set()

    for s in range(b0, b1):
        try:
            g = reader.graph_of(s)
            ops = reader.ops_of(s)
            h = replay(g, ops)
        except Exception:
            return "replay_fail", None
        sg, sh = g.signature(), h.signature()
        states_by_sig[sg] = g
        states_by_sig[sh] = h
        out_deg[sg] += 1
        in_deg[sh] += 1
        adj_dag[sg].append((sh, s))
        rows_info[s] = dict(g=g, h=h, ops=ops, sg=sg, sh=sh)
        for u, v, k, _ in ops:
            if k == "FORM":
                eu, ev = g.atoms[u].elem, g.atoms[v].elem
                if eu == "C" and ev == "N":
                    form_cn_pairs.add((u, v))
                elif eu == "N" and ev == "C":
                    form_cn_pairs.add((v, u))

    roots = [sg for sg in states_by_sig if in_deg[sg] == 0]
    sinks = [sg for sg in states_by_sig if out_deg[sg] == 0]
    if not roots or not sinks:
        return "no_root_or_sink", None

    # Inspect root(s) -> sink(s) for carboxylic acid amidation.
    matched_event = None
    saw_tetrahedral = False
    saw_carbonyl_alt = False
    for r_sig in roots:
        g_root = states_by_sig[r_sig]
        adj_r = _adj_map(g_root)
        # Pre-check candidate carboxylic carbons among form_cn_pairs
        acid_cache: Dict[str, Optional[dict]] = {}
        for c_key, n_key in sorted(form_cn_pairs):
            if c_key not in acid_cache:
                acid_cache[c_key] = _is_carboxylic_carbon(g_root, adj_r, c_key)
            acid = acid_cache[c_key]
            if acid is None:
                continue
            pair_cn = (c_key, n_key) if c_key < n_key else (n_key, c_key)
            if pair_cn in g_root.bonds:
                continue  # already bonded in root
            for s_sig in sinks:
                path = _find_attack_paths(r_sig, s_sig, adj_dag, rows_info, c_key, n_key)
                if path is None:
                    continue
                g_sink = states_by_sig[s_sig]
                if g_sink.bonds.get(pair_cn) != 1:
                    continue
                o_dbl = acid["o_dbl"]
                o_sgl = acid["o_sgl"]
                p_od = (c_key, o_dbl) if c_key < o_dbl else (o_dbl, c_key)
                p_os = (c_key, o_sgl) if c_key < o_sgl else (o_sgl, c_key)
                if p_os in g_sink.bonds:
                    saw_tetrahedral = True
                    continue
                if g_sink.bonds.get(p_od) != 2:
                    saw_carbonyl_alt = True
                    continue
                # Verified carboxylic acid amidation!
                matched_event = (r_sig, s_sig, path, acid, n_key)
                break
            if matched_event is not None:
                break
        if matched_event is not None:
            break

    if matched_event is None:
        if saw_tetrahedral:
            return "boundary_tetrahedral_adduct", None
        if saw_carbonyl_alt:
            return "boundary_carbonyl_altered", None
        return "not_carboxylic_amidation", None

    r_sig, s_sig, path, acid, n_key = matched_event
    g_root = states_by_sig[r_sig]
    g_sink = states_by_sig[s_sig]
    c_key = acid["c_key"]
    o_dbl = acid["o_dbl"]
    o_sgl = acid["o_sgl"]

    adj_r = _adj_map(g_root)
    adj_s = _adj_map(g_sink)

    root_smi = _full_can_smi(g_root)
    sink_smi = _full_can_smi(g_sink)
    if root_smi is None or sink_smi is None:
        return "rdkit_fail", None

    # Components of root & sink
    r_comps = _components_keys(g_root, adj_r)
    s_comps = _components_keys(g_sink, adj_s)
    comp_c = next(c for c in r_comps if c_key in c)
    comp_n = next(c for c in r_comps if n_key in c)
    intermol = comp_c is not comp_n
    nuc_info = _classify_nucleophile(g_root, adj_r, n_key)

    # Reagent fragments: disconnected components containing neither c_key nor n_key.
    atom_role_map: Dict[str, dict] = {}
    stoich_activators: List[dict] = []
    additives: List[dict] = []
    acid_cats: List[dict] = []
    unrec_frags: List[dict] = []
    non_sub_frags_heavy_atoms: Set[str] = set()
    all_reagent_smis: List[str] = []

    for comp in r_comps:
        if c_key in comp or n_key in comp:
            continue
        fsmi = _frag_can_smi(g_root, comp)
        cls = _classify_fragment_reagent(g_root, comp, fsmi)
        if cls["role"] == "stoich_activator":
            stoich_activators.append(dict(smi=fsmi, cat=cls["cat"], detail=cls["detail"], comp=comp))
        elif cls["role"] == "additive":
            additives.append(dict(smi=fsmi, detail=cls["detail"], comp=comp))
        elif cls["role"] == "acid_cat":
            acid_cats.append(dict(smi=fsmi, detail=cls["detail"], comp=comp))
        elif cls["role"] == "unrecognized_extra_frag":
            unrec_frags.append(dict(smi=fsmi, detail=cls["detail"], comp=comp))
        if cls["role"] != "solvent_base_ion":
            if fsmi:
                all_reagent_smis.append(fsmi)
            for k in comp:
                if g_root.atoms[k].elem != "H":
                    non_sub_frags_heavy_atoms.add(k)
                    atom_role_map[k] = cls

    if stoich_activators:
        activator_status = "yes"
    elif additives:
        activator_status = "additive_only"
    elif unrec_frags:
        activator_status = "no_known_but_extra_frag"
    else:
        activator_status = "no_activator"

    # Also check whether reagent fragments are preserved identically in sink.
    reagent_preserved = "n/a"
    if stoich_activators:
        sink_frag_smis = Counter(_frag_can_smi(g_sink, c) for c in s_comps)
        act_smis = Counter(x["smi"] for x in stoich_activators if x["smi"])
        preserved_cnt = sum(min(cnt, sink_frag_smis.get(sm, 0)) for sm, cnt in act_smis.items())
        total_act_cnt = sum(act_smis.values())
        if total_act_cnt == 0:
            reagent_preserved = "unknown"
        elif preserved_cnt == total_act_cnt:
            reagent_preserved = "preserved_all"
        elif preserved_cnt == 0:
            reagent_preserved = "consumed_all"
        else:
            reagent_preserved = "preserved_partial"

    # Trace reaction path up to FORM(c_key, n_key).
    pair_cn = (c_key, n_key) if c_key < n_key else (n_key, c_key)
    t_attack = None
    for idx_in_path, s_idx in enumerate(path):
        if any((u, v) == pair_cn and k == "FORM" for u, v, k, _ in rows_info[s_idx]["ops"]):
            t_attack = idx_in_path
            break
    if t_attack is None:
        return "boundary_no_form_op_on_path", None

    # Check activation before t_attack:
    # Did c_key or o_sgl (or o_dbl) bond to any non-substrate heavy atom in steps [0..t_attack-1]?
    # Note: also check if c_key/o_sgl bonded to an intramolecular activator motif if none external?
    # Keep track strictly of non_sub_frags_heavy_atoms.
    activated_before_attack = False
    activated_kinds: List[str] = []
    bound_keys_seen: Set[str] = set()
    # Also handle intramolecular acylating agent? Only non-substrate heavy atoms here;
    # record if c_key/o_sgl formed ANY non-H bond to a heavy atom outside {c_key, o_dbl, o_sgl, n_key}
    # before attack (could catch solvent/base/catalyst attack too).
    other_heavy_bound_before_attack: Set[str] = set()

    for step_pos in range(t_attack):
        g_after = rows_info[path[step_pos]]["h"]
        adj_a = _adj_map(g_after)
        for tgt_atom in (c_key, o_sgl):
            for nb, _ in adj_a[tgt_atom]:
                if g_after.atoms[nb].elem == "H":
                    continue
                if nb in non_sub_frags_heavy_atoms:
                    activated_before_attack = True
                    bound_keys_seen.add(nb)
                elif step_pos >= 0 and nb not in (c_key, o_dbl, o_sgl, n_key):
                    # Check if this bond already existed in g_root
                    pr = (tgt_atom, nb) if tgt_atom < nb else (nb, tgt_atom)
                    if pr not in g_root.bonds:
                        other_heavy_bound_before_attack.add(nb)

    if activated_before_attack:
        act_int_type = _activation_kind(atom_role_map, bound_keys_seen, g_root)
    elif other_heavy_bound_before_attack:
        # e.g., intramolecular activation OR reaction with a base/solvent/substrate O
        # Still distinguish from textbook activator activation.
        act_int_type = "bonded_to_other_heavy_atom"
    else:
        act_int_type = "none"

    # State immediately before t_attack: is it a direct attack on free acid?
    g_pre_att = rows_info[path[t_attack]]["g"]
    adj_pre = _adj_map(g_pre_att)
    p_od = (c_key, o_dbl) if c_key < o_dbl else (o_dbl, c_key)
    p_os = (c_key, o_sgl) if c_key < o_sgl else (o_sgl, c_key)
    pre_os_heavy = [nb for nb, _ in adj_pre[o_sgl] if g_pre_att.atoms[nb].elem != "H" and nb != c_key]
    pre_c_extra_heavy = [
        nb for nb, _ in adj_pre[c_key]
        if g_pre_att.atoms[nb].elem != "H" and nb not in (o_dbl, o_sgl)
        and ((c_key, nb) if c_key < nb else (nb, c_key)) not in g_root.bonds
    ]
    still_free_acid_at_attack = (
        (not activated_before_attack)
        and (p_od in g_pre_att.bonds)
        and (p_os in g_pre_att.bonds)
        and (not pre_os_heavy)
        and (not pre_c_extra_heavy)
    )
    if still_free_acid_at_attack:
        direct_attack_free_acid = True
    elif not activated_before_attack and (other_heavy_bound_before_attack or pre_os_heavy or pre_c_extra_heavy):
        direct_attack_free_acid = False
        if act_int_type == "none":
            act_int_type = "bonded_to_other_heavy_atom"
    else:
        direct_attack_free_acid = False

    # Leaving form of o_sgl in g_sink
    os_hs_sink = sum(1 for nb, _ in adj_s[o_sgl] if g_sink.atoms[nb].elem == "H")
    os_heavy_sink = [g_sink.atoms[nb].elem for nb, _ in adj_s[o_sgl] if g_sink.atoms[nb].elem != "H"]
    if not os_heavy_sink and os_hs_sink == 2 and g_sink.atoms[o_sgl].charge == 0:
        leave_form = "H2O"
    elif not os_heavy_sink and os_hs_sink == 1 and g_sink.atoms[o_sgl].charge == -1:
        leave_form = "OH-"
    else:
        leave_form = f"other(heavy={','.join(os_heavy_sink)},H={os_hs_sink},q={g_sink.atoms[o_sgl].charge})"

    # Exposure rows count under multi_op_mult=2
    n_rows = b1 - b0
    n_ge4 = sum(1 for s in range(b0, b1) if int(reader.n_ops[s]) >= 4)
    exposed_rows = (n_rows + n_ge4) if not is_mon else 0

    # Check whether activator-like pathway occurs on ANY alternative branch in a branched block
    alt_branch_activated = False
    if len(path) < n_rows:
        # Quick check: does any step in the block form a bond between c_key or o_sgl and non_sub_frags_heavy_atoms?
        for s in range(b0, b1):
            for u, v, k, _ in rows_info[s]["ops"]:
                if k != "FORM":
                    continue
                if (u in (c_key, o_sgl) and v in non_sub_frags_heavy_atoms) or (v in (c_key, o_sgl) and u in non_sub_frags_heavy_atoms):
                    alt_branch_activated = True
                    break
            if alt_branch_activated:
                break

    chain_key = f"{root_smi}>>{sink_smi}"
    step0_desc = _describe_step(rows_info[path[0]]["g"], rows_info[path[0]]["ops"])
    att_desc = _describe_step(rows_info[path[t_attack]]["g"], rows_info[path[t_attack]]["ops"])

    rec = dict(
        shard=shard_idx,
        block_idx=bi,
        row_start=b0,
        row_end=b1,
        n_rows=n_rows,
        n_ge4_rows=n_ge4,
        exposed_rows_m2=exposed_rows,
        in_train_active=not is_mon,
        clean_tag=clean_tag,
        multi_root=len(roots) > 1,
        multi_sink=len(sinks) > 1,
        chain_key=chain_key,
        root_smi=root_smi,
        sink_smi=sink_smi,
        acid_form=acid["acid_form"],
        intermolecular=intermol,
        is_hydrazine=nuc_info["is_hydrazine"],
        nuc_subclass=nuc_info["sub_class"],
        att_role=nuc_info["att_role"],
        activator_status=activator_status,
        activator_cats=sorted({x["cat"] for x in stoich_activators}),
        activator_details=sorted({x["detail"] for x in stoich_activators}),
        additives=sorted({x["detail"] for x in additives}),
        acid_cats=sorted({x["smi"] for x in acid_cats if x["smi"]}),
        unrec_frags=sorted({x["smi"] for x in unrec_frags if x["smi"]}),
        forms_activated_intermediate=activated_before_attack,
        activated_intermediate_type=act_int_type,
        direct_attack_free_acid=direct_attack_free_acid,
        alt_branch_activated_in_block=alt_branch_activated,
        reagent_preserved_in_sink=reagent_preserved,
        leave_form=leave_form,
        path_len=len(path),
        t_attack=t_attack,
        step0_ops=step0_desc,
        attack_ops=att_desc,
    )
    return "matched", rec


def _summarize_records(records: List[dict], label: str) -> dict:
    # Deduplicate by independent reaction chain (chain_key = root_smi >> sink_smi)
    by_chain: Dict[str, List[dict]] = defaultdict(list)
    for r in records:
        by_chain[r["chain_key"]].append(r)

    # Canonical representative per chain (prefer train_active, then activated if any, else first sorted)
    def _pick_rep(rs: List[dict]) -> dict:
        return sorted(
            rs,
            key=lambda x: (
                0 if x["in_train_active"] else 1,
                0 if x["forms_activated_intermediate"] else 1,
                x["shard"],
                x["row_start"],
            ),
        )[0]

    reps = [_pick_rep(rs) for rs in by_chain.values()]
    chain_conflicts_act_vs_direct = sum(
        1 for rs in by_chain.values()
        if any(x["forms_activated_intermediate"] for x in rs) and any(x["direct_attack_free_acid"] for x in rs)
    )

    def _agg(items: List[dict]) -> dict:
        c_act_status = Counter(x["activator_status"] for x in items)
        c_direct = Counter(x["direct_attack_free_acid"] for x in items)
        c_act_int = Counter(x["forms_activated_intermediate"] for x in items)
        c_act_type = Counter(x["activated_intermediate_type"] for x in items)
        c_pres = Counter(x["reagent_preserved_in_sink"] for x in items)
        c_acid = Counter(x["acid_form"] for x in items)
        c_nuc = Counter(x["nuc_subclass"] for x in items)
        c_leave = Counter(x["leave_form"] for x in items)
        c_inter = Counter("intermolecular" if x["intermolecular"] else "intramolecular" for x in items)
        c_act_cat = Counter(cat for x in items for cat in x["activator_cats"])
        c_add = Counter(ad for x in items for ad in x["additives"])
        c_clean = Counter(x["clean_tag"] for x in items)

        # Cross-tab: activator_status x mechanism
        xtab = Counter(
            f"{x['activator_status']}|act_int={int(x['forms_activated_intermediate'])}|direct={int(x['direct_attack_free_acid'])}|pres={x['reagent_preserved_in_sink']}"
            for x in items
        )
        # Subset where stoich activator IS present
        with_act = [x for x in items if x["activator_status"] == "yes"]
        with_act_summary = dict(
            count=len(with_act),
            forms_activated_int=sum(x["forms_activated_intermediate"] for x in with_act),
            direct_attack_free_acid=sum(x["direct_attack_free_acid"] for x in with_act),
            preserved_all=sum(x["reagent_preserved_in_sink"] == "preserved_all" for x in with_act),
            preserved_partial=sum(x["reagent_preserved_in_sink"] == "preserved_partial" for x in with_act),
            consumed_all=sum(x["reagent_preserved_in_sink"] == "consumed_all" for x in with_act),
            direct_and_preserved_all=sum(
                x["direct_attack_free_acid"] and x["reagent_preserved_in_sink"] == "preserved_all"
                for x in with_act
            ),
            alt_branch_activated_in_block=sum(x["alt_branch_activated_in_block"] for x in with_act),
        )
        # Subset where NO known activator
        no_act = [x for x in items if x["activator_status"] == "no_activator"]
        no_act_summary = dict(
            count=len(no_act),
            direct_attack_free_acid=sum(x["direct_attack_free_acid"] for x in no_act),
            forms_activated_int=sum(x["forms_activated_intermediate"] for x in no_act),
            bonded_other_heavy=sum(x["activated_intermediate_type"] == "bonded_to_other_heavy_atom" for x in no_act),
            with_acid_cat=sum(bool(x["acid_cats"]) for x in no_act),
        )
        return dict(
            count=len(items),
            activator_status=dict(c_act_status),
            activator_cats=dict(c_act_cat.most_common()),
            additives=dict(c_add.most_common()),
            forms_activated_intermediate=dict(true=c_act_int[True], false=c_act_int[False]),
            activated_intermediate_type=dict(c_act_type.most_common()),
            direct_attack_free_acid=dict(true=c_direct[True], false=c_direct[False]),
            reagent_preserved_in_sink=dict(c_pres),
            acid_form=dict(c_acid),
            nuc_subclass=dict(c_nuc.most_common()),
            leave_form=dict(c_leave.most_common(10)),
            molecularity=dict(c_inter),
            clean_tags=dict(c_clean.most_common()),
            with_stoich_activator=with_act_summary,
            no_known_activator=no_act_summary,
            crosstab=dict(xtab.most_common()),
        )

    return dict(
        label=label,
        blocks=len(records),
        unique_chains=len(reps),
        duplicate_blocks=len(records) - len(reps),
        total_rows=sum(x["n_rows"] for x in records),
        total_ge4_rows=sum(x["n_ge4_rows"] for x in records),
        exposed_rows_m2_active=sum(x["exposed_rows_m2"] for x in records),
        train_active_blocks=sum(x["in_train_active"] for x in records),
        monitor_blocks=sum(not x["in_train_active"] for x in records),
        multi_root_blocks=sum(x["multi_root"] for x in records),
        multi_sink_blocks=sum(x["multi_sink"] for x in records),
        chain_conflicts_act_vs_direct=chain_conflicts_act_vs_direct,
        by_block=_agg(records),
        by_unique_chain=_agg(reps),
    )


def _sample_examples(records: List[dict], seed: int = 20261222) -> dict:
    rng = random.Random(seed)
    by_chain = {}
    for r in sorted(records, key=lambda x: (x["shard"], x["row_start"])):
        by_chain.setdefault(r["chain_key"], r)
    uniq = list(by_chain.values())

    def _pick(pred, k=4):
        cands = [x for x in uniq if pred(x)]
        if len(cands) <= k:
            return cands
        return sorted(rng.sample(cands, k), key=lambda x: (x["shard"], x["row_start"]))

    return dict(
        all_act_consumed=_pick(lambda x: x["activator_status"] == "yes" and x["forms_activated_intermediate"] and x["reagent_preserved_in_sink"] == "consumed_all", 5),
        all_act_preserved_direct=_pick(lambda x: x["activator_status"] == "yes" and x["direct_attack_free_acid"] and x["reagent_preserved_in_sink"] == "preserved_all", 5),
        all_no_act_direct=_pick(lambda x: x["activator_status"] == "no_activator" and x["direct_attack_free_acid"], 5),
        all_extra_unrec_frag=_pick(lambda x: x["activator_status"] == "no_known_but_extra_frag", 5),
        hyd_act_consumed=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "yes" and x["forms_activated_intermediate"], 5),
        hyd_act_preserved_direct=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "yes" and x["direct_attack_free_acid"] and x["reagent_preserved_in_sink"] == "preserved_all", 5),
        hyd_act_any_direct=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "yes" and x["direct_attack_free_acid"], 5),
        hyd_no_act_direct=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "no_activator" and x["direct_attack_free_acid"], 5),
        hyd_additive_only=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "additive_only", 5),
        hyd_unrec_extra=_pick(lambda x: x["is_hydrazine"] and x["activator_status"] == "no_known_but_extra_frag", 5),
    )


def main() -> None:
    t0 = time.monotonic()
    CC.assert_no_torch()
    plan = json.loads(PLAN_PATH.read_bytes())
    fc_audit = json.loads((FLOWER_DIR / "flower_clean_audit.json").read_bytes())

    # Verify shard SHA-256 against plan.json
    shard_paths = [FLOWER_DIR / f"cache-train-{i:05d}.npz" for i in range(5)]
    shard_shas = {}
    for p in shard_paths:
        sh = CC.file_sha256(p)
        exp = plan["shards"][p.name]
        if sh != exp:
            raise AssertionError(f"Shard SHA mismatch for {p.name}: {sh} != {exp}")
        shard_shas[p.name] = sh
    print("SHARDS_VERIFIED_AGAINST_PLAN_OK", flush=True)

    readers = [CC.NpzCacheReader(p) for p in shard_paths]
    total_rows = sum(r.n for r in readers)
    assert total_rows == plan["total_source_rows"] == 1044705, total_rows

    blocks_per_shard = [_group_blocks_np(r) for r in readers]
    mon_blocks, mon_stats = _reproduce_monitor_split(readers, blocks_per_shard, val_count=plan["monitor_stats"]["n_mon_rows"], seed=plan["seed"])
    print("MONITOR_REPRODUCED", mon_stats, flush=True)
    for k in ("total_primary_blocks", "n_mon_blocks", "n_mon_small", "n_mon_ge4", "n_excluded_train_rows"):
        assert mon_stats[k] == plan["monitor_stats"][k], f"{k}: {mon_stats[k]} != {plan['monitor_stats'][k]}"
    print("PLAN_MONITOR_EXACT_MATCH_OK", flush=True)

    # Load row_ranges & source_scan summary
    source_scan_summary = {}
    row_range_maps: List[Dict[Tuple[int, int], str]] = []
    for i in range(5):
        rr = json.loads((FLOWER_DIR / f"row_ranges_{i}.json").read_bytes())
        ss = json.loads((FLOWER_DIR / f"source_scan_{i}.json").read_bytes())
        source_scan_summary[f"shard_{i}"] = dict(
            orig_blocks=ss["blocks"],
            orig_rows=ss["rows"],
            failed_blocks=len(ss["failed"]),
            failed_reasons=dict(Counter(ss["failed"].values())),
        )
        # Map cleaned row interval (out_start, out_end) -> clean_tag
        rmap: Dict[Tuple[int, int], str] = {}
        for _, _, os_, oe_, tag in rr:
            if oe_ > os_:
                rmap[(os_, oe_)] = tag
        row_range_maps.append(rmap)

    # Scan all blocks across 5 shards
    stage_counts = Counter()
    matched_records: List[dict] = []
    boundary_samples: List[dict] = []

    for ci, (r, blks, rmap) in enumerate(zip(readers, blocks_per_shard, row_range_maps)):
        t_s = time.monotonic()
        c_matched = 0
        for bi, (b0, b1) in enumerate(blks):
            stage_counts["total_blocks"] += 1
            is_mon = (ci, bi) in mon_blocks
            stage_counts["train_active_blocks" if not is_mon else "monitor_blocks"] += 1
            if not _numpy_block_has_cn_form(r, b0, b1):
                stage_counts["no_cn_form_op"] += 1
                continue
            stage_counts["has_cn_form_op"] += 1
            if not _numpy_block_has_coo_cn_candidate(r, b0, b1):
                stage_counts["cn_form_no_coo_env"] += 1
                continue
            stage_counts["coo_cn_candidates"] += 1

            clean_tag = rmap.get((b0, b1), "unchanged")
            status, rec = _analyze_block(ci, bi, b0, b1, r, is_mon, clean_tag)
            stage_counts["status_" + status] += 1
            if status == "matched" and rec is not None:
                matched_records.append(rec)
                c_matched += 1
            elif status in ("replay_fail", "rdkit_fail", "no_root_or_sink", "boundary_tetrahedral_adduct", "boundary_carbonyl_altered"):
                if len(boundary_samples) < 20:
                    boundary_samples.append(dict(shard=ci, bi=bi, row_start=b0, row_end=b1, status=status))
            if bi % 5000 == 0:
                guard.safe()
        print(f"shard {ci}: blocks={len(blks)} matched={c_matched} dt={time.monotonic()-t_s:.1f}s mem={guard.status()['peak_commit_MiB']}MiB", flush=True)

    # Strict accounting checks
    assert stage_counts["total_blocks"] == mon_stats["total_primary_blocks"] == 201860
    assert stage_counts["no_cn_form_op"] + stage_counts["has_cn_form_op"] == stage_counts["total_blocks"]
    assert stage_counts["cn_form_no_coo_env"] + stage_counts["coo_cn_candidates"] == stage_counts["has_cn_form_op"]
    status_sum = sum(v for k, v in stage_counts.items() if k.startswith("status_"))
    assert status_sum == stage_counts["coo_cn_candidates"]

    hyd_records = [x for x in matched_records if x["is_hydrazine"]]
    non_hyd_records = [x for x in matched_records if not x["is_hydrazine"]]
    active_all = [x for x in matched_records if x["in_train_active"]]
    active_hyd = [x for x in hyd_records if x["in_train_active"]]

    out = dict(
        schema="mechgen_v1_flower_amidation_audit_v1",
        torch_imported="torch" in sys.modules,
        elapsed_sec=round(time.monotonic() - t0, 2),
        peak_commit_MiB=guard.status()["peak_commit_MiB"],
        plan_verification=dict(
            plan_path=str(PLAN_PATH),
            plan_sha256=CC.file_sha256(PLAN_PATH),
            shard_sha256=shard_shas,
            total_source_rows=total_rows,
            monitor_stats=mon_stats,
            exact_match_with_plan=True,
        ),
        cleaning_provenance=dict(
            flower_clean_audit_sha256=CC.file_sha256(FLOWER_DIR / "flower_clean_audit.json"),
            revision=fc_audit["revision"],
            orig_total_rows=fc_audit["orig_total_rows"],
            out_total_rows=fc_audit["out_total_rows"],
            total_stats=fc_audit["total_stats"],
            source_scan_by_shard=source_scan_summary,
        ),
        stage_counts=dict(stage_counts),
        missing_or_unidentifiable=dict(
            replay_fail=stage_counts["status_replay_fail"],
            rdkit_fail=stage_counts["status_rdkit_fail"],
            no_root_or_sink=stage_counts["status_no_root_or_sink"],
            boundary_tetrahedral_adduct=stage_counts["status_boundary_tetrahedral_adduct"],
            boundary_carbonyl_altered=stage_counts["status_boundary_carbonyl_altered"],
            boundary_no_form_op_on_path=stage_counts["status_boundary_no_form_op_on_path"],
            total_identifiable_amidation_blocks=len(matched_records),
            total_missing_in_candidates=(
                stage_counts["status_replay_fail"]
                + stage_counts["status_rdkit_fail"]
                + stage_counts["status_no_root_or_sink"]
                + stage_counts["status_boundary_no_form_op_on_path"]
            ),
        ),
        summary_all_flower_clean=_summarize_records(matched_records, "all_flower_clean_carboxylic_amidation"),
        summary_all_train_active=_summarize_records(active_all, "train_active_carboxylic_amidation"),
        summary_hydrazine_flower_clean=_summarize_records(hyd_records, "all_flower_clean_hydrazine_subset"),
        summary_hydrazine_train_active=_summarize_records(active_hyd, "train_active_hydrazine_subset"),
        summary_non_hydrazine_flower_clean=_summarize_records(non_hyd_records, "all_flower_clean_non_hydrazine_subset"),
        examples=_sample_examples(matched_records, seed=20261222),
        boundary_samples=boundary_samples,
    )

    CC.assert_no_torch()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "audit_results.json"
    CC.atomic_write_json(out_path, out)
    # Also save compact matched records table for reproducibility/inspection
    compact_path = OUT_DIR / "matched_amidation_blocks.jsonl"
    with compact_path.open("w", encoding="utf-8") as f:
        for rec in matched_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("AUDIT_OK", out_path, f"dt={out['elapsed_sec']}s", flush=True)
    print(json.dumps(dict(
        stage_counts=out["stage_counts"],
        missing_or_unidentifiable=out["missing_or_unidentifiable"],
        all_chains=out["summary_all_flower_clean"]["unique_chains"],
        hyd_chains=out["summary_hydrazine_flower_clean"]["unique_chains"],
        all_by_chain_act=out["summary_all_flower_clean"]["by_unique_chain"]["activator_status"],
        all_by_chain_direct=out["summary_all_flower_clean"]["by_unique_chain"]["direct_attack_free_acid"],
        all_by_chain_with_act=out["summary_all_flower_clean"]["by_unique_chain"]["with_stoich_activator"],
        hyd_by_chain_act=out["summary_hydrazine_flower_clean"]["by_unique_chain"]["activator_status"],
        hyd_by_chain_direct=out["summary_hydrazine_flower_clean"]["by_unique_chain"]["direct_attack_free_acid"],
        hyd_by_chain_with_act=out["summary_hydrazine_flower_clean"]["by_unique_chain"]["with_stoich_activator"],
    ), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
