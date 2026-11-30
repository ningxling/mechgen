# -*- coding: utf-8 -*-
"""Δ 表示 v5：修正 v4 的两个实现错误。

## v4 的两个错误

错误1：没有先做统一映射，直接 diff 原始数据 → 退回 15.21%
        因为无 map 原子用 RDKit 索引比较，两侧索引本就不同。

错误2：「纯芳香化」判据写错了。
        v4 写成 `abs(ra - 1.5) < 1e-6`，但 from_rdkit 已经 Kekulé 化，
        键级只有 1/2/3，**永远不会有 1.5**，判据从不触发。

## v5 正确做法

1. 先 assign_unified_maps（91.37% 的对齐策略）
2. 「纯芳香化」改用**芳香标记**判断：
   若一根键在 R 和 P 中都处于「RDKit 判定为芳香」的环上，
   且两侧都芳香 → 这根键的键级差异是 Kekulé 式选择问题，不算真实变化
3. 判据：apply(Δ) → 芳香化 → 与 P 的芳香化版本一致
"""
import csv
import io
import sys
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import Graph, Delta, apply, diff, from_rdkit, to_rdkit
from mechgen.clean_pmechdb import assign_unified_maps

PS = Chem.SmilesParserParams()
PS.removeHs = False

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"


def aromatize(g: Graph):
    """执行器自动芳香化：填回芳香标记再 Kekulé 化，得到统一表示。"""
    mol = to_rdkit(g)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    return from_rdkit(mol, require_kekule=False)


def aromatic_ring_bonds(mol):
    """返回 {frozenset({i,j}): True} —— 该键在芳香环内。

    用 RDKit 原子索引；需要先 Sanitize 让 RDKit 标出芳香性。
    """
    if mol is None:
        return set()
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return set()
    out = set()
    for b in m.GetBonds():
        if b.GetIsAromatic():
            out.add(frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
    return out


def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    stat = Counter()
    sizes = {"full_atom": [], "full_bond": [], "cut_atom": [], "cut_bond": []}
    gained = []

    for r in rows:
        if len(r) < 2:
            continue
        smi = r[0].split(" ")[0]
        if ">>" not in smi:
            continue
        stat["样本"] += 1
        rs, pss = smi.split(">>", 1)
        rm = Chem.MolFromSmiles(rs, PS)
        pm = Chem.MolFromSmiles(pss, PS)
        if rm is None or pm is None:
            stat["解析失败"] += 1
            continue

        # --- 步骤 1：统一映射 ---
        r2, p2, _ = assign_unified_maps(rm, pm)
        rg = from_rdkit(r2)
        pg = from_rdkit(p2)
        if rg is None or pg is None:
            stat["Kekulé化失败"] += 1
            continue

        # --- 步骤 2：完整 Δ ---
        d_full = diff(rg, pg)
        a, b = d_full.size()
        sizes["full_atom"].append(a)
        sizes["full_bond"].append(b)
        applied = apply(rg, d_full)
        ok_full = False
        if applied is not None:
            na, npv = aromatize(applied), aromatize(pg)
            if na and npv and na.signature() == npv.signature():
                ok_full = True

        # --- 步骤 3：剔除「两侧都芳香」的键变化 ---
        # 用芳香标记判断：先把两侧 restore 成 RDKit 分子让 RDKit 标芳香
        r_mol_arom = to_rdkit(rg)
        p_mol_arom = to_rdkit(pg)
        r_arom_bonds = aromatic_ring_bonds(r_mol_arom)
        p_arom_bonds = aromatic_ring_bonds(p_mol_arom)

        # 需要把 map key 转成 RDKit idx 才能查
        r_key2idx = {}
        if r_mol_arom is not None:
            for at in r_mol_arom.GetAtoms():
                mp = at.GetAtomMapNum()
                if mp:
                    r_key2idx[f"m{mp}"] = at.GetIdx()
        p_key2idx = {}
        if p_mol_arom is not None:
            for at in p_mol_arom.GetAtoms():
                mp = at.GetAtomMapNum()
                if mp:
                    p_key2idx[f"m{mp}"] = at.GetIdx()

        def is_arom_both(pair):
            ki, kj = pair
            ri, rj = r_key2idx.get(ki), r_key2idx.get(kj)
            pi, pj = p_key2idx.get(ki), p_key2idx.get(kj)
            if None in (ri, rj, pi, pj):
                return False
            return (frozenset((ri, rj)) in r_arom_bonds and
                    frozenset((pi, pj)) in p_arom_bonds)

        kept = [bc for bc in d_full.bond_changes
                if not is_arom_both((bc[0], bc[1]))]
        removed = len(d_full.bond_changes) - len(kept)

        d_cut = Delta(
            atom_changes=list(d_full.atom_changes),
            added_atoms=dict(d_full.added_atoms),
            removed_atoms=list(d_full.removed_atoms),
            bond_changes=kept,
        )
        a2, b2 = d_cut.size()
        sizes["cut_atom"].append(a2)
        sizes["cut_bond"].append(b2)

        ok_cut = False
        applied2 = apply(rg, d_cut)
        if applied2 is not None:
            na, npv = aromatize(applied2), aromatize(pg)
            if na and npv and na.signature() == npv.signature():
                ok_cut = True

        stat["完整Δ成功" if ok_full else "完整Δ失败"] += 1
        stat["去芳香Δ成功" if ok_cut else "去芳香Δ失败"] += 1
        if removed:
            stat["涉及二侧芳香键变化"] += 1
        if ok_cut and not ok_full:
            stat["★ 去芳香后新增成功"] += 1
            if len(gained) < 3:
                gained.append(smi[:70])

    tot = stat["样本"]
    print(f"样本 {tot}\n")
    print("【核心对比】")
    print(f"  完整 Δ + 自动芳香化:      {stat['完整Δ成功']:>6} "
          f"({stat['完整Δ成功']/tot*100:.2f}%)")
    print(f"  剔除两侧芳香键后 + 芳香化: {stat['去芳香Δ成功']:>6} "
          f"({stat['去芳香Δ成功']/tot*100:.2f}%)")
    print(f"  额外收益:                 {stat['★ 去芳香后新增成功']:>6}")
    print(f"  涉及「两侧都芳香」键变化的条目: {stat['涉及二侧芳香键变化']:>6}")

    import statistics as st
    print(f"\nΔ 规模:")
    print(f"  完整:   原子 {st.mean(sizes['full_atom']):.2f} | 键 {st.mean(sizes['full_bond']):.2f} "
          f"(median {st.median(sizes['full_bond']):.0f})")
    print(f"  去芳香: 原子 {st.mean(sizes['cut_atom']):.2f} | 键 {st.mean(sizes['cut_bond']):.2f} "
          f"(median {st.median(sizes['cut_bond']):.0f})")

    if gained:
        print("\n去芳香后新增成功的样例:")
        for g in gained:
            print(f"  {g}")

    return stat


if __name__ == "__main__":
    main()
