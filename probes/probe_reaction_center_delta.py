# -*- coding: utf-8 -*-
"""验证「Δ 只描述反应中心 + 执行器自动芳香化」能否复原完整反应。

## 判据变化

旧判据：apply(Δ, R) 必须**逐原子**等于 P
         ↓ 太严：芳香化会让整环键级从 1/2 变成 1.5，全被判成"变了"

新判据：apply(Δ, R) 经「芳香化感知 + Kekulé 规范化」后，等于 P 的同一处理

## 要回答的问题

1. 只改反应中心（有 map 的原子）+ 执行器自动芳香化，能还原多少？
2. 剩余失败里，有多少是"芳香表示差异"（应该被自动处理），
   有多少是"真的漏了变化"（执行器补不回来）？

## 实现

normalize(g):
  1. Graph → RDKit
  2. Sanitize（RDKit 自动感知芳香性）
  3. Kekulize（芳香键转回确定的单/双键，取一个规范式）
  4. 回 Graph
这样芳香环的键级表示就统一了，不再因「1 vs 1.5」误判。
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

from mechgen.core import (Delta, Graph, apply, diff, from_rdkit, to_rdkit)

PS = Chem.SmilesParserParams()
PS.removeHs = False

ZIP = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"


def normalize(g: Graph):
    """芳香化感知 + Kekulé 规范化。返回新的 Graph 或 None。"""
    mol = to_rdkit(g)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)          # RDKit 感知芳香性
        Chem.Kekulize(mol, clearAromaticFlags=True)  # 转成确定键级
    except Exception:
        return None
    return from_rdkit(mol, require_kekule=False)


def diff_reaction_center(rg: Graph, pg: Graph, mapped_keys):
    """只针对「反应中心原子」求 Δ。

    规则：
      - 原子变化：只记录 mapped_keys 里的原子
      - 键变化：只记录「两端都在 mapped_keys 里」的键
      - 其余一律视为不变（由执行器/规范化处理）
    """
    d = Delta()
    for k in mapped_keys:
        if k not in rg.atoms or k not in pg.atoms:
            continue
        x, y = rg.atoms[k], pg.atoms[k]
        if (x.charge, x.radicals, x.n_h) != (y.charge, y.radicals, y.n_h):
            d.atom_changes.append((k, y.charge, y.radicals, y.n_h))

    for pair in set(rg.bonds) | set(pg.bonds):
        if pair[0] not in mapped_keys or pair[1] not in mapped_keys:
            continue
        oa = rg.bonds.get(pair, 0)
        ob = pg.bonds.get(pair, 0)
        # 只记录非芳香性的键级变化（芳香表示由执行器处理）
        if oa != ob and not (abs(oa - 1.5) < 1e-6 or abs(ob - 1.5) < 1e-6):
            d.bond_changes.append((pair[0], pair[1], ob))
    return d


def main():
    z = zipfile.ZipFile(ZIP)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    stat = Counter()
    d_atoms, d_bonds = [], []
    fail_samples = []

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

        rg = from_rdkit(rm)
        pg = from_rdkit(pm)
        if rg is None or pg is None:
            stat["Kekulé化失败"] += 1
            continue

        # 反应中心 = 有 map 的原子（两侧一致，前面已实测 100%）
        mapped = {k for k, a in rg.atoms.items() if a.map_id}
        mapped &= {k for k, a in pg.atoms.items() if a.map_id}
        if not mapped:
            stat["无反应中心标注"] += 1
            continue

        # 新判据：Δ 只描述反应中心
        d = diff_reaction_center(rg, pg, mapped)
        na, nb = d.size()
        d_atoms.append(na)
        d_bonds.append(nb)

        # 应用 + 规范化
        applied = apply(rg, d)
        if applied is None:
            stat["应用Δ失败"] += 1
            continue
        norm_applied = normalize(applied)
        norm_p = normalize(pg)
        if norm_applied is None or norm_p is None:
            stat["规范化失败"] += 1
            continue

        if norm_applied.signature() == norm_p.signature():
            stat["成功（Δ反应中心 + 自动芳香化）"] += 1
        else:
            stat["失败"] += 1
            if len(fail_samples) < 3:
                a_keys = set(norm_applied.atoms)
                p_keys = set(norm_p.atoms)
                diff_atoms = [k for k in a_keys & p_keys
                              if norm_applied.atoms[k] != norm_p.atoms[k]]
                diff_bonds = [k for k in set(norm_applied.bonds) | set(norm_p.bonds)
                              if norm_applied.bonds.get(k) != norm_p.bonds.get(k)]
                fail_samples.append((smi[:70], len(diff_atoms), len(diff_bonds),
                                     len(mapped), len(rg.atoms)))

    tot = stat["样本"]
    print(f"样本 {tot}")
    for k, v in stat.most_common():
        if k == "样本":
            continue
        print(f"  {k:<34} {v:>6} ({v/tot*100:.2f}%)")

    import statistics as st
    if d_atoms:
        print(f"\nΔ 规模（只算反应中心）:")
        print(f"  原子 mean={st.mean(d_atoms):.2f} median={st.median(d_atoms):.0f} max={max(d_atoms)}")
        print(f"  键   mean={st.mean(d_bonds):.2f} median={st.median(d_bonds):.0f} max={max(d_bonds)}")

    if fail_samples:
        print("\n失败样例（smiles, 不一致原子数, 不一致键数, 反应中心原子数, 总原子数）:")
        for s in fail_samples:
            print(f"  {s}")

    return stat


if __name__ == "__main__":
    main()
