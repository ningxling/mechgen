# -*- coding: utf-8 -*-
"""用配平法判定惰性组分的风险量化。

规则（用户提出）：比较整条链的「起始反应物」与「最终产物」，
两端都相同（canonical SMILES 一致）的组分 → 判为惰性，搜索时跳过。

风险：催化剂也满足「两端相同」，但它在中间步骤里真的参与反应。
     按此规则会被误判为惰性，导致催化循环无法被搜索出来。

本脚本测：
  1. 每条链有多少组分在两端相同（可判惰性）
  2. 这些组分里，有多少是「小分子溶剂/离子」（安全），
     多少是「金属配合物/大分子」（可能是催化剂，危险）
  3. 有多少链含有「可能在中间步骤变化」的组分
"""
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 60000
MAX_CHAINS = 1500

METALS = {
    "Li", "Na", "K", "Mg", "Ca", "Al", "Ti", "V", "Cr", "Mn", "Fe", "Co",
    "Ni", "Cu", "Zn", "Zr", "Mo", "Ru", "Rh", "Pd", "Ag", "Cd", "Ir", "Pt",
    "Au", "Hg", "Sn", "Pb", "B", "Si",
}

# 常见溶剂（canonical SMILES 片段）
COMMON_SOLVENTS = {
    "CC#N",              # 乙腈
    "CS(C)=O",           # DMSO
    "CN(C)C=O",          # DMF
    "C1CCOC1",           # THF
    "ClCCl",             # DCM
    "CCO",               # 乙醇
    "CO",                # 甲醇
    "O",                 # 水
    "CCCCCC",            # 正己烷
    "CCOC(C)=O",         # 乙酸乙酯
    "C1CCOCC1",          # 二氧六环
    "CC(C)=O",           # 丙酮
    "c1ccccc1",          # 苯
    "Cc1ccccc1",         # 甲苯
}


def canon(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return Chem.MolToSmiles(Chem.RemoveHs(m))
    except Exception:
        return None


def has_metal(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return False
    return any(a.GetSymbol() in METALS for a in m.GetAtoms())


def main():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= NLINES:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    stat = Counter()
    chains = 0
    per_chain = []

    for num, steps in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        if len(steps) < 2:
            continue
        first = steps[0].split(">>")[0]
        # 最终产物 = 最后一个非空步的产物
        last = steps[-1].split(">>")[1]
        if canon(first) == canon(last):
            # 收尾空步：真正的最终产物看倒数第二行
            if len(steps) >= 2:
                last = steps[-2].split(">>")[1]

        r_comps = [c for c in first.split(".") if c]
        p_comps = [c for c in last.split(".") if c]
        r_can = [canon(c) for c in r_comps]
        p_can = [canon(c) for c in p_comps]
        p_set = {c for c in p_can if c}

        chains += 1
        n_inert = 0
        n_metal_inert = 0
        n_solvent = 0
        for c, cn in zip(r_comps, r_can):
            if cn is None:
                continue
            if cn in p_set:
                n_inert += 1
                if cn in COMMON_SOLVENTS:
                    n_solvent += 1
                elif has_metal(cn):
                    n_metal_inert += 1
        per_chain.append((len(r_comps), n_inert, n_solvent, n_metal_inert))
        stat["两端相同的总组分"] += n_inert
        stat["其中常见溶剂"] += n_solvent
        stat["其中含金属"] += n_metal_inert
        stat["起始组分总数"] += len(r_comps)
        if n_metal_inert:
            stat["含金属惰性组分的链"] += 1
        if n_solvent:
            stat["含常见溶剂的链"] += 1

    print(f"统计链数: {chains}\n")
    tot = stat["起始组分总数"]
    inert = stat["两端相同的总组分"]
    print(f"起始组分总数           {tot}")
    print(f"两端相同（判惰性）      {inert}  ({inert/tot*100:.1f}%)")
    print(f"  其中常见溶剂          {stat['其中常见溶剂']}")
    print(f"  其中含金属（疑似催化）  {stat['其中含金属']}  "
          f"← 按规则会被误判为惰性")
    print(f"\n含常见溶剂的链: {stat['含常见溶剂的链']} / {chains} "
          f"({stat['含常见溶剂的链']/chains*100:.1f}%)")
    print(f"含金属惰性组分的链: {stat['含金属惰性组分的链']} / {chains} "
          f"({stat['含金属惰性组分的链']/chains*100:.1f}%)")
    print("\n含义：含金属的组分如果两端相同，按配平规则判惰性，")
    print("      但它可能在中间步骤被氧化/配位改变——这就是催化剂。")


if __name__ == "__main__":
    main()
