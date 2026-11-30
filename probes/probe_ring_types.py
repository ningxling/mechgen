# -*- coding: utf-8 -*-
"""芳香环类型普查：哪些环真的需要「离域表示」？

分类：
  A. 六元全碳芳香环（苯型）
  B. 六元含杂原子（吡啶、吡喃鎓…）
  C. 五元杂芳环（吡咯、噻吩、呋喃、咪唑…）
  D. 稠环体系（萘、吲哚、苯并噻吩…）
  E. 其他

并统计：每类环上「箭头/差分变化」发生的频率。
"""
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 40000
MAX_STEPS = 3000


def env(mol):
    d = {}
    for a in mol.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        nbrs = {}
        for b in a.GetBonds():
            o = b.GetOtherAtom(a).GetAtomMapNum()
            if o:
                nbrs[o] = round(b.GetBondTypeAsDouble(), 2)
        d[mp] = (a.GetSymbol(), a.GetFormalCharge(), nbrs)
    return d


def changed_atoms(rmol, pmol):
    re_, pe_ = env(rmol), env(pmol)
    keys = set(re_) & set(pe_)
    ch = {k for k in keys if re_[k] != pe_[k]}
    ch |= (set(re_) ^ set(pe_))
    return ch


def classify_ring(ring_atoms, mol):
    """按环大小 + 杂原子 + 稠合分类"""
    n = len(ring_atoms)
    elems = {mol.GetAtomWithIdx(i).GetSymbol() for i in ring_atoms}
    hetero = elems - {"C"}
    # 是否稠环：环内原子还参与其他环
    ringinfo = mol.GetRingInfo()
    shared = 0
    for i in ring_atoms:
        cnt = sum(1 for r in ringinfo.AtomRings() if i in r)
        if cnt > 1:
            shared += 1
    if n == 6 and not hetero:
        return "A_苯型六元碳环"
    if n == 6 and hetero:
        return "B_六元杂芳环"
    if n == 5 and hetero:
        return "C_五元杂芳环"
    if shared >= 2:
        return "D_稠环"
    return "E_其他"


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

    ring_count = Counter()       # 各类环出现次数
    ring_touched = Counter()     # 各类环上有变化原子
    mol_with = Counter()         # 含该类环的分子数
    steps = 0

    for num, chain in list(groups.items()):
        if steps >= MAX_STEPS:
            break
        for st in chain:
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            rmol = Chem.MolFromSmiles(rs)
            pmol = Chem.MolFromSmiles(ps)
            if rmol is None or pmol is None:
                continue
            steps += 1
            ch = changed_atoms(rmol, pmol)
            if not ch:
                continue
            ch_idx = set()
            for a in rmol.GetAtoms():
                if a.GetAtomMapNum() in ch:
                    ch_idx.add(a.GetIdx())

            seen_types = set()
            for ring in rmol.GetRingInfo().AtomRings():
                if not all(rmol.GetAtomWithIdx(i).GetIsAromatic() for i in ring):
                    continue
                t = classify_ring(ring, rmol)
                ring_count[t] += 1
                seen_types.add(t)
                if ch_idx & set(ring):
                    ring_touched[t] += 1
            for t in seen_types:
                mol_with[t] += 1

    print(f"统计步数(有变化): {steps}")
    print(f"\n{'环类型':<20} {'总实例':>8} {'被扰动':>8} {'扰动率':>8}")
    print("-" * 50)
    for t in sorted(ring_count):
        c = ring_count[t]
        k = ring_touched[t]
        print(f"{t:<20} {c:>8} {k:>8} {k/c*100:>7.1f}%")

    print(f"\n{'环类型':<20} {'涉及该类的步数':>14} {'占比':>8}")
    print("-" * 50)
    for t in sorted(mol_with):
        print(f"{t:<20} {mol_with[t]:>14} {mol_with[t]/steps*100:>7.1f}%")


if __name__ == "__main__":
    main()
