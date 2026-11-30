# -*- coding: utf-8 -*-
"""芳香双表示的影响有多大？

测三件事：
  1. FlowER 的步里，有多少「变化的键」在反应物一侧是芳香键（1.5）
  2. 这些芳香步，Kekulé 化之后「变化的原子集合」会不会变
  3. 有多少分子含无法唯一 Kekulé 化的稠环/杂环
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


def aromatic_changed_bonds(rmol, pmol):
    """返回「变化的键」里，R 侧是芳香键的那些"""
    re_, pe_ = env(rmol), env(pmol)
    out = []
    keys = set(re_) & set(pe_)
    for k in keys:
        for nb, o in re_[k][2].items():
            if nb not in keys or nb < k:
                continue
            po = pe_[k][2].get(nb, 0)
            if abs(o - po) > 1e-6 and abs(o - 1.5) < 1e-6:
                out.append((k, nb))
    return out


def try_kekulize(mol):
    m = Chem.Mol(mol)
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
        return m
    except Exception:
        return None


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
    steps_seen = 0
    kek_fail = 0
    diff_changed = 0
    examples = []

    for num, steps in list(groups.items()):
        if steps_seen >= MAX_STEPS:
            break
        for st in steps:
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            rmol = Chem.MolFromSmiles(rs)
            pmol = Chem.MolFromSmiles(ps)
            if rmol is None or pmol is None:
                continue
            steps_seen += 1
            ch_arom = changed_atoms(rmol, pmol)
            if not ch_arom:
                continue  # 收尾空步
            has_arom = any(a.GetIsAromatic() for a in rmol.GetAtoms())
            if has_arom:
                stat["含芳香分子"] += 1
            ab = aromatic_changed_bonds(rmol, pmol)
            if ab:
                stat["变化键里有芳香键"] += 1

            kr = try_kekulize(rmol)
            kp = try_kekulize(pmol)
            if kr is None or kp is None:
                kek_fail += 1
                stat["Kekulé化失败"] += 1
                continue
            ch_kek = changed_atoms(kr, kp)
            if ch_kek != ch_arom:
                diff_changed += 1
                stat["Kekulé后变化原子集合不同"] += 1
                if len(examples) < 3:
                    examples.append((num, sorted(ch_arom), sorted(ch_kek)))

    total = steps_seen
    print(f"有效步: {total}")
    for k, v in stat.most_common():
        print(f"  {k:<26} {v:>5} ({v/total*100:.1f}%)")
    print(f"\nKekulé 化失败: {kek_fail} / {total} = {kek_fail/total*100:.1f}%")
    print(f"Kekulé 前后「变化原子集合」不同: {diff_changed} / {total} = {diff_changed/total*100:.1f}%")
    for e in examples:
        print("  e.g.", e[0], "芳香表示:", e[1][:8], "→ Kekulé:", e[2][:8])


if __name__ == "__main__":
    main()
