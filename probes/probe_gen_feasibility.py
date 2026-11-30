# -*- coding: utf-8 -*-
"""生成式可行性探针：一步之内到底变了多少？

衡量「以分子为生成目标」的难度：
  - 产物 SMILES 长度（token 数上界）
  - 产物重原子数
  - 单步内环境发生变化的原子数（编辑距离代理）
  - 变化的键数
"""
import zipfile
from collections import Counter, defaultdict
import statistics as st

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
N = 20000


def canon_map(smi):
    """带 map 的规范化：按 map 号建索引，返回 {map: (elem, charge, radicals, bonds_by_map)}"""
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    out = {}
    for a in m.GetAtoms():
        mp = a.GetAtomMapNum()
        if not mp:
            continue
        nbrs = {}
        for b in a.GetBonds():
            o = b.GetOtherAtom(a).GetAtomMapNum()
            if o:
                nbrs[o] = round(b.GetBondTypeAsDouble(), 2)
        out[mp] = (a.GetSymbol(), a.GetFormalCharge(),
                   a.GetNumRadicalElectrons(), frozenset(nbrs.items()))
    return out, m.GetNumHeavyAtoms()


def diff_size(r_map, p_map):
    """有多少个 map 原子的局部环境变了"""
    keys = set(r_map) & set(p_map)
    changed = 0
    for k in keys:
        if r_map[k] != p_map[k]:
            changed += 1
    changed += len(set(r_map) ^ set(p_map))  # 出现/消失的原子
    return changed


def main():
    z = zipfile.ZipFile(FLOWER)
    prod_len, prod_heavy = [], []
    edit_sizes = []
    r_lens, p_lens = [], []
    n = 0
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= N:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" in s:
                s = s.rsplit("|", 1)[0]
            if ">>" not in s:
                continue
            rs, ps = s.split(">>", 1)
            r_lens.append(len(rs))
            p_lens.append(len(ps))
            rmap, _ = canon_map(rs)
            pmap, heavy = canon_map(ps)
            if rmap is None or pmap is None:
                continue
            prod_heavy.append(heavy)
            edit_sizes.append(diff_size(rmap, pmap))
            n += 1

    def desc(name, xs):
        xs2 = sorted(xs)
        print(f"  {name:<22} mean={st.mean(xs):>7.1f} median={st.median(xs):>7.1f} "
              f"p90={xs2[int(len(xs2)*0.9)]:>5} max={max(xs):>5}")

    print(f"样本: {n} 个基元步")
    print("SMILES 长度（字符）:")
    desc("反应物侧", r_lens)
    desc("产物侧", p_lens)
    print("产物重原子数:")
    desc("产物", prod_heavy)
    print("单步编辑量（环境变化的原子数）:")
    desc("变化原子", edit_sizes)
    c = Counter(edit_sizes)
    total = len(edit_sizes)
    for k in [1, 2, 3, 4, 5, 6, 8, 10]:
        cum = sum(v for kk, v in c.items() if kk <= k)
        print(f"    <= {k:>2} 个原子: {cum/total*100:>5.1f}%")
    print("  占产物重原子的比例:", f"{st.mean(edit_sizes)/st.mean(prod_heavy)*100:.1f}%")
    z.close()


if __name__ == "__main__":
    main()
