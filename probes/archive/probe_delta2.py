# -*- coding: utf-8 -*-
"""修正：上一版 65% 重建失败，因为 env 里没记录 H 数。

质子转移 = 电荷变化 + H 数变化。
只记电荷、不记 H 数，Δ 就不完整，重建必然不匹配。

这一版在 env 里加入 H 数，重新测 Δ 的充分性。
"""
import zipfile
from collections import Counter, defaultdict
import statistics as st

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"
NLINES = 60000
MAX_CHAINS = 1200


def env(mol):
    """{map: (elem, charge, radicals, n_h, {nbr_map: order})}"""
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
        d[mp] = (a.GetSymbol(), a.GetFormalCharge(),
                 a.GetNumRadicalElectrons(),
                 a.GetTotalNumHs(),      # ★ 新增：H 数
                 nbrs)
    return d


def make_delta(ra, pa):
    keys = set(ra) & set(pa)
    atom_changes = []
    for k in keys:
        r, p = ra[k], pa[k]
        if (r[1], r[2], r[3]) != (p[1], p[2], p[3]):
            atom_changes.append((k, p[1], p[2], p[3], r[1], r[2], r[3]))
    bond_changes = []
    for k in keys:
        for nb in set(ra[k][4]) | set(pa[k][4]):
            if nb not in keys or nb < k:
                continue
            ro = ra[k][4].get(nb, 0)
            po = pa[k][4].get(nb, 0)
            if abs(ro - po) > 1e-6:
                bond_changes.append((k, nb, po, ro))
    return {
        "atom_changes": atom_changes,
        "bond_changes": bond_changes,
        "added_atoms": sorted(set(pa) - set(ra)),
        "removed_atoms": sorted(set(ra) - set(pa)),
    }


def apply_delta(delta, base_in):
    base = dict(base_in)
    for (k, newch, newrad, newh, oldch, oldrad, oldh) in delta["atom_changes"]:
        if k not in base:
            return None
        elem, _, _, _, nbrs = base[k]
        base[k] = (elem, newch, newrad, newh, dict(nbrs))
    for (i, j, neworder, oldorder) in delta["bond_changes"]:
        if i not in base or j not in base:
            return None
        ei, ci, ri, hi, ni = base[i]
        ej, cj, rj, hj, nj = base[j]
        ni = dict(ni); nj = dict(nj)
        if neworder == 0:
            ni.pop(j, None); nj.pop(i, None)
        else:
            ni[j] = neworder; nj[i] = neworder
        base[i] = (ei, ci, ri, hi, ni)
        base[j] = (ej, cj, rj, hj, nj)
    return base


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
    d_atoms, d_bonds = [], []
    chains = 0
    examples = []

    for num, steps in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        real = []
        for stline in steps:
            if ">>" not in stline:
                continue
            r, p = stline.split(">>", 1)
            rm, pm = Chem.MolFromSmiles(r), Chem.MolFromSmiles(p)
            if rm is None or pm is None:
                continue
            re_, pe_ = env(rm), env(pm)
            if re_ == pe_:
                continue
            real.append((rm, re_, pe_))
        if not real:
            continue
        chains += 1

        for k, (rm, re_, pe_) in enumerate(real):
            delta = make_delta(re_, pe_)
            stat["总步数"] += 1
            d_atoms.append(len(delta["atom_changes"]))
            d_bonds.append(len(delta["bond_changes"]))

            rebuilt = apply_delta(delta, re_)
            if rebuilt is None:
                stat["重建失败"] += 1
                continue
            if rebuilt == pe_:
                stat["重建成功"] += 1
            else:
                stat["重建不匹配"] += 1
                if len(examples) < 3:
                    diff = [k for k in set(rebuilt) & set(pe_)
                            if rebuilt[k] != pe_[k]]
                    ex = [(k, rebuilt[k], pe_[k]) for k in diff[:2]]
                    examples.append((num, k, ex))
                # 缺原子
                if set(rebuilt) != set(pe_):
                    stat["原子集合不同"] += 1

    tot = stat["总步数"]
    print(f"链数: {chains}, 步数: {tot}\n")
    print("【Δ 重建测试（env 含 H 数）】")
    print(f"  重建成功    {stat['重建成功']:>6} ({stat['重建成功']/tot*100:.2f}%)")
    print(f"  重建不匹配   {stat['重建不匹配']:>6} ({stat['重建不匹配']/tot*100:.2f}%)")
    print(f"  重建失败     {stat['重建失败']:>6}")
    print(f"  原子集合不同  {stat['原子集合不同']:>6}")

    print(f"\n【Δ 规模】")
    print(f"  修改原子数: mean={st.mean(d_atoms):.1f} median={st.median(d_atoms):.0f} "
          f"p90={sorted(d_atoms)[int(len(d_atoms)*0.9)]} max={max(d_atoms)}")
    print(f"  修改键数:   mean={st.mean(d_bonds):.1f} median={st.median(d_bonds):.0f} "
          f"p90={sorted(d_bonds)[int(len(d_bonds)*0.9)]} max={max(d_bonds)}")

    for e in examples:
        print(f"\n不匹配 链{e[0]} 步{e[1]}:")
        for (k, got, want) in e[2]:
            print(f"  map{k}: 重建 {got[:4]} != 目标 {want[:4]}")


if __name__ == "__main__":
    main()
