# -*- coding: utf-8 -*-
"""关键验证：从 FlowER 链提取 (状态, Δ) 对，并测试 Δ 能否重建下一步。

关注三件事：
  1. 能提取多少有效的状态转移对
  2. 这些对的 Δ 有多大（多少原子被修改、多少键被改动）
  3. 【最关键】把 Δ 应用到状态上，能否重建出正确的下一步状态

第 3 条如果失败，说明「原子级修改列表」这个 Δ 表示不足以刻画真实变化，
需要换表示（比如直接生成产物）。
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
    """{map: (elem, charge, radicals, {nbr_map: order})}"""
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
                 a.GetNumRadicalElectrons(), nbrs)
    return d


def make_delta(ra, pa):
    """从两个环境的差异构造 Δ

    返回：{atom_changes, bond_changes}
    atom_changes: [(map, new_charge, new_rad, old_charge, old_rad)]
    bond_changes: [(map_i, map_j, new_order, old_order)]
    """
    keys = set(ra) & set(pa)
    atom_changes = []
    for k in keys:
        r, p = ra[k], pa[k]
        if r[1] != p[1] or r[2] != p[2]:
            atom_changes.append((k, p[1], p[2], r[1], r[2]))
    bond_changes = []
    for k in keys:
        for nb in set(ra[k][3]) | set(pa[k][3]):
            if nb not in keys or nb < k:
                continue
            ro = ra[k][3].get(nb, 0)
            po = pa[k][3].get(nb, 0)
            if abs(ro - po) > 1e-6:
                bond_changes.append((k, nb, po, ro))
    added_atoms = sorted(set(pa) - set(ra))
    removed_atoms = sorted(set(ra) - set(pa))
    return {
        "atom_changes": atom_changes,
        "bond_changes": bond_changes,
        "added_atoms": added_atoms,
        "removed_atoms": removed_atoms,
    }


def apply_delta(rmol, delta):
    """把 Δ 应用到 R 上，重建 P。

    这是「Δ 表示是否充分」的核心测试：
    如果应用后得到的环境 == P 的环境，说明 Δ 完全刻画了变化。
    """
    base = env(rmol)
    for (k, newch, newrad, oldch, oldrad) in delta["atom_changes"]:
        if k not in base:
            return None
        elem, ch, rad, nbrs = base[k]
        base[k] = (elem, newch, newrad, nbrs)
    for (i, j, neworder, oldorder) in delta["bond_changes"]:
        if i not in base or j not in base:
            return None
        _, ci, ri, ni = base[i]
        _, cj, rj, nj = base[j]
        if neworder == 0:
            ni.pop(j, None)
            nj.pop(i, None)
        else:
            ni[j] = neworder
            nj[i] = neworder
        base[i] = (_, ci, ri, ni)
        base[j] = (_, cj, rj, nj)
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
    pairs = 0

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
                continue  # 收尾空步
            real.append((rm, pm, re_, pe_))
        if len(real) < 2:
            continue
        chains += 1

        for k in range(len(real)):
            rm, pm, re_, pe_ = real[k]
            delta = make_delta(re_, pe_)
            pairs += 1
            d_atoms.append(len(delta["atom_changes"]))
            d_bonds.append(len(delta["bond_changes"]))
            stat["总步数"] += 1

            # 重建测试
            rebuilt = apply_delta(rm, delta)
            if rebuilt is None:
                stat["重建失败(原子不存在)"] += 1
                continue
            if rebuilt == pe_:
                stat["重建成功"] += 1
            else:
                stat["重建不匹配"] += 1
                if stat["重建不匹配"] <= 3:
                    diff = {k for k in set(rebuilt) & set(pe_)
                            if rebuilt[k] != pe_[k]}
                    stat["_样例"] = (num, k, list(diff)[:5])

    print(f"链数: {chains}, 状态转移对: {pairs}\n")
    tot = stat["总步数"]
    print("【Δ 重建测试】")
    print(f"  重建成功    {stat['重建成功']:>6} ({stat['重建成功']/tot*100:.2f}%)")
    print(f"  重建不匹配   {stat['重建不匹配']:>6} ({stat['重建不匹配']/tot*100:.2f}%)")
    print(f"  重建失败     {stat['重建失败(原子不存在)']:>6}")

    print(f"\n【Δ 规模】")
    print(f"  修改原子数: mean={st.mean(d_atoms):.1f} median={st.median(d_atoms):.0f} "
          f"p90={sorted(d_atoms)[int(len(d_atoms)*0.9)]} max={max(d_atoms)}")
    print(f"  修改键数:   mean={st.mean(d_bonds):.1f} median={st.median(d_bonds):.0f} "
          f"p90={sorted(d_bonds)[int(len(d_bonds)*0.9)]} max={max(d_bonds)}")

    if "_样例" in stat:
        print(f"\n不匹配样例: 链{stat['_样例'][0]} 步{stat['_样例'][1]}, "
              f"差异原子 {stat['_样例'][2]}")


if __name__ == "__main__":
    main()
