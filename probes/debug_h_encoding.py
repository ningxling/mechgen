# -*- coding: utf-8 -*-
"""追查：FlowER 里质子转移到底怎么编码的？

疑点：链 #1 步2 只看到两个 N 的电荷互换，没有任何 H 换键。
如果 H 有 map 号却不动，那「质子转移」在数据里其实是「电荷转移」。

这一步决定了执行器要不要把质子转移当独立动作。
"""
import zipfile
from collections import defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"


def dump(rs, ps, tag):
    print(f"--- {tag} ---")
    for side, smi in (("R", rs), ("P", ps)):
        mol = Chem.MolFromSmiles(smi)
        print(f" {side}: {Chem.MolToSmiles(Chem.RemoveHs(mol))[:120]}")
    rmol = Chem.MolFromSmiles(rs)
    pmol = Chem.MolFromSmiles(ps)

    def info(mol):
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

    ri, pi = info(rmol), info(pmol)
    keys = sorted(set(ri) & set(pi))
    print("  变化的原子:")
    for k in keys:
        if ri[k] != pi[k]:
            print(f"    map{k} {ri[k][0]}: charge {ri[k][1]:+d}→{pi[k][1]:+d}")
            rn, pn = ri[k][2], pi[k][2]
            for nb in sorted(set(rn) | set(pn)):
                if rn.get(nb) != pn.get(nb):
                    rel = ""
                    if ri.get(nb, ("",))[0] == "H":
                        rel = " (邻居是H)"
                    elif pi.get(nb, ("",))[0] == "H":
                        rel = " (邻居是H)"
                    print(f"      键 {k}-{nb}: {rn.get(nb)}→{pn.get(nb)}{rel}")
    print("  R 侧所有 H 原子的归属:")
    for k in keys:
        if ri.get(k, ("",))[0] == "H":
            nbrs = [m for m in ri[k][2]]
            nnbrs = [m for m in pi.get(k, ("", 0, {}))[2]]
            if nbrs != nnbrs:
                print(f"    H map{k}: {nbrs} → {nnbrs}  ★H移动了")
    print()


def main():
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= 60000:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    # 链 #1 (编号373) 的步2
    if "373" in groups and len(groups["373"]) >= 2:
        st = groups["373"][1]
        rs, ps = st.split(">>", 1)
        dump(rs, ps, "链373 步2（疑似质子转移）")

    # 找一个 H 真的换邻居的例子
    found = 0
    for num, chain in groups.items():
        if found >= 2:
            break
        for st in chain:
            if ">>" not in st:
                continue
            rs, ps = st.split(">>", 1)
            rmol = Chem.MolFromSmiles(rs)
            pmol = Chem.MolFromSmiles(ps)
            if rmol is None or pmol is None:
                continue
            rm = {}
            for a in rmol.GetAtoms():
                mp = a.GetAtomMapNum()
                if mp and a.GetSymbol() == "H":
                    rm[mp] = tuple(sorted(b.GetOtherAtom(a).GetAtomMapNum()
                                          for b in a.GetBonds()))
            pm = {}
            for a in pmol.GetAtoms():
                mp = a.GetAtomMapNum()
                if mp and a.GetSymbol() == "H":
                    pm[mp] = tuple(sorted(b.GetOtherAtom(a).GetAtomMapNum()
                                          for b in a.GetBonds()))
            moved = [k for k in set(rm) & set(pm) if rm[k] != pm[k]]
            if moved:
                dump(rs, ps, f"链{num} H真的换邻居")
                found += 1
                break


if __name__ == "__main__":
    main()
