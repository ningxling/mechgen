# -*- coding: utf-8 -*-
"""质子转移 vs 氢负转移：在数据里各占多少？

判据（基于 PMechDB 箭头码 + 显式H）：
  质子转移：箭头「汇」是一个 H 原子
     例 [H:20][O+:21]... 箭头 10=20  → 电子从 10 打到 H20，H 迁移
  氢负转移：箭头「源」是一个含 H 的键（C-H / B-H）
     例 10,11=20 其中 11 是 H → C-H 键的电子打到 20，H 随之迁移
  单电子：箭头用 '-' 分隔（本数据集里没有）

同时对 FlowER 做同样的统计（用 R/P 差分 + H 元素判断）。
"""
import csv
import io
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

PS = Chem.SmilesParserParams()
PS.removeHs = False

PMECH = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"
FLOWER = r"D:\dsh vm工作区\会话\2026-11-29_机理生成\_flower_data.zip"


def parse_arrows(code):
    out = []
    for part in code.split(";"):
        part = part.strip().rstrip(",")
        if "=" not in part:
            continue
        l, r = part.split("=", 1)
        try:
            out.append(([int(x) for x in l.split(",") if x.strip()],
                        [int(x) for x in r.split(",") if x.strip()]))
        except ValueError:
            pass
    return out


def pmech():
    z = zipfile.ZipFile(PMECH)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()

    stat = Counter()
    n = 0
    for r in rows:
        cell = r[0]
        parts = cell.split(" ")
        smi = parts[0]
        code = parts[1] if len(parts) > 1 else ""
        if ">>" not in smi:
            continue
        rs = smi.split(">>")[0]
        mol = Chem.MolFromSmiles(rs, PS)
        if mol is None:
            continue
        n += 1
        is_h = {}
        for a in mol.GetAtoms():
            mp = a.GetAtomMapNum()
            if mp:
                is_h[mp] = a.GetSymbol() == "H"

        arrows = parse_arrows(code)
        kinds = set()
        for src, snk in arrows:
            # 汇是 H → 质子转移
            if any(is_h.get(m) for m in snk):
                kinds.add("质子转移")
            # 源是含 H 的键 → 氢负转移候选
            elif len(src) == 2 and any(is_h.get(m) for m in src):
                kinds.add("氢负转移候选")
            else:
                kinds.add("其他")
        for k in kinds:
            stat[k] += 1
    print("=== PMechDB 手工集（按反应计）===")
    print(f"  反应数: {n}")
    for k, v in stat.most_common():
        print(f"  {k:<14} {v:>6} ({v/n*100:.1f}%)")


def flower_sample(nlines=40000, cap=3000):
    z = zipfile.ZipFile(FLOWER)
    groups = defaultdict(list)
    with z.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= nlines:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    z.close()

    stat = Counter()
    steps = 0
    for num, chain in list(groups.items()):
        if steps >= cap:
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
            # 差分：哪些 H 原子换了归属 / 电荷变了
            renv = {}
            for a in rmol.GetAtoms():
                mp = a.GetAtomMapNum()
                if not mp:
                    continue
                nbrs = {b.GetOtherAtom(a).GetAtomMapNum():
                        round(b.GetBondTypeAsDouble(), 2)
                        for b in a.GetBonds()
                        if b.GetOtherAtom(a).GetAtomMapNum()}
                renv[mp] = (a.GetSymbol(), a.GetFormalCharge(), nbrs)
            penv = {}
            for a in pmol.GetAtoms():
                mp = a.GetAtomMapNum()
                if not mp:
                    continue
                nbrs = {b.GetOtherAtom(a).GetAtomMapNum():
                        round(b.GetBondTypeAsDouble(), 2)
                        for b in a.GetBonds()
                        if b.GetOtherAtom(a).GetAtomMapNum()}
                penv[mp] = (a.GetSymbol(), a.GetFormalCharge(), nbrs)

            h_moved = False
            for mp, (el, ch, nb) in renv.items():
                if el != "H" or mp not in penv:
                    continue
                if nb != penv[mp][2]:
                    h_moved = True
                    break
            # H 换了邻居 → 质子或氢负迁移
            if not h_moved:
                stat["无H迁移"] += 1
                continue
            # 判据：看 H 原来的母原子电荷变化方向
            # 母原子失 H 后变负 → 质子（电子留给母原子）
            # 母原子失 H 后变正 → 氢负（电子跟 H 走）
            judge = None
            for mp, (el, ch, nb) in renv.items():
                if el == "H":
                    continue
                for hmp, o in nb.items():
                    if renv.get(hmp, ("",))[0] != "H":
                        continue
                    if hmp not in penv:
                        continue
                    if o == penv[hmp][2].get(mp, None):
                        continue
                    newch = penv.get(mp, ("", 0, {}))[1]
                    if newch < ch:
                        judge = "质子转移"
                    elif newch > ch:
                        judge = "氢负转移"
                    break
                if judge:
                    break
            stat[judge or "H迁移(方向未定)"] += 1

    print("\n=== FlowER 抽样（按步计）===")
    print(f"  步数: {steps}")
    for k, v in stat.most_common():
        print(f"  {k:<18} {v:>6} ({v/steps*100:.1f}%)")


if __name__ == "__main__":
    pmech()
    flower_sample()
