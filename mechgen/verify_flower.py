# -*- coding: utf-8 -*-
"""P0 验收：在 FlowER 上验证 Δ 表示（真实多步数据）。

与 PMechDB 的关键差异：
  - FlowER 原子映射 100% 覆盖（PMechDB 只有 25%）
  - FlowER 的 H 是隐式的

验收：
  1. 状态转移对可提取
  2. Δ 能重建下一步状态
  3. 收尾空步能被正确识别并丢弃
"""
import io
import sys
import zipfile
from collections import Counter, defaultdict
import statistics as st

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import Graph, apply, check_valence, diff, from_rdkit

OUTER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
NLINES = 40000
MAX_CHAINS = 800

PS = Chem.SmilesParserParams()
PS.removeHs = False


def load_chains(limit_lines=NLINES):
    outer = zipfile.ZipFile(OUTER)
    inner = zipfile.ZipFile(io.BytesIO(outer.read("data.zip")))
    outer.close()
    groups = defaultdict(list)
    with inner.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= limit_lines:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    inner.close()
    return groups


def main():
    groups = load_chains()
    stat = Counter()
    d_atoms, d_bonds = [], []
    chains = 0
    pairs = 0
    valence_bad = 0

    for num, steps in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        real = []
        for line in steps:
            if ">>" not in line:
                continue
            r, p = line.split(">>", 1)
            rm = Chem.MolFromSmiles(r, PS)
            pm = Chem.MolFromSmiles(p, PS)
            if rm is None or pm is None:
                stat["解析失败"] += 1
                continue
            rg = from_rdkit(rm)
            pg = from_rdkit(pm)
            if rg is None or pg is None:
                stat["Kekulé化失败"] += 1
                continue
            if rg.signature() == pg.signature():
                stat["收尾空步(已丢弃)"] += 1
                continue
            real.append((rg, pg))
        if not real:
            continue
        chains += 1

        for (rg, pg) in real:
            pairs += 1
            if check_valence(rg):
                valence_bad += 1
            d = diff(rg, pg)
            na, nb = d.size()
            d_atoms.append(na)
            d_bonds.append(nb)
            rebuilt = apply(rg, d)
            if rebuilt is not None and rebuilt.signature() == pg.signature():
                stat["Δ重建成功"] += 1
            else:
                stat["Δ重建失败"] += 1
                if stat["Δ重建失败"] <= 2:
                    stat["_ex"] = (num, na, nb)

    print(f"链数 {chains}, 状态转移对 {pairs}")
    print(f"  收尾空步（应丢弃）: {stat['收尾空步(已丢弃)']}")
    print(f"  R 侧价态违规: {valence_bad}")
    tot = stat["Δ重建成功"] + stat["Δ重建失败"]
    print(f"\n  Δ 重建成功: {stat['Δ重建成功']}/{tot} = "
          f"{stat['Δ重建成功']/max(tot,1)*100:.2f}%")
    print(f"  Δ 规模: 原子 mean={st.mean(d_atoms):.2f} "
          f"median={st.median(d_atoms):.0f} max={max(d_atoms)}")
    print(f"          键   mean={st.mean(d_bonds):.2f} "
          f"median={st.median(d_bonds):.0f} max={max(d_bonds)}")
    if "_ex" in stat:
        print(f"  失败样例: 链{stat['_ex'][0]} 原子改{stat['_ex'][1]} 键改{stat['_ex'][2]}")

    ok = stat["Δ重建成功"] / max(tot, 1) >= 0.97
    print(f"\n  {'[OK]' if ok else '[FAIL]'} FlowER Δ 重建 ≥ 97%")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
