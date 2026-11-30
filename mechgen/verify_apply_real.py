# -*- coding: utf-8 -*-
"""apply_checked 在真实数据上的验收。

## 目标

证明搜索层可以放心用 apply_checked：
  1. 真实反应的 Δ 应该**全部通过**（不误杀）
  2. 通过后结果必须**精确等于目标**
  3. 拒绝率应极低；若有拒绝，要能归因

## 数据

FlowER（原子映射 100%）+ PMechDB 已对齐子集。
"""
import io
import sys
import zipfile
from collections import Counter

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import (apply_checked, check_valence, diff, from_rdkit,
                          element_tally)

PS = Chem.SmilesParserParams()
PS.removeHs = False

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
PMECH = r"D:\dsh vm工作区\chem-kb-staging\pmechdb_raw.zip"


def flower_steps(max_lines=40000, max_chains=400):
    outer = zipfile.ZipFile(FLOWER)
    inner = zipfile.ZipFile(io.BytesIO(outer.read("data.zip")))
    outer.close()
    from collections import defaultdict
    groups = defaultdict(list)
    with inner.open("data/flower_dataset/train.txt") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            s = line.decode("utf-8", "replace").rstrip("\n")
            if "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            groups[num.strip()].append(body)
    inner.close()

    steps = []
    for num, chain in list(groups.items()):
        if len(steps) >= max_chains * 4:
            break
        for line in chain:
            if ">>" not in line:
                continue
            r, p = line.split(">>", 1)
            steps.append((r, p))
    return steps


def pmech_steps():
    import csv
    z = zipfile.ZipFile(PMECH)
    raw = z.read("pmechdb_data/manually_curated_train.csv").decode("utf-8", "replace")
    rows = list(csv.reader(io.StringIO(raw)))[1:]
    z.close()
    out = []
    for r in rows:
        smi = r[0].split(" ")[0]
        if ">>" not in smi:
            continue
        rs, pss = smi.split(">>", 1)
        out.append((rs, pss))
    return out


def run(name, steps, limit=None):
    stat = Counter()
    reasons = Counter()
    n = 0
    for (rs, pss) in steps:
        if limit and n >= limit:
            break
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
        if rg.signature() == pg.signature():
            stat["空步(跳过)"] += 1
            continue
        n += 1
        stat["有效步"] += 1

        d = diff(rg, pg)
        out, problems = apply_checked(rg, d)
        if out is None:
            stat["被拒"] += 1
            # 归因
            msg = " ".join(problems)
            if "元素不守恒" in msg:
                stat["  因元素不守恒"] += 1
            elif "电荷不守恒" in msg:
                stat["  因电荷不守恒"] += 1
            elif "价态" in msg:
                stat["  因新增价态违规"] += 1
            else:
                stat["  其他"] += 1
            reasons[msg[:70]] += 1
            continue
        if out.signature() == pg.signature():
            stat["通过且精确等于P"] += 1
        else:
            stat["通过但不等于P"] += 1

    print(f"\n=== {name} ===")
    for k, v in stat.most_common():
        if k == "有效步":
            continue
        pct = v / max(stat["有效步"], 1) * 100
        print(f"  {k:<22} {v:>6}  ({pct:>5.1f}%)")
    print(f"  有效步 {stat['有效步']}")

    if reasons:
        print("\n  拒绝原因（前 5）:")
        for msg, c in reasons.most_common(5):
            print(f"    [{c}] {msg}")

    return stat


def main():
    print("=" * 74)
    print("apply_checked 真实数据验收")
    print("=" * 74)

    print("\n加载 FlowER ...")
    fs = flower_steps()
    run("FlowER（基元步转移）", fs, limit=2000)

    print("\n加载 PMechDB 已对齐子集 ...")
    try:
        import csv as _csv
        rows = []
        with open(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\pmechdb_alignable.csv",
                  encoding="utf-8") as f:
            rd = _csv.DictReader(f)
            for x in rd:
                rows.append((x["R_explicit"], x["P_explicit"]))
        run("PMechDB（已对齐 11,694 条）", rows, limit=2000)
    except FileNotFoundError:
        print("  未找到 pmechdb_alignable.csv，跳过")

    print("\n" + "=" * 74)
    print("说明：Δ 由 diff() 从真实 R/P 直接生成。")
    print("      「通过且精确等于P」应接近 100%——这是 apply_checked 的可信度上界。")
    print("      「被拒」说明 Δ 本身违反硬约束，应能归因。")
    print("=" * 74)


if __name__ == "__main__":
    main()
