# -*- coding: utf-8 -*-
"""P1 验收：用真实数据检验执行器，而不是只测单元案例。

## 为什么要这一步

单元测试只能证明「我设计的案例能跑」。真正的隐患是：
**真实数据里的 H 大量是隐式的，执行器会大面积失败。**

## 测什么

1. FlowER 的基元步：用 diff 求 Δ，转成箭头集合，执行，看能否复原产物
2. 统计失败原因分类：
   - 隐式 H（需要 materialize）
   - 多箭头顺序依赖
   - 其他

## 注意

这一步是**诊断**，不是追求高通过率。
通过率低说明「从 Δ 反推箭头」这个方向需要额外机制（P5 再解决）。
"""
import io
import sys
import zipfile
from collections import Counter, defaultdict

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.core import Graph, diff, from_rdkit
from mechgen.executor import (ArrowSpec, ExecutorError, apply_step,
                              element_tally, materialize_h, total_charge,
                              validate_graph)

PS = Chem.SmilesParserParams()
PS.removeHs = False

OUTER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
NLINES = 30000
MAX_CHAINS = 200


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


def delta_to_arrows(rg: Graph, pg: Graph) -> list:
    """把 Δ 转成箭头集合（粗糙版，仅用于诊断执行器能力）。

    规则：
      - 原子电荷下降 + 键升 → 该原子是源
      - 原子电荷上升 + 键降 → 该原子是汇
    这是启发式，不是正确答案，只为测「执行器能否吃下这类输入」。
    """
    d = diff(rg, pg)
    arrows = []
    # 找出变化的原子
    for (k, newchg, newrad, newnh) in d.atom_changes:
        old = rg.atoms[k]
        if newchg < old.charge:      # 失去电子 → 可能是源
            # 找它的成键变化
            for (i, j, neworder) in d.bond_changes:
                if k in (i, j):
                    other = j if k == i else i
                    oldorder = rg.bonds.get(tuple(sorted((i, j))), 0)
                    if neworder > oldorder:
                        arrows.append(("atom_to_atom", k, other))
                        break
        elif newchg > old.charge:    # 得到电子 → 可能是汇
            for (i, j, neworder) in d.bond_changes:
                if k in (i, j):
                    other = j if k == i else i
                    oldorder = rg.bonds.get(tuple(sorted((i, j))), 0)
                    if neworder < oldorder:
                        arrows.append(("bond_to_atom", other, k))
                        break
    return arrows


def main():
    groups = load_chains()
    stat = Counter()
    chains = 0
    steps = 0

    for num, stl in list(groups.items()):
        if chains >= MAX_CHAINS:
            break
        real = []
        for line in stl:
            if ">>" not in line:
                continue
            r, p = line.split(">>", 1)
            rm = Chem.MolFromSmiles(r, PS)
            pm = Chem.MolFromSmiles(p, PS)
            if rm is None or pm is None:
                continue
            rg = from_rdkit(rm)
            pg = from_rdkit(pm)
            if rg is None or pg is None:
                continue
            if rg.signature() == pg.signature():
                continue
            real.append((rg, pg))
        if not real:
            continue
        chains += 1

        for (rg, pg) in real:
            steps += 1
            stat["总步数"] += 1

            # 检查图合法性（执行器前提）
            try:
                validate_graph(rg)
            except ExecutorError as e:
                stat["R 图非法（1.5键级等）"] += 1
                continue

            d = diff(rg, pg)
            # 统计隐式 H 情况
            n_implicit_h = sum(a.n_h for a in rg.atoms.values() if a.elem != "H")
            n_explicit_h = sum(1 for a in rg.atoms.values() if a.elem == "H")
            if n_implicit_h > 0 and n_explicit_h == 0:
                stat["全是隐式H（无法搬运）"] += 1

            # 尝试 Δ → 箭头 → 执行
            arrows = delta_to_arrows(rg, pg)
            if not arrows:
                stat["Δ→箭头 转换失败"] += 1
                continue

            specs = []
            for (kind, a, b) in arrows:
                if kind == "atom_to_atom":
                    specs.append(ArrowSpec((a,), (b,), 2))
                else:
                    # bond_to_atom: 需要键的两端
                    specs.append(ArrowSpec((b,), (a,), 2))
            try:
                out = apply_step(rg, specs)
            except ExecutorError:
                stat["执行抛异常"] += 1
                continue
            if out is None:
                stat["执行返回 None"] += 1
                continue

            # 对比
            if out.signature() == pg.signature():
                stat["执行结果 == P"] += 1
            else:
                stat["执行结果 != P"] += 1
                ok_m, ok_q, _ = (element_tally(rg) == element_tally(out),
                                 total_charge(rg) == total_charge(out), [])
                if not (ok_m and ok_q):
                    stat["  （且守恒被破坏）"] += 1

    print(f"链数 {chains}, 步数 {steps}\n")
    print("【执行器在真实数据上的表现】")
    for k, v in stat.most_common():
        print(f"  {k:<28} {v:>6} ({v/max(steps,1)*100:.1f}%)")

    print("\n【说明】")
    print("  「执行结果 == P」比例低是预期的：")
    print("  1. Δ→箭头 用的是启发式转换，不是正确解法")
    print("  2. 一步内多条箭头可能有顺序依赖")
    print("  3. FlowER 的 H 隐式，质子转移需要 materialize_h")
    print("  这个测试的目的是**摸清执行器的能力边界**，不是追求通过率。")


if __name__ == "__main__":
    main()
