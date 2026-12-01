# -*- coding: utf-8 -*-
"""检测 FlowER 的「分支塌缩」错误配对（2026-12-01）。

## 缺陷的确证过程

渲染最大的 Δ 后追到原始数据，确认了两例：

**test 链 25661**（Friedel-Crafts 酰化）
| 行 | 反应物 | 产物 |
|---|---|---|
| 2 | Wheland，酰基@C23 | 芳香产物，酰基@C23 ✓ |
| **3** | Wheland，酰基@**C19** | 芳香产物，酰基@**C23** ✗ |

**val 链 2600**（硝化）
| 行 | 反应物 | 产物 |
|---|---|---|
| 2 | NO2⁺ + 芳烃 | 芳基正离子，NO2@C3（进攻C3）|
| 3 | NO2⁺ + 芳烃 | 芳基正离子，NO2@C5（进攻C5）|
| 4 | NO2@C3 中间体 | 产物 NO2@C3 ✓ |
| **5** | NO2@**C5** 中间体 | 产物 NO2@**C3** ✗ |

**共同结构**：FlowER 列出了多个进攻位置（分支），
但**不同分支的后续步都指向同一个产物**。
α/C5 分支本该给自己的产物，却被配到了 β/C3 产物上。

## ★ 判据不依赖化学猜测

**同一条链内，存在两步：产物相同，反应物不同。**

这是**数据结构异常**，可直接证明，不需要判断「化学上是否合理」。
（此前三次凭化学启发式判断都出过错：H 置换、重原子错配、氧转移误判。）

## 为什么这不是合法的分支

合法的分支写法应该是：共同前体 → 分支A → 产物A，共同前体 → 分支B → 产物B。
若两个不同的中间体指向同一产物，则至少有一条的原子对应是错的。

## 注意：本模块只检测，不修改

「修正」这类缺陷只能**隔离**（在该步截断，保留有效前缀），
不能「修复」——我们无法知道 FlowER 的本意产物是什么。

用法：
    python -m mechgen.p2.detect_branch_collapse --split val
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import iter_raw_chains, _g

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"


def scan_chain(lines: List[str]) -> List[dict]:
    """在一条原始链里找「产物相同、反应物不同」的步对。"""
    steps = []
    for i, body in enumerate(lines):
        if ">>" not in body:
            continue
        rs, ps = body.split(">>", 1)
        if rs == ps:
            continue
        rg, pg = _g(rs), _g(ps)
        if rg is None or pg is None:
            continue
        if rg.signature() == pg.signature():
            continue
        steps.append((i, rg.signature(), pg.signature()))

    by_prod: Dict[str, List[tuple]] = defaultdict(list)
    for (i, rsig, psig) in steps:
        by_prod[psig].append((i, rsig))

    out = []
    for psig, group in by_prod.items():
        if len(group) < 2:
            continue
        distinct_r = {rsig for _, rsig in group}
        if len(distinct_r) < 2:
            continue          # 反应物也相同 → 只是重复行，不是缺陷
        out.append({
            "lines": [i for i, _ in group],
            "n_distinct_reactants": len(distinct_r),
        })
    return out


def run(split: str, max_lines: Optional[int], out: Optional[str]) -> int:
    st = Counter()
    rows = []
    for cid, cnum, lines, fl in iter_raw_chains(FLOWER, split, max_lines):
        if cnum and not str(cnum).isdigit():
            continue
        st["链数"] += 1
        hits = scan_chain(lines)
        if hits:
            st["★有分支塌缩的链"] += 1
            st["塌缩组数"] += len(hits)
            st["涉及行数"] += sum(len(h["lines"]) for h in hits)
            rows.append({"chain_num": cnum, "first_line": fl, "hits": hits})
    print(f"=== {split}：分支塌缩检测 ===")
    for k, v in st.most_common():
        print(f"  {k:22} {v:>8,}")
    n = st["链数"]
    if n:
        print(f"\n  受影响链占比 {st['★有分支塌缩的链']/n*100:.2f}%")
    if rows:
        print("\n  样例（前 10）:")
        for r in rows[:10]:
            ls = [h["lines"] for h in r["hits"]]
            print(f"    链{r['chain_num']}: 行组 {ls}")
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"split": split, "counts": dict(st),
                                 "rows": rows}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"\n  已写入 {p}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return run(a.split, a.max_lines, a.out)


if __name__ == "__main__":
    sys.exit(main())
