# -*- coding: utf-8 -*-
"""大 Δ 的成分分解与缺陷检测（阶段 3 补充，2026-12-01）。

## 缘起

用户渲染最大的 Δ 后发现：test 链 25661 第 5 步 Δ=20，
其中 18 处键变化有 **13 处只是单双键交替**。
追到 FlowER 原始链，第 3 行把「α-进攻的 Wheland 中间体（酰基@C19）」
与「β-产物（酰基@C23）」**错误配对**——酰基不可能一步内迁移并同时夺质子。

所以大 Δ 有两个来源，必须分开：
  1. **表示膨胀**：芳香环再芳香化 → 整个环的 Kekulé 式翻转
     （一处化学事件被记成十几处键变化）
  2. **数据缺陷**：FlowER 把不对应的反应物/产物配成一步

## 本模块只做「可观测的分解」，不做判断

输出每个步的成分：
  - `order_only`：只改键级、两端原子不变化的键（Kekulé 翻转的候选）
  - `broken` / `formed`：真正断/成的键
  - `migration`：取代基迁移嫌疑（A–X 断、B–X 成，X 为重原子且 A≠B）
  - `h_transfer`：H 换了挂载原子
  - `n_center`：反应中心数（变化键涉及的连通分量数）

**判据只是线索，不是结论。** 任何「缺陷」判定都必须渲染核实。

用法：
    python -m mechgen.p2.audit_big_delta --split val --min-size 7
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

DATA = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def h_owner(g: C.Graph) -> Dict[str, str]:
    """H → 它挂的重原子。"""
    out = {}
    for (i, j), o in g.bonds.items():
        if o <= 0:
            continue
        ai, aj = g.atoms.get(i), g.atoms.get(j)
        if ai is None or aj is None:
            continue
        if ai.elem == "H" and aj.elem != "H":
            out[i] = j
        elif aj.elem == "H" and ai.elem != "H":
            out[j] = i
    return out


def decompose(before: C.Graph, after: C.Graph,
              d: C.Delta) -> Dict[str, object]:
    """把一个 Δ 分解成可观测的成分。"""
    broken: List[Tuple[str, str]] = []
    formed: List[Tuple[str, str]] = []
    order_only: List[Tuple[str, str, int, int]] = []

    old_b = before.bonds
    new_b = after.bonds
    for a, b, new_o in sorted(d.bond_changes):
        key = (a, b) if (a, b) in old_b or (a, b) in new_b else (b, a)
        old_o = old_b.get(key, old_b.get((key[1], key[0]), 0))
        if old_o > 0 and new_o == 0:
            broken.append(key)
        elif old_o == 0 and new_o > 0:
            formed.append(key)
        elif old_o > 0 and new_o > 0:
            order_only.append((key[0], key[1], old_o, new_o))

    # 取代基迁移嫌疑：A–X 断、B–X 成，X 重原子，A≠B
    migration: List[Tuple[str, str, str]] = []
    heavy = lambda k: (k in before.atoms and before.atoms[k].elem != "H")
    for (a1, b1) in broken:
        for (a2, b2) in formed:
            # 找共享端点 X，另两端 A、B 不同且都是重原子
            for x in set((a1, b1)) & set((a2, b2)):
                if not heavy(x):
                    continue
                a = b1 if a1 == x else a1
                b = b2 if a2 == x else a2
                if a != b and heavy(a) and heavy(b):
                    migration.append((x, a, b))

    # H 转移
    ha, hb = h_owner(before), h_owner(after)
    h_transfer = [(h, ha[h], hb[h]) for h in sorted(set(ha) & set(hb))
                  if ha[h] != hb[h]]

    # 反应中心：变化键构成的图的连通分量数
    adj: Dict[str, Set[str]] = {}
    for (a, b) in broken + formed:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen: Set[str] = set()
    n_center = 0
    for k in sorted(adj):
        if k in seen:
            continue
        n_center += 1
        st = [k]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            st.extend(adj[x] - seen)

    return {
        "size": sum(d.size()),
        "n_broken": len(broken),
        "n_formed": len(formed),
        "n_order_only": len(order_only),
        "broken": broken,
        "formed": formed,
        "order_only": order_only,
        "migration": sorted(set(migration)),
        "h_transfer": h_transfer,
        "n_center": n_center,
    }


def run(split: str, min_size: int, limit: Optional[int],
        out: Optional[str], kind: str = "original") -> int:
    st = Counter()
    rows: List[dict] = []
    n_steps = 0
    for rec in read_split(str(DATA), split):
        if not rec.get("graph0"):
            continue
        cn = (rec.get("provenance") or {}).get("source_chain_num")
        cur = dict_to_graph(rec["graph0"])
        for idx, dd in enumerate(rec.get("deltas") or []):
            d = dict_to_delta(dd)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if dd.get("kind") == kind:
                n_steps += 1
                s = sum(d.size())
                if s >= min_size:
                    info = decompose(cur, nxt, d)
                    st["大Δ步"] += 1
                    if info["n_order_only"] >= 4:
                        st["含>=4处键级交替"] += 1
                    if info["migration"]:
                        st["含取代基迁移嫌疑"] += 1
                    if info["migration"] and info["h_transfer"]:
                        st["★迁移+H转移(缺陷嫌疑)"] += 1
                    if info["n_center"] >= 2:
                        st["多个不连通反应中心"] += 1
                    rows.append({
                        "chain_num": cn, "step": idx,
                        "chain_id": rec.get("chain_id"),
                        **{k: v for k, v in info.items()
                           if k not in ("broken", "formed", "order_only")},
                    })
            cur = nxt
        if limit and len(rows) >= limit:
            break

    print(f"=== {split} / {kind} / Δ>={min_size} ===")
    print(f"  该类步总数 {n_steps:,}，其中大 Δ {st['大Δ步']:,}")
    for k, v in st.most_common():
        if k != "大Δ步":
            print(f"  {k:26} {v:>6,}")
    if rows:
        print()
        print("  成分样例（前 12）:")
        for r in rows[:12]:
            print(f"    链{r['chain_num']} 第{r['step']}步 Δ={r['size']} "
                  f"断{r['n_broken']} 成{r['n_formed']} "
                  f"键级{r['n_order_only']} 中心{r['n_center']} "
                  f"迁移{len(r['migration'])} H转移{len(r['h_transfer'])}")
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"split": split, "kind": kind,
                                 "min_size": min_size,
                                 "counts": dict(st), "rows": rows},
                                ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"\n  已写入 {p}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-size", type=int, default=7)
    ap.add_argument("--kind", default="original")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    return run(a.split, a.min_size, a.limit, a.out, a.kind)


if __name__ == "__main__":
    sys.exit(main())
