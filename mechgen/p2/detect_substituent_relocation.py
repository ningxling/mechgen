# -*- coding: utf-8 -*-
"""检测「再芳香化时取代基换位」缺陷（窄判据，2026-12-01）。

## 已确证的两例（渲染 + 原始 SMILES 双重核实）

**test 链 25661**（Friedel-Crafts 酰化）
α-进攻 Wheland（酰基@C19，sp3，带 H32）→ 产物酰基@**C23**，C19 仍带 H32。

**val 链 2600**（硝化）
C5-进攻芳基正离子（NO2@C5，sp3，带 H24）→ 产物 NO2@**C3**，C5 仍带 H24。

共同点：FlowER 列了多个进攻位置，但后续去质子化步都指向同一个产物。

## 判据（四条同时满足）

1. 环碳 k 在反应物中 **sp3**（4 个单键、>=2 个碳邻居），产物中变 **sp2**
2. k **失去一个重原子取代基 X**
3. k **仍保留至少一个 H**
4. **X 在产物中挂到了另一个重原子 Y 上，且 Y 与 k 在同一连通碎片内**

## 为什么要第 3、4 条（排除合法反应）

| 合法反应 | 为什么不会命中 |
|---|---|
| **SNAr**（Meisenheimer 络合物 expel 离去基团）| sp3 碳上没有 H → 第 3 条不满足 |
| **retro-Friedel-Crafts**（丢酰基正离子再芳香化）| 酰基作为**独立碎片**离去 → 第 4 条不满足 |
| **N-氧化 / 氧转移**（链38）| 无 sp3 环碳再芳香化 → 第 1 条不满足 |
| **Williamson 两条竞争路径**（链13）| 同上 |

## 走过的弯路（三次超报，记录以免重犯）

| 宽判据 | 超报情况 |
|---|---|
| 迁移 + H 转移 | 误判合法的 N-氧化 |
| 同链内产物相同、反应物不同 | 1,202 组中 744 是互变异构、259 是共振式 |
| 上面里骨架真不同的 199 组 | 仍含合法收敛路径（链13）|

**教训：宽泛启发式不能用来设过滤阈值——会删掉合法化学。**

## 本模块只检测，不修改

这类缺陷只能**隔离**（在该步截断，保留有效前缀），
不能「修复」——我们无法知道 FlowER 本意要给哪个产物。

用法：
    python -m mechgen.p2.detect_substituent_relocation --split val
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.io import read_split
from mechgen.p2.schema import dict_to_delta, dict_to_graph

DATA = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")


def _neighbors(g: C.Graph) -> Dict[str, List[tuple]]:
    nb: Dict[str, List[tuple]] = {}
    for (i, j), o in g.bonds.items():
        if o <= 0:
            continue
        nb.setdefault(i, []).append((j, o))
        nb.setdefault(j, []).append((i, o))
    return nb


def sp3_ring_carbons(g: C.Graph) -> Set[str]:
    """sp3 环碳候选：4 个单键、至少 2 个碳邻居。"""
    out = set()
    for k, nb in _neighbors(g).items():
        a = g.atoms.get(k)
        if a is None or a.elem != "C" or len(nb) != 4:
            continue
        if any(o != 1 for _, o in nb):
            continue
        if sum(1 for j, _ in nb
               if g.atoms.get(j) and g.atoms[j].elem == "C") >= 2:
            out.add(k)
    return out


def heavy_subs(g: C.Graph, k: str) -> Set[str]:
    return {j for j, _ in _neighbors(g).get(k, [])
            if g.atoms.get(j) and g.atoms[j].elem != "H"}


def h_subs(g: C.Graph, k: str) -> Set[str]:
    return {j for j, _ in _neighbors(g).get(k, [])
            if g.atoms.get(j) and g.atoms[j].elem == "H"}


def fragments(g: C.Graph) -> Dict[str, int]:
    """原子 → 连通碎片编号。"""
    nb = _neighbors(g)
    seen: Set[str] = set()
    out: Dict[str, int] = {}
    fid = 0
    for k in sorted(g.atoms):
        if k in seen:
            continue
        fid += 1
        st = [k]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            out[x] = fid
            st.extend(j for j, _ in nb.get(x, []) if j not in seen)
    return out


def detect(before: C.Graph, after: C.Graph) -> List[dict]:
    """返回命中的缺陷记录（空 = 未命中）。"""
    A, B = sp3_ring_carbons(before), sp3_ring_carbons(after)
    gone = A - B
    if not gone:
        return []
    nb_b = _neighbors(after)
    frag_b = fragments(after)
    hits = []
    for k in sorted(gone):
        if k not in after.atoms:
            continue
        kept_h = h_subs(before, k) & h_subs(after, k)
        if not kept_h:                       # 第 3 条：必须保留 H
            continue
        moved = heavy_subs(before, k) - heavy_subs(after, k)
        for x in sorted(moved):
            if x not in after.atoms:
                continue
            # 第 4 条：X 挂到了同碎片内的另一个重原子上
            # 只算**新增**的宿主（原本就连着的不算，如硝基的 O）
            old_hosts = {j for j, _ in _neighbors(before).get(x, [])}
            new_hosts = [j for j, _ in nb_b.get(x, [])
                         if g_ok(after, j) and j != k and j not in old_hosts]
            same_frag = [j for j in new_hosts
                         if frag_b.get(j) is not None
                         and frag_b.get(j) == frag_b.get(k)]
            if same_frag:
                hits.append({"carbon": k, "group": x,
                             "old_host": k, "new_host": same_frag,
                             "kept_h": sorted(kept_h)})
    return hits


def g_ok(g: C.Graph, k: str) -> bool:
    a = g.atoms.get(k)
    return a is not None and a.elem != "H"


def run(split: str, out: Optional[str], data_dir: Optional[str]) -> int:
    d = Path(data_dir) if data_dir else DATA
    st = Counter()
    rows = []
    for rec in read_split(str(d), split):
        if not rec.get("graph0"):
            continue
        cn = (rec.get("provenance") or {}).get("source_chain_num")
        cur = dict_to_graph(rec["graph0"])
        for i, x in enumerate(rec.get("deltas") or []):
            dd = dict_to_delta(x)
            nxt, _ = C.apply_checked(cur, dd, strict_valence=False)
            if nxt is None:
                break
            st["步数"] += 1
            if x.get("kind") == "original":
                st["原始步"] += 1
                hits = detect(cur, nxt)
                if hits:
                    st["★命中缺陷"] += 1
                    rows.append({"chain_num": cn, "step": i,
                                 "size": sum(dd.size()), "hits": hits})
            cur = nxt
    print(f"=== {split}：再芳香化取代基换位检测 ===")
    for k, v in st.most_common():
        print(f"  {k:18} {v:>8,}")
    if st["原始步"]:
        print(f"\n  占原始步 {st['★命中缺陷']/st['原始步']*100:.3f}%")
    if rows:
        print("\n  命中样例（前 12）:")
        for r in rows[:12]:
            h = r["hits"][0]
            print(f"    链{r['chain_num']} 第{r['step']}步 Δ={r['size']}: "
                  f"{h['group']} 从 {h['old_host']} 移到 {h['new_host']}"
                  f"（{h['carbon']} 保留H {h['kept_h']}）")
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
    ap.add_argument("--out", default=None)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)
    return run(a.split, a.out, a.data_dir)


if __name__ == "__main__":
    sys.exit(main())
