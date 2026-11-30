# -*- coding: utf-8 -*-
"""映射正确性审计：查「同元素 map 号交换」这个盲区。

## 为什么需要

已查过的映射问题（U9）是「同一 map 号**换了元素**」，实测 0.07–0.13%，已隔离。
但**同元素之间互换标号**（如两个 C 交换 map id）从未测过。

危害：H 是显式节点（占全部原子 48%），两个 C 互换标号会表现成
「H 从 C_a 移到 C_b」——**看起来像合理的氢转移，实际是映射错误**。
它能通过我们所有检查：元素守恒 ✓ 电荷守恒 ✓ diff→apply 自洽 ✓ 价态 ✓。

## 判据（用户提出的可检验假设）

> 错误的映射会带来 Δ 的巨幅变大。

反过来用：**如果一个步的 Δ 能通过「重新配对同元素原子」显著变小，
原映射就是次优的（很可能错）。**

原理：正确的原子对应关系应当让「变化最少」（简约原则）。
对称等价的原子互换不改变 Δ 规模，所以任何显著改善都来自**非等价**原子的错配。

## 方法

对每个 `kind=original` 步 (rg, pg)：
  1. 算当前映射下的 Δ 规模 S0
  2. 在 pg 内部贪心交换同元素原子的 map 标号，每次接受能减小规模的交换
  3. 得到 S_min；若 S0 - S_min >= 阈值，判为可疑

只在**发生变化的原子**里找交换候选（未变化的原子互换不影响 Δ），
并限制迭代次数与候选数，保证可跑完。

## 用法

    python -m mechgen.p2.audit_mapping --split val --sample 400
    python -m mechgen.p2.audit_mapping --split val --min-size 8   # 只查大 Δ
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mechgen.core as C
from .io import read_split
from .schema import dict_to_delta, dict_to_graph, expect_of

DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "flower"


def _size(d: C.Delta) -> int:
    n = d.size()
    return n[0] + n[1]


def _swap_labels(g: C.Graph, a: str, b: str) -> C.Graph:
    """交换 g 内部两个原子的 map 标号（返回新图，不改原图）。

    ★ 关键（2026-12-01 修正）：`C.diff` 是按**字典键**配对原子的
      （`a.atoms[k]` vs `b.atoms[k]`），不是按 Atom.map_id 字段。
      所以「交换标号」必须把**键、属性、键的端点**一起搬过去。

      错误实现（曾犯）：只改 map_id 字段 + 改键端点名，
      却把原子属性留在原键上——那等于**交换了成键关系而非标号**，
      分子结构被改掉了，测出来的「改善」全是假的。

      正确语义：分子结构完全不变，只有原子编号互换。
      判据：去掉 map 号后的规范 SMILES 必须**完全相同**。
    """
    if a == b or a not in g.atoms or b not in g.atoms:
        return g
    aa, ab = g.atoms[a], g.atoms[b]
    atoms = {}
    for k, v in g.atoms.items():
        if k == a:
            # a 的原子搬到 b 键上，map_id 用 b 的
            atoms[b] = C.Atom(v.elem, v.charge, v.radicals, v.n_h,
                              ab.map_id, v.isotope, v.chiral)
        elif k == b:
            atoms[a] = C.Atom(v.elem, v.charge, v.radicals, v.n_h,
                              aa.map_id, v.isotope, v.chiral)
        else:
            atoms[k] = v
    bonds = {}
    for (i, j), o in g.bonds.items():
        ni = b if i == a else (a if i == b else i)
        nj = b if j == a else (a if j == b else j)
        bonds[tuple(sorted((ni, nj)))] = o
    return C.Graph(atoms=atoms, bonds=bonds)


def _changed_atoms(d: C.Delta) -> set:
    s = set()
    for (i, *_rest) in d.atom_changes:
        s.add(i)
    for (i, j, _o) in d.bond_changes:
        s.add(i)
        s.add(j)
    return s


def improve_mapping(rg: C.Graph, pg: C.Graph, d0: C.Delta,
                    max_iter: int = 6, max_pairs: int = 240,
                    allow_elements: Optional[set] = None
                    ) -> Tuple[int, int, List[Tuple[str, str]]]:
    """贪心搜索更优映射。返回 (S0, S_min, 交换序列)。

    allow_elements: 只允许交换这些元素的原子（None = 全部）。
      用来区分两类问题：
        - 只允许 H     → 测「H 标号置换造成的虚假 Δ 膨胀」
        - 只允许重原子 → 测「真正的重原子错配」
    """
    s0 = _size(d0)
    best = s0
    cur = pg
    swaps: List[Tuple[str, str]] = []

    changed = _changed_atoms(d0)
    # 候选：同元素、且至少一端在变化集合里
    by_elem: Dict[str, List[str]] = defaultdict(list)
    for mid, at in cur.atoms.items():
        if allow_elements is not None and at.elem not in allow_elements:
            continue
        by_elem[at.elem].append(mid)

    for _ in range(max_iter):
        improved = False
        tried = 0
        for elem, mids in sorted(by_elem.items()):
            if len(mids) < 2:
                continue
            mids = sorted(mids)
            for ii in range(len(mids)):
                for jj in range(ii + 1, len(mids)):
                    a, b = mids[ii], mids[jj]
                    if a not in changed and b not in changed:
                        continue
                    tried += 1
                    if tried > max_pairs:
                        break
                    cand = _swap_labels(cur, a, b)
                    try:
                        s = _size(C.diff(rg, cand))
                    except C.ElementMismatchError:
                        continue
                    if s < best:
                        best = s
                        cur = cand
                        swaps.append((a, b))
                        improved = True
                        break
                if improved or tried > max_pairs:
                    break
            if improved or tried > max_pairs:
                break
        if not improved:
            break
    return s0, best, swaps


# ---------------------------------------------------------------------------
def iter_original_steps(data_dir: Path, split: str):
    """产出 (chain_id, step_idx, rg, pg, delta_size)。

    rg = 当前状态（桥接已对齐），pg = apply(rg, Δ)。
    只取 kind=original —— 那才是 FlowER 的原始步，映射问题在这里。
    """
    for rec in read_split(data_dir, split):
        g0 = rec.get("graph0")
        if not g0:
            continue
        cur = dict_to_graph(g0)
        for idx, dd in enumerate(rec.get("deltas") or []):
            d = dict_to_delta(dd)
            nxt, _ = C.apply_checked(cur, d, strict_valence=False)
            if nxt is None:
                break
            if dd.get("kind") == "original":
                yield (rec.get("chain_id"), idx, cur, nxt, _size(d),
                       (rec.get("provenance") or {}).get("source_chain_num"))
            cur = nxt


def run(data_dir: Path, split: str, sample: int, min_size: int,
        seed: int = 0, verbose: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    pool = []
    size_hist = Counter()
    n_total = 0
    for item in iter_original_steps(data_dir, split):
        n_total += 1
        s = item[4]
        size_hist[min(s, 30)] += 1
        if s >= min_size:
            pool.append(item)

    rng = random.Random(seed)
    if sample and len(pool) > sample:
        pool = rng.sample(pool, sample)

    if verbose:
        print(f"\n原始步总数 {n_total:,}，Δ 规模 >= {min_size} 的 {len(pool):,} 个"
              f"（抽样 {min(sample, len(pool)) if sample else len(pool)}）")
        print("Δ 规模分布（原始步）:")
        for k in sorted(size_hist):
            lbl = f"{k}" if k < 30 else ">=30"
            print(f"  {lbl:>5}: {size_hist[k]:>7,}")

    results = []
    gain_hist = Counter()
    n_susp = 0
    # ★ 分类统计：改善来自 H 还是重原子？两者性质完全不同
    #   H 标号置换 → 分子其实没变，Δ 被虚假膨胀（表示问题）
    #   重原子错配 → 原子对应关系真的错了（化学问题）
    cls = Counter()
    for (cid, idx, rg, pg, s0, cnum) in pool:
        d0 = C.diff(rg, pg)
        a, b, swaps = improve_mapping(rg, pg, d0)
        gain = a - b
        gain_hist[min(gain, 20)] += 1

        # 分别只允许 H / 只允许重原子，看各自能改善多少
        _, b_h, _ = improve_mapping(rg, pg, d0, allow_elements={"H"})
        heavy = {at.elem for at in pg.atoms.values() if at.elem != "H"}
        _, b_heavy, _ = improve_mapping(rg, pg, d0, allow_elements=heavy)
        g_h, g_heavy = a - b_h, a - b_heavy

        if gain >= 2:
            n_susp += 1
            if g_heavy >= 2 and g_h >= 2:
                cls["both"] += 1
            elif g_heavy >= 2:
                cls["heavy_only"] += 1
            elif g_h >= 2:
                cls["H_only"] += 1
            else:
                cls["mixed_small"] += 1
            if len(results) < 40:
                results.append({
                    "chain_id": cid, "chain_num": cnum, "step": idx,
                    "size_before": a, "size_after": b, "gain": gain,
                    "gain_H_only": g_h, "gain_heavy_only": g_heavy,
                    "swaps": swaps[:8],
                    "n_atoms": len(rg.atoms),
                })
        else:
            cls["no_gain"] += 1

    el = time.time() - t0
    out = {
        "split": split,
        "original_steps_total": n_total,
        "min_size_filter": min_size,
        "tested": len(pool),
        "suspicious_gain_ge2": n_susp,
        "suspicious_rate_pct": round(n_susp / max(len(pool), 1) * 100, 3),
        "classification": dict(cls),
        "gain_hist": {str(k): v for k, v in sorted(gain_hist.items())},
        "size_hist": {str(k): v for k, v in sorted(size_hist.items())},
        "examples": results,
        "elapsed_sec": round(el, 1),
    }

    if verbose:
        print(f"\n=== 映射可改善性（{len(pool)} 个步，耗时 {el:.1f}s）===")
        print(f"  能通过重配对减小 Δ >= 2 的: {n_susp} "
              f"({out['suspicious_rate_pct']}%)")
        print("\n  ★ 改善来源分解（性质完全不同）:")
        lbl = {"H_only": "仅 H 标号置换（分子未变，Δ 虚假膨胀）",
               "heavy_only": "仅重原子错配（原子对应真错了）",
               "both": "两者都有",
               "mixed_small": "单独都不足 2，合起来才够",
               "no_gain": "无改善"}
        for k in ("H_only", "heavy_only", "both", "mixed_small", "no_gain"):
            if cls.get(k):
                print(f"    {lbl[k]:38} {cls[k]:>5}")
        print("\n  改善幅度分布:")
        for k in sorted(gain_hist):
            lbl = f"{k}" if k < 20 else ">=20"
            print(f"    改善 {lbl:>4}: {gain_hist[k]:>6}")
        if results:
            print("\n  最可疑的样例:")
            for r in sorted(results, key=lambda x: -x["gain"])[:10]:
                print(f"    链{r['chain_num']} 第{r['step']}步: "
                      f"{r['size_before']} → {r['size_after']} "
                      f"(改善 {r['gain']}, {r['n_atoms']} 原子)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", default="val")
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--min-size", type=int, default=1,
                    help="只测 Δ 规模 >= 此值的步（1=全部）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    out_dir = Path(a.out) if a.out else (
        Path(__file__).resolve().parents[2] / "data" / "diagnosis")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("映射正确性审计：同元素 map 号交换盲区")
    print("=" * 72)
    res = run(Path(a.data), a.split, a.sample, a.min_size, a.seed)

    p = out_dir / f"mapping_audit_{a.split}.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果已写入 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
