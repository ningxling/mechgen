# -*- coding: utf-8 -*-
"""阶段 2：连续性精细诊断。

## 为什么单独一个脚本

主数据里只存了 `graph0 + Δ序列`，**没有存每步的原始反应物 R_i**。
要诊断断裂（比较 P_i 与 R_{i+1}），必须重读 FlowER 原始数据。

## 做什么

对全量链的每个「步间连接」，判断：

1. 连续？ （上一 step 的产物 == 下一 step 的反应物）
2. 不连续时，属于哪一类断裂
3. 该类断裂的规模多大（改几个原子/键）
4. 若做某种归一化，能否修好

## 断裂分类

| 类别 | 定义 | 预期可修 |
|---|---|---|
| `continuous` | signature 完全相同 | — |
| `h_shift` | 键变化**全部**涉及显式 H | ✅ 可归一化 |
| `ring_shift` | 键变化**全部**在环内 | 待定 |
| `bond_only` | 只有键级变化（非环、非 H）| 待定 |
| `atom_only` | 只有原子属性变化 | 待定 |
| `different_atoms` | 原子集合不同 | ❌ 真缺步 |
| `other` | 其他 | ❌ |

## 产出

`data/flower/diagnosis.json`：
- 各类数量与占比
- 每类若干样例（含原始 SMILES，供化学判断）
- 断裂位置/规模分布
- **归一化模拟**：假设应用某类规则后连续性会变成多少

用法：
    python -m mechgen.p2.diagnose_continuity              # 全量
    python -m mechgen.p2.diagnose_continuity --max-lines 50000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import DATASET_DEFAULT, _g, iter_raw_chains

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower")

SAMPLES_PER_KIND = 8


def _ring_atoms(g: C.Graph) -> set:
    """图中所有环上的原子 key。"""
    m = C.to_rdkit(g)
    if m is None:
        return set()
    out = set()
    for ring in m.GetRingInfo().AtomRings():
        for idx in ring:
            mp = m.GetAtomWithIdx(idx).GetAtomMapNum()
            if mp:
                out.add(f"m{mp}")
    return out


def _components(g: C.Graph) -> int:
    """连通分量数（= 分子个数）。"""
    seen = set()
    n = 0
    for start in g.atoms:
        if start in seen:
            continue
        n += 1
        stack = [start]
        seen.add(start)
        while stack:
            k = stack.pop()
            for nb in g.neighbors(k):
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
    return n


def _describe(g: C.Graph, d: C.Delta) -> List[str]:
    """把 Δ 转成人能读的条目，供样例展示。"""
    out = []
    for (k, chg, rad, nh) in d.atom_changes:
        a = g.atoms.get(k)
        if a is None:
            out.append(f"原子 {k} 不存在")
            continue
        bits = []
        if a.charge != chg:
            bits.append(f"电荷 {a.charge:+d}→{chg:+d}")
        if a.radicals != rad:
            bits.append(f"自由基 {a.radicals}→{rad}")
        if a.n_h != nh:
            bits.append(f"H数 {a.n_h}→{nh}")
        if bits:
            out.append(f"{a.elem}{k}: " + ", ".join(bits))
    for (i, j, order) in d.bond_changes:
        old = g.bonds.get(tuple(sorted((i, j))), 0)
        ei = g.atoms[i].elem if i in g.atoms else "?"
        ej = g.atoms[j].elem if j in g.atoms else "?"
        if order == 0:
            out.append(f"断键 {ei}{i}-{ej}{j}（原键级 {old}）")
        elif old == 0:
            out.append(f"成键 {ei}{i}-{ej}{j}（键级 {order}）")
        else:
            out.append(f"键 {ei}{i}-{ej}{j}: {old}→{order}")
    for k in d.removed_atoms:
        e = g.atoms[k].elem if k in g.atoms else "?"
        out.append(f"删除原子 {e}{k}")
    for k, a in d.added_atoms.items():
        out.append(f"新增原子 {a.elem}{k}")
    return out


def classify(prev_p: C.Graph, next_r: C.Graph,
             ring_cache: Optional[set] = None) -> Tuple[str, Dict[str, Any]]:
    """给一个断裂连接分类，并返回诊断细节。

    ★ 2026-11-30 改进：原版把 32% 的断裂都归进 `other`，太笼统。
      实测 `other` 里混着芳香环 Kekulé/共振差异、组分增删等，
      按下面的顺序细分，让每一类都能对应一种归一化策略或明确的「不可修」。
    """
    # ★ 共振式等价（2026-11-30，用户拍板：当连续）
    #   放在最前面：这类「电荷在环内迁移 + 环内键级重排」化学上是同一分子
    is_res, res_why = C.resonance_equivalent(prev_p, next_r)
    if is_res:
        return "resonance", {"reason": res_why}

    try:
        d = C.diff(prev_p, next_r)
    except C.ElementMismatchError as e:
        # map 号在两分子间改了元素（FlowER 上游映射错误）
        # 这在 Delta 表示里等于「原子集合不同」，归为不可修
        return "elem_mismatch", {"error": str(e)[:120]}
    detail: Dict[str, Any] = {
        "n_atom": len(d.atom_changes),
        "n_bond": len(d.bond_changes),
        "n_added": len(d.added_atoms),
        "n_removed": len(d.removed_atoms),
        "changes": _describe(prev_p, d)[:12],
    }

    if not d.atom_changes and not d.bond_changes \
            and not d.added_atoms and not d.removed_atoms:
        return "no_diff_but_sig_diff", detail

    # 1) 原子集合不同 → 真缺步
    if d.added_atoms or d.removed_atoms:
        return "different_atoms", detail

    # 2) 组分变化**只记录，不作为主分类**
    #    ★ 2026-11-30 修正：原版把"组分数量不同"当独立类别，结果吞掉了 22.5%，
    #      但实测那些样例本质是**质子转移导致分子拆分/合并**
    #      （如 [O:4][H:162] → [O-:4]，H 移到别处去了）。
    #      组分变化是断裂的**表现**，不是原因。所以只放进 detail。
    ca, cb = _components(prev_p), _components(next_r)
    detail["components"] = [ca, cb]
    detail["comp_delta"] = cb - ca

    # 两端都在 prev_p 里的键变化
    known = [(i, j, o) for (i, j, o) in d.bond_changes
             if i in prev_p.atoms and j in prev_p.atoms]
    if len(known) != len(d.bond_changes):
        return "different_atoms", detail
    detail["bonds_on_h"] = sum(
        1 for (i, j, o) in known
        if prev_p.atoms[i].elem == "H" or prev_p.atoms[j].elem == "H")

    # 3) 键变化全部涉及 H
    if known and detail["bonds_on_h"] == len(known):
        return "h_shift", detail

    # 4) 没有键变化
    if not known:
        return "atom_only", detail

    # 5) 键变化全在环内 → Kekulé / 共振
    ra = ring_cache if ring_cache is not None else _ring_atoms(prev_p)
    all_ring = bool(ra) and all(i in ra and j in ra for (i, j, o) in known)
    # ★ only_shift 必须同时满足：
    #   旧键级 > 0 且 新键级 > 0 且 差恰好 1 —— 即**没有键的增删**
    #   （2026-11-30 修 bug：原版 `if 旧键级 > 0` 会把「断键 1→0」放过去，
    #     因为 abs(0-1)=1；于是含断键的连接被误判成纯 Kekulé 差异）
    def _is_pure_shift(i: str, j: str, o: int) -> bool:
        old = prev_p.bonds.get(tuple(sorted((i, j))), 0)
        return old > 0 and o > 0 and abs(o - old) == 1

    only_shift = all(_is_pure_shift(i, j, o) for (i, j, o) in known)
    detail["all_ring"] = all_ring
    detail["only_shift"] = only_shift

    if all_ring:
        return "ring_kekule" if only_shift else "ring_rearrange", detail

    # 6) 只有键级变化（有键增减）
    if not d.atom_changes:
        return "bond_only", detail

    # 7) 键级 + 原子属性都变（非环）
    return "bond_and_atom", detail


def normalize_candidate(kind: str) -> Optional[str]:
    """这类断裂可以用哪种归一化规则修。

    返回规则名或 None（不可修）。
    这里只做**判定**，不实际改数据——用来估算归一化上限。

    ★ 判定依据（2026-11-30 分类改进后）：
      h_shift        纯 H 转移 → 质子位置归一化
      ring_kekule    环内键级互换 → Kekulé 规范化（选统一的 Kekulé 式）
      atom_only      只有原子属性 → 电荷/共振规范化
      component_change  组分增删 → 需要判断是否同一次反应（通常不可修）
      different_atoms / ring_rearrange / bond_and_atom / bond_only → 待判断
    """
    return {
        # 共振式等价已在 classify 里直接判为 resonance（视为连续），
        # 不算断裂，也不需要归一化动作
        "h_shift": "proton_notation",
        "atom_only": "charge_resonance",
    }.get(kind)


def run(max_lines: Optional[int] = None,
        split: str = "train",
        dataset: str = DATASET_DEFAULT,
        verbose: bool = True) -> Dict[str, Any]:
    t0 = time.time()
    stat = Counter()
    samples: Dict[str, List[Dict[str, Any]]] = {}
    pos_dist = Counter()          # 第几步断
    size_dist = Counter()         # 变化规模
    loss_dist = Counter()         # 断裂后丢几步
    n_chains = 0
    n_links = 0

    for cid, cnum, lines, fl in iter_raw_chains(
            FLOWER, split, max_lines=max_lines, dataset=dataset):
        n_chains += 1
        # 特殊块跳过
        if cnum and not str(cnum).isdigit():
            stat["special_block"] += 1
            continue

        # 解析成 (R, P, smi) 序列，丢空步
        pairs: List[Tuple[C.Graph, C.Graph, str, str]] = []
        for body in lines:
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
            pairs.append((rg, pg, rs, ps))

        if len(pairs) < 2:
            continue

        ring_cache = None
        for i in range(len(pairs) - 1):
            prev_p = pairs[i][1]
            next_r = pairs[i + 1][0]
            n_links += 1
            if prev_p.signature() == next_r.signature():
                stat["continuous"] += 1
                continue

            kind, detail = classify(prev_p, next_r)
            stat[kind] += 1

            # 共振式等价视为连续：不参与断裂的位置/规模统计
            if kind != "resonance":
                pos_dist[min(i + 1, 10)] += 1
                if "n_atom" in detail:
                    size_dist[f"{detail['n_atom']}a/{detail['n_bond']}b"] += 1
                # 该断裂之后这条链还能产出多少步？（这里只看丢弃步数）
                loss_dist[min(len(pairs) - 1 - i, 10)] += 1

            bucket = samples.setdefault(kind, [])
            if len(bucket) < SAMPLES_PER_KIND:
                bucket.append({
                    "chain": cid,
                    "chain_num": cnum,
                    "step": i + 1,
                    "prev_p_smiles": pairs[i][3][:400],
                    "next_r_smiles": pairs[i + 1][2][:400],
                    "detail": detail,
                    "element_ok": (C.element_tally(prev_p)
                                   == C.element_tally(next_r)),
                })

        if verbose and n_chains % 20000 == 0:
            el = time.time() - t0
            print(f"  {n_chains:>7,} 链  {n_links:>8,} 连接  "
                  f"{el:>5.0f}s  ({n_chains/max(el,1):.0f} 链/s)")

    el = time.time() - t0
    total_links = sum(v for k, v in stat.items()
                      if k not in ("special_block",))
    fixable = sum(v for k, v in stat.items()
                  if normalize_candidate(k) is not None)
    # resonance 已视为连续，不是「可修」而是「本来就连续」

    out = {
        "split": split,
        "dataset": dataset,
        "max_lines": max_lines,
        "chains": n_chains,
        "links": total_links,
        "elapsed_sec": round(el, 1),
        "counts": dict(stat),
        "rates": {k: round(v / max(total_links, 1) * 100, 2)
                  for k, v in stat.items() if k != "special_block"},
        "continuous_rate": round(
            (stat["continuous"] + stat["resonance"])
            / max(total_links, 1) * 100, 2),
        "fixable_rate": round(
            (stat["continuous"] + stat["resonance"] + fixable)
            / max(total_links, 1) * 100, 2),
        "fixable_kinds": {k: v for k, v in stat.items()
                          if normalize_candidate(k) is not None},
        "position_dist": dict(pos_dist),
        "size_dist": dict(size_dist.most_common(30)),
        "loss_dist": dict(loss_dist),
        "samples": samples,
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--dataset", default=DATASET_DEFAULT)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    # ★ 先建输出目录再干活（2026-12-01 纪律 2 小规模试跑抓到）：
    #   原实现在最后写文件时才用 Path(a.out)，目录不存在就 FileNotFoundError，
    #   而诊断已经跑完（val 96s / train 约 65 分钟）——结果全丢。
    #   长跑任务必须在**开始前**就把输出路径准备好。
    out_dir = Path(a.out)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        print(f"输出目录无法创建: {out_dir}  {e}")
        return 2
    probe = out_dir / f"diagnosis_{a.split}.json"
    try:
        with probe.open("a", encoding="utf-8"):
            pass
    except OSError as e:
        print(f"输出文件不可写: {probe}  {e}")
        return 2

    print("=" * 76)
    print("阶段 2：连续性精细诊断")
    print("=" * 76)
    res = run(max_lines=a.max_lines, split=a.split, dataset=a.dataset,
              verbose=not a.quiet)

    print(f"\n链数 {res['chains']:,}，步间连接 {res['links']:,}，"
          f"耗时 {res['elapsed_sec']}s")
    print(f"\n{'类别':22} {'数量':>10} {'占比':>8}")
    for k, v in sorted(res["counts"].items(), key=lambda x: -x[1]):
        r = res["rates"].get(k, 0)
        print(f"  {k:20} {v:>10,} {r:>7.2f}%")
    print(f"\n  ★ 当前连续性:   {res['continuous_rate']:.2f}%")
    print(f"  ★ 归一化后上限: {res['fixable_rate']:.2f}%")

    p = Path(a.out) / f"diagnosis_{a.split}.json"
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n详细结果（含样例）已写入 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
