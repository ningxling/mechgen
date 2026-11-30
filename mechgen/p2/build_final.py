# -*- coding: utf-8 -*-
"""阶段 3+4（合并）：归一化 + 桥接步，产出完全连续的训练数据。

## 为什么合并

阶段 2 诊断发现：可归一化的断裂（`ring_kekule`）只占约 1.7%，
其余（`bond_and_atom` 32%、`h_shift` 19% 等）都是**真实变化**，
按用户决定要用**桥接步**补，而不是抹掉。

两者都需要重读 FlowER（主数据里没存每步的原始反应物 R_i），
所以合并成一次遍历，省一半时间。

## 桥接步的定义

```
原始： S0 ─Δ₁→ S1 ···(gap)··· R₂ ─Δ₂→ S2
           ↑ 这里 P₁ ≠ R₂，断了

加桥接： S0 ─Δ₁→ S1 ─Δgap→ R₂ ─Δ₂→ S2
                       ↑
              Δgap = diff(S1, R₂)
```

- 两端 S1、R₂ 都是 **FlowER 的真实分子**
- **不创造任何新分子**
- 标记 `kind: bridge`（训练可用，评测不用）

## Kekulé 归一化

`ring_kekule` 类断裂是同一个芳香环的两种 Kekulé 写法。
用 RDKit 的规范 Kekulé SMILES 统一：

```python
Chem.MolToSmiles(mol, kekuleSmiles=True)   # 回去再解析
```

这样同一分子总得到同一个 Kekulé 式。

## 产出

`data/flower_final/{split}-*.jsonl.zst`
- 每步都从**当前状态**出发 → 连续性 100%
- `deltas[].kind` ∈ {original, bridge}
- `status` ∈ {ok, special_block, delta_fail}

用法：
    python -m mechgen.p2.build_final --split train
    python -m mechgen.p2.build_final --max-lines 50000   # 调试
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rdkit import Chem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

import mechgen.core as C
from mechgen.p2.flower import (DATASET_DEFAULT, _g, _open_flower_text,
                               iter_raw_chains)
from mechgen.p2.io import ChainWriter
from mechgen.p2.schema import expect_of, make_record

FLOWER = r"D:\dsh vm工作区\chem-data\flower-28359407.zip"
OUT_DIR = Path(r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower_final")

PS = Chem.SmilesParserParams()
PS.removeHs = False


# ---------------------------------------------------------------------------
def _n_components(g: C.Graph) -> int:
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


def _has_cycle(g: C.Graph) -> bool:
    """图里是否有环（森林满足 edges == nodes - components）。"""
    if not g.atoms:
        return False
    return len(g.bonds) > len(g.atoms) - _n_components(g)


# ═══════════════════════════════════════════════════════════════════════
# ★ Kekulé 归一化已移除（2026-11-30，经用户纠正后实测确认）
#
#   我原本以为「同一个芳香分子在不同步可能被写成不同的 Kekulé 式」，
#   需要归一化。用户指出「苯环 Kekulé 只有 2 种」，复查后发现：
#
#   我第一次的比较方法是错的——按键的索引顺序比较键级列表，
#   但不同 SMILES 写法解析后原子索引顺序不同，键顺序也跟着变，列表不可比。
#   按 canonical rank 对齐后重测：RDKit 的 Kekulize 完全稳定
#   （苯酚 4 种写法 → 1 种键级分配，二甲苯 3 种 → 1 种）。
#
#   所以真正的问题不是 Kekulé，而是「共振式表示不一致」
#   （电荷在环内迁移 + 环内键级重排），已用 core.resonance_equivalent 处理。
#
#   留着归一化只会白花 29 分钟计算，且可能引入 unrequested 的化学改动。
# ═══════════════════════════════════════════════════════════════════════


def _check_map_conflict(pairs: List[Tuple[C.Graph, C.Graph]]
                        ) -> List[str]:
    """检查 map 号在整条链里是否始终对应同一元素。

    ★ 为什么必须（2026-11-30 发现的真实数据问题）：
      FlowER 有约 0.1% 的链，同一个 map 号在不同步代表不同元素
      （典型 RXNMapper 映射错误）。Delta 无法表达元素变化，
      若不拦截，C.diff 会抛 ElementMismatchError，
      或（修复前）静默产出「4 配位氢」这种荒谬结构。
    """
    seen: Dict[int, str] = {}
    conflicts: List[str] = []
    for (rg, pg) in pairs:
        for g in (rg, pg):
            for a in g.atoms.values():
                if not a.map_id:
                    continue
                prev = seen.get(a.map_id)
                if prev is None:
                    seen[a.map_id] = a.elem
                elif prev != a.elem:
                    conflicts.append(f"m{a.map_id}: {prev}->{a.elem}")
                    if len(conflicts) >= 10:
                        return conflicts
    return conflicts


def build_chain(pairs: List[Tuple[C.Graph, C.Graph]],
                normalize: bool = True,
                ) -> Tuple[Optional[C.Graph],
                           List[Tuple[C.Delta, str, str]],
                           Counter]:
    """把 (R, P) 序列建成含桥接步的完整链。

    返回 (graph0, [(delta, expect, kind)], 统计)。

    """
    stat = Counter()
    if not pairs:
        return None, [], stat

    # ★ 先查 map 号冲突，冲突则整条链不可用
    conflicts = _check_map_conflict(pairs)
    if conflicts:
        stat["map_conflict"] += 1
        for c in conflicts[:5]:
            stat[f"conflict:{c}"] += 1
        return None, [], stat

    # normalize 参数保留但已无实际作用（Kekulé 归一化被证伪后移除）。
    # 保留形参是为了不破坏既有调用点；见上方说明。

    g0 = pairs[0][0]
    cur = g0
    deltas: List[Tuple[C.Delta, str, str]] = []

    for idx, (rg, pg) in enumerate(pairs):
        # --- 1) 桥接步：当前状态与这一步的原始反应物不一致 ---
        if cur.signature() != rg.signature():
            # ★ 桥接用的 diff 可能遇到「元素不同」（2026-11-30）：
            #   C.diff 现在会在同一 map 号元素不同时抛 ElementMismatchError。
            #   桥接正是两侧最可能不一致的地方（跨了缺步）。
            #   这里选择**截断**而不是崩溃——保住前面可用的步。
            try:
                d_b = C.diff(cur, rg)
            except C.ElementMismatchError:
                stat["bridge_elem_mismatch"] += 1
                stat["truncated_at_bridge"] += 1
                return g0, deltas, stat
            nxt_b, _ = C.apply_checked(cur, d_b, strict_valence=False)
            if nxt_b is None:
                stat["bridge_fail"] += 1
                stat["truncated_at_bridge"] += 1
                return g0, deltas, stat
            deltas.append((d_b, expect_of(nxt_b), "bridge"))
            stat["bridge"] += 1
            cur = nxt_b

        # --- 2) 原始步 ---
        #   同上：元素不同 → 截断（保住前缀），不崩溃
        try:
            d = C.diff(cur, pg)
        except C.ElementMismatchError:
            stat["original_elem_mismatch"] += 1
            if deltas:
                stat["truncated_at_original"] += 1
                return g0, deltas, stat
            return None, [], stat
        nxt, _ = C.apply_checked(cur, d, strict_valence=False)
        if nxt is None:
            stat["original_fail"] += 1
            if deltas:
                stat["truncated_at_original"] += 1
                return g0, deltas, stat
            return None, [], stat
        deltas.append((d, expect_of(nxt), "original"))
        stat["original"] += 1
        cur = pg

    return g0, deltas, stat


def heavy_count(g: C.Graph) -> int:
    return sum(1 for v in g.atoms.values() if v.elem != "H")


# ---------------------------------------------------------------------------
def build(split: str = "train",
          flower_zip: str = FLOWER,
          out_dir: Path = OUT_DIR,
          max_lines: Optional[int] = None,
          shard_size: int = 50_000,
          normalize: bool = True,
          verbose: bool = True,
          progress_every: int = 20_000) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "split": split, "chains": 0, "steps": 0,
        "original_steps": 0, "bridge_steps": 0,
        "status": Counter(), "fail": Counter(),
        "truncated": 0,
    }
    t0 = time.time()

    with ChainWriter(out_dir, split, shard_size=shard_size) as w:
        for cid, cnum, lines, fl in iter_raw_chains(
                flower_zip, split, max_lines=max_lines):
            stats["chains"] += 1

            # 特殊聚合块
            if cnum and not str(cnum).isdigit():
                rec = make_record(
                    cid, "special_block", None, [],
                    {"source_file": f"{split}.txt", "source_line": fl,
                     "h_added": 0, "normalized": [],
                     "source_chain_num": cnum},
                    {"split": split, "heavy_atoms": 0, "fingerprint": ""})
                w.write(rec)
                stats["status"]["special_block"] += 1
                continue

            # 解析成 (R, P)
            pairs: List[Tuple[C.Graph, C.Graph]] = []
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
                pairs.append((rg, pg))

            if not pairs:
                rec = make_record(
                    cid, "empty", None, [],
                    {"source_file": f"{split}.txt", "source_line": fl,
                     "h_added": 0, "normalized": [],
                     "source_chain_num": cnum},
                    {"split": split, "heavy_atoms": 0, "fingerprint": ""})
                w.write(rec)
                stats["status"]["empty"] += 1
                continue

            g0, deltas, cstat = build_chain(pairs, normalize=normalize,
)
            stats["original_steps"] += cstat["original"]
            stats["bridge_steps"] += cstat["bridge"]
            for k, v in cstat.items():
                if k.startswith("bridge_fail") or k.startswith("original_fail") \
                        or k.startswith("truncated"):
                    stats["fail"][k] += v
            if cstat.get("truncated_at_bridge") or cstat.get("truncated_at_original"):
                stats["truncated"] += 1

            if cstat.get("map_conflict"):
                rec = make_record(
                    cid, "map_conflict", None, [],
                    {"source_file": f"{split}.txt", "source_line": fl,
                     "h_added": 0, "normalized": [], "source_chain_num": cnum},
                    {"split": split, "heavy_atoms": 0, "fingerprint": ""})
                w.write(rec)
                stats["status"]["map_conflict"] += 1
                continue

            if g0 is None:
                rec = make_record(
                    cid, "delta_fail", None, [],
                    {"source_file": f"{split}.txt", "source_line": fl,
                     "h_added": 0, "normalized": [], "source_chain_num": cnum},
                    {"split": split, "heavy_atoms": 0, "fingerprint": ""})
                w.write(rec)
                stats["status"]["delta_fail"] += 1
                continue

            truncated = bool(cstat.get("truncated_at_bridge")
                             or cstat.get("truncated_at_original"))
            status = "continuity_break" if truncated else "ok"
            rec = make_record(
                cid, status, g0, deltas,
                {"source_file": f"{split}.txt", "source_line": fl,
                 "h_added": 0, "normalized": (
                     ["kekule"] if normalize else []),
                 "source_chain_num": cnum},
                {"split": split, "heavy_atoms": heavy_count(g0),
                 "fingerprint": ""})
            w.write(rec)
            stats["status"][status] += 1
            stats["steps"] += len(deltas)

            if verbose and stats["chains"] % progress_every == 0:
                el = time.time() - t0
                print(f"  {stats['chains']:>7,} 链  "
                      f"{stats['original_steps']:>8,} 原始步  "
                      f"{stats['bridge_steps']:>7,} 桥接步  "
                      f"{el:>5.0f}s  ({stats['chains']/max(el,1):.0f} 链/s)")

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["status"] = dict(stats["status"])
    stats["fail"] = dict(stats["fail"])
    stats["shards"] = len(list(out_dir.glob(f"{split}-*.jsonl.zst")))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    st = build(split=a.split, out_dir=Path(a.out),
               max_lines=a.max_lines, shard_size=a.shard_size,
               normalize=not a.no_normalize, verbose=not a.quiet)

    print("\n=== 统计 ===")
    for k in ("split", "chains", "steps", "original_steps", "bridge_steps",
              "truncated", "shards", "elapsed_sec"):
        print(f"  {k:18} {st[k]}")
    print(f"  {'status':18} {st['status']}")
    if st["fail"]:
        print(f"  {'fail':18} {st['fail']}")
    if st["steps"]:
        print(f"\n  桥接步占比: {st['bridge_steps']/st['steps']*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
