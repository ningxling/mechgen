# -*- coding: utf-8 -*-
"""阶段 1：全量解析 FlowER → 链级主数据 + 统计报告。

用法：
    python -m mechgen.p2.build_flower                    # 全量
    python -m mechgen.p2.build_flower --max-lines 50000  # 只跑前 5 万行（调试）
    python -m mechgen.p2.build_flower --split test       # 只跑某个 split

产出：
    data/flower/{split}-{NNNNN}.jsonl.zst
    data/flower/{split}.index.json
    data/flower/stats_parse.json

## 为什么不在这里做归一化和桥接

那属于阶段 3 / 4。阶段 1 只做「如实记录」：
把 FlowER 的每条链解析出来，失败和不连续都**标记但保留**，
这样后续归一化才有原始数据可比对。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, r"D:\dsh vm工作区\会话\2026-11-29_机理生成")

from mechgen.p2.flower import (ChainDiag, DATASET_DEFAULT, DATASET_DIRS,
                               heavy_count, iter_raw_chains, parse_chain,
                               split_files, to_record)
from mechgen.p2.io import ChainWriter

# ★ 路径可跨平台（2026-11-30）：原来写死 Windows 路径，在 Linux/VM 上直接报
#   FileNotFoundError。改成「环境变量优先，否则用本机默认」。
#   这样同一份代码在本机和 VM 都能跑，不需要改源码。
import os as _os

FLOWER_ZIP = _os.environ.get(
    "MECHGEN_FLOWER_ZIP",
    r"D:\dsh vm工作区\chem-data\flower-28359407.zip") if _os.name == "nt" else _os.environ.get(
    "MECHGEN_FLOWER_ZIP", "/home/rocky/mechgen_work/flower-28359407.zip")

OUT_DIR = Path(_os.environ.get(
    "MECHGEN_OUT_DIR",
    r"D:\dsh vm工作区\会话\2026-11-29_机理生成\data\flower") if _os.name == "nt" else _os.environ.get(
    "MECHGEN_OUT_DIR", "/home/rocky/mechgen_work/data/flower"))


def build(split: str = "train",
          flower_zip: str = FLOWER_ZIP,
          out_dir: Path = OUT_DIR,
          max_lines: Optional[int] = None,
          shard_size: int = 50_000,
          limit_chains: Optional[int] = None,
          progress_every: int = 20_000,
          verbose: bool = True,
          dataset: str = DATASET_DEFAULT) -> Dict[str, Any]:
    """解析一个 split 并写盘。返回统计。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "split": split, "dataset": dataset, "max_lines": max_lines,
        "chains": 0, "status": Counter(), "breaks": Counter(),
        "steps": 0, "empty_steps": 0, "parse_fail_mols": 0,
        "n_break": 0, "elapsed_sec": 0.0,
    }

    t0 = time.time()
    with ChainWriter(out_dir, split, shard_size=shard_size) as w:
        for chain_id, chain_num, lines, first_line in iter_raw_chains(
                flower_zip, split, max_lines=max_lines, dataset=dataset):
            if limit_chains is not None and stats["chains"] >= limit_chains:
                break
            stats["chains"] += 1

            g0, deltas, diag = parse_chain(chain_id, lines, first_line,
                                           chain_num=chain_num)
            rec = to_record(
                chain_id, g0, deltas, diag, split,
                heavy_atoms=heavy_count(g0) if g0 else 0,
                chain_num=chain_num,
            )
            w.write(rec)

            stats["status"][diag.status] += 1
            stats["steps"] += len(deltas)
            stats["empty_steps"] += diag.n_empty
            stats["parse_fail_mols"] += diag.n_parse_fail
            stats["n_break"] += diag.n_break
            for b in diag.breaks:
                stats["breaks"][b] += 1

            if verbose and stats["chains"] % progress_every == 0:
                el = time.time() - t0
                rate = stats["chains"] / max(el, 0.001)
                print(f"  {stats['chains']:>7,} 链  "
                      f"{stats['steps']:>8,} 步  "
                      f"{el:>6.0f}s  ({rate:.0f} 链/s)")

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["status"] = dict(stats["status"])
    stats["breaks"] = dict(stats["breaks"])
    stats["shards"] = len(list(out_dir.glob(f"{split}-*.jsonl.zst")))
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description="解析 FlowER 成链级主数据")
    ap.add_argument("--split", default="train",
                    choices=("train", "val", "test"))
    ap.add_argument("--dataset", default=DATASET_DEFAULT,
                    choices=tuple(DATASET_DIRS))
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--limit-chains", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--zip", default=FLOWER_ZIP)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    st = build(split=a.split, flower_zip=a.zip, out_dir=Path(a.out),
               max_lines=a.max_lines, shard_size=a.shard_size,
               limit_chains=a.limit_chains, verbose=not a.quiet,
               dataset=a.dataset)

    print("\n=== 统计 ===")
    for k in ("dataset", "split", "chains", "steps", "empty_steps",
              "parse_fail_mols", "n_break", "shards", "elapsed_sec"):
        print(f"  {k:18} {st[k]}")
    print(f"  {'status':18} {st['status']}")
    if st["breaks"]:
        print(f"  {'breaks':18} {st['breaks']}")

    # 落盘统计
    p = Path(a.out) / "stats_parse.json"
    if p.exists():
        allst = json.loads(p.read_text(encoding="utf-8"))
    else:
        allst = {}
    allst[a.split] = st
    p.write_text(json.dumps(allst, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    print(f"\n统计已写入 {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
