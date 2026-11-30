# -*- coding: utf-8 -*-
"""并行版 FlowER 解析（多进程）。

## 为什么需要

单进程解析 25 万链要 60 分钟（本机）。VM 有 4 核但单核慢 1.8 倍，
4 进程并行后约 27 分钟。

## 并行策略：为什么不是「按字节区间切分」

第一直觉是让每个 worker 打开 zip、seek 到自己的字节偏移。
**实测不可行**：内层 `train.txt` 是 DEFLATED 压缩的，
`seek()` 虽然能定位，但**必须解压前面所有数据**才能继续读——
跳到 1 GB 处再读 5 万行要 29 秒，而顺序读只要 0.46 秒。

## 实际策略：master 只做 IO，worker 做解析

    master: 顺序读 zip → 攒批 → 通过队列发给 worker
    worker: 收到一批原始行 → 解析 → 返回记录

实测顺序读 108,000 行/s，读完 193 万行只要 18 秒；
所以 master 的 IO 开销可以忽略，瓶颈在 worker 的解析。

## 为什么用 `imap` + 定长批次

- 队列里传的是**原始 SMILES 行**（字符串），不是 Graph 对象——
  避免了跨进程 pickle 大量对象（Graph 有几十个原子，pickle 很贵）
- 批次定长（默认 200 链），保证负载均衡的同时不让单批过大
- `imap` 保持顺序，写入端不需要额外排序

## 输出

和单进程版完全一致（同样的分片名、index、trailer）。
**唯一区别是 index 里的 records 顺序按链的原始顺序**，
因为 `imap` 保序。

用法：
    python -m mechgen.p2.build_flower_parallel --split train --workers 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mechgen.p2.flower import (DATASET_DEFAULT, DATASET_DIRS, _open_flower_text,
                               heavy_count, parse_chain, to_record)
from mechgen.p2.io import ChainWriter

FLOWER_ZIP = r"/home/rocky/mechgen_work/flower-28359407.zip"
OUT_DIR = Path(r"/home/rocky/mechgen_work/data/flower")

# 每批多少条链。太小 → 队列开销大；太大 → 负载不均 + 内存高
DEFAULT_BATCH = 200


# ---------------------------------------------------------------------------
# worker：解析一批链
# ---------------------------------------------------------------------------
def _parse_batch(payload: Tuple[str, List[Tuple[str, str, List[str], int]]]
                 ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """解析一批链，返回 (记录列表, 统计)。

    这个函数在 worker 进程里跑，必须是模块级（可 pickle）。
    """
    split, batch = payload
    recs: List[Dict[str, Any]] = []
    stat = Counter()
    for chain_id, chain_num, lines, first_line in batch:
        g0, deltas, diag = parse_chain(chain_id, lines, first_line,
                                       chain_num=chain_num)
        rec = to_record(chain_id, g0, deltas, diag, split,
                        heavy_atoms=heavy_count(g0) if g0 else 0,
                        chain_num=chain_num)
        recs.append(rec)
        stat[diag.status] += 1
        stat["_steps"] += len(deltas)
        stat["_empty"] += diag.n_empty
        stat["_parse_fail"] += diag.n_parse_fail
        stat["_break"] += diag.n_break
        for b in diag.breaks:
            stat["_brk:" + b] += 1
    return recs, dict(stat)


# ---------------------------------------------------------------------------
def _batched(it: Iterator[Tuple[str, str, List[str], int]], n: int
             ) -> Iterator[List[Tuple[str, str, List[str], int]]]:
    buf: List[Tuple[str, str, List[str], int]] = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


def build_parallel(split: str = "train",
                   flower_zip: str = FLOWER_ZIP,
                   out_dir: Path = OUT_DIR,
                   workers: int = 4,
                   batch: int = DEFAULT_BATCH,
                   max_lines: Optional[int] = None,
                   limit_chains: Optional[int] = None,
                   shard_size: int = 50_000,
                   verbose: bool = True,
                   progress_every: int = 20_000,
                   dataset: str = DATASET_DEFAULT) -> Dict[str, Any]:
    """并行解析一个 split 并写盘。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "split": split, "dataset": dataset, "workers": workers,
        "batch": batch, "chains": 0, "steps": 0,
        "empty_steps": 0, "parse_fail_mols": 0, "n_break": 0,
        "status": Counter(), "breaks": Counter(), "elapsed_sec": 0.0,
    }
    t0 = time.time()

    # ★ 源迭代器必须在主进程创建（zip 句柄不可 pickle）
    src = iter_raw_chains_local(flower_zip, split, max_lines=max_lines,
                                dataset=dataset)
    batches = _batched(src, batch)

    # 限制链数：把 batches 截断（按链数而非批数）
    if limit_chains is not None:
        batches = _limit(batches, limit_chains)

    payloads = ((split, b) for b in batches)

    with ChainWriter(out_dir, split, shard_size=shard_size) as w, \
            mp.Pool(processes=workers) as pool:
        for recs, cstat in pool.imap(_parse_batch, payloads):
            for r in recs:
                w.write(r)
            stats["chains"] += len(recs)
            stats["steps"] += cstat.get("_steps", 0)
            stats["empty_steps"] += cstat.get("_empty", 0)
            stats["parse_fail_mols"] += cstat.get("_parse_fail", 0)
            stats["n_break"] += cstat.get("_break", 0)
            for k, v in cstat.items():
                if k.startswith("_brk:"):
                    stats["breaks"][k[5:]] += v
                elif not k.startswith("_"):
                    stats["status"][k] += v

            if verbose and stats["chains"] % progress_every < len(recs):
                el = time.time() - t0
                rate = stats["chains"] / max(el, 0.001)
                print(f"  {stats['chains']:>7,} 链  "
                      f"{stats['steps']:>8,} 步  "
                      f"{el:>6.0f}s  ({rate:.0f} 链/s)", flush=True)

    stats["elapsed_sec"] = round(time.time() - t0, 1)
    stats["status"] = dict(stats["status"])
    stats["breaks"] = dict(stats["breaks"])
    stats["shards"] = len(list(out_dir.glob(f"{split}-*.jsonl.zst")))
    return stats


def _limit(batches: Iterator[List[Any]], max_chains: int
           ) -> Iterator[List[Any]]:
    """只产出前 max_chains 条链（可能截断最后一批）。"""
    n = 0
    for b in batches:
        if n >= max_chains:
            return
        if n + len(b) > max_chains:
            b = b[:max_chains - n]
        n += len(b)
        yield b


def iter_raw_chains_local(flower_zip, split, max_lines=None, dataset=DATASET_DEFAULT):
    """包装 flower.iter_raw_chains（保持导入路径清晰）。"""
    from mechgen.p2.flower import iter_raw_chains
    return iter_raw_chains(flower_zip, split, max_lines=max_lines,
                           dataset=dataset)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="并行解析 FlowER")
    ap.add_argument("--split", default="train")
    ap.add_argument("--dataset", default=DATASET_DEFAULT, choices=tuple(DATASET_DIRS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--limit-chains", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--zip", default=FLOWER_ZIP)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    st = build_parallel(split=a.split, flower_zip=a.zip,
                        out_dir=Path(a.out), workers=a.workers,
                        batch=a.batch, max_lines=a.max_lines,
                        limit_chains=a.limit_chains,
                        shard_size=a.shard_size,
                        verbose=not a.quiet, dataset=a.dataset)

    print("\n=== 统计 ===")
    for k in ("dataset", "split", "workers", "chains", "steps",
              "empty_steps", "parse_fail_mols", "n_break",
              "shards", "elapsed_sec"):
        print(f"  {k:18} {st[k]}")
    print(f"  {'status':18} {st['status']}")
    if st["breaks"]:
        print(f"  {'breaks':18} {st['breaks']}")
    if st["elapsed_sec"]:
        print(f"\n  {st['chains']/st['elapsed_sec']:.0f} 链/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
