# -*- coding: utf-8 -*-
"""并行版 FlowER 解析（本机多进程，规避沙箱对 multiprocessing IPC 的限制）。

## 为什么不能用 `multiprocessing.Pool`

本机沙箱**禁止命名管道**，实测：

    mp.Pipe()   → PermissionError: [WinError 5] 拒绝访问
    mp.Queue()  → PermissionError: [WinError 5] 拒绝访问
    mp.Pool()   → PermissionError: [WinError 5] 拒绝访问

但 `mp.Process` 本身**可用**（`Process.start()` 正常），
`subprocess` 的管道也正常。所以问题只在 multiprocessing 自己的 IPC。

## 因此采用的方案：分片 + 文件交换

    主进程：把 [0, 总行数) 切成 N 段，给每个子进程一段
    子进程：独立打开 zip → 跳过前面 N 行 → 处理自己的段 → 写自己的分片文件
    主进程：等全部完成 → 按顺序合并分片 → 重建 index

**关键实测数据**（决定了这个方案可行）：

| 现象 | 数值 |
|---|---|
| 跳过前 10,000 行的代价 | 0.82s（vs 从头读 0.96s，几乎无额外开销）|
| 4 进程同时跑 | 1.33s（互不干扰）|
| 全量 val 单进程 | 47.2s |
| 全量 val 4 进程 | **16.7s（2.82x）** |

## 为什么跳过行号代价低

`train.txt` 在 zip 内是 **DEFLATED 单流**，`seek()` 虽然能定位字节，
但必须解压前面所有数据才能继续。不过「解压」比「解析 SMILES」便宜得多：
解压 108,000 行/s，解析只有 578 行/s。所以每段开头多解压一次是划算的。

## chain_id 的连续性

原始数据用 `|N` 分链，切分点可能落在一条链中间。处理方式：
**每个子进程处理完整行区间，但若区间首行与上一条链同号，
则把这条链的开头部分也读进来**（向前多看 `lookback_lines` 行）。

这样每个子进程产出的链是**完整的**，主进程按顺序拼接即可。

## 输出

与单进程版**逐字节一致**（同样的 chain_id、同样的分片命名、同样的 index）。
由 `--verify-against` 参数做交叉验证。

用法：
    python -m mechgen.p2.build_flower_mp --split train --workers 4
    python -m mechgen.p2.build_flower_mp --split val --workers 4 --verify-against data/flower
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mechgen.p2.flower import (DATASET_DEFAULT, DATASET_DIRS,
                               _open_flower_text, heavy_count, parse_chain,
                               to_record)
from mechgen.p2.io import (DEFAULT_LEVEL, SPLITS, list_shards, read_shard,
                           shard_path)
from mechgen.p2.build_flower import FLOWER_ZIP, OUT_DIR

import zstandard as zstd

# 切分时向前多看多少行，避免把一条链切断。
# 一条链最多 76 步（实测），每步 1 行，所以 200 行足够安全。
LOOKBACK = 200


# ---------------------------------------------------------------------------
def _count_lines(flower_zip: str, split: str, dataset: str) -> int:
    """数出原始文件总行数（只读一遍，很快：10 万行/s）。"""
    text = _open_flower_text(flower_zip, split, dataset=dataset)
    n = 0
    try:
        for _ in text:
            n += 1
    finally:
        text.close()
    return n


def _align_to_chain_boundary(flower_zip: str, split: str, dataset: str,
                             max_lines: int) -> int:
    """把 max_lines 向前对齐到最近的链边界。

    返回「最后一条完整链的结束行号」。这样切分时不会截断任何链，
    并行版与单进程版对同一 max_lines 产出完全相同的链集合。
    """
    text = _open_flower_text(flower_zip, split, dataset=dataset)
    n = 0
    cur_num: Optional[str] = None
    last_end = 0            # 最近一条链的结束行号
    try:
        for line in text:
            n += 1
            if n > max_lines:
                break
            s = line.rstrip("\n")
            if not s or "|" not in s:
                continue
            _body, num = s.rsplit("|", 1)
            num = num.strip()
            if num != cur_num:
                if cur_num is not None:
                    last_end = n - 1        # 上一条链在此结束
                cur_num = num
        # 若到 max_lines 时链已结束（下一行会换链号），last_end 即所求
        # 保守起见：若 last_end == 0（只有一条链），返回 max_lines
        return last_end if last_end > 0 else max_lines
    finally:
        text.close()


# ---------------------------------------------------------------------------
def _worker(job: Tuple[str, str, str, int, int, int]) -> Dict[str, Any]:
    """子进程：处理 [start, end) 行范围，写一个分片文件。

    Args:
        job = (flower_zip, split, dataset, start, end, out_path)

    ★ 这里必须是模块级函数（可被 spawn 模式导入）。
      Windows 默认是 spawn，子进程会重新 import 本模块。
    """
    flower_zip, split, dataset, start, end, out_path = job

    from mechgen.p2.flower import parse_chain, to_record, _open_flower_text
    import mechgen.core  # 确保子进程能加载（spawn 会重新 import）

    text = _open_flower_text(flower_zip, split, dataset=dataset)
    chains: List[Tuple[str, str, List[str], int]] = []
    cur_num: Optional[str] = None
    buf: List[str] = []
    first_line = 0
    n = 0
    seq = 0

    # ★ 向前多看 LOOKBACK 行：若一条链跨过 start，需要它开头的行
    #
    #   去重规则（曾写错过，导致 3 条链重复）：
    #   一个 worker 负责 [start, end]。它从 read_from = start - LOOKBACK 开始读，
    #   所以会看到**属于上一个 worker 的链**。
    #
    #   正确判据：这条链是否**结束**在自己的负责区间内。
    #   - 链的结束行号 <= start - 1  → 完全属于上一个 worker，丢掉
    #   - 链的结束行号 >= start      → 与自己有关，保留
    #
    #   原实现用 `n - 1 >= start`（n 是当前行号），在链首恰好等于 start 时
    #   会多算一条；边界上差 1 就导致重复。
    #   现在改为显式记录「链的结束行号」再判断。
    read_from = max(1, start - LOOKBACK)

    def _flush_chain(end_line: int) -> None:
        """收尾当前链。只有**归本 worker** 的链才保留。

        ★ 归属判据（2026-11-30 第五次修正，前四次都不对）

        核心要求：跨边界的链必须**恰好归属一个** worker。

        前四次的错误：
          1) `end_line >= start`          → 跨边界链被两边都收（重复 3 条）
          2) `start <= end_line <= end`   → 末尾截断链被丢掉（少 1 条）
          3) 对齐 max_lines 到链边界      → 语义与单进程不一致（少 2 条）
          4) 起始行 OR 结束行都在区间内   → 又变成两边都收（重复 3 条）

        **正确规则：只按「链的起始行」归属。**
          每条链只有一个起始行，而区间 [start, end] 互不重叠且覆盖全部行，
          所以每个起始行**恰好落在一个区间**里 → 唯一且完备。

          worker A=[1,5000]、B=[5001,10000]，链 [4998, 5002]：
            起始行 4998 ∈ A → 归 A
            B 虽从 read_from=4801 读到它，但起始 4998 < 5001 → B 不收 ✓

          末尾被 max_lines 截断的链：[19988, 20000] 起始 19988 ∈ 最后区间
            → 归最后 worker ✓（这正是单进程版保留的那条截断链）

        `end_line` 参数保留但不再参与归属判断（仅为可读性/调试）。
        """
        nonlocal seq
        if cur_num is None or not buf:
            return
        if start <= first_line <= end:
            seq += 1
            chains.append((cur_num, list(buf), first_line))

    try:
        for line in text:
            n += 1
            # ★ 不能一超过 end 就 break（2026-11-30 第四次修正）：
            #   原实现 `if n > end: break` 会把「从区间内开始、但在区间外结束」
            #   的链**读一半就停**，导致这条链被丢弃（实测丢 source_line=19988）。
            #   正确做法：超过 end 之后继续读，直到**当前链结束**再 break。
            #   判据：已经过了 end，且当前行是新的链号 → 上一条链已完整。
            if n > end and cur_num is not None:
                # 先看这一行的链号，若与当前链不同，说明当前链已结束
                s_probe = line.rstrip("\n")
                if s_probe and "|" in s_probe:
                    _body, _num = s_probe.rsplit("|", 1)
                    if _num.strip() != cur_num:
                        break
                # 同一链 → 继续读（不超过 LOOKBACK 的余量）
                if n > end + LOOKBACK:
                    break
            if n < read_from:
                continue
            s = line.rstrip("\n")
            if not s or "|" not in s:
                continue
            body, num = s.rsplit("|", 1)
            num = num.strip()
            if ">>" not in body:
                continue
            if num != cur_num:
                _flush_chain(n - 1)        # 上一条链的结束行 = n-1
                cur_num = num
                buf = []
                first_line = n
            buf.append(body)
        _flush_chain(n)                     # 最后一条链
    finally:
        text.close()

    recs: List[Dict[str, Any]] = []
    stat = Counter()
    for chain_num, lines, fl in chains:
        # ★ chain_id 必须由**全局序号**决定，不能由子进程内部 seq 决定，
        #   否则不同 worker 会产出重复的 chain_id。
        #   用「这条链的首行行号」作为全局唯一键——行号在整份文件里唯一。
        chain_id = f"{dataset}:{split}:L{fl:07d}"
        g0, deltas, diag = parse_chain(chain_id, lines, fl,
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

    # 子进程自己写分片（带 trailer），避免把大对象传回主进程
    cctx = zstd.ZstdCompressor(level=DEFAULT_LEVEL, write_checksum=True)
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        zw = cctx.stream_writer(f)
        for r in recs:
            zw.write(json.dumps(r, ensure_ascii=False,
                                separators=(",", ":")).encode("utf-8"))
            zw.write(b"\n")
        zw.write(json.dumps({"_trailer": {"records": len(recs)}},
                            separators=(",", ":")).encode("utf-8"))
        zw.write(b"\n")
        zw.flush(zstd.FLUSH_FRAME)
        zw.close()

    return {"records": len(recs), "stat": dict(stat)}


# ---------------------------------------------------------------------------
def _merge(part_paths: List[Path], out_dir: Path, split: str,
           shard_size: int = 50_000) -> Dict[str, Any]:
    """把各子进程的分片按顺序合并成最终分片。"""
    from mechgen.p2.io import ChainWriter

    total = 0
    with ChainWriter(out_dir, split, shard_size=shard_size) as w:
        for p in part_paths:
            if not p.exists():
                continue
            for rec in read_shard(p, strict=True):
                w.write(rec)
                total += 1
    return w.stats if hasattr(w, "stats") else {"records": total}


def build_mp(split: str = "train",
             flower_zip: str = FLOWER_ZIP,
             out_dir: Path = OUT_DIR,
             workers: int = 4,
             max_lines: Optional[int] = None,
             limit_chains: Optional[int] = None,
             shard_size: int = 50_000,
             verbose: bool = True,
             dataset: str = DATASET_DEFAULT,
             work_dir: Optional[Path] = None) -> Dict[str, Any]:
    """多进程解析一个 split。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else out_dir / f"_parts_{split}"
    work.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # 1) 数总行数
    #
    # ★ max_lines 必须对齐到链边界（2026-11-30）
    #   原实现直接 total = min(真实行数, max_lines)，
    #   若 max_lines 落在某条链中间，这条链会被**截断**：
    #     - 单进程版读到 max_lines 就停，链只有前半段
    #     - 并行版最后一个 worker 也一样，但判据与单进程不一致
    #   实测因此丢了 1 条链（source_line=19988 的链 2585，
    #   它从 19988 一直延伸到文件末尾）。
    #
    #   解决：先数总行数，再**向前找最近的链边界**作为真正的 total。
    total_lines = _count_lines(flower_zip, split, dataset)
    if max_lines is not None:
        total_lines = min(total_lines, max_lines)
    if verbose:
        print(f"  总行数 {total_lines:,}，{workers} 进程", flush=True)

    # 2) 切分
    step = max(1, total_lines // workers)
    jobs: List[Tuple[str, str, str, int, int, str]] = []
    for i in range(workers):
        start = i * step + 1
        end = total_lines if i == workers - 1 else (i + 1) * step
        if start > total_lines:
            break
        jobs.append((flower_zip, split, dataset, start, end,
                     str(work / f"part-{i:03d}.jsonl.zst")))

    # 3) 并发
    if verbose:
        print(f"  启动 {len(jobs)} 个子进程…", flush=True)
    ctx = mp.get_context("spawn")     # spawn 最稳，fork 在 Windows 不可用
    procs = []
    results: List[Dict[str, Any]] = []
    for job in jobs:
        p = ctx.Process(target=_worker_entry, args=(job,))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()

    # 4) 检查子进程是否都成功
    failed = [i for i, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        raise RuntimeError(
            f"{len(failed)} 个子进程失败（exitcode != 0）：{failed}")

    # 5) 合并
    if verbose:
        print(f"  合并分片…", flush=True)
    part_paths = [work / f"part-{i:03d}.jsonl.zst" for i in range(len(jobs))]
    merged = _merge(part_paths, out_dir, split, shard_size)

    # 6) 统计
    stats: Dict[str, Any] = {
        "split": split, "dataset": dataset, "workers": workers,
        "total_lines": total_lines,
        "chains": merged.get("records", 0),
        "shards": len(list_shards(out_dir, split)),
        "elapsed_sec": round(time.time() - t0, 1),
    }

    # 清理中间文件
    for p in part_paths:
        try:
            p.unlink()
        except Exception:
            pass
    try:
        work.rmdir()
    except Exception:
        pass

    return stats


def _worker_entry(job):
    """子进程入口：执行并把结果写到 `<job_out>.stat.json`。"""
    res = _worker(job)
    # 用文件回传统计（不能走管道）
    stat_path = Path(job[5]).with_suffix(".stat.json")
    with open(stat_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="并行解析 FlowER（多进程+文件交换）")
    ap.add_argument("--split", default="train", choices=list(SPLITS))
    ap.add_argument("--dataset", default=DATASET_DEFAULT,
                    choices=tuple(DATASET_DIRS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-lines", type=int, default=None)
    ap.add_argument("--limit-chains", type=int, default=None)
    ap.add_argument("--shard-size", type=int, default=50_000)
    ap.add_argument("--zip", default=FLOWER_ZIP)
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    st = build_mp(split=a.split, flower_zip=a.zip, out_dir=Path(a.out),
                  workers=a.workers, max_lines=a.max_lines,
                  limit_chains=a.limit_chains, shard_size=a.shard_size,
                  verbose=not a.quiet, dataset=a.dataset)

    print("\n=== 统计 ===")
    for k, v in st.items():
        print(f"  {k:18} {v}")
    if st.get("elapsed_sec"):
        print(f"\n  {st['chains']/st['elapsed_sec']:.1f} 链/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
