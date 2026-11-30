# -*- coding: utf-8 -*-
"""对照实验：确认「先攒再解析」是不是并行低效的根因。

## 为什么要做这个实验

并行版 4 进程只有 1.9x 加速（期望 ~3.5x），有人怀疑是内存/GC 导致。
但这是**猜测**，必须用对照实验证实或推翻。

## 设计

同一批数据（从 zip 预读 N 行的原始字符串），两种处理方式：

  A 累加式（当前实现）：
      第一遍：把所有链攒进 `chains` 列表
      第二遍：遍历 `chains` 解析

  B 流式（拟改）：
      一遍：边分组边解析，一条链读完立刻处理，不留引用

两者**解析逻辑完全相同**，唯一差别是「是否同时持有全部原始行」。

## 测量

  - wall time
  - tracemalloc 峰值（只跟踪 Python 层分配，两种方式可比）
  - 结果正确性（两者产出的记录数必须相同）

用法：
    python probes/exp_memory_pattern.py --lines 30000
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechgen.p2.flower import (DATASET_DEFAULT, _open_flower_text,
                               heavy_count, parse_chain, to_record)

FLOWER = str(ROOT / ".." / ".." / "chem-data" / "flower-28359407.zip")


def load_raw(flower_zip: str, split: str, n_lines: int) -> List[str]:
    """预读原始行（共享 setup，不计入两种方法的差异）。"""
    text = _open_flower_text(flower_zip, split, dataset=DATASET_DEFAULT)
    out: List[str] = []
    try:
        for line in text:
            out.append(line)
            if len(out) >= n_lines:
                break
    finally:
        text.close()
    return out


# ---------------------------------------------------------------------------
def method_accumulate(raw: List[str], split: str) -> Tuple[int, List[str]]:
    """A：先攒全部链，再统一解析。"""
    # 第一遍：分组
    chains: List[Tuple[str, str, List[str], int]] = []
    cur_num = None
    buf: List[str] = []
    first = 0
    for n, line in enumerate(raw, 1):
        s = line.rstrip("\n")
        if not s or "|" not in s:
            continue
        body, num = s.rsplit("|", 1)
        num = num.strip()
        if ">>" not in body:
            continue
        if num != cur_num:
            if cur_num is not None and buf:
                chains.append((cur_num, list(buf), first))
            cur_num = num
            buf = []
            first = n
        buf.append(body)
    if cur_num is not None and buf:
        chains.append((cur_num, list(buf), first))

    # 第二遍：解析
    recs = []
    for i, (cnum, lines, fl) in enumerate(chains):
        g0, ds, dg = parse_chain(f"t:{i:06d}", lines, fl, chain_num=cnum)
        recs.append(to_record(f"t:{i:06d}", g0, ds, dg, split,
                              heavy_atoms=heavy_count(g0) if g0 else 0,
                              chain_num=cnum))
    return len(recs), [r["chain_id"] for r in recs]


def method_stream(raw: List[str], split: str) -> Tuple[int, List[str]]:
    """B：边分组边解析，一条链处理完立刻释放。"""
    recs_count = 0
    ids: List[str] = []
    cur_num = None
    buf: List[str] = []
    first = 0

    def flush() -> None:
        nonlocal recs_count
        if cur_num is None or not buf:
            return
        cid = f"t:{recs_count:06d}"
        g0, ds, dg = parse_chain(cid, list(buf), first, chain_num=cur_num)
        to_record(cid, g0, ds, dg, split,
                  heavy_atoms=heavy_count(g0) if g0 else 0,
                  chain_num=cur_num)
        ids.append(cid)
        recs_count += 1

    for n, line in enumerate(raw, 1):
        s = line.rstrip("\n")
        if not s or "|" not in s:
            continue
        body, num = s.rsplit("|", 1)
        num = num.strip()
        if ">>" not in body:
            continue
        if num != cur_num:
            flush()
            cur_num = num
            buf = []
            first = n
        buf.append(body)
    flush()
    return recs_count, ids


# ---------------------------------------------------------------------------
def run_one(name, fn, raw, split):
    gc.collect()
    tracemalloc.start()
    t0 = time.time()
    n, ids = fn(raw, split)
    dt = time.time() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"name": name, "chains": n, "sec": dt,
            "peak_mb": peak / 1e6, "ids": ids}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", type=int, default=30000)
    ap.add_argument("--split", default="val")
    ap.add_argument("--zip", default=FLOWER)
    a = ap.parse_args(argv)

    z = Path(a.zip)
    if not z.exists():
        print(f"找不到 {z}")
        return 1

    print(f"预读 {a.lines:,} 行（共享 setup，不计入对照）…")
    raw = load_raw(str(z), a.split, a.lines)
    print(f"  实得 {len(raw):,} 行")

    print("\n跑 A（累加式，当前实现）…")
    A = run_one("accumulate", method_accumulate, raw, a.split)
    print(f"  {A['chains']} 链, {A['sec']:.1f}s, 峰值 {A['peak_mb']:.0f} MB")

    print("跑 B（流式，拟改）…")
    B = run_one("stream", method_stream, raw, a.split)
    print(f"  {B['chains']} 链, {B['sec']:.1f}s, 峰值 {B['peak_mb']:.0f} MB")

    print("\n" + "=" * 64)
    print(f"{'':12} {'耗时':>10} {'峰值内存':>12} {'链数':>8}")
    print(f"{'A 累加式':12} {A['sec']:>9.1f}s {A['peak_mb']:>10.0f} MB {A['chains']:>8}")
    print(f"{'B 流式':12} {B['sec']:>9.1f}s {B['peak_mb']:>10.0f} MB {B['chains']:>8}")
    print("=" * 64)
    if A["chains"] == B["chains"]:
        print(f"✓ 两者链数一致（{A['chains']}）")
    else:
        print(f"✗ 链数不同！A={A['chains']} B={B['chains']}")

    if B["sec"] > 0:
        print(f"\n流式相对累加式：耗时 {A['sec']/B['sec']:.2f}x，"
              f"内存 {A['peak_mb']/max(B['peak_mb'],1):.1f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
