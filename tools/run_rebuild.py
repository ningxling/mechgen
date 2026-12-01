#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""无人值守分段重跑驱动器（2026-12-01）。

为什么需要：后台任务撑不过 harness 重启，而全量 train 约 3.7 小时。
分段后每段独立落盘，本脚本按顺序推进各段并在最后合并 + 验证。

设计要点：
  1) **可重入**：已完成的段（分片文件已就位）直接跳过，重启后接着跑。
  2) **失败即停**：任一段失败绝不继续合并——宁可不产出，也不产出混杂数据。
  3) 子进程输出写文件而非管道（本机沙箱对捕获 stdio 有限制）。
  4) 进度写 JSON，便于外部查看而不必解析日志。

用法：
    python tools/run_rebuild.py --split train --workers 4
    python tools/run_rebuild.py --status          # 只看进度
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PY = sys.executable
DATA = ROOT / "data" / "flower"
LOGDIR = Path(r"D:\dsh vm工作区\.tmp")
PROGRESS = ROOT / "data" / "rebuild_progress.json"

# train 总行数 1,933,750；切 4 段，边界取整便于人工核对
SEGMENTS = [
    ("a", 1, 480_000),
    ("b", 480_001, 960_000),
    ("c", 960_001, 1_440_000),
    ("d", 1_440_001, None),      # None = 到文件末尾
]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _save(state: dict) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    state["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    PROGRESS.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                        encoding="utf-8")


def _parts_dir(split: str) -> Path:
    return DATA / f"_parts_{split}"


def _segment_done(split: str, prefix: str, workers: int) -> bool:
    """该段的分片是否全部就位（.partial 已改名）。"""
    d = _parts_dir(split)
    if not d.is_dir():
        return False
    for i in range(workers):
        if not (d / f"{prefix}-part-{i:03d}.jsonl.zst").exists():
            return False
    return True


def _wait_segment(split: str, prefix: str, workers: int,
                  timeout_s: int = 7200) -> bool:
    """等某段完成（用于接管已在跑的段）。"""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if _segment_done(split, prefix, workers):
            return True
        time.sleep(30)
    return False


def _run_segment(split: str, prefix: str, lo: int, hi, workers: int) -> bool:
    args = [PY, "-u", "-X", "utf8", "-m", "mechgen.p2.build_flower_mp",
            "--split", split, "--workers", str(workers),
            "--part-prefix", f"{prefix}-", "--keep-parts"]
    if lo > 1:
        args += ["--start-line", str(lo)]
    if hi is not None:
        args += ["--max-lines", str(hi)]
    log = LOGDIR / f"rebuild_{split}_{prefix}.log"
    LOGDIR.mkdir(parents=True, exist_ok=True)
    _log(f"段 {prefix} 开始（行 {lo:,}–{hi or '末尾'}），日志 {log.name}")
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(args, cwd=str(ROOT), stdout=f,
                             stderr=subprocess.STDOUT)
    ok = (rc == 0) and _segment_done(split, prefix, workers)
    _log(f"段 {prefix} {'完成' if ok else '★失败'}（exit={rc}）")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description="无人值守分段重跑")
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--adopt-running", action="store_true",
                    help="第一段已在别处跑着，先等它完成")
    a = ap.parse_args(argv)

    if a.status:
        if PROGRESS.exists():
            print(PROGRESS.read_text(encoding="utf-8"))
        else:
            print("尚无进度记录")
        for pfx, lo, hi in SEGMENTS:
            done = _segment_done(a.split, pfx, a.workers)
            print(f"  段 {pfx}: {'✓ 完成' if done else '未完成'}")
        return 0

    state = {"split": a.split, "workers": a.workers, "segments": {},
             "phase": "running"}
    t_start = time.time()

    for idx, (pfx, lo, hi) in enumerate(SEGMENTS):
        if _segment_done(a.split, pfx, a.workers):
            _log(f"段 {pfx} 已完成，跳过")
            state["segments"][pfx] = "skipped_done"
            _save(state)
            continue
        if idx == 0 and a.adopt_running:
            _log("段 a 已在运行，等待其完成…")
            state["phase"] = "waiting_a"
            _save(state)
            if not _wait_segment(a.split, pfx, a.workers):
                state["phase"] = "failed_wait_a"
                _save(state)
                _log("★ 等待段 a 超时，中止（不合并）")
                return 1
            state["segments"][pfx] = "adopted"
            _save(state)
            continue
        state["phase"] = f"segment_{pfx}"
        _save(state)
        if not _run_segment(a.split, pfx, lo, hi, a.workers):
            state["phase"] = f"failed_{pfx}"
            _save(state)
            _log("★ 该段失败，中止后续（绝不合并半截数据）")
            return 1
        state["segments"][pfx] = "done"
        state["elapsed_sec"] = round(time.time() - t_start, 1)
        _save(state)

    # 全部段完成 → 合并
    state["phase"] = "merging"
    _save(state)
    _log("全部段完成，开始合并…")
    log = LOGDIR / f"rebuild_{a.split}_merge.log"
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(
            [PY, "-u", "-X", "utf8", "-m", "mechgen.p2.build_flower_mp",
             "--split", a.split, "--merge-only"],
            cwd=str(ROOT), stdout=f, stderr=subprocess.STDOUT)
    if rc != 0:
        state["phase"] = "failed_merge"
        _save(state)
        _log(f"★ 合并失败 exit={rc}，见 {log}")
        return 1
    _log("合并完成")

    state["phase"] = "done"
    state["elapsed_sec"] = round(time.time() - t_start, 1)
    _save(state)
    _log(f"全部完成，用时 {state['elapsed_sec']/60:.1f} 分钟")
    return 0


if __name__ == "__main__":
    sys.exit(main())