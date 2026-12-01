# -*- coding: utf-8 -*-
"""阶段5：并行反应指纹的逐条等价性、确定性与故障审计。

只测试并行实现；化学正负对照由 audit_p2_fingerprint.py 负责，不在这里重复。
默认使用真实 val 前 150 链。每次运行需要一个新的/空的 --work-root。
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mechgen.p2 import reaction_fingerprint as F
from mechgen.p2 import reaction_fingerprint_parallel as P
from mechgen.p2 import training_view as TV
from mechgen.p2.io import read_shard
from probes import measure_fingerprint_memory as MEM

DATA = ROOT / "data" / "flower"
VIEW = TV.DEFAULT_ROOT
DEFAULT_WORK = ROOT / "probes" / "_fingerprint_parallel_audit"
MANIFEST_KEYS = (
    "fingerprint_version", "split_version", "data_fingerprint", "chains",
    "partial", "matrix", "fallback", "cache_hits", "canonical_calls",
    "resonance_changed", "unique_fingerprints",
    "chains_sharing_fingerprint", "fingerprint_groups_with_multiple_chains",
    "fingerprints_crossing_original_splits", "cross_split_examples",
)


def _rows(out: Path) -> List[Dict[str, Any]]:
    return list(read_shard(out / "assignments.jsonl.zst", strict=True))


def _manifest(out: Path) -> Dict[str, Any]:
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _sampled_child_rss_mb(proc) -> float:
    """用 MEM 同款 Windows PMC API 采样子进程；已退出即已由 OS 释放，记 0。"""
    if proc.exitcode is not None:
        return 0.0
    pmc = MEM.PMC()
    pmc.cb = ctypes.sizeof(MEM.PMC)
    handle = proc._popen._handle  # Windows multiprocessing 自带查询句柄，不 OpenProcess 新句柄。
    if not MEM._k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
        return -1.0
    return pmc.WorkingSetSize / 1e6


def _assert_empty_final(out: Path) -> None:
    assert not (out / "assignments.jsonl.zst").exists(), f"故障后仍合并了 assignments: {out}"
    assert not (out / "manifest.json").exists(), f"故障后仍生成了 manifest: {out}"


def _assert_equivalent(reference: Path, candidate: Path, chains: int) -> None:
    """逐字段、逐行比较；manifest 的串行字段也必须完全相同。"""
    a, b = _rows(reference), _rows(candidate)
    assert len(a) == len(b) == chains, (len(a), len(b), chains)
    for i, (ra, rb) in enumerate(zip(a, b)):
        assert ra == rb, f"第 {i} 条 assignment 不同:\nserial={ra}\nparallel={rb}"
    expected = [r["chain_id"] for r in F._contexts(DATA, VIEW, "val")][:chains]
    assert [r["chain_id"] for r in b] == expected, "未恢复原 split/context 序号"
    ma, mb = _manifest(reference), _manifest(candidate)
    for key in MANIFEST_KEYS:
        assert mb.get(key) == ma.get(key), (key, ma.get(key), mb.get(key))
    assert mb["parallel"]["ordering"] == "split order, then zero-based context index"


def _broken_view(root: Path, source_fingerprint: str) -> Path:
    """从真实 val 取 8 条，仅把 context[2] 的图改成 None 以令 worker 2 失败。"""
    view = root / "broken_view"
    (view / "val").mkdir(parents=True)
    contexts = []
    for i, rec in enumerate(F._contexts(DATA, VIEW, "val")):
        if i >= 8:
            break
        rec = dict(rec)
        if i == 2:
            rec["initial_graph"] = None
        contexts.append(rec)
    assert len(contexts) == 8
    with TV._writer(view / "val" / "contexts-val.jsonl.zst") as write:
        for rec in contexts:
            write(rec)
    manifest = {
        "view_version": TV.VIEW_VERSION,
        "data_fingerprint": source_fingerprint,
        "splits": {"val": {
            "split": "val", "partial": False, "context_records": len(contexts),
            "context_file": "contexts-val.jsonl.zst",
        }},
    }
    (view / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return view


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chains", type=int, default=150,
                    help="真实 val 前 N 链；按要求限制在 100–200")
    ap.add_argument("--work-root", default=str(DEFAULT_WORK),
                    help="新的/空审计目录；不会使用串行正式输出目录")
    args = ap.parse_args(argv)
    if not 100 <= args.chains <= 200:
        ap.error("--chains 必须在 100–200 之间")
    work = Path(args.work_root)
    if work.exists() and any(work.iterdir()):
        raise FileExistsError(f"审计目录非空，拒绝覆盖: {work}")
    work.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []
    timings: Dict[str, float] = {}
    shared: Dict[str, Any] = {}
    t_all = time.perf_counter()
    source_fp = TV.data_fingerprint(DATA)

    def check(name: str, fn) -> None:
        t0 = time.perf_counter()
        try:
            fn()
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            checks.append({"name": name, "ok": False, "elapsed_sec": round(elapsed, 3),
                           "error": str(exc)})
            print(f"[FAIL] {name} ({elapsed:.2f}s): {exc}", flush=True)
            traceback.print_exc()
        else:
            elapsed = time.perf_counter() - t0
            checks.append({"name": name, "ok": True, "elapsed_sec": round(elapsed, 3)})
            timings[name] = round(elapsed, 3)
            print(f"[OK] {name} ({elapsed:.2f}s)", flush=True)

    def serial_reference() -> None:
        out = work / "serial_val150"
        t0 = time.perf_counter()
        F.build_assignments(DATA, VIEW, out, splits=("val",),
                            limit_per_split=args.chains)
        timings["serial_reference"] = round(time.perf_counter() - t0, 3)
        assert len(_rows(out)) == args.chains
        shared["reference"] = out

    def parallel_workers(workers: int, tag: str) -> None:
        assert "reference" in shared, "串行基准失败，无法比较"
        out = work / tag
        t0 = time.perf_counter()
        P.build_assignments(DATA, VIEW, out, splits=("val",),
                            limit_per_split=args.chains, workers=workers,
                            keep_parts=(tag == "parallel_w4"), verbose=False)
        timings[tag] = round(time.perf_counter() - t0, 3)
        _assert_equivalent(shared["reference"], out, args.chains)
        shared[tag] = out

    check("真实 val 串行基准", serial_reference)
    for n in (1, 2, 4):
        check(f"真实 val workers={n} 逐条及 manifest 等价",
              lambda n=n: parallel_workers(n, f"parallel_w{n}"))

    def segmented_equivalence() -> None:
        assert "reference" in shared, "串行基准失败，无法比较"
        out = work / "parallel_w4_seg40"
        P.build_assignments(DATA, VIEW, out, splits=("val",),
                            limit_per_split=args.chains, workers=4,
                            segment_chains=40, verbose=False)
        _assert_equivalent(shared["reference"], out, args.chains)
        report = _manifest(out)
        expected_ranges = {(start, min(start + 40, args.chains))
                           for start in range(0, args.chains, 40)}
        assert report["parallel"]["segment_chains"] == 40
        assert report["parallel"]["segments_per_split"] == {"val": len(expected_ranges)}
        assert len(report["parallel"]["worker_stats"]) == 4 * len(expected_ranges)
        ranges = {(s["seg_start"], s["seg_end"])
                  for s in report["parallel"]["worker_stats"]}
        assert ranges == expected_ranges

    check("segment_chains=40 四段逐条及 manifest 等价", segmented_equivalence)

    def repeated_w4() -> None:
        parallel_workers(4, "parallel_w4_repeat")
        a = work / "parallel_w4" / "assignments.jsonl.zst"
        b = work / "parallel_w4_repeat" / "assignments.jsonl.zst"
        assert _sha256(a) == _sha256(b), "重复运行的压缩 assignments 字节也不确定"
        ma = _manifest(work / "parallel_w4")
        mb = _manifest(work / "parallel_w4_repeat")
        # elapsed_sec 和输出绝对路径属于运行环境，不参与逐条/化学统计确定性。
        def stable_worker_stats(report):
            return [{k: v for k, v in stat.items() if k != "part_path"}
                    for stat in report["parallel"]["worker_stats"]]
        assert stable_worker_stats(ma) == stable_worker_stats(mb)
        assert ma["parallel"]["workers"] == mb["parallel"]["workers"] == 4

    check("4-worker 重跑逐记录且文件字节确定", repeated_w4)

    def worker_failure() -> None:
        bad_view = _broken_view(work, source_fp)
        out = work / "error_worker_failure"
        try:
            P.build_assignments(DATA, bad_view, out, splits=("val",), workers=4,
                                keep_parts=True, verbose=False)
        except RuntimeError as exc:
            assert "worker" in str(exc).lower() or "子进程" in str(exc)
        else:
            raise AssertionError("worker 2 失败未被拒绝")
        _assert_empty_final(out)
        failure_files = list((out / "_parts").glob("*.failure.json"))
        assert len(failure_files) == 1, f"预期恰好一个失败 worker，实际 {failure_files}"
        success_parts = list((out / "_parts").glob("*.jsonl.zst"))
        assert len(success_parts) == 3, f"故障测试应有其余 3 个 part，实际 {success_parts}"

    check("单 worker 异常显式中止且不合并", worker_failure)

    def missing_part() -> None:
        out = work / "error_missing_part"
        original = P._run_jobs

        def run_then_remove(jobs):
            stats = original(jobs)
            Path(jobs[0]["part_path"]).unlink()
            return stats

        P._run_jobs = run_then_remove
        try:
            P.build_assignments(DATA, VIEW, out, splits=("val",),
                                limit_per_split=8, workers=2,
                                keep_parts=True, verbose=False)
        except (FileNotFoundError, RuntimeError) as exc:
            assert "part" in str(exc).lower() or "分片" in str(exc)
        else:
            raise AssertionError("缺 part 未被拒绝")
        finally:
            P._run_jobs = original
        _assert_empty_final(out)

    check("缺 part 显式中止且不合并", missing_part)

    def bad_output_and_workers() -> None:
        nonempty = work / "error_nonempty_output"
        nonempty.mkdir()
        sentinel = nonempty / "keep.txt"
        sentinel.write_text("do-not-overwrite", encoding="utf-8")
        try:
            P.build_assignments(DATA, VIEW, nonempty, splits=("val",),
                                limit_per_split=1, workers=1, verbose=False)
        except FileExistsError:
            pass
        else:
            raise AssertionError("非空输出目录未被拒绝")
        assert sentinel.read_text(encoding="utf-8") == "do-not-overwrite"
        zero = work / "error_zero_workers"
        try:
            P.build_assignments(DATA, VIEW, zero, splits=("val",),
                                limit_per_split=1, workers=0, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError("workers=0 未被拒绝")
        assert not zero.exists(), "参数错误不应创建输出目录"

    check("非空输出与非法 worker 数显式拒绝", bad_output_and_workers)

    def bounded_memory_one_segment() -> None:
        """真实 train 单段1500链：父进程采样，段末子进程退出即完成硬释放。"""
        out = work / "memory_train_seg1500_w1"
        jobs, _ = P._prepare(DATA, VIEW, out, ("train",), 1500, 1,
                             segment_chains=1500)
        assert len(jobs) == 1
        job = jobs[0]
        assert (job["segment"], job["seg_start"], job["seg_end"]) == (0, 0, 1500)
        out.mkdir(parents=True)
        (out / "_parts").mkdir()
        proc = P.mp.get_context("spawn").Process(
            target=P._worker_entry, args=(job,), name="fingerprint-memory-seg0000")
        samples = []
        stop = threading.Event()

        def sampler():
            while not stop.is_set():
                samples.append((time.perf_counter(), _sampled_child_rss_mb(proc)))
                stop.wait(0.5)  # 比 MEM 的2秒更密；同一 Windows API，避免漏掉短峰。

        t0 = time.perf_counter()
        proc.start()
        thread = threading.Thread(target=sampler, daemon=True)
        thread.start()
        try:
            proc.join()
        finally:
            stop.set()
            thread.join()
        elapsed = time.perf_counter() - t0
        assert proc.exitcode == 0, f"内存段 worker 失败: exitcode={proc.exitcode}"
        post = _sampled_child_rss_mb(proc)  # joined + exitcode != None -> 已释放。
        proc.close()
        status = json.loads(Path(job["status_path"]).read_text(encoding="utf-8"))
        assert status["records"] == 1500
        alive_samples = [(t, rss) for t, rss in samples if rss > 0]
        assert alive_samples, "没有取得任何有效子进程 RSS 样本"
        peak = max(rss for _, rss in alive_samples)
        last_alive = alive_samples[-1][1]
        memory = {
            "split": "train", "segment_chains": 1500, "workers": 1,
            "selected_contexts": 1500, "segments": 1,
            "samples": len(alive_samples), "peak_rss_mb": round(peak, 3),
            "last_alive_sample_rss_mb": round(last_alive, 3),
            "post_segment_rss_mb": round(post, 3),
            "peak_limit_mb": 900, "post_segment_limit_mb": 250,
            "release_mechanism": "joined short-lived child; OS process exit, not gc assumption",
            "elapsed_sec": round(elapsed, 3),
        }
        shared["memory"] = memory
        (out / "memory_samples.json").write_text(json.dumps({
            "summary": memory,
            "samples": [{"elapsed_sec": round(t - t0, 3), "rss_mb": round(rss, 3)}
                        for t, rss in samples],
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        assert peak < 900, f"单段峰值 RSS {peak:.1f}MB 未达到 <900MB"
        assert post < 250, f"段结束进程退出后 RSS {post:.1f}MB 未达到 <250MB"

    check("train 单段1500链峰值<900MB且退出后<250MB", bounded_memory_one_segment)

    def source_unchanged() -> None:
        assert TV.data_fingerprint(DATA) == source_fp, "源 flower 数据内容发生变化"

    check("源数据内容 hash 未改变", source_unchanged)

    passed = sum(bool(c["ok"]) for c in checks)
    report = {
        "ok": passed == len(checks),
        "chains_compared": args.chains,
        "executions": ("serial once; parallel workers=1/2/4; workers=4 repeated; "
                       "workers=4 segment_chains=40; train one segment workers=1"),
        "comparison": "all assignment records and all serial manifest fields exactly equal",
        "memory": shared.get("memory"),
        "chemical_controls": "not repeated; owned by audit_p2_fingerprint.py",
        "checks": checks,
        "timings_sec": timings,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
        "work_root": str(work),
    }
    (work / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
