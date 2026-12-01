# -*- coding: utf-8 -*-
"""测量单个指纹 worker 在真实 train 片段上的内存增长曲线（Windows API + 采样线程）。"""
from __future__ import annotations
import ctypes
import ctypes.wintypes as wt
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mechgen.p2 import reaction_fingerprint_parallel as FP
from mechgen.p2 import training_view as TV

DATA = ROOT / "data" / "flower"
VIEW = TV.DEFAULT_ROOT
TMP = Path(r"D:\dsh vm工作区\.tmp")


class PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_k32 = ctypes.windll.kernel32
_k32.GetCurrentProcess.restype = wt.HANDLE
_k32.K32GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC), wt.DWORD]
_k32.K32GetProcessMemoryInfo.restype = wt.BOOL
_H = _k32.GetCurrentProcess()


def rss_mb():
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    if not _k32.K32GetProcessMemoryInfo(_H, ctypes.byref(pmc), pmc.cb):
        return -1.0
    return pmc.WorkingSetSize / 1e6


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    work = TMP / "fp_mem_measure"
    work.mkdir(parents=True, exist_ok=True)
    for p in work.glob("measure*"):
        p.unlink()
    part = work / "measure.jsonl.zst"
    job = {
        "parallel_version": FP.PARALLEL_VERSION,
        "split": "train", "segment": 0, "seg_start": 0, "seg_end": n,
        "worker_id": 0, "workers": 1,
        "limit_per_split": n,
        "context_path": str(VIEW / "train" / "contexts-train.jsonl.zst"),
        "context_records": 258984, "expected_selected": n,
        "part_path": str(part),
        "status_path": str(work / "measure.status.json"),
        "failure_path": str(work / "measure.failure.json"),
    }
    samples = []
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            samples.append((time.perf_counter(), rss_mb()))
            stop.wait(2.0)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    stats = FP._worker(job)
    dt = time.perf_counter() - t0
    stop.set()
    th.join()
    print(f"chains={stats['records']} elapsed={dt:.1f}s "
          f"cache_hits={stats['cache_hits']} canonical_calls={stats['canonical_calls']}")
    print("时间(s)  RSS(MB)")
    for t, m in samples:
        print(f"  {t-t0:6.1f}  {m:7.0f}")
    if samples:
        print(f"起始 {samples[0][1]:.0f}MB → 结束 {samples[-1][1]:.0f}MB，"
              f"峰值 {max(m for _, m in samples):.0f}MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
