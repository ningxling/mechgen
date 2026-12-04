# -*- coding: utf-8 -*-
"""有界内存的Lite-0 cache选择器：与原_select_records同语义，但不保留cache记录。"""
from __future__ import annotations
import ctypes, hashlib, sys
from ctypes import wintypes
from typing import Any, Callable, Dict
from mechgen.p3.precompute import read_cache


def process_memory(limit_gb=8.0):
    """Windows当前进程实际工作集；测不到就报错，禁止谎称内存已审计。"""
    if sys.platform != "win32":
        raise RuntimeError("当前内存保护仅支持Windows，不能无保护地运行全量val")
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    info = PMC()
    info.cb = ctypes.sizeof(info)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    handle = get_process()
    get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
    get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    get_memory.restype = wintypes.BOOL
    ok = get_memory(handle, ctypes.byref(info), info.cb)
    if not ok:
        raise RuntimeError(f"GetProcessMemoryInfo失败；没有内存测量不允许启动全量val: {ctypes.WinError()}")
    snap = {"working_set_mb": info.WorkingSetSize / 1048576,
            "peak_working_set_mb": info.PeakWorkingSetSize / 1048576}
    if snap["peak_working_set_mb"] >= limit_gb * 1024:
        raise MemoryError(f"进程内存超过保护线{limit_gb}GB: {snap}（预算低于用户要求10GB）")
    return snap


def select_records(cache, cache_size: int, limit: int, stride: int, start: int,
                   limit_gb: float = 8.0, audit_every: int = 32,
                   on_progress: Callable[[Dict[str, Any]], None] | None = None):
    """返回惰性 iterator（每条最多保留当前选中记录）和与旧selector相同的metadata。"""
    if audit_every <= 0:
        raise ValueError("audit_every必须>0")
    grid_n = (cache_size - start + stride - 1) // stride
    if limit > grid_n:
        raise ValueError(f"limit={limit} 超过 stride 网格 {grid_n}")
    if limit == 1:
        positions = [0]
    else:
        positions = [round(i * (grid_n - 1) / (limit - 1)) for i in range(limit)]
    assert len(positions) == len(set(positions)) == limit
    selected_indices = [start + p * stride for p in positions]
    wanted = set(selected_indices)
    info = {"cache_steps_verified": cache_size, "stride": stride, "start": start,
            "stride_grid_n": grid_n, "n": limit,
            "selection": "inclusive round-linspace over full stride grid",
            "grid_positions": positions,
            "cache_indices_sha256": hashlib.sha256(
                ",".join(str(x) for x in selected_indices).encode("ascii")).hexdigest()}

    def iterator():
        total = 0
        produced = 0
        seen = set()
        for i, rec in enumerate(read_cache(cache)):
            total += 1
            if total % audit_every == 0:
                snap = process_memory(limit_gb)
                if on_progress:
                    on_progress({"cache_read": total, "produced": produced, "memory": snap})
            if i not in wanted:
                continue
            if i in seen:
                raise AssertionError(f"重复cache index {i}")
            seen.add(i)
            produced += 1
            yield i, rec
            if produced % audit_every == 0:
                snap = process_memory(limit_gb)
                if on_progress:
                    on_progress({"cache_read": total, "produced": produced, "memory": snap})
        if total != cache_size:
            raise AssertionError(f"缓存实际 {total} 步，预期 {cache_size}；拒绝悄悄改样本")
        if produced != limit or seen != wanted:
            raise AssertionError(f"选择缺步/重复: {produced}/{limit}")
        process_memory(limit_gb)
    return iterator(), info
