"""Memory guard (2,048 MiB Windows Job Object) and Local\\MechGen793Heavy mutex.

Zero torch import. Gracefully degrades on non-Windows platforms with explicit status.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
from ctypes import wintypes as W
import os
import sys
import time

GiB = 1024**3
CAP = 2 * GiB
RESERVE = 4 * GiB
MUTEX_NAME = "Local\\MechGen793Heavy"

IS_WIN64 = (sys.platform == "win32" and C.sizeof(C.c_void_p) == 8)

if IS_WIN64:
    _kernel = C.WinDLL("kernel32", use_last_error=True)
    _size = C.c_size_t

    class _Basic(C.Structure):
        _fields_ = [
            ("user", C.c_int64), ("job", C.c_int64), ("flags", W.DWORD),
            ("minimum", _size), ("maximum", _size), ("active", W.DWORD),
            ("affinity", _size), ("priority", W.DWORD), ("scheduling", W.DWORD),
        ]

    class _Extended(C.Structure):
        _fields_ = [
            ("base", _Basic), ("io", C.c_uint64 * 6), ("limit", _size),
            ("job_limit", _size), ("peak", _size), ("peak_job", _size),
        ]

    def _api(name, result, *args):
        f = getattr(_kernel, name)
        f.restype = result
        f.argtypes = args
        return f

    def _check(ok):
        if not ok:
            raise C.WinError(C.get_last_error())
        return ok
else:
    _kernel = None

_job = None


def free() -> tuple[int, int] | None:
    if not IS_WIN64:
        return None
    values = (C.c_uint64 * 8)()
    values[0] = 64
    _check(_kernel.GlobalMemoryStatusEx(C.byref(values)))
    return int(values[2]), int(values[4])


def safe(minimum: int = RESERVE, timeout: float = 60.0) -> None:
    if not IS_WIN64:
        return
    end = time.monotonic() + timeout
    while min(free()) < minimum:
        if time.monotonic() >= end:
            raise MemoryError("Insufficient available physical/commit memory. Resume later.")
        print("Memory guard paused", flush=True)
        time.sleep(3)


def install() -> None:
    global _job
    if not IS_WIN64 or _job is not None:
        return
    safe(RESERVE + CAP, timeout=0)
    _job = _check(_api("CreateJobObjectW", W.HANDLE, C.c_void_p, W.LPCWSTR)(None, None))
    info = _Extended()
    info.base.flags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.limit = CAP
    _check(_api("SetInformationJobObject", W.BOOL, W.HANDLE, C.c_int, C.c_void_p, W.DWORD)(
        _job, 9, C.byref(info), C.sizeof(info)
    ))
    proc = _api("GetCurrentProcess", W.HANDLE)()
    _check(_api("AssignProcessToJobObject", W.BOOL, W.HANDLE, W.HANDLE)(_job, proc))
    checked = inspect()
    if checked.limit != CAP or not (checked.base.flags & 0x100):
        raise RuntimeError("Missing memory cap")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(key, "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def inspect():
    if not IS_WIN64 or _job is None:
        return None
    info = _Extended()
    _check(_api("QueryInformationJobObject", W.BOOL, W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p)(
        _job, 9, C.byref(info), C.sizeof(info), None
    ))
    return info


def status() -> dict:
    if not IS_WIN64:
        return dict(platform=sys.platform, enforced=False, note="Windows x64 Job Object guard unavailable")
    if _job is None:
        return dict(platform="win32-x64", enforced=False, note="install() not called")
    physical, commit = free()
    info = inspect()
    return dict(
        limit_MiB=int(info.limit >> 20),
        peak_commit_MiB=int(info.peak >> 20),
        available_MiB=int(physical >> 20),
        commit_available_MiB=int(commit >> 20),
    )


@contextmanager
def compute_slot(timeout_sec: float = 3600.0):
    """Only one heavy worker at a time on Windows. Released automatically on process exit."""
    if not IS_WIN64:
        yield
        return
    k = C.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = C.c_void_p
    k.CreateMutexW.argtypes = (C.c_void_p, C.c_int, C.c_wchar_p)
    k.CloseHandle.argtypes = (C.c_void_p,)
    end = time.monotonic() + timeout_sec
    notified = False
    while True:
        C.set_last_error(0)
        h = k.CreateMutexW(None, False, MUTEX_NAME)
        if not h:
            raise C.WinError(C.get_last_error())
        if C.get_last_error() != 183:  # ERROR_ALREADY_EXISTS
            break
        k.CloseHandle(h)
        if time.monotonic() >= end:
            raise SystemExit("BUSY for one hour. Resume this job once the other task finishes.")
        if not notified:
            print("Another MechGen worker holds the slot. Waiting without loading weights.", flush=True)
            notified = True
        time.sleep(5)
    try:
        safe()
        yield
    finally:
        k.CloseHandle(h)
