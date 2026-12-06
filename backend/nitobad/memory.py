"""Memory helpers: give cached GPU memory back, and explain out-of-memory errors.

On Windows every GPU allocation also counts against the "commit limit" (RAM + page file).
When the system drive is full the page file cannot grow, and the graphics driver reports
"out of memory" even though the card still has free memory.
"""

from __future__ import annotations

import ctypes
import gc
import os
import shutil
import sys
from pathlib import Path

from . import device

GB = 1024**3
# below these, the system (not the graphics card) is the likely culprit
LOW_COMMIT_GB = 4.0
LOW_DISK_GB = 5.0


def _torch():
    """PyTorch, when the engine has loaded it. It is not imported here: the job store uses
    these helpers and has to work (and be tested) without it, and as long as nothing has
    loaded it there is no memory of ours on the GPU."""
    return sys.modules.get("torch")


def free_gpu() -> None:
    """Give the memory PyTorch keeps in its cache back to the driver, so that an idle
    backend or the next stage does not run short."""
    gc.collect()
    if _torch() is not None:
        device.empty_cache()


def is_out_of_memory(exc: BaseException) -> bool:
    # torch.OutOfMemoryError is what CUDA and ROCm raise; the other back-ends (Apple,
    # Intel) raise a plain RuntimeError, recognised by its message below
    torch = _torch()
    if isinstance(exc, MemoryError) or (torch is not None and isinstance(exc, torch.OutOfMemoryError)):
        return True
    text = str(exc).lower()
    return any(s in text for s in ("out of memory", "not enough memory", "alloc_failed"))


def system_drive() -> Path:
    return Path(os.environ.get("SystemDrive", "C:") + "\\") if sys.platform == "win32" else Path("/")


def commit_free_gb() -> float | None:
    """Windows: how much more RAM + page file programs can still reserve."""
    if sys.platform != "win32":
        return None

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullAvailPageFile / GB


def memory_report() -> dict:
    """Facts shown with an out-of-memory error: free space on the system drive and, on
    Windows, free RAM + page file. `system` is true when they, not the graphics card, are
    the likely cause."""
    drive = system_drive()
    info: dict = {"drive": str(drive).rstrip("\\/") or "/"}
    try:
        info["disk_free_gb"] = round(shutil.disk_usage(drive).free / GB, 1)
    except OSError:
        info["disk_free_gb"] = None
    info["disk_low"] = info["disk_free_gb"] is not None and info["disk_free_gb"] < LOW_DISK_GB
    commit = commit_free_gb()
    info["commit_free_gb"] = None if commit is None else round(commit, 1)
    info["system"] = (commit is not None and commit < LOW_COMMIT_GB) or (sys.platform == "win32" and info["disk_low"])
    return info
