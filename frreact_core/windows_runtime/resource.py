"""Process peak resident memory for native Windows solver diagnostics."""
import ctypes
from ctypes import wintypes
from typing import NamedTuple

RUSAGE_SELF = 0


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _Usage(NamedTuple):
    ru_maxrss: int


def getrusage(who):
    """Report the peak working set in KiB, the unit used by Linux workers."""
    if who != RUSAGE_SELF:
        raise ValueError("Only the current process is supported")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    query = kernel32.K32GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
    query.restype = wintypes.BOOL
    counters = _MemoryCounters()
    if not query(kernel32.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters)):
        raise ctypes.WinError(ctypes.get_last_error())
    return _Usage(counters.PeakWorkingSetSize // 1024)
