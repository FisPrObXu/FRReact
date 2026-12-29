"""Windows implementation of the advisory lock operations FRReact uses.

Only the Windows runtime adds this directory to its module path. Reserve the
first byte of each dedicated lock file, even when it is empty. This also
coordinates with the project store's msvcrt lock without touching file data.
"""
import ctypes
from ctypes import wintypes
import errno
import msvcrt

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8
_FAIL_IMMEDIATELY = 1
_EXCLUSIVE_LOCK = 2
_ERROR_LOCK_VIOLATION = 33


class _Overlapped(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t),
        ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_lock = _kernel32.LockFileEx
_unlock = _kernel32.UnlockFileEx
_unlock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                    wintypes.DWORD, ctypes.POINTER(_Overlapped)]
_lock.argtypes = [wintypes.HANDLE, wintypes.DWORD, *_unlock.argtypes[1:]]
_lock.restype = _unlock.restype = wintypes.BOOL


def flock(file, operation):
    """Keep the lock until explicit release or handle close, including crashes."""
    handle = msvcrt.get_osfhandle(file if isinstance(file, int) else file.fileno())
    offset = _Overlapped()
    if operation == LOCK_UN:
        ok = _unlock(handle, 0, 1, 0, ctypes.byref(offset))
    elif operation & ~LOCK_NB in (LOCK_SH, LOCK_EX):
        flags = _EXCLUSIVE_LOCK if operation & LOCK_EX else 0
        if operation & LOCK_NB:
            flags |= _FAIL_IMMEDIATELY
        ok = _lock(handle, flags, 0, 1, 0, ctypes.byref(offset))
    else:
        raise ValueError("Unsupported lock operation")
    if not ok:
        error = ctypes.get_last_error()
        if error == _ERROR_LOCK_VIOLATION and operation & LOCK_NB:
            raise BlockingIOError(errno.EWOULDBLOCK, "File is locked")
        raise ctypes.WinError(error)
