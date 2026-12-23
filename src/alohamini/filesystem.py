"""Shared file locking and directory fsync helpers for recording, training, and env sync."""

import errno
import os

if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [
            ("internal", ctypes.c_size_t),
            ("internal_high", ctypes.c_size_t),
            ("offset", wintypes.DWORD),
            ("offset_high", wintypes.DWORD),
            ("event", wintypes.HANDLE),
        ]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.LockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]
    _kernel.UnlockFileEx.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
        wintypes.DWORD, ctypes.POINTER(_Overlapped),
    ]

if os.name != "nt":
    import fcntl


def lock_file(stream, *, exclusive=True, blocking=False):
    """Lock an open file descriptor; the lock is released when the file is closed."""
    if os.name != "nt":
        flags = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(stream, flags if blocking else flags | fcntl.LOCK_NB)
        return

    handle = msvcrt.get_osfhandle(stream.fileno())
    flags = (0 if blocking else 0x01) | (0x02 if exclusive else 0)
    if _kernel.LockFileEx(handle, flags, 0, 1, 0, ctypes.byref(_Overlapped())):
        return
    error = ctypes.get_last_error()
    if error == 33:
        raise BlockingIOError(errno.EAGAIN, "File lock is already held")
    raise ctypes.WinError(error)


def unlock_file(stream):
    if os.name == "nt":
        handle = msvcrt.get_osfhandle(stream.fileno())
        if not _kernel.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(_Overlapped())):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    fcntl.flock(stream, fcntl.LOCK_UN)


def sync_directory(path):
    if os.name == "nt":
        # Windows file descriptors cannot open directories; callers still fsync written files.
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
