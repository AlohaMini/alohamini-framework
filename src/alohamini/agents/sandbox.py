"""Linux confinement for the disposable Python cell process only.

The kernel enforces filesystem access and a syscall allowlist. Python-level
guards provide readable errors for common mistakes in model-generated code.
"""

import builtins
import ctypes
import errno
import importlib
import os
import platform
import resource
import sys
from pathlib import Path

# Linux UAPI, <linux/landlock.h>. The two supported architectures share these IDs.
_CREATE, _ADD, _RESTRICT = 444, 445, 446
_VERSION = _PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
_WRITE_FILE, _READ_FILE, _READ_DIR = 1 << 1, 1 << 2, 1 << 3
_REMOVE_DIR, _REMOVE_FILE, _MAKE_DIR, _MAKE_REG = 1 << 4, 1 << 5, 1 << 7, 1 << 8
_TRUNCATE = 1 << 14


class _PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int)]


def _landlock(workspace):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def syscall(number, *args):
        result = libc.syscall(number, *args)
        if result < 0:
            error = ctypes.get_errno()
            raise OSError(error, f"Landlock syscall {number} failed ({os.strerror(error)})")
        return result

    abi = syscall(_CREATE, None, ctypes.c_size_t(0), _VERSION)
    if abi < 1:
        raise RuntimeError("Landlock is unavailable")
    # Handle all filesystem actions through the available ABI, including
    # cross-directory references, truncation and device ioctls when supported.
    bits = 13 + (abi >= 2) + (abi >= 3) + (abi >= 5)
    fs = ctypes.c_uint64((1 << bits) - 1)
    rules = syscall(_CREATE, ctypes.byref(fs), ctypes.c_size_t(ctypes.sizeof(fs)), 0)
    try:
        allowed = _WRITE_FILE | _READ_FILE | _READ_DIR | _REMOVE_DIR | _REMOVE_FILE
        allowed |= _MAKE_DIR | _MAKE_REG | _TRUNCATE
        directory = os.open(workspace, os.O_PATH | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            rule = _PathRule(allowed & fs.value, directory)
            syscall(_ADD, rules, _PATH_BENEATH, ctypes.byref(rule), 0)
        finally:
            os.close(directory)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "Cannot set no_new_privs")
        syscall(_RESTRICT, rules, 0)
    finally:
        os.close(rules)


# No sockets can be created or connected. The inherited controller socket is
# already connected. No process creation, execution, tracing or signal sending.
_SYSCALLS = """
read write readv writev pread64 pwrite64 close fstat newfstatat statx lseek
openat getdents64 mkdirat unlinkat getcwd readlinkat fcntl dup dup3
mmap mremap munmap mprotect madvise brk futex sched_yield sched_getaffinity
getpid getppid gettid getuid geteuid getgid getegid getrandom
rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack setitimer getitimer
clock_gettime clock_getres clock_nanosleep gettimeofday getrusage times
sendto recvfrom ppoll pselect6 restart_syscall exit exit_group
""".split()


def _seccomp(lib):
    # libseccomp resolves names for the native architecture and checks the
    # syscall ABI. A rule installation failure must abort before any code runs.
    deny = 0x00050000 | errno.EPERM
    allow = 0x7FFF0000
    sync_threads = 4
    lib.seccomp_init.argtypes = (ctypes.c_uint32,)
    lib.seccomp_init.restype = ctypes.c_void_p
    context = ctypes.c_void_p(lib.seccomp_init(deny))
    if not context:
        raise RuntimeError("libseccomp initialization failed")

    def check(code, operation):
        if code < 0:
            raise OSError(-code, f"libseccomp failed to {operation}")

    try:
        check(lib.seccomp_attr_set(context, sync_threads, 1), "enable thread synchronization")
        names = list(_SYSCALLS)
        if platform.machine() == "x86_64":
            names.extend(
                (
                    "poll",
                    "open",
                    "stat",
                    "lstat",
                    "readlink",
                    "mkdir",
                    "rmdir",
                    "unlink",
                    "nanosleep",
                )
            )
        for name in names:
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number == -1:
                raise RuntimeError(f"Unknown syscall {name}")
            check(lib.seccomp_rule_add(context, allow, number, 0), f"allow {name}")
        check(lib.seccomp_load(context), "load restrictions")
    finally:
        lib.seccomp_release(context)


_MODULES = frozenset(
    """abc bisect cmath collections colorsys contextlib copy cv2 dataclasses datetime decimal
    enum fractions functools heapq itertools json math numbers numpy operator pprint random re
    statistics string textwrap time typing""".split()
)


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.partition(".")[0] not in _MODULES:
        raise ImportError(f"Module {name!r} is unavailable in cells")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _open(file, mode="r", *args, **kwargs):
    if isinstance(file, int) or not Path(file).resolve().is_relative_to(Path.cwd()):
        raise PermissionError("Cells can only open files in the session workspace")
    return builtins.open(file, mode, *args, **kwargs)


def confine():
    """Prepare approved imports and restrict this worker before the first cell."""
    if sys.platform != "linux" or platform.machine() not in ("aarch64", "x86_64"):
        raise RuntimeError("Python cells require Linux on x86-64 or AArch64")
    for name in _MODULES:
        importlib.import_module(name)
    import cv2
    import numpy.fft  # noqa: F401
    import numpy.linalg  # noqa: F401
    import numpy.ma  # noqa: F401
    import numpy.polynomial  # noqa: F401
    import numpy.random  # noqa: F401

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    lib = ctypes.CDLL("libseccomp.so.2")
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("Cell worker must start single-threaded")

    for limit, cap in (
        (resource.RLIMIT_FSIZE, 1 << 20),
        (resource.RLIMIT_AS, 2 << 30),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_CORE, 0),
    ):
        hard = resource.getrlimit(limit)[1]
        value = cap if hard == resource.RLIM_INFINITY else min(hard, cap)
        resource.setrlimit(limit, (value, value))
    _landlock(Path.cwd())
    _seccomp(lib)
    scope = vars(builtins).copy()
    for key in ("exit", "quit", "breakpoint", "input", "help", "copyright", "credits", "license"):
        scope.pop(key, None)
    scope.update(__import__=_import, open=_open)
    return scope
