"""
Cross-process file locking utility.

Provides OS-level exclusive file locking that works across processes
(threading.Lock is per-process, insufficient for the worker/GUI split).

Windows: msvcrt.locking
POSIX:   fcntl.flock
Fallback: no-op (when neither is available, e.g. some受限 environments)
"""

import os
import sys
import contextlib
import logging

logger = logging.getLogger(__name__)

_HAS_WIN32 = sys.platform == "win32"
_HAS_FCNTL = False

if not _HAS_WIN32:
    try:
        import fcntl
        _HAS_FCNTL = True
    except ImportError:
        _HAS_FCNTL = False


def _acquire_exclusive(fd: int, blocking: bool) -> None:
    """Acquire an exclusive (write) lock on *fd*."""
    if _HAS_WIN32:
        import msvcrt
        if not blocking:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            # CPython implements msvcrt.locking(LK_LOCK) as a poll loop with
            # ~1000 ms Sleep() between attempts, so a "blocking" acquisition
            # can lag up to a full second after the lock frees. That wake
            # latency makes unlocked check-then-act patterns around this
            # lock clobber concurrently written data. Poll LK_NBLCK with a
            # short, growing backoff instead.
            import time as _time
            delay = 0.005
            while True:
                try:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    return
                except OSError:
                    _time.sleep(delay)
                    delay = min(delay * 2, 0.05)
    elif _HAS_FCNTL:
        import fcntl
        flags = fcntl.LOCK_EX
        if not blocking:
            flags |= fcntl.LOCK_NB
        fcntl.flock(fd, flags)


def _release_lock(fd: int) -> None:
    """Release any lock on *fd*."""
    if _HAS_WIN32:
        import msvcrt
        try:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError:
            pass
    elif _HAS_FCNTL:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def file_lock(path: str, blocking: bool = True):
    """Context manager that acquires an exclusive file lock on *path*.

    The file is created if it does not exist.  The lock is released when
    the context exits (or the file is closed, whichever comes first).

    Usage::

        with file_lock("/path/to/.lock"):
            data = read_file()
            write_file(data)

    If the platform has no file-locking API the context manager is a
    no-op — callers still work correctly, just without cross-process
    exclusion.
    """
    fd = None
    try:
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        _acquire_exclusive(fd, blocking)
        yield
    finally:
        if fd is not None:
            _release_lock(fd)
            os.close(fd)
