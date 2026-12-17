"""
Cross-process file locking utility.

Provides OS-level exclusive file locking that works across processes
(threading.Lock is per-process, insufficient for the worker/GUI split).

Windows: msvcrt.locking
POSIX:   fcntl.flock
Fallback: no-op (when neither is available, e.g. some restricted environments)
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


def remove_lock_file_if_free(path, logger=None) -> bool:
    """Delete the lock file at *path* only if no other context holds it.

    Probe-then-delete: try-acquire the lock non-blocking (platform-correct
    via file_lock — msvcrt on Windows, flock on POSIX); unlink only after
    the probe lock is released. (Windows refuses to delete a file whose
    handle is still open, so the unlink cannot happen inside the probe.)
    The probe/unlink race window is negligible: a concurrent holder that
    re-locks in between makes our unlink fail with FileNotFoundError,
    which is swallowed — never worse than the old unconditional delete.

    Replaces two broken patterns (WP7, 2026-12):
    - unconditional unlink at service close → raced with a live worker;
    - fcntl-only probe → ImportError on Windows, lock never cleaned up.

    Returns True if the file was deleted, False if it was missing or held.
    """
    if not os.path.exists(path):
        return False
    try:
        with file_lock(path, blocking=False):
            pass  # acquired → nobody else holds it; released on exit
    except OSError:
        if logger is not None:
            logger.warning("Lock file %s is held by another process — keeping it", path)
        return False
    try:
        os.unlink(path)
        return True
    except OSError:
        return False
