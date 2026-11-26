"""
Tests for src/utils/file_lock.py — the cross-process lock primitive.

Key invariant: on Windows, a blocking waiter must be granted the lock
promptly (well under 1 second) once the holder releases it.

Historical bug: relying on msvcrt.locking(fd, LK_LOCK, 1) for blocking
acquisition — CPython implements that as a poll loop with ~1000 ms
Sleep() between attempts, so a waiter whose lock frees up in 50 ms
still waits up to ~1 s. With that wake latency, unlocked
"check-then-act" patterns around the lock (e.g. `_ensure_jobs_file`)
clobbered concurrently written data.
"""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.file_lock import file_lock  # noqa: E402


class TestBlockingLatency:
    def test_waiter_granted_promptly_after_release(self):
        """Holder holds for 50 ms; waiter must be granted in < 500 ms."""
        d = Path(tempfile.mkdtemp())
        lock_path = str(d / "t.lock")
        granted_after: list[float] = []
        barrier = threading.Barrier(2)

        def holder():
            barrier.wait()
            with file_lock(lock_path):
                time.sleep(0.05)

        def waiter():
            barrier.wait()
            time.sleep(0.01)  # let the holder grab the lock first
            t0 = time.monotonic()
            with file_lock(lock_path):
                granted_after.append(time.monotonic() - t0)

        a = threading.Thread(target=holder)
        b = threading.Thread(target=waiter)
        a.start(); b.start()
        a.join(); b.join()
        assert granted_after, "waiter never granted"
        assert granted_after[0] < 0.5, (
            f"waiter waited {granted_after[0]:.3f}s for a lock that freed "
            f"in ~0.05s — lock wake-up latency too coarse"
        )

    def test_eight_threads_lose_no_updates(self):
        """8 threads × 10 read-modify-write counter increments → 80."""
        d = Path(tempfile.mkdtemp())
        lock_path = str(d / "c.lock")
        data = d / "c.json"
        data.write_text('{"n": 0}')

        def runner():
            for _ in range(10):
                with file_lock(lock_path):
                    n = json.loads(data.read_text())["n"]
                    data.write_text('{"n": ' + str(n + 1) + '}')

        barrier = threading.Barrier(8)

        def r2():
            barrier.wait()
            runner()

        ts = [threading.Thread(target=r2) for _ in range(8)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert json.loads(data.read_text())["n"] == 80
