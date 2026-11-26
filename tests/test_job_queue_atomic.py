"""
R12: JobQueue mutations must be atomic across PROCESSES, and PidLock
acquisition must be TOCTOU-safe.

The queue file is shared between the worker process and the client
(GUI) process. Each mutation must therefore do read+modify+write inside
ONE file-lock acquisition; a separate lock section per step lets a
concurrent submit_job land in the gap and get clobbered by the stale
write (same bug class as R11).
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.utils.file_lock as fl  # noqa: E402
from src.worker.indexing_worker import JobQueue, PidLock, IndexingJob  # noqa: E402


class TestJobQueueAtomic:
    def test_enqueue_survives_concurrent_external_writer(self, tmp_path):
        """A worker_client-style external RMW (own lock section) must not be
        clobbered by a JobQueue.enqueue whose read happened earlier."""
        qf = tmp_path / "indexing_jobs.json"
        q = JobQueue(qf)

        # Widen the window between enqueue's read and write:
        real_atomic_write = q._atomic_write

        def slow_write(data):
            time.sleep(0.2)  # while this sleeps, the external writer lands
            real_atomic_write(data)

        q._atomic_write = slow_write

        def external_writer():
            # exactly what worker_client.submit_job does: one locked RMW
            lock_path = str(qf.with_suffix(".lock"))
            with fl.file_lock(lock_path):
                try:
                    with open(qf, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except (FileNotFoundError, json.JSONDecodeError, OSError):
                    data = {"version": 1, "jobs": []}
                data["jobs"].append({"job_id": "external-1", "status": "pending"})
                tmp = qf.with_suffix(".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                os.replace(tmp, qf)

        t = threading.Thread(target=external_writer)
        te = threading.Thread(
            target=lambda: q.enqueue(IndexingJob(
                job_id="worker-1", collection="col", input_dir="/x",
                options={}, submitted_at="now", status="pending"))
        )
        # enqueue reads the (empty) file, appends, then sleeps inside its
        # (slow) write path — the external writer must land IN that gap,
        # after enqueue's read and before enqueue's write.
        te.start()
        time.sleep(0.05)  # enqueue is now parked between read and write
        t.start()
        t.join()
        te.join()

        with fl.file_lock(str(qf.with_suffix(".lock"))):
            jobs = json.load(open(qf))["jobs"]
        ids = {j["job_id"] for j in jobs}
        assert {"worker-1", "external-1"} <= ids, (
            f"cross-process clobber: expected both jobs, got {sorted(ids)}"
        )


class TestPidLock:
    def _dead_pid(self) -> int:
        # A PID that is (with overwhelming probability) not alive.
        return 2147480000 + int(time.time() * 1000) % 1000

    def test_acquire_refuses_live_holder(self, tmp_path):
        lockf = tmp_path / ".worker.lock"
        # Spawn a stand-in "worker": a script whose filename contains
        # indexing_worker so the cmdline liveness check accepts it.
        script = tmp_path / "indexing_worker_standin.py"
        script.write_text("import time\ntime.sleep(30)\n")
        proc = subprocess.Popen([sys.executable, str(script)])
        try:
            lockf.write_text(str(proc.pid))
            pl = PidLock(lockf)
            assert pl.acquire() is False
            # and it must not have overwritten the holder's pid
            assert int(lockf.read_text().strip()) == proc.pid
        finally:
            proc.kill()
            proc.wait()

    def test_acquire_reclaims_stale_pid(self, tmp_path):
        lockf = tmp_path / ".worker.lock"
        lockf.write_text(str(self._dead_pid()))
        pl = PidLock(lockf)
        assert pl.acquire() is True
        assert int(lockf.read_text().strip()) == os.getpid()

    def test_acquire_reclaims_empty_placeholder(self, tmp_path):
        """Empty file = crash between O_EXCL create and pid write.
        Must be reclaimed, never clobbered into a live holder."""
        lockf = tmp_path / ".worker.lock"
        lockf.write_text("")
        pl = PidLock(lockf)
        assert pl.acquire() is True
        assert int(lockf.read_text().strip()) == os.getpid()

    def test_acquire_reacquires_own_pid(self, tmp_path):
        lockf = tmp_path / ".worker.lock"
        lockf.write_text(str(os.getpid()))
        pl = PidLock(lockf)
        assert pl.acquire() is True
