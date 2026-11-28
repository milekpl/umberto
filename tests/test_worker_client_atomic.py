"""R11: submit_job must be atomic — read, append, and write under a single
file-lock acquisition, with no unlocked check-then-act decisions.

Reproduces the historical clobber: a thread decides "jobs file missing →
create empty" OUTSIDE the lock, then performs the locked write ~1 s later
(msvcrt.locking wake latency); the stale empty write lands AFTER other
threads appended jobs and wipes them out.
"""
import contextlib
import json
import threading
import time
from pathlib import Path

import pytest

import src.utils.file_lock as fl
import src.worker.worker_client as wc


@pytest.fixture
def client_env(tmp_path, monkeypatch):
    monkeypatch.setattr(wc, "_JOBS_FILE", tmp_path / "indexing_jobs.json")
    monkeypatch.setattr(wc, "_STATUS_FILE", tmp_path / "worker_status.json")
    monkeypatch.setattr(wc, "_LOCK_FILE", tmp_path / ".worker.lock")
    monkeypatch.setattr(wc, "_DATA_DIR", tmp_path)
    return tmp_path


@contextlib.contextmanager
def _hold_lock_delay(client_env, delay=0.2, first_n=1):
    """Patch wc.file_lock so the first *first_n* acquisitions hold the lock
    an extra *delay* seconds. Returns (cleanup) — caller restores."""
    real_fl = fl.file_lock
    state = {"held": 0}
    sl = threading.Lock()

    @contextlib.contextmanager
    def delayed(path, blocking=True):
        with sl:
            state["held"] += 1
            mine = state["held"]
        with real_fl(path, blocking):
            if mine <= first_n:
                time.sleep(delay)
            yield

    wc.file_lock = delayed
    try:
        yield
    finally:
        wc.file_lock = real_fl


class TestSubmitJobAtomic:
    def test_concurrent_submissions_lose_no_jobs(self, client_env):
        """8 threads × 10 submissions → exactly 80 unique jobs."""
        n_threads, per_thread = 8, 10
        barrier = threading.Barrier(n_threads)
        errors = []

        def runner():
            try:
                barrier.wait()
                for _ in range(per_thread):
                    wc.submit_job("col", "/x")
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=runner) for _ in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        data = wc._read_jobs()
        jobs = data["jobs"]
        assert len(jobs) == n_threads * per_thread, (
            f"lost jobs: expected {n_threads * per_thread}, got {len(jobs)}"
        )
        assert len({j["job_id"] for j in jobs}) == len(jobs)

    def test_existing_jobs_survive_delayed_first_submission(self, client_env):
        """The clobber repro: thread B's first submit holds the lock 0.2 s.
        Thread A submits (fast) while B is still inside its ensure/read.
        B's stale 'file missing → empty' decision must not erase A's job.
        """
        def fast():
            wc.submit_job("col", "/a")

        def slow():
            with _hold_lock_delay(client_env, delay=0.2, first_n=1):
                wc.submit_job("col", "/b")

        # B grabs the delayed lock first, A runs concurrently.
        t_b = threading.Thread(target=slow)
        t_b.start()
        time.sleep(0.05)
        t_a = threading.Thread(target=fast)
        t_a.start()
        t_a.join()
        t_b.join()

        data = wc._read_jobs()
        jobs = data["jobs"]
        dirs = {j["input_dir"] for j in jobs}
        assert dirs == {"/a", "/b"}, (
            f"job clobbered: expected both /a and /b, got {sorted(dirs)}"
        )

    def test_cancel_current_job_is_atomic(self, client_env, monkeypatch):
        """cancel_current_job must read+modify+write in ONE lock section."""
        wc.submit_job("col", "/x")  # one pending job

        # Slow the read path inside the locked section: wrap file_lock so
        # the FIRST acquisition (the read) holds for 0.15 s; a concurrent
        # submit must not be clobbered by cancel's stale write.
        with _hold_lock_delay(client_env, delay=0.15, first_n=1):
            t_sub = threading.Thread(target=lambda: wc.submit_job("col", "/y"))
            t_sub.start()
            time.sleep(0.05)
            found = wc.cancel_current_job()
            t_sub.join()

        assert found
        data = wc._read_jobs()
        jobs = data["jobs"]
        # The cancelled job must be one of them, and /y must survive.
        assert any(j["input_dir"] == "/y" for j in jobs), "cancel clobbered concurrent submit"
        cancelled = [j for j in jobs if j["status"] == "cancelled"]
        assert len(cancelled) == 1


# ---------------------------------------------------------------------------
# get_queue: list queued jobs for the GUI worker panel (TDD)
# ---------------------------------------------------------------------------

class TestGetQueue:
    def _seed(self, tmp_path, monkeypatch):
        import src.worker.worker_client as wc
        jobs_file = tmp_path / "jobs.json"
        monkeypatch.setattr(wc, "_JOBS_FILE", jobs_file)
        wc._write_jobs({
            "version": 1,
            "jobs": [
                {"job_id": "a", "collection": "Zotero", "status": "pending",
                 "submitted_at": "2026-11-28T22:00:00"},
                {"job_id": "b", "collection": "Other", "status": "running",
                 "submitted_at": "2026-11-28T22:01:00"},
                {"job_id": "c", "collection": "Zotero", "status": "completed",
                 "submitted_at": "2026-11-28T22:02:00"},
            ],
        })

    def test_filters_by_collection_newest_first(self, tmp_path, monkeypatch):
        import src.worker.worker_client as wc
        self._seed(tmp_path, monkeypatch)
        q = wc.get_queue("Zotero")
        assert [j["job_id"] for j in q] == ["c", "a"]  # newest first

    def test_no_filter_returns_all(self, tmp_path, monkeypatch):
        import src.worker.worker_client as wc
        self._seed(tmp_path, monkeypatch)
        q = wc.get_queue()
        assert [j["job_id"] for j in q] == ["c", "b", "a"]

    def test_respects_limit(self, tmp_path, monkeypatch):
        import src.worker.worker_client as wc
        self._seed(tmp_path, monkeypatch)
        q = wc.get_queue(limit=2)
        assert [j["job_id"] for j in q] == ["c", "b"]
