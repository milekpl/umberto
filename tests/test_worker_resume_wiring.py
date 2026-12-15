"""R10: worker auto-resume must use per-collection checkpoint dirs and
pass the job's input_dir into durable indexing so the resume gate in
``resolve_resume`` can match it.

These are wiring tests: they construct ``IndexingWorker`` against
monkeypatched temp paths and stubs, so no real Qdrant/torch is needed.
"""
import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.worker.indexing_worker as iw
from src.models.checkpoint import IndexingCheckpoint, IndexingStats
from src.services.checkpoint_manager import CheckpointManager


def _seed_checkpoint(base_data_dir, collection, input_dir, files, idx=0):
    """Persist an in-progress checkpoint under <base>/checkpoints/<collection>."""
    d = base_data_dir / "checkpoints" / collection
    d.mkdir(parents=True, exist_ok=True)
    cp = IndexingCheckpoint(
        run_id="r1",
        status="in_progress",
        input_dir=input_dir,
        files_to_index=files,
        current_file_index=idx,
    )
    CheckpointManager(checkpoint_dir=str(d)).save_checkpoint(cp)


def _make_worker(tmp_path, monkeypatch):
    """Build an IndexingWorker against temp paths + stubbed collection manager."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(iw, "_DATA_DIR", data_dir)
    monkeypatch.setattr(iw, "_JOBS_FILE", tmp_path / "jobs.json")
    monkeypatch.setattr(iw, "_STATUS_FILE", tmp_path / "status.json")
    monkeypatch.setattr(iw, "_LOCK_FILE", tmp_path / ".worker.lock")
    fake_mgr = MagicMock()
    fake_mgr.get_collections.return_value = [
        SimpleNamespace(name="col1", source_folders=["/src"])
    ]
    fake_mgr.get_collection.return_value = None
    monkeypatch.setattr(iw, "CollectionManager", lambda: fake_mgr)
    return iw.IndexingWorker(), data_dir


class TestWorkerCheckpointDirs:
    def test_collection_checkpoint_dir_is_per_collection(self, tmp_path, monkeypatch):
        monkeypatch.setattr(iw, "_DATA_DIR", tmp_path / "data")
        p = iw.collection_checkpoint_dir("col1")
        assert p.replace("\\", "/").endswith("data/checkpoints/col1")

    def test_on_startup_uses_per_collection_dir(self, tmp_path, monkeypatch):
        worker, data_dir = _make_worker(tmp_path, monkeypatch)
        queued = []
        worker._queue.prepend_job = lambda job: queued.append(job)
        _seed_checkpoint(data_dir, "col1", "/src", ["a.txt", "b.txt"], idx=0)
        # New crash-recovery semantics: auto-resume only when the worker
        # died mid-job, i.e. a job is still marked 'running' in the queue.
        (tmp_path / "jobs.json").write_text(
            '{"version": 1, "jobs": [{"job_id": "dead", "collection": "col1",'
            ' "input_dir": "/src", "options": {}, "submitted_at": "now",'
            ' "status": "running", "completed_at": null}]}',
            encoding="utf-8",
        )
        worker._on_startup()
        assert len(queued) == 1
        assert queued[0].collection == "col1"
        assert queued[0].input_dir == "/src"
        assert queued[0].options.get("resume") is True

    def test_on_startup_ignores_legacy_shared_dir(self, tmp_path, monkeypatch):
        """A checkpoint in the old shared <data>/checkpoints/ dir must not
        be picked up as belonging to a collection."""
        worker, data_dir = _make_worker(tmp_path, monkeypatch)
        queued = []
        worker._queue.prepend_job = lambda job: queued.append(job)
        legacy_dir = data_dir / "checkpoints"
        legacy_dir.mkdir(parents=True, exist_ok=True)
        cp = IndexingCheckpoint(
            run_id="legacy", status="in_progress",
            input_dir="/src", files_to_index=["a.txt"],
        )
        CheckpointManager(checkpoint_dir=str(legacy_dir)).save_checkpoint(cp)
        worker._on_startup()
        assert queued == []


class TestProcessJobInputDir:
    def _run(self, tmp_path, monkeypatch, job_input_dir, seeded_input_dir=None, files=("a.txt",)):
        worker, _ = _make_worker(tmp_path, monkeypatch)
        fake_service = MagicMock()
        if seeded_input_dir is not None:
            ckpt = IndexingCheckpoint(
                run_id="r1", status="in_progress",
                input_dir=seeded_input_dir,
                files_to_index=list(files),
            )
            fake_service.load_checkpoint.return_value = ckpt
        else:
            fake_service.load_checkpoint.return_value = None
        fake_service.get_indexed_files_fast.return_value = []
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            total_files=0, successful_files=0, failed_files=0,
            errors=[], success=True,
        )
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)
        job = iw.IndexingJob(
            job_id="j1",
            collection="col1",
            input_dir=job_input_dir,
            options={"new_only": False, "resume": True, "batch_size": 50},
            submitted_at="now",
            status="pending",
        )
        worker._process_job(job)
        assert fake_service.index_documents_durable.called
        return fake_service.index_documents_durable.call_args

    def test_job_input_dir_forwarded(self, tmp_path, monkeypatch):
        call = self._run(tmp_path, monkeypatch, job_input_dir="/src/x")
        assert call.kwargs.get("input_dir") == "/src/x"

    def test_auto_resume_uses_checkpoint_own_input_dir(self, tmp_path, monkeypatch):
        """An auto-resume job has no directory of its own; it resumes the
        checkpoint it was created for, so the checkpoint's own input_dir is
        passed (matching gate semantics, not a silent fresh run)."""
        call = self._run(
            tmp_path, monkeypatch,
            job_input_dir="",
            seeded_input_dir="/old/papers",
        )
        assert call.kwargs.get("input_dir") == "/old/papers"


class TestNewOnlySkipsStaleResume:
    """'New only' must win over checkpoint resume: the new-or-changed file
    list (derived from the sidecar) already contains everything that is not
    indexed yet, so resuming a stale in-progress checkpoint's old full
    file list would silently re-index the whole library."""

    def test_new_only_job_does_not_resume_stale_checkpoint(self, tmp_path, monkeypatch):
        worker, _ = _make_worker(tmp_path, monkeypatch)
        src_dir = tmp_path / "srcdocs"
        src_dir.mkdir()
        fake_service = MagicMock()
        ckpt = IndexingCheckpoint(
            run_id="r1", status="in_progress",
            input_dir=str(src_dir),
            files_to_index=["a.txt", "b.txt", "c.txt"],
            current_file_index=1,
        )
        fake_service.load_checkpoint.return_value = ckpt
        fake_service.get_new_or_changed_files.return_value = ["new.txt"]
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            total_files=0, successful_files=0, failed_files=0,
            errors=[], success=True,
        )
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)
        job = iw.IndexingJob(
            job_id="j1", collection="col1",
            input_dir=str(src_dir),
            options={"new_only": True, "resume": True, "batch_size": 50},
            submitted_at="now", status="pending",
        )
        worker._process_job(job)
        call = fake_service.index_documents_durable.call_args
        # The filtered new-or-changed list is indexed, NOT the checkpoint's
        # stale remaining files (b.txt, c.txt), and resume is off.
        assert call.args[0] == ["new.txt"]
        assert call.kwargs.get("resume") is False

    def test_full_run_still_resumes(self, tmp_path, monkeypatch):
        """new_only=False + resume=True keeps resuming the checkpoint."""
        worker, _ = _make_worker(tmp_path, monkeypatch)
        src_dir = tmp_path / "srcdocs"
        src_dir.mkdir()
        fake_service = MagicMock()
        fake_service.load_checkpoint.return_value = None
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            total_files=0, successful_files=0, failed_files=0,
            errors=[], success=True,
        )
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)
        job = iw.IndexingJob(
            job_id="j1", collection="col1",
            input_dir=str(src_dir),
            options={"new_only": False, "resume": True, "batch_size": 50},
            submitted_at="now", status="pending",
        )
        worker._process_job(job)
        call = fake_service.index_documents_durable.call_args
        assert call.kwargs.get("resume") is True


class TestAutoResumeOnlyCrashRecovery:
    """Auto-resume must only fire when the worker died MID-JOB (a job is
    still marked 'running'). An in-progress checkpoint with no running
    job is stale residue and must NOT be resurrected — otherwise a single
    unwanted full run keeps re-indexing the whole library for days
    (Zotero incident, Nov 2026)."""

    def _seed_queue(self, tmp_path, jobs):
        import json
        p = tmp_path / "jobs.json"
        p.write_text(json.dumps({"version": 1, "jobs": jobs}), encoding="utf-8")
        return p

    def _read_queue(self, tmp_path):
        import json
        return json.loads((tmp_path / "jobs.json").read_text(encoding="utf-8"))["jobs"]

    def _running_job(self, collection="col1"):
        return {
            "job_id": "dead-run", "collection": collection,
            "input_dir": "/src", "options": {"new_only": False, "resume": True},
            "submitted_at": "now", "status": "running", "completed_at": None,
        }

    def test_stale_checkpoint_without_running_job_is_not_resumed(self, tmp_path, monkeypatch):
        worker, data_dir = _make_worker(tmp_path, monkeypatch)
        _seed_checkpoint(data_dir, "col1", "/src", ["a.txt", "b.txt"], idx=0)
        self._seed_queue(tmp_path, [])  # no running job — worker was simply idle
        worker._on_startup()
        jobs = self._read_queue(tmp_path)
        assert jobs == [], f"no auto-resume expected, got: {[j['job_id'] for j in jobs]}"

    def test_running_job_triggers_auto_resume(self, tmp_path, monkeypatch):
        worker, data_dir = _make_worker(tmp_path, monkeypatch)
        _seed_checkpoint(data_dir, "col1", "/src", ["a.txt", "b.txt"], idx=0)
        self._seed_queue(tmp_path, [self._running_job()])  # worker died mid-job
        worker._on_startup()
        jobs = self._read_queue(tmp_path)
        auto = [j for j in jobs if j["job_id"] != "dead-run" and j["status"] == "pending"]
        assert len(auto) == 1
        assert auto[0]["collection"] == "col1"
        assert auto[0]["options"].get("resume") is True


class TestWorkerAutoPrune:
    """WP6: orphan pruning runs only after FULL jobs. prune_orphans()
    scrolls the whole collection, which dominated incremental runs; the
    new-only flow rarely removes pointers, and manual prune stays available
    (Collections tab / CLI). Dead pointers from incremental runs are cleaned
    by the next full job or a manual prune."""

    def test_full_job_triggers_prune(self, tmp_path, monkeypatch):
        worker, _ = _make_worker(tmp_path, monkeypatch)
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("hello world")

        fake_service = MagicMock()
        fake_service.get_new_or_changed_files.side_effect = lambda files: files
        fake_service.load_checkpoint.return_value = None
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            successful_files=1, total_files=1, failed_files=0,
        )
        fake_service.prune_orphans.return_value = {
            "checked": 2, "missing": 1, "duplicate_of_live": 1, "gone": 0,
            "deleted": 1, "failed": 0, "dry_run": False, "errors": [],
        }
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)

        job = iw.IndexingJob(
            job_id="j-prune", collection="col1", input_dir=str(src),
            options={"new_only": False}, submitted_at="now", status="pending",
        )
        worker._process_job(job)

        fake_service.index_documents_durable.assert_called_once()
        fake_service.prune_orphans.assert_called_once()

    def test_new_only_job_skips_prune(self, tmp_path, monkeypatch):
        """WP6: incremental (new_only) jobs must NOT pay the full-corpus
        prune scroll after every run."""
        worker, _ = _make_worker(tmp_path, monkeypatch)
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("hello world")

        fake_service = MagicMock()
        fake_service.get_new_or_changed_files.side_effect = lambda files: files
        fake_service.load_checkpoint.return_value = None
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            successful_files=1, total_files=1, failed_files=0,
        )
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)

        job = iw.IndexingJob(
            job_id="j-no-prune", collection="col1", input_dir=str(src),
            options={"new_only": True}, submitted_at="now", status="pending",
        )
        worker._process_job(job)

        fake_service.index_documents_durable.assert_called_once()
        fake_service.prune_orphans.assert_not_called()

    def test_prune_failure_does_not_fail_the_job(self, tmp_path, monkeypatch):
        worker, _ = _make_worker(tmp_path, monkeypatch)
        src = tmp_path / "src"
        src.mkdir()
        (src / "a.txt").write_text("hello world")

        fake_service = MagicMock()
        fake_service.get_new_or_changed_files.side_effect = lambda files: files
        fake_service.load_checkpoint.return_value = None
        fake_service.index_documents_durable.return_value = SimpleNamespace(
            successful_files=1, total_files=1, failed_files=0,
        )
        fake_service.prune_orphans.side_effect = RuntimeError("qdrant gone")
        monkeypatch.setattr(iw, "UnifiedIndexService", lambda config: fake_service)

        job = iw.IndexingJob(
            job_id="j-prune-fail", collection="col1", input_dir=str(src),
            options={"new_only": False}, submitted_at="now", status="pending",
        )
        worker._queue.enqueue(job)
        worker._process_job(job)  # must not raise

        data = worker._queue._read()
        jobs = {j["job_id"]: j for j in data["jobs"]}
        # Job finished with indexing success despite the prune error.
        assert jobs["j-prune-fail"]["status"] == "completed"
