"""
Fast unit tests: UnifiedIndexService.index_documents_durable must honor
CheckpointConfig.checkpoint_dir.

Root cause (CODE_REVIEW M3 / R10): durable indexing called
``self.load_checkpoint()`` / ``self.save_checkpoint()``, which are bound to
the service-level checkpoint directory (canonical
``CHECKPOINTS_DIR/<collection>``) and silently ignored the
``checkpoint_config.checkpoint_dir`` the caller passed in.

These tests use a fake service (no model, no Qdrant, no Tantivy) and a
monkeypatched canonical dir so they run in milliseconds.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.models.checkpoint import CheckpointConfig, IndexingCheckpoint, IndexingStats
from src.services import index_service as index_service_module
from src.services.checkpoint_manager import CheckpointManager

from conftest import make_fake_index_service


@pytest.fixture
def durable_env(tmp_path, monkeypatch):
    """Fake service wired for durable indexing with an isolated canonical dir."""
    canonical = tmp_path / "canonical_checkpoints"
    monkeypatch.setattr(index_service_module, "_CHECKPOINTS_DIR", canonical)

    service = make_fake_index_service()
    service.config.skip_embedding = True
    service._get_indexed_files = lambda: set()
    service._save_metadata = lambda files=None, **kw: None
    service.sync_tantivy = lambda: None

    processed: list = []

    def fake_process(file_path):
        processed.append(file_path)
        return SimpleNamespace(
            success=True,
            doc_id=f"doc-{len(processed)}",
            file_path=file_path,
            title="title",
            chunk_count=1,
            error=None,
        )

    service._process_single_document = fake_process
    # Durable indexing now runs files through the batched path in groups;
    # delegate to the per-file fake so these tests stay focused on
    # checkpoint-directory behavior.
    service._index_documents_batched = lambda paths, progress_callback=None: [
        fake_process(fp) for fp in paths
    ]
    return service, processed, tmp_path


def _config(tmp_path, **kw) -> CheckpointConfig:
    kw.setdefault("error_log_path", str(tmp_path / "logs"))
    kw.setdefault("sync_tantivy", False)
    return CheckpointConfig(**kw)


def test_durable_saves_checkpoint_to_configured_dir(durable_env):
    service, processed, tmp_path = durable_env
    ckpt_dir = str(tmp_path / "ckpt")

    result = service.index_documents_durable(
        file_paths=["a.txt", "b.txt"],
        checkpoint_config=_config(tmp_path, checkpoint_dir=ckpt_dir),
        input_dir=str(tmp_path / "papers"),
    )

    assert result.successful_files == 2
    assert processed == ["a.txt", "b.txt"]
    assert (Path(ckpt_dir) / "active_checkpoint.json").exists()


def test_durable_resumes_from_configured_dir(durable_env):
    service, processed, tmp_path = durable_env
    ckpt_dir = str(tmp_path / "ckpt")

    # Simulate an interrupted run: 1 of 2 files done, checkpoint in the
    # configured dir.
    cm = CheckpointManager(checkpoint_dir=ckpt_dir)
    cm.save_checkpoint(IndexingCheckpoint(
        run_id="r1",
        status="in_progress",
        input_dir=str(tmp_path / "papers"),
        files_to_index=["a.txt", "b.txt"],
        current_file_index=1,
        stats=IndexingStats(processed_files=1, successful_files=1),
    ))

    result = service.index_documents_durable(
        file_paths=["a.txt", "b.txt"],
        checkpoint_config=_config(tmp_path, checkpoint_dir=ckpt_dir),
        input_dir=str(tmp_path / "papers"),
    )

    # Resume must skip the already-processed file.
    assert processed == ["b.txt"]
    assert result.successful_files == 2
    loaded = cm.load_checkpoint()
    assert loaded.status == "completed"
    assert loaded.current_file_index == 2


def test_durable_default_uses_per_collection_canonical_dir(durable_env):
    """Without an explicit checkpoint_dir, durable must use the service
    default (canonical CHECKPOINTS_DIR/<collection>), matching the
    service-level save/load/clear methods."""
    service, processed, tmp_path = durable_env

    result = service.index_documents_durable(
        file_paths=["a.txt"],
        checkpoint_config=_config(tmp_path),
        input_dir=str(tmp_path / "papers"),
    )

    assert result.successful_files == 1
    expected = tmp_path / "canonical_checkpoints" / service.config.collection_name / "active_checkpoint.json"
    assert expected.exists()


def test_durable_resume_false_starts_fresh_despite_matching_checkpoint(durable_env):
    """resume=False must ignore a matching in-progress checkpoint: the
    caller's file list wins (e.g. a new-only run whose filtered list
    already contains everything not indexed)."""
    service, processed, tmp_path = durable_env
    ckpt_dir = str(tmp_path / "ckpt")
    cm = CheckpointManager(checkpoint_dir=ckpt_dir)
    cm.save_checkpoint(IndexingCheckpoint(
        run_id="stale",
        status="in_progress",
        input_dir=str(tmp_path / "papers"),
        files_to_index=["old1.txt", "old2.txt"],
        current_file_index=0,
        stats=IndexingStats(processed_files=0, successful_files=0),
    ))

    result = service.index_documents_durable(
        file_paths=["fresh1.txt"],
        checkpoint_config=_config(tmp_path, checkpoint_dir=ckpt_dir),
        input_dir=str(tmp_path / "papers"),
        resume=False,
    )

    assert processed == ["fresh1.txt"]
    assert result.successful_files == 1
    loaded = cm.load_checkpoint()
    assert loaded.run_id != "stale"  # replaced by the fresh run
    assert loaded.files_to_index == ["fresh1.txt"]
