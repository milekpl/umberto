"""Durable indexing should batch files into shared embedding/upsert passes.

Per-file processing issues one Qdrant upsert RPC + one Tantivy writer
session per file. Batching N files per pass (the existing
_index_documents_batched path) removes that per-file overhead while
keeping per-file checkpoint granularity. Point IDs are deterministic
(uuid5 of chunk_id), so re-processing a batch after a partial failure is
idempotent.
"""
from types import SimpleNamespace

from src.models.checkpoint import CheckpointConfig
from tests.conftest import make_fake_index_service


def _service(tmp_path, batch_size=2):
    svc = make_fake_index_service()
    svc.config.skip_embedding = True
    svc.config.collection_name = "batch-test"
    svc.config.qdrant_path = str(tmp_path / "qdrant")  # keep sidecars out of the real data dir
    svc.config.indexing_file_batch = batch_size
    svc._get_indexed_files = lambda: set()
    svc._save_metadata = lambda files=None, **kw: None
    svc.sync_tantivy = lambda: None
    return svc


def _cp_config(tmp_path):
    return CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        error_log_path=str(tmp_path / "logs"),
        sync_tantivy=False,
    )


def _doc_result(file_path, success=True, error=None):
    return SimpleNamespace(
        success=success,
        doc_id=f"doc-{file_path}",
        file_path=file_path,
        title="t",
        chunk_count=1,
        error=error,
    )


class TestDurableFileBatching:
    def test_groups_files_into_batched_passes(self, tmp_path):
        svc = _service(tmp_path)
        batch_calls = []

        def fake_batched(file_paths, progress_callback=None):
            batch_calls.append(list(file_paths))
            return [_doc_result(fp) for fp in file_paths]

        svc._index_documents_batched = fake_batched
        svc._process_single_document = lambda fp: (_ for _ in ()).throw(
            AssertionError(f"per-file path should not be used for {fp}")
        )

        result = svc.index_documents_durable(
            ["a.txt", "b.txt", "c.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 3
        assert batch_calls == [["a.txt", "b.txt"], ["c.txt"]]

    def test_batch_failure_falls_back_to_per_file(self, tmp_path):
        svc = _service(tmp_path)
        per_file = []

        def fake_batched(file_paths, progress_callback=None):
            raise RuntimeError("simulated batch crash")

        def fake_single(fp):
            per_file.append(fp)
            return _doc_result(fp)

        svc._index_documents_batched = fake_batched
        svc._process_single_document = fake_single

        result = svc.index_documents_durable(
            ["a.txt", "b.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 2
        assert per_file == ["a.txt", "b.txt"]

    def test_batch_failure_still_reports_per_file_errors(self, tmp_path):
        """A failed file inside a successful batched pass is still recorded
        as a failure (not silently dropped)."""
        svc = _service(tmp_path)

        def fake_batched(file_paths, progress_callback=None):
            return [
                _doc_result(fp, success=(fp != "bad.txt"),
                            error=None if fp != "bad.txt" else "extract failed")
                for fp in file_paths
            ]

        svc._index_documents_batched = fake_batched

        result = svc.index_documents_durable(
            ["a.txt", "bad.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 1
        assert result.failed_files == 1

    def test_batch_size_one_is_per_file(self, tmp_path):
        svc = _service(tmp_path, batch_size=1)
        per_file = []
        svc._index_documents_batched = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("batch path must not be used when batch size is 1")
        )
        svc._process_single_document = lambda fp: (per_file.append(fp), _doc_result(fp))[1]

        result = svc.index_documents_durable(
            ["a.txt", "b.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 2
        assert per_file == ["a.txt", "b.txt"]
