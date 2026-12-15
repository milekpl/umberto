"""Durable indexing must accumulate total_chunks across batches.

The durable loop reads checkpoint.stats.total_chunks when building
DurableIndexingResult (index_service.py), but the batched path never
incremented it — only the legacy single-document path did
(index_service.py:1080). Result: checkpoint stats and the final
DurableIndexingResult always reported total_chunks=0 for real runs.
"""
from types import SimpleNamespace

from src.models.checkpoint import CheckpointConfig
from tests.conftest import make_fake_index_service


def _service(tmp_path):
    svc = make_fake_index_service()
    svc.config.skip_embedding = True
    svc.config.collection_name = "chunks-test"
    svc.config.qdrant_path = str(tmp_path / "qdrant")
    svc.config.indexing_file_batch = 2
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


def _doc_result(file_path, chunk_count, success=True, error=None):
    return SimpleNamespace(
        success=success,
        doc_id=f"doc-{file_path}",
        file_path=file_path,
        title="t",
        chunk_count=chunk_count,
        error=error,
    )


class TestDurableTotalChunks:
    def test_total_chunks_sums_successful_files(self, tmp_path):
        svc = _service(tmp_path)
        chunks = {"a.txt": 2, "b.txt": 3, "c.txt": 1, "bad.txt": 99}

        def fake_batched(file_paths, progress_callback=None):
            return [
                _doc_result(
                    fp,
                    chunks[fp],
                    success=(fp != "bad.txt"),
                    error=None if fp != "bad.txt" else "extract failed",
                )
                for fp in file_paths
            ]

        svc._index_documents_batched = fake_batched

        result = svc.index_documents_durable(
            ["a.txt", "b.txt", "c.txt", "bad.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 3
        assert result.failed_files == 1
        # Failed file's chunk_count (99) must NOT be counted.
        assert result.total_chunks == 6

    def test_total_chunks_sums_per_file_fallback_path(self, tmp_path):
        svc = _service(tmp_path)

        def fake_batched(file_paths, progress_callback=None):
            raise RuntimeError("simulated batch crash")

        svc._index_documents_batched = fake_batched
        svc._process_single_document = lambda fp: _doc_result(fp, 4)

        result = svc.index_documents_durable(
            ["a.txt", "b.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.total_chunks == 8