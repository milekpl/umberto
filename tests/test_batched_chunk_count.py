"""Behavior pin for per-file chunk_count in _index_documents_batched.

The batched path counted chunks per doc with an O(docs x chunks)
comprehension (`len([c for c in valid_chunks if c["doc_id"] == doc_id])`
inside the per-file loop). Replaced by a single-pass Counter; these
tests pin the observable contract (exact per-file counts, including
zero-chunk files) across the refactor.
"""
import numpy as np
from types import SimpleNamespace

from conftest import make_fake_index_service


def _stub_service(tmp_path):
    service = make_fake_index_service()
    service.config.skip_embedding = True
    service.config.embedding_batch_size = 4
    service.config.qdrant_path = str(tmp_path / "qdrant")
    service.config.collection_name = "chunkcount-test"
    service.embedding_model = "fake-model"
    service.embedding_dim = 8
    service._encode_with_oom_retry = lambda batch, n: np.zeros((n, 8), dtype=np.float32)
    service._ensure_schema_payload_indexes = lambda: None
    service._get_indexed_files = lambda: set()
    service._save_metadata = lambda *a, **k: True
    # _index_documents_batched gates on self.extractor being present; the
    # real per-file work is stubbed via _extract_one_file below.
    service.extractor = SimpleNamespace(extract=lambda fp: None)
    return service


def _chunk(i, doc_id):
    return {
        "uuid": f"u{i}", "doc_id": doc_id, "chunk_id": f"c{i}",
        "file_path": f"/p/{doc_id}.txt", "title": doc_id,
        "text": f"text {i}", "metadata": {},
    }


def _test_chunks_per_file():
    # doc-a: 2 chunks, doc-b: 5 chunks, doc-c: 0 chunks
    return {
        "a": [ _chunk(i, "a") for i in range(2) ],
        "b": [ _chunk(10 + i, "b") for i in range(5) ],
        "c": [],
    }


def test_chunk_count_exact_per_file(tmp_path):
    service = _stub_service(tmp_path)
    chunks_by_file = _test_chunks_per_file()

    def fake_extract(file_path):
        key = file_path.rsplit("/", 1)[-1].split(".")[0]
        chunks = chunks_by_file[key]
        doc_result = SimpleNamespace(
            success=True, doc_id=key, file_path=file_path,
            title=key, chunk_count=len(chunks), processing_time_ms=0, error=None,
        )
        extracted = SimpleNamespace(title=key, metadata={})
        # chunks=None means "extraction produced nothing at all"
        return file_path, doc_result, (chunks if chunks else []), extracted, key

    service._extract_one_file = fake_extract
    results = service._index_documents_batched(["/p/a.txt", "/p/b.txt", "/p/c.txt"])
    by_path = {r.file_path: r for r in results}
    assert by_path["/p/a.txt"].chunk_count == 2
    assert by_path["/p/b.txt"].chunk_count == 5
    assert by_path["/p/c.txt"].chunk_count == 0
    assert all(r.success for r in results)