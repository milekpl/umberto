"""
R2: Qdrant point IDs must be deterministic uuid5(NAMESPACE_URL, chunk_id) in
BOTH indexing paths.

The single-document path already used uuid5 (index_service.py ~line 793),
while the batched path used the raw chunk_id string, so the same logical
chunk could land under different point IDs depending on the path — breaking
upsert dedup across paths.
"""

import uuid

import numpy as np
from types import SimpleNamespace

from conftest import make_fake_index_service


def _fake_batch_service(tmp_path):
    service = make_fake_index_service()
    service.config.skip_embedding = True
    service.config.embedding_batch_size = 2
    service.embedding_model = "fake-model"
    service.extractor = SimpleNamespace(
        extract=lambda fp: SimpleNamespace(success=True, text="word " * 100, title="T", metadata={})
    )
    service._encode_with_oom_retry = lambda batch, n: np.zeros((n, 8), dtype=np.float32)
    return service


def test_batched_path_point_ids_are_uuid5_of_chunk_id(tmp_path):
    service = _fake_batch_service(tmp_path)
    files = [tmp_path / "a.txt", tmp_path / "b.txt"]
    for f in files:
        f.write_text("content")

    service._index_documents_batched([str(f) for f in files])

    assert service.qdrant.upsert_embeddings.called
    args, kwargs = service.qdrant.upsert_embeddings.call_args
    point_ids = kwargs["point_ids"]
    payloads = args[1]  # upsert_embeddings(embeddings, payloads, ...)
    assert len(point_ids) == len(payloads) > 0

    for pid, payload in zip(point_ids, payloads):
        # Must be a valid UUID string...
        uuid.UUID(pid)
        # ...and deterministic per chunk_id, matching the single-doc path scheme.
        assert pid == str(uuid.uuid5(uuid.NAMESPACE_URL, payload["chunk_id"]))
