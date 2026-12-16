"""
R5: UnifiedIndexService.search must support mode="hybrid" (default),
"semantic" (Qdrant only) and "keyword" (Tantivy only — no embedding
generation, works with skip_embedding services).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services.keyword_search import TantivyResult
from tests.conftest import make_fake_index_service


def _qdrant_hit(chunk_id="c1", doc_id="d1", score=0.9, text="semantic text"):
    return SimpleNamespace(
        score=score,
        payload={
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "file_path": f"/corpus/{doc_id}.txt",
            "title": "T",
            "text": text,
        },
    )


def _tantivy_hit(chunk_id="c2", doc_id="d2", score=2.5, text="match text"):
    return TantivyResult(
        uuid=f"u-{chunk_id}",
        doc_id=doc_id,
        chunk_id=chunk_id,
        file_path=f"/corpus/{doc_id}.txt",
        title="T",
        text=text,
        score=score,
        rank=1,
    )


def _service(qdrant_hits=None, tantivy_hits=None):
    svc = make_fake_index_service()
    svc.config.top_k = 5
    # Replace the plain-function embedding stub with a MagicMock so calls
    # can be asserted (search() calls _generate_embedding([q])[0].tolist()).
    svc._generate_embedding = MagicMock(
        side_effect=lambda texts, role="passage": [SimpleNamespace(tolist=lambda: [0.0] * 8) for _ in texts]
    )
    if qdrant_hits is not None:
        svc.qdrant.search.return_value = qdrant_hits
    if tantivy_hits is not None:
        svc.tantivy.search.return_value = tantivy_hits
    return svc


def test_hybrid_is_default_and_uses_both_backends():
    svc = _service(qdrant_hits=[_qdrant_hit()], tantivy_hits=[_tantivy_hit()])

    results = svc.search("query")

    svc._generate_embedding.assert_called_once()
    svc.qdrant.search.assert_called_once()
    svc.tantivy.search.assert_called()
    # both docs present (one per backend)
    assert {r.doc_id for r in results} == {"d1", "d2"}


def test_semantic_mode_skips_tantivy_but_uses_embedding():
    svc = _service(qdrant_hits=[_qdrant_hit()], tantivy_hits=[_tantivy_hit()])

    results = svc.search("query", mode="semantic")

    svc._generate_embedding.assert_called_once()
    svc.qdrant.search.assert_called_once()
    svc.tantivy.search.assert_not_called()
    assert [r.doc_id for r in results] == ["d1"]
    assert results[0].source == "semantic"


def test_keyword_mode_skips_embedding_and_qdrant():
    svc = _service(qdrant_hits=[_qdrant_hit()], tantivy_hits=[_tantivy_hit()])

    results = svc.search("query", mode="keyword")

    svc._generate_embedding.assert_not_called()
    svc.qdrant.search.assert_not_called()
    svc.tantivy.search.assert_called_once()
    assert [r.doc_id for r in results] == ["d2"]
    assert results[0].source == "keyword"


def test_keyword_mode_works_with_skip_embedding_service():
    """A service built with skip_embedding=True has no model at all —
    keyword mode must not touch the embedding path."""
    svc = _service(tantivy_hits=[_tantivy_hit()])
    svc._generate_embedding.side_effect = RuntimeError("no model loaded")

    results = svc.search("query", mode="keyword")

    assert [r.doc_id for r in results] == ["d2"]


def test_semantic_mode_requires_qdrant():
    svc = _service(tantivy_hits=[_tantivy_hit()])
    svc.qdrant = None

    with pytest.raises(RuntimeError):
        svc.search("query", mode="semantic")


def test_keyword_mode_requires_tantivy():
    svc = _service(qdrant_hits=[_qdrant_hit()])
    svc.tantivy = None

    with pytest.raises(RuntimeError):
        svc.search("query", mode="keyword")


def test_invalid_mode_raises_value_error():
    svc = _service(qdrant_hits=[_qdrant_hit()])

    with pytest.raises(ValueError):
        svc.search("query", mode="bogus")


def test_no_backend_raises():
    svc = make_fake_index_service()
    svc.qdrant = None
    svc.tantivy = None

    with pytest.raises(RuntimeError):
        svc.search("query")
