"""R2: search() snippet enrichment must bulk-fetch chunk texts, not re-search.

After R17 dropped "text" from the Qdrant search payload, missing snippets are
filled by fetching the ~10 *displayed* chunks' text in ONE Qdrant retrieve RPC.
The old path re-issued a full Tantivy search with the raw (unparsed) user
query — slow, and unsafe for queries containing Tantivy syntax.
"""

import types

import pytest


def _qdrant_hit(chunk_id: str, doc_id: str, score: float, text: str = ""):
    return types.SimpleNamespace(
        score=score,
        payload={
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "file_path": f"/p/{doc_id}.txt",
            "title": f"title {doc_id}",
            "text": text,  # absent in real search payloads (R17)
        },
    )


def _tantivy_hit(doc_id: str, text: str, score: float = 0.9):
    from src.services.keyword_search import TantivyResult

    return TantivyResult(
        uuid=f"u-{doc_id}",
        doc_id=doc_id,
        chunk_id=f"{doc_id}_chunk_0",
        file_path=f"/p/{doc_id}.txt",
        title=f"title {doc_id}",
        text=text,
        score=score,
        rank=1,
    )


def _service(tmp_path, qdrant_hits, tantivy_hits=None):
    from tests.conftest import make_fake_index_service

    svc = make_fake_index_service()
    svc.config.top_k = 5
    # Fake embedding stub from conftest is a plain function; search() only
    # needs .tolist on the first result.
    import numpy as np

    rng = np.random.default_rng(7)

    def _embed(texts):
        return [
            types.SimpleNamespace(tolist=lambda: [0.0] * 8) for _ in texts
        ]

    svc._generate_embedding = _embed
    svc.qdrant.search = lambda **kw: list(qdrant_hits)
    # Default: keyword leg returns nothing (avoid MagicMock iteration in
    # _fuse_results); tests override with real hits when needed.
    svc.tantivy.search = lambda **kw: list(tantivy_hits or [])
    return svc


class TestRetrieveTextsManager:
    """Pins the real QdrantManager.retrieve_texts client contract."""

    def test_single_retrieve_call_with_text_only_payload(self):
        from src.services.qdrant_manager import QdrantManager, QdrantConfig
        from unittest.mock import MagicMock

        mgr = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333"))
        client = MagicMock()
        mgr._client = client
        client.retrieve.return_value = [
            types.SimpleNamespace(id="c1", payload={"text": "T1"}),
            types.SimpleNamespace(id="c2", payload={}),  # no text -> dropped
        ]
        out = mgr.retrieve_texts(["c1", "c2"])
        assert out == {"c1": "T1"}
        kwargs = client.retrieve.call_args.kwargs
        assert kwargs["ids"] == ["c1", "c2"]
        assert kwargs["with_payload"] == ["text"]

    def test_empty_ids_no_rpc(self):
        from src.services.qdrant_manager import QdrantManager, QdrantConfig
        from unittest.mock import MagicMock

        mgr = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333"))
        client = MagicMock()
        mgr._client = client
        assert mgr.retrieve_texts([]) == {}
        client.retrieve.assert_not_called()


class TestSnippetBulkFetch:
    def test_missing_text_filled_via_single_retrieve(self, tmp_path):
        """Qdrant hits without text -> ONE retrieve call fills them."""
        hits = [
            _qdrant_hit("c1", "d1", 0.9),
            _qdrant_hit("c2", "d2", 0.8),
        ]
        svc = _service(tmp_path, qdrant_hits=hits)
        retrieved = []

        def fake_retrieve(chunk_ids):
            retrieved.append(list(chunk_ids))
            return {cid: f"text of {cid}" for cid in chunk_ids}

        svc.qdrant.retrieve_texts = fake_retrieve

        results = svc.search("some query")

        assert retrieved, "expected a retrieve call for missing snippet texts"
        # Exactly one bulk fetch, for the displayed chunks only
        assert len(retrieved) == 1
        assert set(retrieved[0]) == {"c1", "c2"}
        texts = {r.doc_id: r.text for r in results}
        assert texts["d1"] == "text of c1"
        assert texts["d2"] == "text of c2"

    def test_hits_with_text_not_re_fetched(self, tmp_path):
        """Chunks whose payload already carries text need no retrieve."""
        hits = [_qdrant_hit("c1", "d1", 0.9, text="already there")]
        svc = _service(tmp_path, qdrant_hits=hits)
        svc.qdrant.retrieve_texts = lambda *a, **kw: pytest.fail(
            "retrieve must not be called when all texts present"
        )
        results = svc.search("q")
        assert results[0].text == "already there"

    def test_keyword_mode_needs_no_retrieve(self, tmp_path):
        """Keyword mode: Tantivy results carry text; qdrant not involved."""
        svc = _service(tmp_path, qdrant_hits=[])
        svc.tantivy.search = lambda **kw: [_tantivy_hit("d1", "kw text")]
        svc.qdrant.retrieve_texts = lambda *a, **kw: pytest.fail(
            "keyword mode must not hit Qdrant for snippets"
        )
        results = svc.search("q", mode="keyword")
        assert len(results) == 1
        assert results[0].text == "kw text"

    def test_retrieve_failure_degrades_gracefully(self, tmp_path):
        """If retrieve fails, results still return (text stays empty)."""
        hits = [_qdrant_hit("c1", "d1", 0.9)]
        svc = _service(tmp_path, qdrant_hits=hits)

        def broken(*a, **kw):
            raise RuntimeError("qdrant down")

        svc.qdrant.retrieve_texts = broken
        results = svc.search("q")
        assert len(results) == 1
        assert results[0].text == ""
