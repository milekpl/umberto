"""Tests for UnifiedIndexService.find_duplicate_clusters — the whole-collection
content_hash scan that backs the Streamlit Duplicates tab.

The scan must:
1. Page through the Qdrant scroll (payload-only, no vectors) to completion.
2. Delegate clustering to the pure group_duplicate_clusters helper (same
   cluster/stats shape as the `dupes` CLI report).
3. Degrade gracefully: no Qdrant or a failing scroll returns empty results
   instead of raising (the GUI must not crash on a backend hiccup).
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.index_service import group_duplicate_clusters  # noqa: E402


class FakePoint:
    def __init__(self, payload):
        self.payload = payload


class FakeScrollClient:
    """Mimics qdrant_client.scroll: returns (points, next_offset_or_None)."""

    def __init__(self, pages, raise_on_call=0):
        # pages: list of (payloads, next_offset); raise_on_call: 1-based call
        # number that raises (0 = never)
        self.pages = pages
        self.raise_on_call = raise_on_call
        self.calls = []

    def scroll(self, collection_name=None, limit=None, offset=None,
               with_payload=None, with_vectors=None):
        self.calls.append({
            "collection": collection_name,
            "limit": limit,
            "offset": offset,
            "with_payload": with_payload,
            "with_vectors": with_vectors,
        })
        if self.raise_on_call and len(self.calls) == self.raise_on_call:
            raise RuntimeError("qdrant down")
        idx = len(self.calls) - 1
        payloads, nxt = self.pages[idx] if idx < len(self.pages) else ([], None)
        return [FakePoint(p) for p in payloads], nxt


class FakeQM:
    def __init__(self, client, collection="test_coll"):
        self.client = client
        self.config = type("Cfg", (), {"collection_name": collection})()


def _mk_svc(qm):
    from services.index_service import UnifiedIndexService

    svc = UnifiedIndexService.__new__(UnifiedIndexService)  # no __init__
    svc.qdrant = qm
    return svc


def _pt(doc_id, chash, path="/lib/x.pdf", title="T"):
    return {"doc_id": doc_id, "file_path": path, "title": title,
            "content_hash": chash}


# ---------------------------------------------------------------------------
# 1. Happy path: multi-page scan, clustering delegated to the pure helper
# ---------------------------------------------------------------------------

def test_clusters_across_pages():
    client = FakeScrollClient([
        ([_pt("doc_a", "h1"), _pt("doc_b", "h1"), _pt("doc_c", "h2")], "off1"),
        ([_pt("doc_d", ""), _pt("doc_e", "h1")], None),
    ])
    svc = _mk_svc(FakeQM(client))
    clusters, stats = svc.find_duplicate_clusters()

    # h1 has 3 copies (doc_a, doc_b, doc_e) -> one cluster; h2/doc_d excluded
    assert len(clusters) == 1
    c = clusters[0]
    assert c["content_hash"] == "h1"
    assert c["doc_count"] == 3
    assert sorted(d["doc_id"] for d in c["docs"]) == ["doc_a", "doc_b", "doc_e"]
    # stats match the pure helper's shape
    assert stats == group_duplicate_clusters(
        [{"payload": p} for p in
         [_pt("doc_a", "h1"), _pt("doc_b", "h1"), _pt("doc_c", "h2"),
          _pt("doc_d", ""), _pt("doc_e", "h1")]]
    )[1]
    assert stats["points"] == 5
    assert stats["unique_docs"] == 5
    assert stats["clusters"] == 1
    assert stats["redundant_docs"] == 2


def test_scroll_call_shape_and_pagination():
    client = FakeScrollClient([([_pt("doc_a", "h1")], "off1"), ([], None)])
    svc = _mk_svc(FakeQM(client))
    svc.find_duplicate_clusters()

    assert len(client.calls) == 2  # stopped at None offset
    first = client.calls[0]
    assert first["collection"] == "test_coll"
    assert first["with_vectors"] is False  # payload-only scan
    assert "content_hash" in first["with_payload"]
    assert first["offset"] is None
    assert client.calls[1]["offset"] == "off1"  # offset threaded through


def test_progress_callback_receives_counts():
    client = FakeScrollClient([
        ([_pt("doc_a", "h1")], "off1"),
        ([_pt("doc_b", "h1")], None),
    ])
    svc = _mk_svc(FakeQM(client))
    seen = []
    svc.find_duplicate_clusters(progress_callback=lambda n: seen.append(n))
    assert seen == [1, 2]  # cumulative point count per page


# ---------------------------------------------------------------------------
# 2. Graceful degradation
# ---------------------------------------------------------------------------

def test_no_qdrant_returns_empty():
    svc = _mk_svc(None)
    clusters, stats = svc.find_duplicate_clusters()
    assert clusters == []
    assert stats["points"] == 0
    assert stats["clusters"] == 0


def test_scroll_failure_returns_empty_not_raise():
    client = FakeScrollClient([([], None)], raise_on_call=1)
    svc = _mk_svc(FakeQM(client))
    clusters, stats = svc.find_duplicate_clusters()
    assert clusters == []
    assert stats["points"] == 0


def test_empty_collection():
    client = FakeScrollClient([([], None)])
    svc = _mk_svc(FakeQM(client))
    clusters, stats = svc.find_duplicate_clusters()
    assert clusters == []
    assert stats["points"] == 0