"""R23: MCP result hygiene — doc-level dedup + full_text size cap."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.mcp import server as mcp_server


def _fake_service(doc_chunks):
    """service.qdrant.get_points_by_doc_id(doc_id) -> chunk list for one doc."""
    service = MagicMock()
    service.qdrant.get_points_by_doc_id.side_effect = (
        lambda doc_id: doc_chunks.get(doc_id, [])
    )
    return service


def _chunk(chunk_index: int, text: str):
    return SimpleNamespace(payload={"metadata": {"chunk_index": chunk_index}, "text": text})


class TestDedupeByDoc:
    def test_keeps_best_hit_per_doc(self):
        results = [
            {"doc_id": "d1", "score": 0.9, "text": "best"},
            {"doc_id": "d1", "score": 0.5, "text": "dup"},
            {"doc_id": "d2", "score": 0.8, "text": "other"},
        ]
        out = mcp_server._dedupe_by_doc(results)
        assert len(out) == 2
        assert [r["doc_id"] for r in out] == ["d1", "d2"]
        assert out[0]["text"] == "best"  # first (highest-score) hit kept

    def test_empty_input(self):
        assert mcp_server._dedupe_by_doc([]) == []


class TestFullTextCap:
    def test_under_cap_unchanged(self):
        service = _fake_service({"d1": [_chunk(0, "alpha"), _chunk(1, "beta")]})
        results = [{"doc_id": "d1", "text": "snippet"}]
        out = mcp_server._enrich_full_text(service, results)
        assert out[0]["text"] == "alpha\n\nbeta"
        assert out[0].get("truncated") is not True

    def test_over_cap_truncated_and_flagged(self):
        big = "x" * 300_000
        service = _fake_service({"d1": [_chunk(0, big)]})
        results = [{"doc_id": "d1", "text": "snippet"}]
        out = mcp_server._enrich_full_text(service, results)
        assert len(out[0]["text"]) == mcp_server._MAX_FULL_TEXT_CHARS
        assert out[0]["truncated"] is True
        # still valid JSON-serializable output
        json.dumps(out)

    def test_multiple_docs_each_capped(self):
        big = "y" * 300_000
        service = _fake_service({"d1": [_chunk(0, big)], "d2": [_chunk(0, "small")]})
        results = [{"doc_id": "d1"}, {"doc_id": "d2"}]
        out = mcp_server._enrich_full_text(service, results)
        assert out[0]["truncated"] is True
        assert out[1]["text"] == "small"
        assert out[1].get("truncated") is not True
