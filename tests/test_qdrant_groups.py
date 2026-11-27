"""Server-side per-document grouping for semantic search.

Without grouping, the semantic leg fetches a wide window of CHUNKS and
dedups documents in Python. A long document occupies many window slots,
wasting RPC payload and under-delivering unique documents per page.
`query_points_groups(group_by="doc_id", group_size=1)` returns the best
chunk per document directly from Qdrant.
"""
import types
from unittest.mock import MagicMock

import pytest

from src.services.qdrant_manager import QdrantManager, QdrantConfig, SEARCH_PAYLOAD_FIELDS


def _mgr_with_fake_client():
    mgr = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333"))
    client = MagicMock()
    mgr._client = client
    mgr._collection_initialized = True
    return mgr, client


def _grouped_response():
    return types.SimpleNamespace(
        groups=[
            types.SimpleNamespace(
                group_id="d1",
                hit_count=1,
                hits=[types.SimpleNamespace(id="c1", score=0.9, payload={"doc_id": "d1", "title": "T1"})],
            ),
            types.SimpleNamespace(
                group_id="d2",
                hit_count=1,
                hits=[types.SimpleNamespace(id="c2", score=0.8, payload={"doc_id": "d2", "title": "T2"})],
            ),
        ]
    )


class TestGroupedSearch:
    def test_group_docs_uses_groups_api(self):
        mgr, client = _mgr_with_fake_client()
        client.query_points_groups.return_value = _grouped_response()

        results = mgr.search([0.1] * 8, limit=10, group_docs=True)

        kwargs = client.query_points_groups.call_args.kwargs
        assert kwargs["group_by"] == "doc_id"
        assert kwargs["group_size"] == 1
        assert kwargs["limit"] == 10
        assert kwargs["with_payload"] == SEARCH_PAYLOAD_FIELDS
        assert kwargs["with_vectors"] is False
        # One result per group (best chunk), scores preserved, order kept
        assert [r.score for r in results] == [0.9, 0.8]
        assert [r.point_id for r in results] == ["c1", "c2"]
        assert results[0].payload == {"doc_id": "d1", "title": "T1"}

    def test_group_docs_empty_groups(self):
        mgr, client = _mgr_with_fake_client()
        client.query_points_groups.return_value = types.SimpleNamespace(groups=[])
        assert mgr.search([0.1] * 8, limit=5, group_docs=True) == []

    def test_default_search_unchanged(self):
        mgr, client = _mgr_with_fake_client()
        client.query_points.return_value = types.SimpleNamespace(
            points=[types.SimpleNamespace(id="c9", score=0.5, payload={"doc_id": "d9"})]
        )

        results = mgr.search([0.1] * 8, limit=5)

        client.query_points.assert_called_once()
        client.query_points_groups.assert_not_called()
        assert len(results) == 1
        assert results[0].point_id == "c9"
