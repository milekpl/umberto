"""R17: hot-path Qdrant reads must request only the payload fields they use.

Full-payload reads transfer every chunk's text over the wire. The search
hot path, the indexed-files sidecar scan, and the document listing only
need a handful of metadata fields; text stays in the payload (doc-get
depends on it) but is only fetched where it is consumed (doc-get scroll,
sync_tantivy rebuild).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services.index_service import IndexConfig, UnifiedIndexService
from src.services.qdrant_manager import QdrantManager

SEARCH_PAYLOAD_FIELDS = [
    "uuid", "doc_id", "chunk_id", "file_path", "title", "metadata",
    "doi", "article_title", "journal", "journal_abbrev", "authors",
    "keywords", "publication_year", "mtime",
]


def _bare_qdrant_manager(client: MagicMock) -> QdrantManager:
    mgr = QdrantManager.__new__(QdrantManager)
    mgr.config = IndexConfig()
    mgr._client = client
    mgr._collection_initialized = True
    return mgr


class TestSearchPayloadNarrowing:
    def test_query_points_requests_only_metadata_fields(self):
        client = MagicMock()
        client.query_points.return_value = SimpleNamespace(
            points=[SimpleNamespace(id="p1", score=0.9, payload={"doc_id": "d1"})]
        )
        mgr = _bare_qdrant_manager(client)
        mgr.search([0.1] * 8, limit=5)

        _, kwargs = client.query_points.call_args
        assert kwargs["with_payload"] == SEARCH_PAYLOAD_FIELDS
        assert kwargs["with_payload"] is not True
        assert kwargs["with_vectors"] is False

    def test_get_points_by_doc_id_still_fetches_full_payload(self):
        # doc-get reconstructs full text from payload["text"] — must stay True
        client = MagicMock()
        client.scroll.return_value = ([], None)
        mgr = _bare_qdrant_manager(client)
        mgr.get_points_by_doc_id("doc_x")

        kwargs = client.scroll.call_args.kwargs
        assert kwargs["with_payload"] is True


class TestIndexServicePayloadNarrowing:
    def test_get_indexed_files_requests_only_file_path(self, tmp_path):
        from src.services.index_service import UnifiedIndexService

        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.qdrant = MagicMock()
        svc.qdrant.client.scroll.return_value = ([], None)
        svc.tantivy = None

        svc._scroll_indexed_files()

        kwargs = svc.qdrant.client.scroll.call_args.kwargs
        assert kwargs["with_payload"] == ["file_path"]

    def test_list_indexed_documents_requests_only_list_fields(self, tmp_path):
        from src.services.index_service import UnifiedIndexService

        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.qdrant = MagicMock()
        svc.qdrant.client.scroll.return_value = ([], None)
        svc.tantivy = None
        svc._save_metadata = MagicMock()

        svc.list_indexed_documents()

        kwargs = svc.qdrant.client.scroll.call_args.kwargs
        assert kwargs["with_payload"] == ["doc_id", "file_path", "title", "mtime"]
