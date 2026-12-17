"""WP-B1: list_indexed_documents fast path — Qdrant facet + sidecar join.

The legacy implementation scrolls all ~1.5M points (38 s measured on the
live Zotero collection; RPC-round-trip bound, payload narrowing does not
help). The fast path derives the same (file_path, title, chunks, mtime)
rows from:
  - Qdrant facet aggregation (doc_id -> chunk count, single RPC ~0.5 s),
  - the sidecar index_metadata.json (file_path -> mtime),
  - doc_id = "doc_" + md5(file_path)[:12]  (index_service.py indexing code),
  - title = Path(file_path).stem           (~98% parity with payload title).
Any facet failure or truncation falls back to the legacy full scroll.
"""

import hashlib
from unittest.mock import MagicMock

import pytest


def _doc_id(file_path: str) -> str:
    return f"doc_{hashlib.md5(file_path.encode()).hexdigest()[:12]}"


def _facet_hit(doc_id: str, count: int):
    hit = MagicMock()
    hit.value = doc_id
    hit.count = count
    return hit


def _make_svc(tmp_path, facet_hits=None, facet_exc=None, metadata=None):
    """Build a UnifiedIndexService shell with mocked Qdrant + sidecar."""
    from src.services.index_service import UnifiedIndexService, IndexConfig

    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.config.collection_name = "Zotero"
    svc.qdrant = MagicMock()
    if facet_exc is not None:
        svc.qdrant.client.facet.side_effect = facet_exc
    else:
        resp = MagicMock()
        resp.hits = list(facet_hits or [])
        svc.qdrant.client.facet.return_value = resp
    svc.qdrant.client.scroll.return_value = ([], None)
    svc.tantivy = None
    svc._load_metadata = MagicMock(
        return_value=metadata if metadata is not None else {}
    )
    svc._save_metadata = MagicMock()
    return svc


class TestListFastPath:
    def test_facet_plus_sidecar_returns_rows_without_scroll(self, tmp_path):
        fp1 = str(tmp_path / "Author - 2020 - First Paper.pdf")
        fp2 = str(tmp_path / "Other - 2021 - Second.docx")
        metadata = {
            "indexed_file_stats": {
                fp1: {"mtime": 111.0, "size": 10, "hash": "a"},
                fp2: {"mtime": 222.0, "size": 20, "hash": "b"},
            }
        }
        svc = _make_svc(
            tmp_path,
            facet_hits=[_facet_hit(_doc_id(fp1), 7), _facet_hit(_doc_id(fp2), 3)],
            metadata=metadata,
        )

        rows = svc.list_indexed_documents()

        from pathlib import Path

        assert (fp1, Path(fp1).stem, 7, 111.0) in rows
        assert (fp2, Path(fp2).stem, 3, 222.0) in rows
        assert len(rows) == 2
        svc.qdrant.client.scroll.assert_not_called()
        kwargs = svc.qdrant.client.facet.call_args.kwargs
        assert kwargs["key"] == "doc_id"
        assert kwargs["exact"] is True

    def test_facet_failure_falls_back_to_scroll(self, tmp_path):
        svc = _make_svc(tmp_path, facet_exc=RuntimeError("facet unsupported"))

        rows = svc.list_indexed_documents()

        assert rows == []  # scroll mock returns ([], None)
        svc.qdrant.client.scroll.assert_called()

    def test_truncated_facet_falls_back_to_scroll(self, tmp_path, monkeypatch):
        import src.services.index_service as isvc

        monkeypatch.setattr(isvc, "_LIST_FACET_LIMIT", 2)
        fp = str(tmp_path / "Doc.pdf")
        svc = _make_svc(
            tmp_path,
            facet_hits=[_facet_hit(_doc_id(fp), 1), _facet_hit("doc_other", 2)],
            metadata={"indexed_file_stats": {fp: {"mtime": 1.0}}},
        )

        rows = svc.list_indexed_documents()

        assert rows == []  # fallback used the empty scroll mock
        svc.qdrant.client.scroll.assert_called()

    def test_qdrant_doc_missing_from_sidecar_is_included(self, tmp_path):
        svc = _make_svc(
            tmp_path,
            facet_hits=[_facet_hit("doc_unknown99", 5)],
            metadata={"indexed_file_stats": {}},
        )

        rows = svc.list_indexed_documents()

        assert rows == [("", "doc_unknown99", 5, 0.0)]

    def test_sidecar_doc_missing_from_qdrant_is_excluded(self, tmp_path):
        fp = str(tmp_path / "Deleted - 2019 - Gone.pdf")
        svc = _make_svc(
            tmp_path,
            facet_hits=[],
            metadata={"indexed_file_stats": {fp: {"mtime": 5.0}}},
        )

        rows = svc.list_indexed_documents()

        assert rows == []

    def test_no_qdrant_falls_back(self, tmp_path):
        svc = _make_svc(tmp_path)
        svc.qdrant = None

        rows = svc.list_indexed_documents()

        assert rows == []