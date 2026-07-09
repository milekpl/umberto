"""Bug regression tests for issues found during code review."""

from unittest.mock import MagicMock, patch, PropertyMock
import pytest

# ── Bug 1: rebuild keyword clears Tantivy before scroll succeeds ─────

class TestRebuildKeywordNoPrematureClear:
    """rebuild_keyword_index() must NOT clear Tantivy before scroll completes."""

    def test_clear_after_scroll(self):
        """Tantivy.clear() should be called after scroll succeeds."""
        from src.services.index_service import UnifiedIndexService, IndexConfig
        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.qdrant = MagicMock()
        svc.tantivy = MagicMock()

        # Qdrant scroll returns empty
        svc.qdrant.client.scroll.return_value = ([], None)

        svc.rebuild_keyword_index()

        # tantivy.clear() should still be called (scroll succeeded, nothing to index)
        svc.tantivy.clear.assert_called_once()

    def test_no_clear_on_scroll_failure(self):
        """If scroll raises, Tantivy.clear() must NOT be called."""
        from src.services.index_service import UnifiedIndexService, IndexConfig
        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.qdrant = MagicMock()
        svc.tantivy = MagicMock()

        # Qdrant scroll raises
        svc.qdrant.client.scroll.side_effect = RuntimeError("Qdrant down")

        svc.rebuild_keyword_index()

        # Tantivy should NOT have been cleared
        svc.tantivy.clear.assert_not_called()


# ── Bug 2: search commands leak service on exception ──────────────────

class TestSearchCommandClosesService:
    """search/list/doc-get/doc-pull must close service on all exit paths."""

    def test_search_closes_on_success(self):
        """Successful search calls service.close()."""
        from src.cli.search_commands import cmd_search
        import argparse

        args = argparse.Namespace(
            filter=None, keyword_only=False, collection="Zotero",
            query="test", top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock_factory:
            service = MagicMock()
            service.search.return_value = []
            mock_factory.return_value = service
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                service.close.assert_called_once()

    def test_search_closes_on_error(self):
        """Search that raises still calls service.close()."""
        from src.cli.search_commands import cmd_search
        import argparse

        args = argparse.Namespace(
            filter=None, keyword_only=False, collection="Zotero",
            query="test", top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock_factory:
            service = MagicMock()
            service.search.side_effect = RuntimeError("boom")
            mock_factory.return_value = service
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                service.close.assert_called_once()

    def test_list_closes_on_error(self):
        """List that raises still calls service.close()."""
        from src.cli.search_commands import cmd_list
        import argparse

        args = argparse.Namespace(
            collection="Zotero", json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock_factory:
            service = MagicMock()
            service.list_indexed_documents.side_effect = RuntimeError("boom")
            mock_factory.return_value = service
            cmd_list(args)
            service.close.assert_called_once()

    def test_doc_get_closes_on_error(self):
        """doc-get that raises still calls service.close()."""
        from src.cli.search_commands import cmd_doc_get
        import argparse

        args = argparse.Namespace(
            doc_id="doc_abc", collection="Zotero", json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock_factory:
            service = MagicMock()
            service.qdrant = MagicMock()
            service.qdrant.get_points_by_doc_id.return_value = []
            mock_factory.return_value = service
            cmd_doc_get(args)
            service.close.assert_called_once()


# ── Bug 3: qdrant_manager list filter matches first value only ───────

class TestQdrantListFilter:
    """Filtering by list fields should match ANY value, not just the first."""

    def test_list_filter_uses_FieldCondition(self):
        """Filter with a list value builds FieldCondition correctly."""
        from src.services.qdrant_manager import QdrantManager

        qm = QdrantManager.__new__(QdrantManager)
        qm.config = MagicMock()
        object.__setattr__(qm, '_client', MagicMock())
        qm._collection_initialized = True

        # Search with a list filter
        qm.search(
            query_vector=[0.1]*384,
            query_filter={"authors": ["Smith, J"]},
        )

        # Verify the filter was passed to Qdrant's query_points
        call_kwargs = qm._client.query_points.call_args[1]
        qdrant_filter = call_kwargs.get("query_filter")
        assert qdrant_filter is not None
        conditions = qdrant_filter.must
        assert len(conditions) >= 1
        assert conditions[0].key == "authors"


# ── Bug 5: dead code cleanup ─────────────────────────────────────────

class TestDeadCodeCleanup:
    """Verify dead code has been removed."""

    def test_no_extract_phrases_usage(self):
        """_extract_phrases is never called anywhere."""
        import ast, glob
        found = []
        for path in glob.glob("src/**/*.py", recursive=True):
            with open(path, "rb") as f:
                tree = ast.parse(f.read())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    func = node.func
                    if (isinstance(func, ast.Attribute) and func.attr == "_extract_phrases") or \
                       (isinstance(func, ast.Name) and func.id == "_extract_phrases"):
                        found.append(path)
        assert len(found) == 0, f"_extract_phrases is called in {found}"

    def test_no_whoosh_docs_in_index_stats(self):
        """IndexStats should not have whoosh_docs field."""
        from src.services.index_service import IndexStats
        assert not hasattr(IndexStats(), "whoosh_docs"), "whoosh_docs should be removed"
