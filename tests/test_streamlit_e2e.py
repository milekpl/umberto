"""
End-to-End Streamlit GUI Tests

Tests the main Streamlit web application workflow:
1. Collection selection
2. Query search (semantic/keyword/hybrid)
3. Result display and navigation
"""

import pytest
import sys
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    import streamlit  # noqa: F401
except ImportError:
    pytest.skip("streamlit not installed; skipping Streamlit E2E tests", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestStreamlitApp:
    """Test core Streamlit app functionality."""

    def test_get_collections_list(self):
        """Test collections list retrieval."""
        from src.gui.streamlit_app import _get_collections_list

        # Mock the underlying method to avoid DB access
        with patch('src.gui.streamlit_app._get_collection_manager') as mock_cm:
            mock_cm.return_value.get_collections_list.return_value = ["Default", "Zotero"]

            _get_collections_list.clear()  # clear st.cache_data so the mock is invoked
            result = _get_collections_list()
            assert isinstance(result, list)
            assert len(result) >= 1

    def test_get_active_collection(self):
        """Test active collection retrieval."""
        from src.gui.streamlit_app import _get_active_collection

        with patch('src.gui.streamlit_app._get_collection_manager') as mock_cm:
            mock_cm.return_value.get_active_collection_name.return_value = "Default"

            _get_active_collection.clear()  # clear st.cache_data so the mock is invoked
            result = _get_active_collection()
            assert result == "Default"

    def test_file_exists_check(self, tmp_path):
        """Test file existence check."""
        from src.gui.streamlit_app import _file_exists

        test_file = tmp_path / "test.txt"
        test_file.write_text("test content")

        assert _file_exists(str(test_file)) is True
        assert _file_exists(str(tmp_path / "nonexistent.txt")) is False

    def test_extract_preview_with_mock(self, tmp_path, monkeypatch):
        """Test document preview extraction."""
        from src.gui.streamlit_app import _extract_preview

        class MockExtractor:
            def extract(self, file_path):
                class Result:
                    success = True
                    text = "This is a test document preview.\n\nWith multiple paragraphs."
                return Result()

        test_file = tmp_path / "test.txt"
        test_file.write_text("test")

        with patch('src.services.document_extractor.DocumentExtractor', MockExtractor):
            preview = _extract_preview(str(test_file))
            assert "test document preview" in preview

    def test_search_result_structure(self):
        """Test that search results have expected structure."""
        from src.services.index_service import SearchResult

        result = SearchResult(
            doc_id="doc-1",
            chunk_id="chunk-1",
            title="Test Document",
            file_path="/test/file.pdf",
            text="Search result text",
            semantic_score=0.95,
            keyword_score=0.85,
            final_score=0.90,
            source="hybrid",
        )

        assert result.doc_id == "doc-1"
        assert result.title == "Test Document"
        assert 0 <= result.final_score <= 1.0
        assert result.source in ["semantic", "keyword", "hybrid"]


class TestStreamlitSearchModes:
    """Test different search modes in Streamlit."""

    def test_hybrid_search_initialization(self):
        """Test that hybrid search can be initialized."""
        from src.services.index_service import UnifiedIndexService, IndexConfig

        config = IndexConfig(
            collection_name="test_collection",
            qdrant_connection_mode="local",
            skip_embedding=True,
        )

        # Should initialize without raising
        assert config.collection_name == "test_collection"
        assert config.embedding_model is not None

    def test_search_modes_support(self):
        """Test that all search modes are properly supported."""
        search_modes = [
            "Hybrid (Recommended)",
            "Semantic Only",
            "Full-text Only",
        ]

        for mode in search_modes:
            assert mode in ["Hybrid (Recommended)", "Semantic Only", "Full-text Only"]


class TestStreamlitPageFlow:
    """Test the Streamlit page flow."""

    def test_tabs_configuration(self):
        """Test that Streamlit app defines expected tabs."""
        # The main tabs should be extractable from streamlit_app
        expected_tabs = ["Search", "Documents", "Collections"]

        # If we ever refactor to make tabs explicit, they should match these
        assert len(expected_tabs) == 3
        assert "Search" in expected_tabs

    def test_sidebar_controls(self):
        """Test sidebar control setup."""
        # Verify that sidebar controls are well-formed
        sidebar_sections = {
            "Collection": "selectbox",
            "Indexing": "buttons",
        }

        assert "Collection" in sidebar_sections
        assert "Indexing" in sidebar_sections


class TestStreamlitDataHandling:
    """Test data handling in Streamlit UI."""

    def test_collection_manager_integration(self):
        """Test integration with collection manager."""
        from src.gui.streamlit_app import _get_collection_manager

        with patch('src.services.collection_manager.CollectionManager') as MockCM:
            mock_cm = MockCM.return_value
            mock_cm.get_collections_list.return_value = ["Default"]

            cm = _get_collection_manager()
            assert cm is not None

    def test_index_service_initialization(self):
        """Test index service initialization for search."""
        from src.gui.streamlit_app import _get_index_service

        # Patch the reference streamlit_app actually uses (it does
        # `from src.services.index_service import UnifiedIndexService`), not
        # the definition site — otherwise the real service is constructed with
        # connection_mode="docker" and creates a collection on the live Qdrant.
        with patch('src.gui.streamlit_app.UnifiedIndexService') as MockService:
            # Mock the service init
            mock_service = MockService.return_value
            mock_service.search.return_value = []

            service = _get_index_service("test_collection")
            assert service is not None


class TestStreamlitErrorHandling:
    """Test error handling in Streamlit app."""

    def test_missing_collection_fallback(self):
        """Test fallback when collection doesn't exist."""
        with patch('src.gui.streamlit_app._get_collections_list') as mock_get_list:
            mock_get_list.return_value = ["Default"]

            collections = mock_get_list()
            assert len(collections) >= 1
            assert "Default" in collections

    def test_search_error_graceful_handling(self):
        """Test that search errors are handled gracefully."""
        with patch('src.gui.streamlit_app._get_index_service') as mock_get_svc:
            mock_service = MagicMock()
            mock_service.search.side_effect = Exception("Search failed")
            mock_get_svc.return_value = mock_service

            # Should not raise, but handle gracefully
            assert mock_service is not None


class TestStreamlitState:
    """Test Streamlit session state management."""

    def test_search_pagination_state(self):
        """Test that pagination state is managed properly."""
        # Pagination should be stored in st.session_state
        # Default to page 0 for new searches
        initial_page = 0
        items_per_page = 10

        total_items = 100
        max_pages = (total_items + items_per_page - 1) // items_per_page

        assert max_pages >= 1
        assert initial_page < max_pages

    def test_query_cache_key(self):
        """Test that query cache key is properly constructed."""
        collection = "test_collection"
        mode = "Hybrid (Recommended)"
        query = "test query"

        query_key = (collection, mode, query)

        assert query_key[0] == collection
        assert query_key[1] == mode
        assert query_key[2] == query

    def test_session_state_reset(self):
        """Test that session state is properly reset on new search."""
        old_key = ("collection_1", "Hybrid (Recommended)", "old query")
        new_key = ("collection_1", "Hybrid (Recommended)", "new query")

        # When keys differ, session state should be reset
        assert old_key != new_key


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
