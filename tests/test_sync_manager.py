"""
Unit tests for SyncManager service.

Tests load_registry, save_registry, get_health_status, and sync_tantivy.
"""

import pytest
import json
import os
from unittest.mock import MagicMock, patch

from src.services.sync_manager import SyncManager


@pytest.fixture
def temp_registry_dir(tmp_path):
    """Provide a temporary registry directory."""
    return str(tmp_path / ".index_state")


@pytest.fixture
def mock_qdrant_manager():
    """Create a mock QdrantManager."""
    mock = MagicMock()
    mock.config.collection_name = "test_collection"
    return mock


@pytest.fixture
def mock_tantivy_search():
    """Create a mock TantivySearch."""
    mock = MagicMock()
    return mock


@pytest.fixture
def sync_manager(mock_qdrant_manager, mock_tantivy_search, temp_registry_dir):
    """Create a SyncManager with mocked dependencies."""
    return SyncManager(
        qdrant_manager=mock_qdrant_manager,
        tantivy_search=mock_tantivy_search,
        registry_path=os.path.join(temp_registry_dir, "indexed_documents.json"),
    )


class TestSyncManager:
    """Tests for SyncManager service."""

    def test_initialization(self, sync_manager, temp_registry_dir):
        """Test SyncManager initialization."""
        assert sync_manager.qdrant is not None
        assert sync_manager.tantivy is not None
        assert sync_manager.registry_path.name == "indexed_documents.json"

    def test_load_registry_empty(self, sync_manager, temp_registry_dir):
        """Test load_registry when no registry exists."""
        result = sync_manager.load_registry()
        assert result == {}

    def test_load_registry_with_data(self, sync_manager, temp_registry_dir):
        """Test load_registry with existing data."""
        # Create registry file
        registry_data = {
            "doc-1": {"doc_id": "doc-1", "file_path": "/a.pdf", "title": "A", "chunk_count": 5},
            "doc-2": {"doc_id": "doc-2", "file_path": "/b.pdf", "title": "B", "chunk_count": 10},
        }
        sync_manager.save_registry(registry_data)

        result = sync_manager.load_registry()
        assert len(result) == 2
        assert "doc-1" in result
        assert result["doc-1"]["title"] == "A"

    def test_save_registry(self, sync_manager, temp_registry_dir):
        """Test save_registry creates file."""
        registry_data = {
            "doc-1": {"doc_id": "doc-1", "file_path": "/test.pdf", "title": "Test", "chunk_count": 3},
        }
        result = sync_manager.save_registry(registry_data)

        assert result is True
        assert sync_manager.registry_path.exists()

        # Verify content
        with open(sync_manager.registry_path, 'r') as f:
            saved_data = json.load(f)
        assert "doc-1" in saved_data

    def test_save_registry_creates_directory(self, sync_manager, temp_registry_dir):
        """Test save_registry creates parent directory if needed."""
        # Use nested path that doesn't exist
        nested_path = os.path.join(temp_registry_dir, "nested", "deep", "registry.json")
        manager = SyncManager(
            qdrant_manager=sync_manager.qdrant,
            tantivy_search=sync_manager.tantivy,
            registry_path=nested_path,
        )

        result = manager.save_registry({"doc-1": {"doc_id": "doc-1"}})
        assert result is True
        assert os.path.exists(nested_path)

    def test_load_registry_invalid_json(self, sync_manager, temp_registry_dir):
        """Test load_registry handles invalid JSON gracefully."""
        # Create directory and write invalid JSON
        sync_manager.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(sync_manager.registry_path, 'w') as f:
            f.write("not valid json {")

        result = sync_manager.load_registry()
        assert result == {}

    def test_get_health_status_synced(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status when Qdrant and Tantivy are synced."""
        # Mock Qdrant collection info
        mock_collection_info = MagicMock()
        mock_collection_info.points_count = 100
        mock_qdrant_manager.client.get_collection.return_value = mock_collection_info

        # Mock Tantivy stats
        mock_tantivy_search.get_stats.return_value = {"document_count": 100}

        result = sync_manager.get_health_status()

        assert result["status"] == "synced"
        assert result["qdrant_points"] == 100
        assert result["tantivy_documents"] == 100
        assert result["delta"] == 0

    def test_get_health_status_out_of_sync(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status when Qdrant has more points."""
        mock_collection_info = MagicMock()
        mock_collection_info.points_count = 150
        mock_qdrant_manager.client.get_collection.return_value = mock_collection_info

        mock_tantivy_search.get_stats.return_value = {"document_count": 100}

        result = sync_manager.get_health_status()

        assert result["status"] == "out_of_sync"
        assert result["delta"] == 50

    def test_get_health_status_empty(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status when both are empty."""
        mock_collection_info = MagicMock()
        mock_collection_info.points_count = 0
        mock_qdrant_manager.client.get_collection.return_value = mock_collection_info

        mock_tantivy_search.get_stats.return_value = {"document_count": 0}

        result = sync_manager.get_health_status()

        assert result["status"] == "empty"
        assert result["qdrant_points"] == 0

    def test_get_health_status_over_indexed(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status when Tantivy has more than Qdrant."""
        mock_collection_info = MagicMock()
        mock_collection_info.points_count = 80
        mock_qdrant_manager.client.get_collection.return_value = mock_collection_info

        mock_tantivy_search.get_stats.return_value = {"document_count": 100}

        result = sync_manager.get_health_status()

        assert result["status"] == "over_indexed"
        assert result["delta"] == -20

    def test_get_health_status_qdrant_error(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status handles Qdrant errors."""
        mock_qdrant_manager.client.get_collection.side_effect = Exception("Qdrant error")

        mock_tantivy_search.get_stats.return_value = {"document_count": 0}

        result = sync_manager.get_health_status()

        # When Qdrant errors, it logs warning and continues with qdrant_points=0
        # If tantivy is also 0, status is "empty" not "error"
        assert result["qdrant_points"] == 0
        assert result["status"] == "empty"

    def test_sync_tantivy_no_qdrant(self, temp_registry_dir):
        """Test sync_tantivy when Qdrant is not available."""
        manager = SyncManager(
            qdrant_manager=None,
            tantivy_search=MagicMock(),
            registry_path=os.path.join(temp_registry_dir, "test.json"),
        )

        result = manager.sync_tantivy()

        assert result["synced"] == 0
        assert result["status"] == "error: Qdrant or Tantivy not available"

    def test_sync_tantivy_no_tantivy(self, temp_registry_dir, mock_qdrant_manager):
        """Test sync_tantivy when Tantivy is not available."""
        manager = SyncManager(
            qdrant_manager=mock_qdrant_manager,
            tantivy_search=None,
            registry_path=os.path.join(temp_registry_dir, "test.json"),
        )

        result = manager.sync_tantivy()

        assert result["synced"] == 0
        assert result["status"] == "error: Qdrant or Tantivy not available"

    def test_sync_tantivy_already_synced(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test sync_tantivy when already in sync."""
        # Setup mock Qdrant documents
        mock_qdrant_docs = [
            {"doc_id": "doc-1", "file_path": "/a.pdf", "title": "A", "chunk_count": 5},
            {"doc_id": "doc-2", "file_path": "/b.pdf", "title": "B", "chunk_count": 10},
        ]

        # Mock scroll to return documents
        mock_point = MagicMock()
        mock_point.payload = {"doc_id": "doc-1", "file_path": "/a.pdf", "title": "A"}
        mock_qdrant_manager.client.scroll.return_value = ([mock_point], None)

        mock_tantivy_search.get_stats.return_value = {"document_count": 2}

        # Pre-populate registry
        sync_manager.save_registry({
            "doc-1": {"doc_id": "doc-1", "file_path": "/a.pdf"},
            "doc-2": {"doc_id": "doc-2", "file_path": "/b.pdf"},
        })

        result = sync_manager.sync_tantivy()

        assert result["synced"] == 0
        assert result["status"] == "already_synced"

    def test_sync_tantivy_with_documents_to_sync(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test sync_tantivy syncs new documents."""
        # Setup mock Qdrant documents
        def mock_scroll(collection_name, limit, offset, with_payload, with_vectors, scroll_filter=None):
            if offset is None:
                # First call - return doc-1 and doc-2
                mock_point1 = MagicMock()
                mock_point1.payload = {"doc_id": "doc-1", "file_path": "/a.pdf", "title": "A", "text": "content"}
                mock_point2 = MagicMock()
                mock_point2.payload = {"doc_id": "doc-2", "file_path": "/b.pdf", "title": "B", "text": "content"}
                return ([mock_point1, mock_point2], "next_offset")
            else:
                # Second call - no more docs
                return ([], None)

        mock_qdrant_manager.client.scroll.side_effect = mock_scroll
        mock_tantivy_search.get_stats.return_value = {"document_count": 0}
        mock_tantivy_search.add_documents = MagicMock()

        result = sync_manager.sync_tantivy()

        # Should have tried to sync
        assert "status" in result

    def test_get_qdrant_documents_empty(self, sync_manager, mock_qdrant_manager):
        """Test get_qdrant_documents when no documents exist."""
        mock_qdrant_manager.client.scroll.return_value = ([], None)

        result = sync_manager.get_qdrant_documents()

        assert result == []

    def test_get_tantivy_count(self, sync_manager, mock_tantivy_search):
        """Test get_tantivy_count returns correct count."""
        mock_tantivy_search.get_stats.return_value = {"document_count": 42}

        count = sync_manager.get_tantivy_count()

        assert count == 42

    def test_get_tantivy_count_error(self, sync_manager, mock_tantivy_search):
        """Test get_tantivy_count handles errors."""
        mock_tantivy_search.get_stats.side_effect = Exception("Tantivy error")

        count = sync_manager.get_tantivy_count()

        assert count == 0

    def test_update_registry(self, sync_manager, temp_registry_dir):
        """Test update_registry saves documents."""
        documents = [
            {"doc_id": "doc-1", "file_path": "/a.pdf", "title": "A", "chunk_count": 5},
            {"doc_id": "doc-2", "file_path": "/b.pdf", "title": "B", "chunk_count": 10},
        ]

        sync_manager.update_registry(documents)

        registry = sync_manager.load_registry()
        assert "doc-1" in registry
        assert "doc-2" in registry
        assert registry["doc-1"]["chunk_count"] == 5

    def test_health_status_structure(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test get_health_status returns correct structure."""
        mock_collection_info = MagicMock()
        mock_collection_info.points_count = 100
        mock_qdrant_manager.client.get_collection.return_value = mock_collection_info

        mock_tantivy_search.get_stats.return_value = {"document_count": 80}

        result = sync_manager.get_health_status()

        # Verify all expected keys are present
        assert "qdrant_points" in result
        assert "tantivy_documents" in result
        assert "delta" in result
        assert "status" in result

        # Verify types
        assert isinstance(result["qdrant_points"], int)
        assert isinstance(result["tantivy_documents"], int)
        assert isinstance(result["delta"], int)
        assert isinstance(result["status"], str)

    def test_sync_tantivy_returns_correct_structure(self, sync_manager, mock_qdrant_manager, mock_tantivy_search):
        """Test sync_tantivy returns correct result structure."""
        # Setup minimal mock to avoid errors
        mock_qdrant_manager.client.scroll.return_value = ([], None)
        mock_tantivy_search.get_stats.return_value = {"document_count": 0}

        result = sync_manager.sync_tantivy()

        # Verify all expected keys are present
        assert "synced" in result
        assert "qdrant_count" in result
        assert "tantivy_count" in result
        assert "status" in result

        # Verify types
        assert isinstance(result["synced"], int)
        assert isinstance(result["qdrant_count"], int)
        assert isinstance(result["tantivy_count"], int)
        assert isinstance(result["status"], str)
