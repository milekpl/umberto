"""
Unit tests for checkpoint data models.

Tests CheckpointConfig, IndexingCheckpoint, IndexedDocumentInfo,
FailedDocumentInfo, ErrorEntry, IndexingStats, and DurableIndexingResult.
"""

import pytest
from datetime import datetime
from src.models.checkpoint import (
    CheckpointConfig,
    IndexedDocumentInfo,
    FailedDocumentInfo,
    ErrorEntry,
    IndexingStats,
    IndexingCheckpoint,
    DurableIndexingResult,
)


class TestCheckpointConfig:
    """Tests for CheckpointConfig serialization/deserialization."""

    def test_default_values(self):
        """Test CheckpointConfig has correct default values."""
        from src.config import LOGS_DIR
        config = CheckpointConfig()
        assert config.commit_every_documents == 50
        assert config.commit_every_seconds == 60
        # None = the service-level default (canonical CHECKPOINTS_DIR/<collection>)
        assert config.checkpoint_dir is None
        assert config.skip_errors is True
        assert config.max_retries == 1
        # Normal indexing writes Tantivy incrementally per document, so the
        # expensive full Qdrant->Tantivy resync is OFF by default (kept as an
        # explicit repair option: CheckpointConfig(sync_tantivy=True)).
        assert config.sync_tantivy is False
        assert config.error_log_path == str(LOGS_DIR)
        assert config.verbose is False

    def test_custom_values(self):
        """Test CheckpointConfig with custom values."""
        config = CheckpointConfig(
            commit_every_documents=100,
            commit_every_seconds=120,
            checkpoint_dir="/custom/path",
            skip_errors=False,
            max_retries=3,
            sync_tantivy=False,
            error_log_path="/custom/logs",
            verbose=True,
        )
        assert config.commit_every_documents == 100
        assert config.commit_every_seconds == 120
        assert config.checkpoint_dir == "/custom/path"
        assert config.skip_errors is False
        assert config.max_retries == 3
        assert config.sync_tantivy is False
        assert config.error_log_path == "/custom/logs"
        assert config.verbose is True

    def test_to_dict(self):
        """Test CheckpointConfig serialization to dict."""
        config = CheckpointConfig(
            commit_every_documents=25,
            max_retries=2,
        )
        result = config.to_dict()
        assert isinstance(result, dict)
        assert result["commit_every_documents"] == 25
        assert result["max_retries"] == 2

    def test_from_dict(self):
        """Test CheckpointConfig deserialization from dict."""
        data = {
            "commit_every_documents": 75,
            "commit_every_seconds": 30,
            "checkpoint_dir": "/test/dir",
            "skip_errors": True,
            "max_retries": 5,
            "sync_tantivy": True,
            "error_log_path": "/test/logs",
            "verbose": True,
        }
        config = CheckpointConfig.from_dict(data)
        assert config.commit_every_documents == 75
        assert config.commit_every_seconds == 30
        assert config.checkpoint_dir == "/test/dir"
        assert config.skip_errors is True
        assert config.max_retries == 5
        assert config.sync_tantivy is True
        assert config.verbose is True

    def test_roundtrip_serialization(self):
        """Test CheckpointConfig to_dict and from_dict roundtrip."""
        original = CheckpointConfig(
            commit_every_documents=150,
            checkpoint_dir="/roundtrip/path",
            verbose=True,
        )
        data = original.to_dict()
        restored = CheckpointConfig.from_dict(data)
        assert restored.commit_every_documents == original.commit_every_documents
        assert restored.checkpoint_dir == original.checkpoint_dir
        assert restored.verbose == original.verbose


class TestIndexedDocumentInfo:
    """Tests for IndexedDocumentInfo data model."""

    def test_creation(self):
        """Test IndexedDocumentInfo creation."""
        info = IndexedDocumentInfo(
            doc_id="doc-123",
            file_path="/path/to/file.pdf",
            title="Test Document",
            chunk_count=10,
            indexed_at="2024-01-15T10:30:00",
            qdrant_point_ids=["pt-1", "pt-2", "pt-3"],
        )
        assert info.doc_id == "doc-123"
        assert info.file_path == "/path/to/file.pdf"
        assert info.title == "Test Document"
        assert info.chunk_count == 10
        assert info.indexed_at == "2024-01-15T10:30:00"
        assert len(info.qdrant_point_ids) == 3

    def test_to_dict(self):
        """Test IndexedDocumentInfo serialization."""
        info = IndexedDocumentInfo(
            doc_id="doc-456",
            file_path="/test.pdf",
            title="Test",
            chunk_count=5,
            indexed_at="2024-02-01",
            qdrant_point_ids=["p1", "p2"],
        )
        result = info.to_dict()
        assert result["doc_id"] == "doc-456"
        assert result["qdrant_point_ids"] == ["p1", "p2"]

    def test_from_dict(self):
        """Test IndexedDocumentInfo deserialization."""
        data = {
            "doc_id": "doc-789",
            "file_path": "/source.doc",
            "title": "Source",
            "chunk_count": 8,
            "indexed_at": "2024-03-01T12:00:00",
            "qdrant_point_ids": ["id1", "id2", "id3"],
        }
        info = IndexedDocumentInfo.from_dict(data)
        assert info.doc_id == "doc-789"
        assert info.chunk_count == 8
        assert len(info.qdrant_point_ids) == 3


class TestFailedDocumentInfo:
    """Tests for FailedDocumentInfo data model."""

    def test_creation_with_defaults(self):
        """Test FailedDocumentInfo creation with default retry_count."""
        info = FailedDocumentInfo(
            file_path="/failed/file.pdf",
            error_type="extraction",
            error_message="Parse error",
            error_traceback="Traceback...",
            attempted_at="2024-01-15T10:00:00",
        )
        assert info.file_path == "/failed/file.pdf"
        assert info.error_type == "extraction"
        assert info.retry_count == 0

    def test_creation_with_retries(self):
        """Test FailedDocumentInfo creation with retry_count."""
        info = FailedDocumentInfo(
            file_path="/failed/file.pdf",
            error_type="embedding",
            error_message="Model error",
            error_traceback="",
            attempted_at="2024-01-15T11:00:00",
            retry_count=2,
        )
        assert info.retry_count == 2

    def test_to_dict(self):
        """Test FailedDocumentInfo serialization."""
        info = FailedDocumentInfo(
            file_path="/error.pdf",
            error_type="qdrant",
            error_message="Connection failed",
            error_traceback="...",
            attempted_at="2024-01-15",
            retry_count=1,
        )
        result = info.to_dict()
        assert result["error_type"] == "qdrant"
        assert result["retry_count"] == 1

    def test_from_dict(self):
        """Test FailedDocumentInfo deserialization."""
        data = {
            "file_path": "/test/error.doc",
            "error_type": "tantivy",
            "error_message": "Index error",
            "error_traceback": "stack...",
            "attempted_at": "2024-01-20T09:00:00",
            "retry_count": 3,
        }
        info = FailedDocumentInfo.from_dict(data)
        assert info.error_type == "tantivy"
        assert info.retry_count == 3


class TestErrorEntry:
    """Tests for ErrorEntry data model."""

    def test_creation_with_defaults(self):
        """Test ErrorEntry creation with default values."""
        entry = ErrorEntry(
            timestamp="2024-01-15T10:00:00",
            error_type="ValueError",
            severity="error",
            file_path="/path/to/file.pdf",
        )
        assert entry.message == ""
        assert entry.traceback == ""
        assert entry.recoverable is True
        assert entry.document_id is None
        assert entry.chunk_id is None

    def test_creation_full(self):
        """Test ErrorEntry creation with all fields."""
        entry = ErrorEntry(
            timestamp="2024-01-15T10:00:00",
            error_type="RuntimeError",
            severity="critical",
            file_path="/path/to/file.pdf",
            document_id="doc-123",
            chunk_id="chunk-456",
            message="Processing failed",
            traceback="Full traceback here",
            recoverable=False,
        )
        assert entry.document_id == "doc-123"
        assert entry.chunk_id == "chunk-456"
        assert entry.recoverable is False

    def test_to_dict(self):
        """Test ErrorEntry serialization."""
        entry = ErrorEntry(
            timestamp="2024-01-15T10:00:00",
            error_type="KeyError",
            severity="warning",
            file_path="/test.pdf",
            message="Missing key",
        )
        result = entry.to_dict()
        assert result["severity"] == "warning"
        assert result["message"] == "Missing key"

    def test_from_dict(self):
        """Test ErrorEntry deserialization."""
        data = {
            "timestamp": "2024-02-01T12:00:00",
            "error_type": "IOError",
            "severity": "error",
            "file_path": "/io/error.pdf",
            "document_id": None,
            "chunk_id": "ch-1",
            "message": "File not found",
            "traceback": "",
            "recoverable": True,
        }
        entry = ErrorEntry.from_dict(data)
        assert entry.error_type == "IOError"
        assert entry.chunk_id == "ch-1"


class TestIndexingStats:
    """Tests for IndexingStats data model."""

    def test_default_values(self):
        """Test IndexingStats default values."""
        stats = IndexingStats()
        assert stats.total_files == 0
        assert stats.processed_files == 0
        assert stats.successful_files == 0
        assert stats.failed_files == 0
        assert stats.total_documents == 0
        assert stats.total_chunks == 0
        assert stats.total_embedding_time_ms == 0
        assert stats.total_qdrant_time_ms == 0
        assert stats.total_tantivy_time_ms == 0
        assert stats.total_tantivy_time_ms == 0
        assert stats.last_file_processed is None

    def test_custom_values(self):
        """Test IndexingStats with custom values."""
        stats = IndexingStats(
            total_files=100,
            processed_files=50,
            successful_files=45,
            failed_files=5,
            total_documents=50,
            total_chunks=500,
            total_embedding_time_ms=10000,
            total_qdrant_time_ms=5000,
            total_tantivy_time_ms=3000,
            last_file_processed="/path/to/last.pdf",
        )
        assert stats.total_files == 100
        assert stats.successful_files == 45
        assert stats.failed_files == 5
        assert stats.last_file_processed == "/path/to/last.pdf"

    def test_to_dict(self):
        """Test IndexingStats serialization."""
        stats = IndexingStats(total_files=10, successful_files=8)
        result = stats.to_dict()
        assert result["total_files"] == 10
        assert result["successful_files"] == 8

    def test_from_dict(self):
        """Test IndexingStats deserialization."""
        data = {
            "total_files": 20,
            "processed_files": 15,
            "successful_files": 12,
            "failed_files": 3,
            "total_documents": 15,
            "total_chunks": 150,
            "total_embedding_time_ms": 5000,
            "total_qdrant_time_ms": 2000,
            "total_tantivy_time_ms": 1000,
            "last_file_processed": "/final.pdf",
        }
        stats = IndexingStats.from_dict(data)
        assert stats.total_files == 20
        assert stats.successful_files == 12


class TestIndexingCheckpoint:
    """Tests for IndexingCheckpoint data model."""

    def test_default_values(self):
        """Test IndexingCheckpoint default values."""
        checkpoint = IndexingCheckpoint()
        assert checkpoint.version == "1.0"
        assert checkpoint.run_id  # UUID should be generated
        assert checkpoint.status == "in_progress"
        assert checkpoint.files_to_index == []
        assert checkpoint.current_file_index == 0
        assert checkpoint.indexed_documents == []
        assert checkpoint.failed_documents == []
        assert checkpoint.stats is not None

    def test_custom_status(self):
        """Test IndexingCheckpoint with custom status."""
        checkpoint = IndexingCheckpoint(status="completed")
        assert checkpoint.status == "completed"

    def test_to_dict(self):
        """Test IndexingCheckpoint serialization."""
        config = CheckpointConfig(commit_every_documents=100)
        checkpoint = IndexingCheckpoint(
            status="in_progress",
            files_to_index=["/a.pdf", "/b.pdf"],
            current_file_index=1,
        )
        checkpoint.config_snapshot = config
        result = checkpoint.to_dict()
        assert result["status"] == "in_progress"
        assert result["current_file_index"] == 1
        assert len(result["files_to_index"]) == 2

    def test_from_dict(self):
        """Test IndexingCheckpoint deserialization."""
        data = {
            "version": "1.0",
            "run_id": "test-run-123",
            "status": "paused",
            "files_to_index": ["/1.pdf", "/2.pdf"],
            "current_file_index": 2,
            "indexed_documents": [],
            "failed_documents": [],
            "started_at": "2024-01-15T10:00:00",
            "last_updated_at": "2024-01-15T11:00:00",
            "last_checkpoint_at": "2024-01-15T11:00:00",
            "config_snapshot": {
                "commit_every_documents": 50,
                "commit_every_seconds": 60,
                "checkpoint_dir": "./data/.checkpoints",
                "skip_errors": True,
                "max_retries": 1,
                "sync_tantivy": True,
                "error_log_path": "./data/.logs",
                "verbose": False,
            },
            "stats": {
                "total_files": 10,
                "processed_files": 5,
                "successful_files": 4,
                "failed_files": 1,
                "total_documents": 5,
                "total_chunks": 50,
                "total_embedding_time_ms": 1000,
                "total_qdrant_time_ms": 500,
                "total_tantivy_time_ms": 300,
                "last_file_processed": None,
            },
            "error_log": [],
        }
        checkpoint = IndexingCheckpoint.from_dict(data)
        assert checkpoint.run_id == "test-run-123"
        assert checkpoint.status == "paused"
        assert checkpoint.current_file_index == 2
        assert checkpoint.stats.total_files == 10


class TestDurableIndexingResult:
    """Tests for DurableIndexingResult data model."""

    def test_creation(self):
        """Test DurableIndexingResult creation."""
        result = DurableIndexingResult(
            success=True,
            total_files=100,
            successful_files=95,
            failed_files=5,
            total_chunks=1000,
            errors=[],
            duration_seconds=120.5,
        )
        assert result.success is True
        assert result.total_files == 100
        assert result.successful_files == 95

    def test_to_dict(self):
        """Test DurableIndexingResult serialization."""
        result = DurableIndexingResult(
            success=False,
            total_files=50,
            successful_files=45,
            failed_files=5,
            total_chunks=500,
            errors=[],
            duration_seconds=60.0,
        )
        result_dict = result.to_dict()
        assert result_dict["success"] is False
        assert result_dict["duration_seconds"] == 60.0

    def test_to_dict_with_errors(self):
        """Test DurableIndexingResult serialization with errors."""
        error = ErrorEntry(
            timestamp="2024-01-15T10:00:00",
            error_type="ValueError",
            severity="error",
            file_path="/error.pdf",
        )
        result = DurableIndexingResult(
            success=False,
            total_files=10,
            successful_files=8,
            failed_files=2,
            total_chunks=20,
            errors=[error],
            duration_seconds=30.0,
        )
        result_dict = result.to_dict()
        assert len(result_dict["errors"]) == 1
        assert result_dict["errors"][0]["error_type"] == "ValueError"

    def test_from_dict(self):
        """Test DurableIndexingResult deserialization."""
        data = {
            "success": True,
            "total_files": 25,
            "successful_files": 24,
            "failed_files": 1,
            "total_chunks": 250,
            "errors": [],
            "duration_seconds": 45.5,
        }
        result = DurableIndexingResult.from_dict(data)
        assert result.success is True
        assert result.total_files == 25

    def test_from_dict_with_errors(self):
        """Test DurableIndexingResult deserialization with errors."""
        data = {
            "success": False,
            "total_files": 10,
            "successful_files": 9,
            "failed_files": 1,
            "total_chunks": 100,
            "errors": [
                {
                    "timestamp": "2024-01-15T10:00:00",
                    "error_type": "KeyError",
                    "severity": "error",
                    "file_path": "/test.pdf",
                    "document_id": None,
                    "chunk_id": None,
                    "message": "Missing key",
                    "traceback": "",
                    "recoverable": True,
                }
            ],
            "duration_seconds": 10.0,
        }
        result = DurableIndexingResult.from_dict(data)
        assert len(result.errors) == 1
        assert result.errors[0].error_type == "KeyError"


class TestCheckpointDetailCap:
    """Long runs must not grow the serialized checkpoint O(n) per file.

    Totals live in IndexingStats; the per-document lists are diagnostic
    detail. Without a cap, save_checkpoint rewrites an ever-larger JSON on
    every commit -> O(n^2) I/O on long runs.
    """

    def _checkpoint(self):
        from src.models.checkpoint import (
            IndexingCheckpoint, IndexedDocumentInfo, FailedDocumentInfo,
            IndexingStats,
        )
        return IndexingCheckpoint(
            run_id="cap-run",
            status="in_progress",
            files_to_index=["a.txt"],
            current_file_index=0,
            stats=IndexingStats(),
        )

    @staticmethod
    def _indexed(i):
        from src.models.checkpoint import IndexedDocumentInfo
        return IndexedDocumentInfo(
            doc_id=f"doc-{i}", file_path=f"f{i}.txt", title="t",
            chunk_count=1, indexed_at="2026-01-01T00:00:00", qdrant_point_ids=[],
        )

    @staticmethod
    def _failed(i):
        from src.models.checkpoint import FailedDocumentInfo
        return FailedDocumentInfo(
            file_path=f"bad{i}.txt", error_type="indexing",
            error_message=f"boom {i}", error_traceback="",
            attempted_at="2026-01-01T00:00:00",
        )

    def test_indexed_documents_capped_to_most_recent(self):
        from src.models.checkpoint import IndexedDocumentInfo

        cp = self._checkpoint()
        for i in range(500):
            cp.indexed_documents.append(self._indexed(i))
        cp.stats.successful_files = 500
        cp.prune_detail_lists()

        assert len(cp.indexed_documents) == 200
        # Most RECENT entries survive
        assert cp.indexed_documents[-1].doc_id == "doc-499"
        assert cp.indexed_documents[0].doc_id == "doc-300"
        # Totals untouched
        assert cp.stats.successful_files == 500

    def test_failed_documents_capped_to_most_recent(self):
        from src.models.checkpoint import FailedDocumentInfo

        cp = self._checkpoint()
        for i in range(60):
            cp.failed_documents.append(self._failed(i))
        cp.stats.failed_files = 60
        cp.prune_detail_lists()

        assert len(cp.failed_documents) == 50
        assert cp.failed_documents[-1].error_message == "boom 59"
        assert cp.stats.failed_files == 60

    def test_small_checkpoints_untouched(self):
        from src.models.checkpoint import IndexedDocumentInfo

        cp = self._checkpoint()
        cp.indexed_documents.append(self._indexed(1))
        cp.prune_detail_lists()
        assert len(cp.indexed_documents) == 1
