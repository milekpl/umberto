"""
Unit tests for error data models.

Tests ErrorPhase, ErrorSeverity enums, IndexingError to_dict/from_dict,
and ErrorSummary.
"""

import pytest
from src.models.errors import (
    ErrorPhase,
    ErrorSeverity,
    IndexingError,
    ErrorSummary,
)


class TestErrorPhase:
    """Tests for ErrorPhase enum."""

    def test_error_phase_values(self):
        """Test ErrorPhase enum has all expected values."""
        assert ErrorPhase.EXTRACTION.value == "extraction"
        assert ErrorPhase.CHUNKING.value == "chunking"
        assert ErrorPhase.EMBEDDING.value == "embedding"
        assert ErrorPhase.QDRANT.value == "qdrant"
        assert ErrorPhase.TANTIVY.value == "tantivy"
        assert ErrorPhase.WHOOSH.value == "whoosh"
        assert ErrorPhase.CHECKPOINT.value == "checkpoint"

    def test_error_phase_count(self):
        """Test ErrorPhase has expected number of values."""
        assert len(ErrorPhase) == 7


class TestErrorSeverity:
    """Tests for ErrorSeverity enum."""

    def test_error_severity_values(self):
        """Test ErrorSeverity enum has all expected values."""
        assert ErrorSeverity.WARNING.value == "warning"
        assert ErrorSeverity.ERROR.value == "error"
        assert ErrorSeverity.CRITICAL.value == "critical"

    def test_error_severity_count(self):
        """Test ErrorSeverity has expected number of values."""
        assert len(ErrorSeverity) == 3


class TestIndexingError:
    """Tests for IndexingError data model."""

    def test_creation(self):
        """Test IndexingError creation with required fields."""
        error = IndexingError(
            timestamp="2024-01-15T10:00:00",
            indexing_run_id="run-123",
            phase=ErrorPhase.EXTRACTION,
            file_path="/path/to/file.pdf",
            error_type="ParseError",
            error_message="Failed to parse PDF",
            error_traceback="Traceback (most recent call last):...",
            severity=ErrorSeverity.ERROR,
            recoverable=True,
        )
        assert error.timestamp == "2024-01-15T10:00:00"
        assert error.indexing_run_id == "run-123"
        assert error.phase == ErrorPhase.EXTRACTION
        assert error.error_type == "ParseError"
        assert error.severity == ErrorSeverity.ERROR
        assert error.recoverable is True

    def test_creation_with_optional_fields(self):
        """Test IndexingError creation with optional fields."""
        error = IndexingError(
            timestamp="2024-01-15T10:00:00",
            indexing_run_id="run-456",
            phase=ErrorPhase.EMBEDDING,
            file_path="/doc.pdf",
            error_type="ModelError",
            error_message="Embedding failed",
            error_traceback="...",
            severity=ErrorSeverity.CRITICAL,
            recoverable=False,
            document_id="doc-123",
            chunk_id="chunk-456",
            chunk_index=5,
            suggested_action="Check model availability",
        )
        assert error.document_id == "doc-123"
        assert error.chunk_id == "chunk-456"
        assert error.chunk_index == 5
        assert error.suggested_action == "Check model availability"

    def test_to_dict(self):
        """Test IndexingError serialization to dict."""
        error = IndexingError(
            timestamp="2024-01-15T10:00:00",
            indexing_run_id="run-789",
            phase=ErrorPhase.QDRANT,
            file_path="/test.pdf",
            error_type="ConnectionError",
            error_message="Cannot connect to Qdrant",
            error_traceback="...",
            severity=ErrorSeverity.ERROR,
            recoverable=True,
        )
        result = error.to_dict()
        assert isinstance(result, dict)
        assert result["timestamp"] == "2024-01-15T10:00:00"
        assert result["phase"] == "qdrant"  # Enum value, not name
        assert result["severity"] == "error"
        assert result["error_type"] == "ConnectionError"

    def test_from_dict(self):
        """Test IndexingError deserialization from dict."""
        data = {
            "timestamp": "2024-02-01T12:00:00",
            "indexing_run_id": "run-abc",
            "phase": "embedding",
            "file_path": "/source.doc",
            "error_type": "ModelError",
            "error_message": "Model not loaded",
            "error_traceback": "...",
            "severity": "critical",
            "recoverable": False,
            "document_id": "doc-999",
            "chunk_id": None,
            "chunk_index": 10,
            "suggested_action": "Reload model",
        }
        error = IndexingError.from_dict(data)
        assert error.timestamp == "2024-02-01T12:00:00"
        assert error.phase == ErrorPhase.EMBEDDING
        assert error.severity == ErrorSeverity.CRITICAL
        assert error.document_id == "doc-999"
        assert error.chunk_index == 10

    def test_roundtrip_serialization(self):
        """Test IndexingError to_dict and from_dict roundtrip."""
        original = IndexingError(
            timestamp="2024-03-01T09:00:00",
            indexing_run_id="run-roundtrip",
            phase=ErrorPhase.WHOOSH,
            file_path="/index.pdf",
            error_type="IndexError",
            error_message="Write failed",
            error_traceback="stack",
            severity=ErrorSeverity.WARNING,
            recoverable=True,
            document_id="doc-111",
        )
        data = original.to_dict()
        restored = IndexingError.from_dict(data)
        assert restored.timestamp == original.timestamp
        assert restored.phase == original.phase
        assert restored.severity == original.severity
        assert restored.file_path == original.file_path

    def test_from_dict_invalid_phase(self):
        """Test IndexingError from_dict with invalid phase value."""
        data = {
            "timestamp": "2024-01-01T00:00:00",
            "indexing_run_id": "run-1",
            "phase": "invalid_phase",
            "file_path": "/test.pdf",
            "error_type": "Error",
            "error_message": "msg",
            "error_traceback": "",
            "severity": "error",
            "recoverable": True,
        }
        with pytest.raises(ValueError):
            IndexingError.from_dict(data)

    def test_from_dict_invalid_severity(self):
        """Test IndexingError from_dict with invalid severity value."""
        data = {
            "timestamp": "2024-01-01T00:00:00",
            "indexing_run_id": "run-1",
            "phase": "extraction",
            "file_path": "/test.pdf",
            "error_type": "Error",
            "error_message": "msg",
            "error_traceback": "",
            "severity": "invalid_severity",
            "recoverable": True,
        }
        with pytest.raises(ValueError):
            IndexingError.from_dict(data)


class TestErrorSummary:
    """Tests for ErrorSummary data model."""

    def test_creation(self):
        """Test ErrorSummary creation."""
        summary = ErrorSummary(
            total_errors=10,
            critical_count=2,
            error_count=5,
            warning_count=3,
            by_phase={
                ErrorPhase.EXTRACTION: 3,
                ErrorPhase.EMBEDDING: 4,
                ErrorPhase.QDRANT: 3,
            },
            failed_files=["/a.pdf", "/b.pdf", "/c.pdf"],
        )
        assert summary.total_errors == 10
        assert summary.critical_count == 2
        assert summary.error_count == 5
        assert summary.warning_count == 3
        assert len(summary.failed_files) == 3

    def test_to_dict(self):
        """Test ErrorSummary serialization."""
        summary = ErrorSummary(
            total_errors=5,
            critical_count=1,
            error_count=2,
            warning_count=2,
            by_phase={
                ErrorPhase.CHUNKING: 2,
                ErrorPhase.WHOOSH: 3,
            },
            failed_files=["/1.pdf"],
        )
        result = summary.to_dict()
        assert result["total_errors"] == 5
        assert result["by_phase"]["chunking"] == 2
        assert result["by_phase"]["whoosh"] == 3
        assert "/1.pdf" in result["failed_files"]

    def test_from_dict(self):
        """Test ErrorSummary deserialization."""
        data = {
            "total_errors": 8,
            "critical_count": 1,
            "error_count": 4,
            "warning_count": 3,
            "by_phase": {
                "extraction": 2,
                "embedding": 3,
                "qdrant": 2,
                "whoosh": 1,
            },
            "failed_files": ["/x.pdf", "/y.pdf"],
        }
        summary = ErrorSummary.from_dict(data)
        assert summary.total_errors == 8
        assert summary.by_phase[ErrorPhase.EXTRACTION] == 2
        assert summary.by_phase[ErrorPhase.EMBEDDING] == 3
        assert len(summary.failed_files) == 2

    def test_roundtrip_serialization(self):
        """Test ErrorSummary to_dict and from_dict roundtrip."""
        original = ErrorSummary(
            total_errors=15,
            critical_count=3,
            error_count=7,
            warning_count=5,
            by_phase={
                ErrorPhase.EXTRACTION: 5,
                ErrorPhase.CHUNKING: 3,
                ErrorPhase.EMBEDDING: 4,
                ErrorPhase.QDRANT: 2,
                ErrorPhase.WHOOSH: 1,
            },
            failed_files=["/f1.pdf", "/f2.pdf", "/f3.pdf"],
        )
        data = original.to_dict()
        restored = ErrorSummary.from_dict(data)
        assert restored.total_errors == original.total_errors
        assert restored.critical_count == original.critical_count
        assert ErrorPhase.CHUNKING in restored.by_phase
        assert len(restored.failed_files) == 3

    def test_empty_summary(self):
        """Test ErrorSummary with no errors."""
        summary = ErrorSummary(
            total_errors=0,
            critical_count=0,
            error_count=0,
            warning_count=0,
            by_phase={},
            failed_files=[],
        )
        assert summary.total_errors == 0
        assert len(summary.failed_files) == 0

    def test_single_phase_summary(self):
        """Test ErrorSummary with errors in single phase."""
        summary = ErrorSummary(
            total_errors=3,
            critical_count=0,
            error_count=1,
            warning_count=2,
            by_phase={
                ErrorPhase.EXTRACTION: 3,
            },
            failed_files=["/a.pdf"],
        )
        result = summary.to_dict()
        assert result["by_phase"]["extraction"] == 3
