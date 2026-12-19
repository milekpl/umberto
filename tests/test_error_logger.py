"""
Unit tests for ErrorLogger service.

Tests log_exception, log_error, get_errors, get_error_summary,
save_error_log, and clear_errors.
"""

import pytest
import json
import os
from unittest.mock import patch, MagicMock

from src.services.error_logger import ErrorLogger
from src.models.errors import (
    ErrorPhase,
    ErrorSeverity,
    IndexingError,
    ErrorSummary,
)


@pytest.fixture
def temp_log_dir(tmp_path):
    """Provide a temporary log directory."""
    return str(tmp_path / ".logs")


@pytest.fixture
def error_logger(temp_log_dir):
    """Create an ErrorLogger with temporary directory."""
    return ErrorLogger(log_dir=temp_log_dir, run_id="test-run-123")


class TestErrorLogger:
    """Tests for ErrorLogger service."""

    def test_initialization(self, temp_log_dir):
        """Test ErrorLogger initialization creates log directory."""
        logger = ErrorLogger(log_dir=temp_log_dir, run_id="init-test")
        assert logger.run_id == "init-test"
        assert os.path.exists(temp_log_dir)
        assert logger.errors == []

    def test_initialization_generates_run_id(self, temp_log_dir):
        """Test ErrorLogger generates run_id if not provided."""
        logger = ErrorLogger(log_dir=temp_log_dir)
        assert logger.run_id is not None

    def test_log_exception(self, error_logger):
        """Test log_exception creates IndexingError."""
        try:
            raise ValueError("Test error message")
        except ValueError as e:
            error = error_logger.log_exception(
                phase="extraction",
                file_path="/test/file.pdf",
                exception=e,
                severity="error",
                recoverable=True,
            )

        assert error is not None
        assert isinstance(error, IndexingError)
        assert error.phase == ErrorPhase.EXTRACTION
        assert error.file_path == "/test/file.pdf"
        assert error.error_type == "ValueError"
        assert error.severity == ErrorSeverity.ERROR

    def test_log_exception_with_optional_fields(self, error_logger):
        """Test log_exception with optional document/chunk fields."""
        try:
            raise RuntimeError("Chunk processing failed")
        except RuntimeError as e:
            error = error_logger.log_exception(
                phase="embedding",
                file_path="/doc.pdf",
                document_id="doc-123",
                chunk_id="chunk-456",
                chunk_index=5,
                exception=e,
                severity="critical",
                recoverable=False,
                suggested_action="Check embedding model",
            )

        assert error.document_id == "doc-123"
        assert error.chunk_id == "chunk-456"
        assert error.chunk_index == 5
        assert error.recoverable is False
        assert error.suggested_action == "Check embedding model"

    def test_log_exception_without_exception(self, error_logger):
        """Test log_exception when no exception is provided."""
        error = error_logger.log_exception(
            phase="chunking",
            file_path="/noexcept.pdf",
            exception=None,
            severity="warning",
        )

        assert error.error_type == "UnknownError"
        assert error.error_message == "No exception details"

    def test_log_exception_invalid_phase(self, error_logger):
        """Test log_exception with invalid phase defaults to EXTRACTION."""
        try:
            raise Exception("test")
        except Exception as e:
            error = error_logger.log_exception(
                phase="invalid_phase",
                file_path="/test.pdf",
                exception=e,
            )

        assert error.phase == ErrorPhase.EXTRACTION

    def test_log_error(self, error_logger):
        """Test log_error creates IndexingError without exception."""
        error = error_logger.log_error(
            phase="qdrant",
            file_path="/qdrant/error.pdf",
            message="Connection refused",
            error_type="ConnectionError",
            severity="error",
            recoverable=True,
        )

        assert error is not None
        assert error.phase == ErrorPhase.QDRANT
        assert error.file_path == "/qdrant/error.pdf"
        assert error.error_message == "Connection refused"
        assert error.error_type == "ConnectionError"
        assert error.error_traceback == ""

    def test_log_error_with_optional_fields(self, error_logger):
        """Test log_error with optional fields."""
        error = error_logger.log_error(
            phase="tantivy",
            file_path="/tantivy/index.pdf",
            message="Index write failed",
            error_type="WriteError",
            document_id="doc-999",
            severity="warning",
            recoverable=True,
            suggested_action="Check disk space",
        )

        assert error.document_id == "doc-999"
        assert error.suggested_action == "Check disk space"

    def test_log_error_invalid_severity(self, error_logger):
        """Test log_error with invalid severity defaults to ERROR."""
        error = error_logger.log_error(
            phase="extraction",
            file_path="/test.pdf",
            message="test",
            error_type="Error",
            severity="invalid_severity",
        )

        assert error.severity == ErrorSeverity.ERROR

    def test_get_errors(self, error_logger):
        """Test get_errors returns all logged errors."""
        # Log some errors
        error_logger.log_error(
            phase="extraction",
            file_path="/a.pdf",
            message="Error A",
            error_type="ErrorA",
        )
        error_logger.log_error(
            phase="embedding",
            file_path="/b.pdf",
            message="Error B",
            error_type="ErrorB",
        )

        errors = error_logger.get_errors()
        assert len(errors) == 2
        assert errors[0].file_path == "/a.pdf"
        assert errors[1].file_path == "/b.pdf"

    def test_get_error_summary(self, error_logger):
        """Test get_error_summary aggregates errors correctly."""
        # Log various errors
        error_logger.log_error(
            phase="extraction",
            file_path="/a.pdf",
            message="Warning 1",
            error_type="Warning",
            severity="warning",
        )
        error_logger.log_error(
            phase="extraction",
            file_path="/b.pdf",
            message="Error 1",
            error_type="Error1",
            severity="error",
        )
        error_logger.log_error(
            phase="embedding",
            file_path="/c.pdf",
            message="Critical error",
            error_type="Critical",
            severity="critical",
        )
        error_logger.log_error(
            phase="qdrant",
            file_path="/d.pdf",
            message="Error 2",
            error_type="Error2",
            severity="error",
        )

        summary = error_logger.get_error_summary()

        assert summary.total_errors == 4
        assert summary.warning_count == 1
        assert summary.error_count == 2
        assert summary.critical_count == 1
        assert summary.by_phase[ErrorPhase.EXTRACTION] == 2
        assert summary.by_phase[ErrorPhase.EMBEDDING] == 1
        assert summary.by_phase[ErrorPhase.QDRANT] == 1
        assert "/a.pdf" in summary.failed_files
        assert "/b.pdf" in summary.failed_files

    def test_get_error_summary_empty(self, error_logger):
        """Test get_error_summary with no errors."""
        summary = error_logger.get_error_summary()

        assert summary.total_errors == 0
        assert summary.warning_count == 0
        assert summary.error_count == 0
        assert summary.critical_count == 0
        assert summary.failed_files == []

    def test_save_error_log(self, error_logger, temp_log_dir):
        """Test save_error_log writes errors to file."""
        # Log some errors
        error_logger.log_error(
            phase="extraction",
            file_path="/test.pdf",
            message="Test error",
            error_type="TestError",
        )

        filepath = error_logger.save_error_log()

        assert os.path.exists(filepath)

        # Verify content
        with open(filepath, 'r') as f:
            data = json.load(f)

        assert data["run_id"] == "test-run-123"
        assert data["error_count"] == 1
        assert len(data["errors"]) == 1
        assert data["errors"][0]["file_path"] == "/test.pdf"

    def test_save_error_log_empty(self, error_logger, temp_log_dir):
        """Test save_error_log with no errors."""
        filepath = error_logger.save_error_log()

        assert os.path.exists(filepath)

        with open(filepath, 'r') as f:
            data = json.load(f)

        assert data["error_count"] == 0
        assert data["errors"] == []

    def test_clear_errors(self, error_logger):
        """Test clear_errors removes all errors."""
        # Log some errors
        error_logger.log_error(
            phase="extraction",
            file_path="/a.pdf",
            message="Error",
            error_type="Error",
        )
        error_logger.log_error(
            phase="embedding",
            file_path="/b.pdf",
            message="Error",
            error_type="Error",
        )

        assert len(error_logger.get_errors()) == 2

        error_logger.clear_errors()

        assert len(error_logger.get_errors()) == 0

    def test_multiple_phases(self, error_logger):
        """Test logging errors from all phases."""
        phases = ["extraction", "chunking", "embedding", "qdrant", "tantivy", "checkpoint"]

        for phase in phases:
            error_logger.log_error(
                phase=phase,
                file_path=f"/{phase}.pdf",
                message=f"Error in {phase}",
                error_type="Error",
            )

        errors = error_logger.get_errors()
        assert len(errors) == 6

        summary = error_logger.get_error_summary()
        assert summary.by_phase[ErrorPhase.EXTRACTION] == 1
        assert summary.by_phase[ErrorPhase.CHUNKING] == 1
        assert summary.by_phase[ErrorPhase.EMBEDDING] == 1
        assert summary.by_phase[ErrorPhase.QDRANT] == 1
        assert summary.by_phase[ErrorPhase.TANTIVY] == 1
        assert summary.by_phase[ErrorPhase.CHECKPOINT] == 1

    def test_severity_levels(self, error_logger):
        """Test logging with different severity levels."""
        error_logger.log_error(
            phase="extraction",
            file_path="/warn.pdf",
            message="Warning",
            error_type="Warning",
            severity="warning",
        )
        error_logger.log_error(
            phase="extraction",
            file_path="/err.pdf",
            message="Error",
            error_type="Error",
            severity="error",
        )
        error_logger.log_error(
            phase="extraction",
            file_path="/crit.pdf",
            message="Critical",
            error_type="Critical",
            severity="critical",
        )

        summary = error_logger.get_error_summary()
        assert summary.warning_count == 1
        assert summary.error_count == 1
        assert summary.critical_count == 1

    def test_error_traceback_captured(self, error_logger):
        """Test that exception traceback is captured correctly."""
        try:
            raise ValueError("Traceback test")
        except ValueError as e:
            error = error_logger.log_exception(
                phase="extraction",
                file_path="/trace.pdf",
                exception=e,
            )

        assert "ValueError" in error.error_traceback
        assert "Traceback test" in error.error_traceback or "Traceback" in error.error_traceback
