"""
Error Logger Service - Tracks and persists indexing errors.

Provides centralized error logging for the indexing pipeline with
full context tracking and error summary generation.
"""

import json
import logging
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.models.errors import (
    ErrorPhase,
    ErrorSeverity,
    ErrorSummary,
    IndexingError,
)
from src.config import LOGS_DIR as _LOGS_DIR

logger = logging.getLogger(__name__)

_DEFAULT_LOGS_DIR = str(_LOGS_DIR)

# Retention cap for per-run error dumps in data/logs/ (log hygiene:
# indexing_errors_*.json previously accumulated without bound).
ERROR_LOG_KEEP = 20


class ErrorLogger:
    """
    Centralized error logger for indexing pipeline errors.

    Captures detailed error information including phase, file context,
    optional chunk information, and suggested recovery actions.
    """

    def __init__(self, log_dir: str = _DEFAULT_LOGS_DIR, run_id: str = None):
        """
        Initialize the error logger.

        Args:
            log_dir: Directory to store error log files
            run_id: Optional unique identifier for this indexing run
        """
        self.log_dir = Path(log_dir)
        self.run_id = run_id or str(uuid.uuid4())
        self.errors: List[IndexingError] = []

        # Create log directory if it doesn't exist
        self.log_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"ErrorLogger initialized with run_id: {self.run_id}")

    def log_exception(
        self,
        phase: str,
        file_path: str,
        document_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        chunk_index: Optional[int] = None,
        exception: Exception = None,
        severity: str = "error",
        recoverable: bool = True,
        suggested_action: Optional[str] = None,
    ) -> IndexingError:
        """
        Log an exception with full context.

        Args:
            phase: The indexing phase where the error occurred
            file_path: Path to the file being processed
            document_id: Optional document identifier
            chunk_id: Optional chunk identifier
            chunk_index: Optional chunk index
            exception: The exception that was raised
            severity: Error severity level (warning, error, critical)
            recoverable: Whether the error is recoverable
            suggested_action: Suggested action to resolve the error

        Returns:
            The IndexingError that was created and logged
        """
        # Get full traceback
        tb_str = traceback.format_exc() if exception else ""

        # Parse phase into enum
        try:
            phase_enum = ErrorPhase(phase)
        except ValueError:
            phase_enum = ErrorPhase.EXTRACTION
            logger.warning(f"Unknown phase '{phase}', defaulting to EXTRACTION")

        # Parse severity into enum
        try:
            severity_enum = ErrorSeverity(severity)
        except ValueError:
            severity_enum = ErrorSeverity.ERROR
            logger.warning(f"Unknown severity '{severity}', defaulting to ERROR")

        # Create error object
        error = IndexingError(
            timestamp=datetime.now().isoformat(),
            indexing_run_id=self.run_id,
            phase=phase_enum,
            file_path=file_path,
            error_type=type(exception).__name__ if exception else "UnknownError",
            error_message=str(exception) if exception else "No exception details",
            error_traceback=tb_str,
            severity=severity_enum,
            recoverable=recoverable,
            document_id=document_id,
            chunk_id=chunk_id,
            chunk_index=chunk_index,
            suggested_action=suggested_action,
        )

        self.errors.append(error)
        logger.error(
            f"Logged {severity} in {phase} for {file_path}: {error.error_message}"
        )

        return error

    def log_error(
        self,
        phase: str,
        file_path: str,
        message: str,
        error_type: str,
        document_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        severity: str = "error",
        recoverable: bool = True,
        suggested_action: Optional[str] = None,
    ) -> IndexingError:
        """
        Log a known error (not from an exception).

        Args:
            phase: The indexing phase where the error occurred
            file_path: Path to the file being processed
            message: Error message
            error_type: Type/class of error
            document_id: Optional document identifier
            chunk_id: Optional chunk identifier
            severity: Error severity level (warning, error, critical)
            recoverable: Whether the error is recoverable
            suggested_action: Suggested action to resolve the error

        Returns:
            The IndexingError that was created and logged
        """
        # Parse phase into enum
        try:
            phase_enum = ErrorPhase(phase)
        except ValueError:
            phase_enum = ErrorPhase.EXTRACTION
            logger.warning(f"Unknown phase '{phase}', defaulting to EXTRACTION")

        # Parse severity into enum
        try:
            severity_enum = ErrorSeverity(severity)
        except ValueError:
            severity_enum = ErrorSeverity.ERROR
            logger.warning(f"Unknown severity '{severity}', defaulting to ERROR")

        # Create error object
        error = IndexingError(
            timestamp=datetime.now().isoformat(),
            indexing_run_id=self.run_id,
            phase=phase_enum,
            file_path=file_path,
            error_type=error_type,
            error_message=message,
            error_traceback="",  # No traceback for non-exception errors
            severity=severity_enum,
            recoverable=recoverable,
            document_id=document_id,
            chunk_id=chunk_id,
            chunk_index=None,
            suggested_action=suggested_action,
        )

        self.errors.append(error)
        logger.error(f"Logged {severity} in {phase} for {file_path}: {message}")

        return error

    def get_errors(self) -> List[IndexingError]:
        """
        Return all logged errors.

        Returns:
            List of all IndexingError objects
        """
        return self.errors

    def get_error_summary(self) -> ErrorSummary:
        """
        Get summary of all errors.

        Returns:
            ErrorSummary with aggregated statistics
        """
        critical_count = 0
        error_count = 0
        warning_count = 0
        by_phase: dict = {}
        failed_files = set()

        for error in self.errors:
            # Count by severity
            if error.severity == ErrorSeverity.CRITICAL:
                critical_count += 1
            elif error.severity == ErrorSeverity.ERROR:
                error_count += 1
            elif error.severity == ErrorSeverity.WARNING:
                warning_count += 1

            # Count by phase
            if error.phase not in by_phase:
                by_phase[error.phase] = 0
            by_phase[error.phase] += 1

            # Track failed files
            failed_files.add(error.file_path)

        return ErrorSummary(
            total_errors=len(self.errors),
            critical_count=critical_count,
            error_count=error_count,
            warning_count=warning_count,
            by_phase=by_phase,
            failed_files=sorted(list(failed_files)),
        )

    def save_error_log(self) -> str:
        """
        Save errors to JSON file.

        Returns:
            Path to the saved error log file
        """
        filename = f"indexing_errors_{self.run_id}.json"
        filepath = self.log_dir / filename

        # Build error data
        error_data = {
            "run_id": self.run_id,
            "saved_at": datetime.now().isoformat(),
            "error_count": len(self.errors),
            "errors": [error.to_dict() for error in self.errors],
        }

        # Write to file
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(error_data, f, indent=2, ensure_ascii=False)

        # Retention: keep only the newest ERROR_LOG_KEEP dumps.
        try:
            dumps = sorted(
                self.log_dir.glob("indexing_errors_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for old in dumps[ERROR_LOG_KEEP:]:
                old.unlink(missing_ok=True)
        except OSError:
            logger.warning("Failed to prune old error dumps", exc_info=True)

        logger.info(f"Saved {len(self.errors)} errors to {filepath}")
        return str(filepath)

    def clear_errors(self) -> None:
        """Clear all logged errors."""
        self.errors.clear()
        logger.info("Cleared all logged errors")
