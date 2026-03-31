"""
Error data models for Umberto.

Provides structured error tracking for the indexing pipeline.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


class ErrorPhase(Enum):
    """Phases in the indexing pipeline where errors can occur."""

    EXTRACTION = "extraction"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    QDRANT = "qdrant"
    TANTIVY = "tantivy"
    WHOOSH = "whoosh"  # Backward compatibility
    CHECKPOINT = "checkpoint"


class ErrorSeverity(Enum):
    """Severity levels for indexing errors."""

    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class IndexingError:
    """
    Structured error entry for indexing failures.

    Captures detailed information about errors that occur during the
    indexing pipeline for debugging and reporting purposes.
    """

    timestamp: str
    indexing_run_id: str
    phase: ErrorPhase
    file_path: str
    error_type: str
    error_message: str
    error_traceback: str
    severity: ErrorSeverity
    recoverable: bool
    document_id: Optional[str] = None
    chunk_id: Optional[str] = None
    chunk_index: Optional[int] = None
    suggested_action: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data["phase"] = self.phase.value
        data["severity"] = self.severity.value
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "IndexingError":
        """Create IndexingError from dictionary."""
        data = data.copy()
        data["phase"] = ErrorPhase(data["phase"])
        data["severity"] = ErrorSeverity(data["severity"])
        return cls(**data)


@dataclass
class ErrorSummary:
    """
    Summary of errors for end-of-run reporting.

    Provides aggregated statistics about errors that occurred during
    an indexing run.
    """

    total_errors: int
    critical_count: int
    error_count: int
    warning_count: int
    by_phase: Dict[ErrorPhase, int]
    failed_files: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data["by_phase"] = {phase.value: count for phase, count in self.by_phase.items()}
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ErrorSummary":
        """Create ErrorSummary from dictionary."""
        data = data.copy()
        data["by_phase"] = {
            ErrorPhase(phase): count for phase, count in data["by_phase"].items()
        }
        return cls(**data)
