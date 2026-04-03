"""
Checkpoint data models for durable indexing.

Provides data structures for tracking indexing progress, errors, and statistics
during the durable indexing process.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional
import uuid
import json
from src.config import CHECKPOINTS_DIR as _CHECKPOINTS_DIR, LOGS_DIR as _LOGS_DIR

_DEFAULT_CHECKPOINT_DIR = str(_CHECKPOINTS_DIR)
_DEFAULT_LOGS_DIR = str(_LOGS_DIR)


@dataclass
class CheckpointConfig:
    """Configuration for durable indexing."""

    commit_every_documents: int = 50
    commit_every_seconds: int = 60
    checkpoint_dir: str = _DEFAULT_CHECKPOINT_DIR
    skip_errors: bool = True
    max_retries: int = 1
    sync_tantivy: bool = True
    error_log_path: str = _DEFAULT_LOGS_DIR
    verbose: bool = False

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'CheckpointConfig':
        """Create CheckpointConfig from dictionary."""
        data = data.copy()
        if 'sync_whoosh' in data:
            data['sync_tantivy'] = data.pop('sync_whoosh')
        return cls(**data)


@dataclass
class IndexedDocumentInfo:
    """Information about an indexed document."""

    doc_id: str
    file_path: str
    title: str
    chunk_count: int
    indexed_at: str
    qdrant_point_ids: List[str]

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'IndexedDocumentInfo':
        """Create IndexedDocumentInfo from dictionary."""
        return cls(**data)


@dataclass
class FailedDocumentInfo:
    """Information about a failed document."""

    file_path: str
    error_type: str  # "extraction", "embedding", "qdrant", "whoosh"
    error_message: str
    error_traceback: str
    attempted_at: str
    retry_count: int = 0

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'FailedDocumentInfo':
        """Create FailedDocumentInfo from dictionary."""
        return cls(**data)


@dataclass
class ErrorEntry:
    """Structured error log entry."""

    timestamp: str
    error_type: str
    severity: str  # "warning", "error", "critical"
    file_path: str
    document_id: Optional[str] = None
    chunk_id: Optional[str] = None
    message: str = ""
    traceback: str = ""
    recoverable: bool = True

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'ErrorEntry':
        """Create ErrorEntry from dictionary."""
        return cls(**data)


@dataclass
class IndexingStats:
    """Runtime statistics for indexing."""

    total_files: int = 0
    processed_files: int = 0
    successful_files: int = 0
    failed_files: int = 0
    total_documents: int = 0
    total_chunks: int = 0
    total_embedding_time_ms: int = 0
    total_qdrant_time_ms: int = 0
    total_tantivy_time_ms: int = 0
    last_file_processed: Optional[str] = None

    @property
    def total_whoosh_time_ms(self) -> int:
        """Legacy alias for Tantivy timing."""
        return self.total_tantivy_time_ms

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'IndexingStats':
        """Create IndexingStats from dictionary."""
        data = data.copy()
        if 'total_whoosh_time_ms' in data:
            data['total_tantivy_time_ms'] = data.pop('total_whoosh_time_ms')
        return cls(**data)


@dataclass
class IndexingCheckpoint:
    """Main checkpoint state for durable indexing."""

    version: str = "1.0"
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    config_snapshot: CheckpointConfig = field(default_factory=CheckpointConfig)
    status: str = "in_progress"  # "in_progress", "completed", "failed", "paused"
    files_to_index: List[str] = field(default_factory=list)
    current_file_index: int = 0
    indexed_documents: List[IndexedDocumentInfo] = field(default_factory=list)
    failed_documents: List[FailedDocumentInfo] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_updated_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_checkpoint_at: str = field(default_factory=lambda: datetime.now().isoformat())
    stats: IndexingStats = field(default_factory=IndexingStats)
    error_log: List[ErrorEntry] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        # Convert nested dataclasses
        data['config_snapshot'] = self.config_snapshot.to_dict()
        data['stats'] = self.stats.to_dict()
        data['indexed_documents'] = [doc.to_dict() for doc in self.indexed_documents]
        data['failed_documents'] = [doc.to_dict() for doc in self.failed_documents]
        data['error_log'] = [err.to_dict() for err in self.error_log]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'IndexingCheckpoint':
        """Create IndexingCheckpoint from dictionary."""
        # Convert nested dataclasses
        if 'config_snapshot' in data and isinstance(data['config_snapshot'], dict):
            data['config_snapshot'] = CheckpointConfig.from_dict(data['config_snapshot'])
        if 'stats' in data and isinstance(data['stats'], dict):
            data['stats'] = IndexingStats.from_dict(data['stats'])
        if 'indexed_documents' in data:
            data['indexed_documents'] = [
                IndexedDocumentInfo.from_dict(doc) if isinstance(doc, dict) else doc
                for doc in data['indexed_documents']
            ]
        if 'failed_documents' in data:
            data['failed_documents'] = [
                FailedDocumentInfo.from_dict(doc) if isinstance(doc, dict) else doc
                for doc in data['failed_documents']
            ]
        if 'error_log' in data:
            data['error_log'] = [
                ErrorEntry.from_dict(err) if isinstance(err, dict) else err
                for err in data['error_log']
            ]
        return cls(**data)


@dataclass
class DurableIndexingResult:
    """Result of durable indexing operation."""

    success: bool
    total_files: int
    successful_files: int
    failed_files: int
    total_chunks: int
    errors: List[ErrorEntry]
    duration_seconds: float

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        data = asdict(self)
        data['errors'] = [err.to_dict() if isinstance(err, ErrorEntry) else err for err in self.errors]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> 'DurableIndexingResult':
        """Create DurableIndexingResult from dictionary."""
        if 'errors' in data:
            data['errors'] = [
                ErrorEntry.from_dict(err) if isinstance(err, dict) else err
                for err in data['errors']
            ]
        return cls(**data)
