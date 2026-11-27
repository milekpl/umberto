"""
Checkpoint data models for durable indexing.

Provides data structures for tracking indexing progress, errors, and statistics
during the durable indexing process.
"""

from dataclasses import dataclass, field, asdict, fields
from datetime import datetime
from typing import List, Optional, Tuple
import os
import uuid
import json
from src.config import LOGS_DIR as _LOGS_DIR

_DEFAULT_LOGS_DIR = str(_LOGS_DIR)


@dataclass
class CheckpointConfig:
    """Configuration for durable indexing."""

    commit_every_documents: int = 50
    commit_every_seconds: int = 60
    # None → the service-level default (canonical CHECKPOINTS_DIR/<collection>).
    checkpoint_dir: Optional[str] = None
    skip_errors: bool = True
    max_retries: int = 1
    # OFF by default: index_document writes Tantivy incrementally per
    # document, so a final full Qdrant->Tantivy resync is redundant for
    # normal runs and very expensive on large collections (full scroll with
    # payloads). Enable explicitly as a repair (sync_tantivy=True).
    sync_tantivy: bool = False
    error_log_path: str = _DEFAULT_LOGS_DIR
    verbose: bool = False

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'CheckpointConfig':
        """Create CheckpointConfig from dictionary."""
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


# Cap for per-document detail lists persisted in a checkpoint. Totals live
# in IndexingStats; these lists are diagnostic detail only. Without a cap,
# save_checkpoint rewrites an ever-larger JSON on every commit -> O(n^2)
# I/O on long runs.
_INDEXED_DOC_DETAIL_KEEP = 200
_FAILED_DOC_DETAIL_KEEP = 50


@dataclass
class IndexingCheckpoint:
    """Main checkpoint state for durable indexing."""

    version: str = "1.0"
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    config_snapshot: CheckpointConfig = field(default_factory=CheckpointConfig)
    status: str = "in_progress"  # "in_progress", "completed", "failed", "paused"
    input_dir: Optional[str] = None  # the --input-dir this run was built for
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
        data = dict(data)
        # Backward compatibility: checkpoints written before input_dir existed
        # simply get input_dir=None.
        data.setdefault("input_dir", None)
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
        # Drop unknown keys so future schema changes don't break loading.
        allowed = {f.name for f in fields(cls)}
        data = {k: v for k, v in data.items() if k in allowed}
        return cls(**data)

    def prune_detail_lists(self) -> None:
        """Bound the per-document detail lists so the checkpoint stays small.

        Totals live in IndexingStats and are untouched; only the most recent
        diagnostic entries are kept ("what happened last"). Called once per
        file by the durable loop.
        """
        if len(self.indexed_documents) > _INDEXED_DOC_DETAIL_KEEP:
            self.indexed_documents = self.indexed_documents[-_INDEXED_DOC_DETAIL_KEEP:]
        if len(self.failed_documents) > _FAILED_DOC_DETAIL_KEEP:
            self.failed_documents = self.failed_documents[-_FAILED_DOC_DETAIL_KEEP:]


def normalize_dir(path: str) -> str:
    """Normalize a directory path for reliable comparison.

    Handles the common Windows spellings of the same location: backslash vs
    slash, case, and the ``\\\\?\\`` extended-length prefix.
    """
    p = os.path.normpath(path)
    if os.name == "nt":
        if p.startswith("\\\\?\\"):
            p = p[4:]
        p = p.lower()
    return p


def resolve_resume(
    checkpoint: Optional[IndexingCheckpoint],
    resume: bool,
    input_dir: str,
) -> Tuple[bool, List[str]]:
    """Decide whether an indexing run should resume from *checkpoint*.

    Resume requires ALL of:
      * an explicit resume request (``resume=True``),
      * an in-progress checkpoint,
      * a checkpoint ``input_dir`` that matches the current ``input_dir``
        (a checkpoint without a recorded input_dir is legacy and is never
        resumed silently),
      * at least one file remaining in the checkpoint's file list.

    Returns ``(should_resume, remaining_files)``.
    """
    if not resume:
        return False, []
    if checkpoint is None or checkpoint.status != "in_progress":
        return False, []
    if not checkpoint.input_dir or not input_dir:
        return False, []
    if normalize_dir(checkpoint.input_dir) != normalize_dir(input_dir):
        return False, []
    remaining = checkpoint.files_to_index[checkpoint.current_file_index:]
    if not remaining:
        return False, []
    return True, remaining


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
