# Durable Indexing System with Checkpointing - Specification

## Executive Summary

This specification defines a durable indexing system that solves critical data persistence issues in the current implementation:
- **Data Loss**: 12K documents indexed but only ~400 persisted due to insufficient commit frequency
- **No Resume Capability**: Cannot stop/restart indexing without starting over
- **Index Desync**: Qdrant contains data that Whoosh does not (index drift)
- **CLI Gap**: No batch indexing available via command line
- **Poor Diagnostics**: Only crashes logged, not all exceptions

---

## 1. Architecture Overview

### 1.1 System Components

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    DURABLE INDEXING SYSTEM ARCHITECTURE                  │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐           │
│  │   CLI Batch │     │  GUI Index   │     │  REST API    │           │
│  │   Indexer   │     │   Handler    │     │   Handler    │           │
│  └──────┬───────┘     └──────┬───────┘     └──────┬───────┘           │
│         │                     │                     │                    │
│         └─────────────────────┼─────────────────────┘                    │
│                               ▼                                          │
│  ┌──────────────────────────────────────────────────────────────────┐   │
│  │                   DURABLE INDEXING ORCHESTRATOR                   │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌───────────┐ │   │
│  │  │Checkpoint  │  │  Progress  │  │   Error    │  │  Resume   │ │   │
│  │  │  Manager   │  │   Tracker  │  │   Logger   │  │  Detector │ │   │
│  │  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └─────┬─────┘ │   │
│  │        │               │               │               │        │   │
│  │        └───────────────┼───────────────┼───────────────┘        │   │
│  │                        ▼               ▼                          │   │
│  │  ┌─────────────────────────────────────────────────────────┐   │   │
│  │  │              INDEXING PIPELINE                          │   │   │
│  │  │  Extract → Chunk → Embed → Qdrant → Whoosh (Sync)     │   │   │
│  │  └─────────────────────────────────────────────────────────┘   │   │
│  └──────────────────────────────────────────────────────────────────┘   │
│                               │                                          │
│         ┌────────────────────┼────────────────────┐                    │
│         ▼                    ▼                    ▼                    │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐          │
│  │   Qdrant    │      │   Whoosh    │      │  Checkpoint │          │
│  │  (Vectors)  │◄────►│  (Keywords) │      │   Storage  │          │
│  └─────────────┘      └─────────────┘      └─────────────┘          │
│         │                    │                    │                    │
│         └────────────────────┴────────────────────┘                    │
│                              ▼                                          │
│  ┌────────────────────────────────────────────────────────────────┐    │
│  │                    INDEX HEALTH DASHBOARD                      │    │
│  │   Qdrant: X points │ Whoosh: Y docs │ Delta: Z │ Status: OK  │    │
│  └────────────────────────────────────────────────────────────────┘    │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Data Flow with Checkpointing

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    INDEXING FLOW WITH CHECKPOINTING                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  START                                                                  │
│    │                                                                    │
│    ▼                                                                    │
│  ┌─────────────────────────┐                                           │
│  │ Check for Checkpoint    │                                           │
│  └────────────┬────────────┘                                           │
│               │                                                         │
│    ┌──────────┴──────────┐                                              │
│    ▼                     ▼                                              │
│  [Checkpoint Found]   [No Checkpoint]                                  │
│    │                     │                                               │
│    ▼                     ▼                                              │
│  Load State           Start Fresh                                       │
│  Resume from:         Set current_file_index = 0                        │
│  - file_index                                                           │
│  - last_doc_id                                                           │
│  - last_chunk_id                                                         │
│    │                     │                                               │
│    └──────────┬──────────┘                                              │
│               ▼                                                          │
│  ┌─────────────────────────┐                                           │
│  │ Get Next File to Index │                                           │
│  └────────────┬────────────┘                                           │
│               │                                                         │
│    ┌──────────┴──────────┐                                              │
│    ▼                     ▼                                              │
│  [Files Remain]      [All Done]                                         │
│    │                     │                                               │
│    ▼                     ▼                                               │
│  ┌─────────────────────┐  ┌────────────────┐                            │
│  │ Process Document    │  │ Save Final    │                            │
│  │ - Extract          │  │ Checkpoint     │                            │
│  │ - Chunk            │  │ Mark Complete  │                            │
│  │ - Embed            │  │ Generate Stats │                            │
│  │ - Qdrant Upsert   │  └───────┬────────┘                            │
│  │ - Whoosh Index    │          │                                       │
│  └─────────┬─────────┘          │                                       │
│            │                     │                                       │
│            ▼                     │                                       │
│  ┌─────────────────────────┐     │                                       │
│  │ Log ALL Errors         │     │                                       │
│  │ (not just crashes)     │     │                                       │
│  └────────────┬────────────┘     │                                       │
│               │                   │                                       │
│               ▼                   │                                       │
│  ┌─────────────────────────┐     │                                       │
│  │ Checkpoint Trigger?     │     │                                       │
│  │ - Every N documents    │     │                                       │
│  │ - Every N seconds      │     │                                       │
│  └────────────┬────────────┘     │                                       │
│               │                   │                                       │
│    ┌──────────┴──────────┐       │                                       │
│    ▼                     │       │                                       │
│  [Triggered]            │       │                                       │
│    │                     │       │                                       │
│    ▼                     │       │                                       │
│  ┌─────────────────────┐ │       │                                       │
│  │ SAVE CHECKPOINT     │ │       │                                       │
│  │ - current_file_index│ │       │                                       │
│  │ - last_doc_id       │ │       │                                       │
│  │ - indexed_files[]   │ │       │                                       │
│  │ - error_log[]       │ │       │                                       │
│  │ - stats             │ │       │                                       │
│  └─────────┬───────────┘ │       │                                       │
│            │             │       │                                       │
│            └──────┬──────┘       │                                       │
│                   │              │                                       │
│                   └──────┬───────┘                                       │
│                          ▼                                               │
│                    [LOOP BACK]                                           │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Checkpoint Data Structure

### 2.1 Checkpoint File Format

**Location**: `{qdrant_path}/.checkpoints/indexing_checkpoint.json`

```python
@dataclass
class IndexingCheckpoint:
    """
    Durable checkpoint state for resumable indexing.

    Stored in: {qdrant_path}/.checkpoints/checkpoint_{timestamp}.json
    Active checkpoint: {qdrant_path}/.checkpoints/active_checkpoint.json
    """

    # Version for forward compatibility
    version: str = "1.0"

    # Unique identifier for this indexing run
    run_id: str  # UUID

    # Indexing configuration snapshot (for resume with same config)
    config_snapshot: IndexConfig

    # Current state
    status: str  # "in_progress", "completed", "failed", "paused"

    # File-level progress
    files_to_index: List[str]           # All files to index
    current_file_index: int = 0         # Current position in files_to_index

    # Document-level tracking
    indexed_documents: List[IndexedDocumentInfo]  # Successfully indexed docs
    failed_documents: List[FailedDocumentInfo]    # Documents that failed

    # Checkpoint timing
    started_at: str  # ISO timestamp
    last_updated_at: str  # ISO timestamp
    last_checkpoint_at: str  # ISO timestamp

    # Statistics
    stats: IndexingStats

    # Error log (all exceptions, not just crashes)
    error_log: List[ErrorEntry]


@dataclass
class IndexedDocumentInfo:
    """Information about an indexed document."""
    doc_id: str
    file_path: str
    title: str
    chunk_count: int
    indexed_at: str  # ISO timestamp
    qdrant_point_ids: List[str]  # For potential rollback


@dataclass
class FailedDocumentInfo:
    """Information about a failed document."""
    file_path: str
    error_type: str  # "extraction", "embedding", "qdrant", "whoosh"
    error_message: str
    error_traceback: str  # Full traceback for debugging
    attempted_at: str  # ISO timestamp
    retry_count: int = 0


@dataclass
class ErrorEntry:
    """Structured error log entry."""
    timestamp: str  # ISO timestamp
    error_type: str  # "extraction_error", "embedding_error", "storage_error"
    severity: str  # "warning", "error", "critical"
    file_path: str
    document_id: str
    chunk_id: Optional[str]
    message: str
    traceback: str
    recoverable: bool  # Whether indexing can continue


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
    total_whoosh_time_ms: int = 0
    last_file_processed: Optional[str] = None
```

### 2.2 Checkpoint Storage Structure

```
{qdrant_path}/
├── .checkpoints/
│   ├── active_checkpoint.json      # Current working checkpoint
│   ├── checkpoint_20260216_143022.json  # Timestamped backups
│   ├── checkpoint_20260216_143045.json
│   ├── ...
│   └── checkpoint_history.json     # Metadata about all checkpoints
├── .index_state/
│   └── indexed_documents.json     # Registry of all indexed docs
└── ...
```

---

## 3. Incremental Whoosh Sync

### 3.1 Sync Strategy

**Problem**: Qdrant has ~12K documents but Whoosh has only ~400. Need to sync incrementally.

**Solution**: On startup, compare Qdrant state with Whoosh state and index missing documents.

### 3.2 Document Registry

**Location**: `{qdrant_path}/.index_state/indexed_documents.json`

```python
@dataclass
class DocumentRegistry:
    """
    Registry tracking all indexed documents.
    Used for incremental sync between Qdrant and Whoosh.
    """

    version: str = "1.0"
    last_sync_at: str  # ISO timestamp

    # Document tracking: doc_id -> DocumentState
    documents: Dict[str, DocumentState]

    # Sync metadata
    qdrant_count: int = 0
    whoosh_count: int = 0


@dataclass
class DocumentState:
    """State of a single document across indexes."""
    doc_id: str
    file_path: str
    title: str
    chunk_count: int

    # Index states
    in_qdrant: bool = False
    in_whoosh: bool = False

    # Timestamps
    qdrant_indexed_at: Optional[str] = None
    whoosh_indexed_at: Optional[str] = None

    # For potential rollback
    qdrant_point_ids: List[str] = None
```

### 3.3 Sync Algorithm

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    INCREMENTAL WHOOSH SYNC ALGORITHM                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  1. LOAD REGISTRY                                                       │
│     └─ Load {qdrant_path}/.index_state/indexed_documents.json         │
│        If not exists, create new registry                              │
│                                                                          │
│  2. SCAN QDRANT                                                         │
│     └─ Query all unique doc_ids from Qdrant                             │
│     └─ For each doc_id, get chunk_count and metadata                   │
│     └─ Update registry with Qdrant state                                │
│                                                                          │
│  3. COMPARE WITH WHOOSH                                                 │
│     └─ Get Whoosh document count                                        │
│     └─ For each doc_id in registry:                                    │
│        ├─ If in_qdrant AND NOT in_whoosh → NEEDS_INDEX                │
│        ├─ If in_qdrant AND in_whoosh → OK                             │
│        └─ If NOT in_qdrant → MARKED_FOR_DELETION (if exists)          │
│                                                                          │
│  4. EXECUTE SYNC                                                        │
│     └─ For each NEEDS_INDEX document:                                  │
│        ├─ Retrieve chunks from Qdrant                                    │
│        ├─ Index missing chunks in Whoosh                                │
│        └─ Update registry.whoosh_indexed_at                            │
│                                                                          │
│  5. UPDATE REGISTRY                                                     │
│     └─ Save updated registry to disk                                    │
│     └─ Commit Whoosh changes                                            │
│                                                                          │
│  6. REPORT                                                              │
│     └─ Log: "Synced X documents to Whoosh. Qdrant: Y, Whoosh: Z"      │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 4. CLI Batch Indexing

### 4.1 Command Interface

**Command**: `umberto index` (or `python -m umberto.cli index`)

```bash
# Basic usage
umberto index --input-dir ./documents

# With checkpoint options
umberto index --input-dir ./documents --resume          # Resume from checkpoint
umberto index --input-dir ./documents --clear-checkpoints  # Start fresh

# With batching options
umberto index --input-dir ./documents --batch-size 100 --commit-every 50

# With time-based checkpointing
umberto index --input-dir ./documents --commit-every 60s

# Full options
umberto index \
    --input-dir ./documents \
    --batch-size 100 \
    --commit-every 50 \
    --commit-timeout 60s \
    --resume \
    --clear-checkpoints \
    --verbose \
    --output ./indexing_report.json
```

### 4.2 CLI Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--input-dir` | path | required | Directory containing documents to index |
| `--batch-size` | int | 50 | Number of documents to process before checkpoint |
| `--commit-every` | int/str | 50 | Documents OR seconds between checkpoints |
| `--commit-timeout` | str | "30s" | Max time to wait for commit confirmation |
| `--resume` | flag | False | Resume from existing checkpoint if available |
| `--clear-checkpoints` | flag | False | Delete existing checkpoints before starting |
| `--output` | path | None | JSON file to write indexing report |
| `--verbose` | flag | False | Enable verbose logging |
| `--sync-whoosh` | flag | True | Sync Whoosh after indexing |
| `--skip-errors` | flag | True | Continue on individual document errors |

### 4.3 Progress Output

```
$ umberto index --input-dir ./documents --batch-size 100

Umberto Durable Indexer v1.0
============================

[14:30:22] Loading configuration...
[14:30:22] Checking for existing checkpoint...
[14:30:22] No checkpoint found, starting fresh
[14:30:22] Found 1,247 files to index
[14:30:22]
[14:30:22] Starting indexing...
[14:30:22] [0/1247] Processing: document_001.pdf
[14:30:23] [1/1247] Processing: document_002.docx
[14:30:24] [2/1247] Processing: document_003.pdf
...
[14:32:15] [50/1247] CHECKPOINT SAVED (2.0s)
[14:32:15]   Processed: 50, Successful: 49, Failed: 1
[14:32:15]   Elapsed: 1m 53s, ETA: 44m 32s
...
[14:35:22] [100/1247] CHECKPOINT SAVED (1.8s)
[14:35:22]   Processed: 100, Successful: 97, Failed: 3
[14:35:22]   Elapsed: 2m 60s, ETA: 38m 12s
...
[14:58:45] [1247/1247] INDEXING COMPLETE
[14:58:45]   Total: 1,247 files, Successful: 1,210, Failed: 37
[14:58:45]   Total chunks: 45,892
[14:58:45]   Total time: 28m 23s
[14:58:45]   Average: 1.36s/file
[14:58:45]
[14:58:45] Syncing Whoosh index...
[14:58:50]   Whoosh sync complete: 45,892 chunks indexed
[14:58:50]
[14:58:50] INDEX HEALTH:
[14:58:50]   Qdrant points: 45,892
[14:58:50]   Whoosh documents: 45,892
[14:58:50]   Status: SYNCHRONIZED
[14:58:50]
[14:58:50] ERROR SUMMARY:
[14:58:50]   Failed documents: 37
[14:58:50]   - extraction_error: 15 (unreadable files)
[14:58:50]   - embedding_error: 2 (GPU memory issues)
[14:58:50:   - storage_error: 20 (Qdrant connection)
[14:58:50]   Full log: ./data/indexing_errors_20260216.json
```

---

## 5. Comprehensive Error Logging

### 5.1 Error Logging Strategy

**Current Problem**: Only crashes logged, not individual document errors.

**Solution**: Log ALL exceptions during indexing with full context.

### 5.2 Error Entry Structure

```python
@dataclass
class IndexingError:
    """Structured error entry for comprehensive logging."""

    # Timing
    timestamp: str  # ISO 8601
    indexing_run_id: str  # Links to checkpoint run_id

    # Context
    phase: str  # "extraction", "chunking", "embedding", "qdrant", "whoosh"
    file_path: str
    document_id: Optional[str]
    chunk_id: Optional[str]
    chunk_index: Optional[int]  # Which chunk failed (for multi-chunk docs)

    # Error details
    error_type: str  # Exception class name
    error_message: str  # Exception message
    error_traceback: str  # Full traceback

    # Severity and recoverability
    severity: str  # "warning" (logged), "error" (logged + continue), "critical" (may stop)
    recoverable: bool  # Whether continuing is safe

    # Resolution hints
    suggested_action: Optional[str]  # e.g., "retry", "skip", "manual_review"
```

### 5.3 Error Categories

| Phase | Error Type | Severity | Recovery |
|-------|-----------|----------|----------|
| extraction | `ExtractionError` | warning | Skip, log, continue |
| extraction | `UnsupportedFormat` | warning | Skip, log, continue |
| extraction | `FileNotFound` | warning | Skip, log, continue |
| chunking | `EmptyContent` | warning | Skip, log, continue |
| embedding | `EmbeddingError` | error | Retry once, then skip |
| embedding | `GPUMemoryError` | critical | Reduce batch size, pause |
| qdrant | `QdrantConnectionError` | error | Retry with backoff |
| qdrant | `QdrantUpsertError` | error | Log, continue |
| whoosh | `WhooshIndexError` | error | Log, continue |
| checkpoint | `CheckpointWriteError` | critical | Retry or abort |

### 5.4 Error Log Output Formats

**Console Output** (during indexing):
```
[14:32:15] [47/1247] WARNING: extraction_error in document_047.pdf
[14:32:15]   Error: Unable to extract text - PDF is encrypted
[14:32:15]   Action: Skipping file, continuing with next
```

**Error Log File** (`{qdrant_path}/.logs/indexing_errors_{run_id}.json`):
```json
{
  "run_id": "idx_20260216_143022_a1b2c3",
  "indexing_session": "20260216_143022",
  "total_errors": 37,
  "errors": [
    {
      "timestamp": "2026-02-16T14:32:15.123Z",
      "phase": "extraction",
      "file_path": "/data/documents/document_047.pdf",
      "error_type": "EncryptionError",
      "error_message": "PDF is password protected",
      "severity": "warning",
      "recoverable": true,
      "suggested_action": "skip"
    }
  ]
}
```

### 5.5 Error Summary Report

Generated at end of indexing run:

```
ERROR SUMMARY:
==============
Total Errors: 37

By Severity:
  - Critical: 0
  - Error: 22
  - Warning: 15

By Phase:
  - extraction: 17
  - embedding: 3
  - qdrant: 15
  - whoosh: 2

Failed Files (37):
  - document_047.pdf (extraction: PDF encrypted)
  - document_123.docx (extraction: unsupported format)
  - document_456.pdf (embedding: GPU memory)
  ... (full list in error log)
```

---

## 6. Index Health Dashboard

### 6.1 Health Check API

```python
def get_index_health() -> IndexHealth:
    """
    Get comprehensive index health status.

    Returns:
        IndexHealth with Qdrant/Whoosh counts, sync status, last checkpoint info
    """

    # Get Qdrant count
    qdrant_info = qdrant.get_collection_info()
    qdrant_count = qdrant_info.get("points_count", 0)

    # Get Whoosh count
    whoosh_stats = whoosh.get_stats()
    whoosh_count = whoosh_stats.get("document_count", 0)

    # Get checkpoint info
    checkpoint = load_active_checkpoint()

    # Calculate delta
    delta = qdrant_count - whoosh_count

    # Determine status
    if delta == 0:
        status = "SYNCHRONIZED"
    elif delta > 0:
        status = f"WHOOSH_BEHIND ({delta} docs)"
    else:
        status = f"QDRANT_BEHIND ({abs(delta)} docs)"

    return IndexHealth(
        qdrant_points=qdrant_count,
        whoosh_documents=whoosh_count,
        delta=delta,
        status=status,
        checkpoint=checkpoint,
        last_sync=registry.last_sync_at if registry else None
    )


@dataclass
class IndexHealth:
    """Index health status."""
    qdrant_points: int
    whoosh_documents: int
    delta: int
    status: str  # "SYNCHRONIZED", "WHOOSH_BEHIND", "QDRANT_BEHIND", "UNKNOWN"
    checkpoint: Optional[IndexingCheckpoint]
    last_sync: Optional[str]
```

### 6.2 Health Dashboard Output

```
$ umberto health

INDEX HEALTH STATUS
===================
Generated: 2026-02-16 14:58:50

QDRANT:
  Points: 45,892
  Status: Ready
  Storage: 1.2 GB

WHOOSH:
  Documents: 45,892
  Status: Ready
  Storage: 245 MB

SYNC STATUS: SYNCHRONIZED

LAST CHECKPOINT:
  Run ID: idx_20260216_143022_a1b2c3
  Status: completed
  Files: 1,247 / 1,247 (100%)
  Documents: 1,210 successful, 37 failed
  Last updated: 2026-02-16 14:58:45

ERRORS FROM LAST RUN:
  Total: 37
  - Critical: 0
  - Error: 22
  - Warning: 15
  Full log: ./data/.logs/indexing_errors_idx_20260216_143022.json
```

---

## 7. Implementation Details

### 7.1 Files to Modify

| File | Changes |
|------|---------|
| `src/services/index_service.py` | Add checkpointing, error logging, batch CLI support |
| `src/services/qdrant_manager.py` | Add document registry, incremental sync methods |
| `src/services/keyword_search.py` | Minimal changes (existing is sufficient) |
| `src/cli/` (new) | Add new CLI module with `index` and `health` commands |
| `src/models/` (new) | Add checkpoint and error data models |

### 7.2 New Files to Create

| File | Purpose |
|------|---------|
| `src/services/checkpoint_manager.py` | Checkpoint save/load/resume logic |
| `src/services/sync_manager.py` | Incremental Whoosh sync |
| `src/services/error_logger.py` | Comprehensive error logging |
| `src/cli/commands.py` | CLI command implementations |
| `src/models/checkpoint.py` | Checkpoint data models |
| `src/models/errors.py` | Error logging data models |

### 7.3 Key Method Changes

#### `UnifiedIndexService` (index_service.py)

```python
class UnifiedIndexService:
    # NEW: Checkpointing
    def save_checkpoint(self, checkpoint: IndexingCheckpoint) -> bool:
        """Save current indexing state to checkpoint."""

    def load_checkpoint(self) -> Optional[IndexingCheckpoint]:
        """Load existing checkpoint if available."""

    def clear_checkpoints(self) -> bool:
        """Delete all checkpoints to start fresh."""

    # NEW: Durable batch indexing
    def index_documents_durable(
        self,
        file_paths: List[str],
        checkpoint_config: CheckpointConfig,
        progress_callback=None,
        error_callback=None
    ) -> DurableIndexingResult:
        """
        Index documents with checkpointing.

        - Commits after N documents or N seconds
        - Saves checkpoint state
        - Logs all errors (not just crashes)
        - Returns comprehensive result with stats
        """

    # NEW: Incremental sync
    def sync_whoosh_incremental(self) -> SyncResult:
        """Sync Whoosh to match Qdrant state."""

    # NEW: Health check
    def get_index_health(self) -> IndexHealth:
        """Get comprehensive index health."""
```

#### `CheckpointConfig` (new model)

```python
@dataclass
class CheckpointConfig:
    """Configuration for durable indexing."""

    # Commit triggers (either triggers checkpoint)
    commit_every_documents: int = 50  # Commit after N documents
    commit_every_seconds: int = 60     # OR commit after N seconds

    # Checkpoint location
    checkpoint_dir: str = "./data/.checkpoints"

    # Error handling
    skip_errors: bool = True           # Continue on individual doc errors
    max_retries: int = 1               # Retry failed docs

    # Whoosh sync
    sync_whoosh: bool = True           # Sync Whoosh after indexing

    # Output
    error_log_path: str = "./data/.logs"
    verbose: bool = False
```

### 7.4 Integration Points

#### With GUI
- GUI calls `index_documents_durable()` instead of `index_documents()`
- Progress updates via callback
- Health dashboard accessible from GUI

#### With REST API
- New endpoints:
  - `POST /api/index/durable` - Start durable indexing
  - `GET /api/index/health` - Get index health
  - `POST /api/index/sync` - Trigger Whoosh sync
  - `GET /api/index/checkpoint` - Get checkpoint info

---

## 8. Backward Compatibility

### 8.1 Existing Data Migration

On first run of new system:
1. Detect existing Qdrant data without registry
2. Scan Qdrant to build initial registry
3. Create initial Whoosh sync if needed
4. Log: "Migration: Built document registry from existing Qdrant data"

### 8.2 Config Changes

- Default `commit_every_documents = 50` (safe default)
- Old batch size parameter still works (converted to checkpoint config)
- CLI defaults to durable mode (safer)

---

## 9. Testing Strategy

### 9.1 Unit Tests
- Checkpoint save/load
- Error logging structure
- Document registry operations

### 9.2 Integration Tests
- Full indexing with checkpointing
- Resume from checkpoint
- Error recovery
- Whoosh sync

### 9.3 Stress Tests
- Large document sets (10K+)
- Interruption/resume
- Error conditions

---

## 10. Migration Path

### Phase 1: Core Infrastructure
1. Create checkpoint models
2. Create checkpoint manager
3. Add checkpoint save/load to index_service

### Phase 2: Durable Indexing
4. Add `index_documents_durable()` method
5. Add comprehensive error logging
6. Add CLI commands

### Phase 3: Sync and Health
7. Create sync manager
8. Add incremental Whoosh sync
9. Add health dashboard

### Phase 4: Polish
10. Error summary reports
11. Progress output improvements
12. Documentation

---

## 11. Acceptance Criteria

- [ ] Checkpoint saved after every 50 documents (configurable)
- [ ] Checkpoint saved after every 60 seconds (configurable)
- [ ] Resume from checkpoint works correctly
- [ ] All exceptions logged with full context
- [ ] CLI batch indexing available and functional
- [ ] Incremental Whoosh sync works
- [ ] Index health shows accurate Qdrant vs Whoosh counts
- [ ] Error summary generated at end of indexing
- [ ] Backward compatible with existing data
- [ ] No data loss during normal operation

---

## Appendix A: Configuration Reference

### CheckpointConfig Defaults

```python
default_checkpoint_config = CheckpointConfig(
    commit_every_documents=50,
    commit_every_seconds=60,
    checkpoint_dir="./data/.checkpoints",
    skip_errors=True,
    max_retries=1,
    sync_whoosh=True,
    error_log_path="./data/.logs",
    verbose=False
)
```

### CLI Default Behavior

```bash
# Default: durable indexing with checkpointing
umberto index --input-dir ./docs

# Legacy behavior (no checkpointing) - NOT RECOMMENDED
umberto index-legacy --input-dir ./docs
```

---

## Appendix B: File Locations

| Component | Path |
|-----------|------|
| Checkpoints | `{qdrant_path}/.checkpoints/` |
| Document Registry | `{qdrant_path}/.index_state/indexed_documents.json` |
| Error Logs | `{qdrant_path}/.logs/indexing_errors_{run_id}.json` |
| Health Status | Runtime (in-memory) |
| Whoosh Index | `{whoosh_path}/` |

---

*Document Version: 1.0*
*Created: 2026-02-16*
*Author: Product Manager (Athena)*
