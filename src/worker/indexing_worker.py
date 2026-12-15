"""
Umberto Indexing Worker

Long-running background process that processes indexing jobs from a file-based queue.

Can run as:
  - A Windows service  (via scripts/service_windows.py)
  - A Linux systemd daemon  (via scripts/umberto-indexer.service)
  - A macOS launchd agent   (via scripts/com.umberto.indexer.plist)
  - An on-demand subprocess launched by the Streamlit GUI

On startup the worker auto-resumes any in-progress checkpoint found in the data
directory before picking up new jobs from the queue.

Usage (direct):
    python src/worker/indexing_worker.py
"""

import os
import sys
import json
import time
import uuid
import signal
import logging
import threading
import contextlib
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, List

# Ensure project root is on sys.path regardless of cwd
_HERE = Path(__file__).resolve()
_PROJECT_ROOT = _HERE.parents[2]  # src/worker -> src -> project_root
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.services.index_service import UnifiedIndexService, IndexConfig
from src.services.checkpoint_manager import CheckpointManager
from src.services.collection_manager import CollectionManager
from src.models.checkpoint import CheckpointConfig
from src.config import JOBS_FILE as _JOBS_FILE, STATUS_FILE as _STATUS_FILE, LOCK_FILE as _LOCK_FILE
from src.config import APP_DATA_DIR as _DATA_DIR
from src.utils.file_lock import file_lock

logger = logging.getLogger(__name__)

_POLL_INTERVAL = 2.0          # seconds between idle queue polls
_STATUS_WRITE_INTERVAL = 5.0  # minimum seconds between progress status writes
_JOB_RETENTION_HOURS = 24     # prune completed/failed jobs older than this


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class IndexingJob:
    job_id: str
    collection: str
    input_dir: str
    options: dict          # new_only, resume, batch_size, commit_every
    submitted_at: str
    status: str            # pending | running | completed | failed | cancelled
    completed_at: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "IndexingJob":
        return cls(
            job_id=d["job_id"],
            collection=d["collection"],
            input_dir=d["input_dir"],
            options=d.get("options", {}),
            submitted_at=d["submitted_at"],
            status=d["status"],
            completed_at=d.get("completed_at"),
        )


@dataclass
class WorkerStatusData:
    worker_pid: int
    state: str                       # idle | running | error
    current_job_id: Optional[str]
    progress: dict                   # {indexed, total, failed}
    last_updated: str
    last_error: Optional[str]
    cancel_requested: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WorkerStatusData":
        return cls(
            worker_pid=d.get("worker_pid", 0),
            state=d.get("state", "idle"),
            current_job_id=d.get("current_job_id"),
            progress=d.get("progress", {"indexed": 0, "total": 0, "failed": 0}),
            last_updated=d.get("last_updated", ""),
            last_error=d.get("last_error"),
            cancel_requested=d.get("cancel_requested", False),
        )


# ---------------------------------------------------------------------------
# Job Queue — atomic file-based queue
# ---------------------------------------------------------------------------

class JobQueue:
    """Thread-safe, file-based job queue with atomic writes."""

    def __init__(self, jobs_file: Path):
        self._path = jobs_file
        self._lock = threading.Lock()
        self._cache: Optional[tuple[float, dict]] = None  # (mtime, data)
        self._ensure_file()

    def _ensure_file(self) -> None:
        # R12: the missing-file decision and the create must happen INSIDE
        # the lock — an unlocked exists() check followed by a locked write
        # can clobber a file created in between (e.g. by the client).
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = str(self._path.with_suffix(".lock"))
        with file_lock(lock_path):
            if not self._path.exists():
                tmp = self._path.parent / (self._path.name + ".tmp")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump({"version": 1, "jobs": []}, f, indent=2, ensure_ascii=False)
                os.replace(tmp, self._path)

    def _read(self) -> dict:
        # Cache the parsed file and only re-read when its mtime has changed.
        # This eliminates the full-JSON parse on every 2-second idle poll.
        try:
            current_mtime = self._path.stat().st_mtime
            if self._cache is not None and self._cache[0] == current_mtime:
                return self._cache[1]
        except OSError:
            pass

        lock_path = str(self._path.with_suffix(".lock"))
        try:
            with file_lock(lock_path), open(self._path, "r", encoding="utf-8") as f:
                data = json.load(f)
            try:
                self._cache = (self._path.stat().st_mtime, data)
            except OSError:
                pass
            return data
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return {"version": 1, "jobs": []}

    def _atomic_write(self, data: dict) -> None:
        """Atomic write of *data* (caller must NOT rely on this being
        paired with a prior locked read — use _mutate for RMW)."""
        self._cache = None  # Invalidate any cached read
        lock_path = str(self._path.with_suffix(".lock"))
        tmp = self._path.parent / (self._path.name + ".tmp")
        with file_lock(lock_path):
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            # os.replace is atomic on POSIX; on Windows it replaces atomically since Python 3.3+
            os.replace(tmp, self._path)

    @contextlib.contextmanager
    def _mutate(self):
        """R12: read + (caller mutation) + write inside ONE file-lock
        acquisition. The file is shared with the client process, so the
        whole read-modify-write must be one critical section — separate
        lock sections per step let a concurrent client submit land in the
        gap and get clobbered by the stale write."""
        lock_path = str(self._path.with_suffix(".lock"))
        tmp = self._path.parent / (self._path.name + ".tmp")
        with file_lock(lock_path):
            try:
                with open(self._path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError, OSError):
                data = {"version": 1, "jobs": []}
            yield data
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, self._path)
        self._cache = None  # Invalidate any cached read

    def has_running_job(self, collection_name: str) -> bool:
        """True if the queue still holds a job marked 'running' for this
        collection — i.e. the previous worker died mid-job (crash/kill)."""
        data = self._read()
        return any(
            j.get("collection") == collection_name and j.get("status") == "running"
            for j in data.get("jobs", [])
        )

    def enqueue(self, job: IndexingJob) -> None:
        with self._lock:
            with self._mutate() as data:
                data["jobs"].append(job.to_dict())

    def prepend_job(self, job: IndexingJob) -> None:
        """Insert job at front of queue (auto-resume on startup)."""
        with self._lock:
            with self._mutate() as data:
                data["jobs"].insert(0, job.to_dict())

    def peek_next_pending(self) -> Optional[IndexingJob]:
        data = self._read()
        for j in data["jobs"]:
            if j["status"] == "pending":
                return IndexingJob.from_dict(j)
        return None

    def mark_running(self, job_id: str) -> None:
        with self._lock:
            with self._mutate() as data:
                for j in data["jobs"]:
                    if j["job_id"] == job_id:
                        j["status"] = "running"
                        break

    def mark_done(self, job_id: str, status: str) -> None:
        with self._lock:
            with self._mutate() as data:
                now = _now_iso()
                for j in data["jobs"]:
                    if j["job_id"] == job_id:
                        j["status"] = status
                        j["completed_at"] = now
                        break

    def is_cancelled(self, job_id: str) -> bool:
        """Check whether a job has been marked cancelled (by the client)."""
        data = self._read()
        for j in data["jobs"]:
            if j["job_id"] == job_id:
                return j["status"] == "cancelled"
        return False

    def cancel_job(self, job_id: str) -> bool:
        """Mark a pending or running job as cancelled. Returns True if found."""
        with self._lock:
            with self._mutate() as data:
                for j in data["jobs"]:
                    if j["job_id"] == job_id and j["status"] in ("pending", "running"):
                        j["status"] = "cancelled"
                        j["completed_at"] = _now_iso()
                        return True
        return False

    def get_running_job_id(self) -> Optional[str]:
        """Return the job_id of the currently running job, if any."""
        data = self._read()
        for j in data["jobs"]:
            if j["status"] == "running":
                return j["job_id"]
        return None

    def prune_old_jobs(self, retention_hours: int = 24) -> None:
        """Remove completed/failed/cancelled jobs older than retention_hours."""
        with self._lock:
            with self._mutate() as data:
                cutoff = datetime.now(timezone.utc) - timedelta(hours=retention_hours)
                surviving = []
                for j in data["jobs"]:
                    if j["status"] in ("completed", "failed", "cancelled") and j.get("completed_at"):
                        try:
                            completed = datetime.fromisoformat(j["completed_at"])
                            if completed.tzinfo is None:
                                completed = completed.replace(tzinfo=timezone.utc)
                            if completed < cutoff:
                                continue
                        except ValueError:
                            pass
                    surviving.append(j)
                data["jobs"] = surviving


# ---------------------------------------------------------------------------
# Status Writer
# ---------------------------------------------------------------------------

class StatusWriter:
    """Writes WorkerStatusData to worker_status.json with rate-limiting."""

    def __init__(self, status_file: Path):
        self._path = status_file
        self._lock = threading.Lock()
        self._last_write_mono = 0.0

    def write(self, status: WorkerStatusData, force: bool = False) -> None:
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_write_mono) < _STATUS_WRITE_INTERVAL:
                return
            self._last_write_mono = time.monotonic()
            tmp = self._path.with_suffix(".tmp")
            lock_path = str(self._path.with_suffix(".lock"))
            try:
                with file_lock(lock_path):
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(status.to_dict(), f, indent=2, ensure_ascii=False)
                    os.replace(tmp, self._path)
            except OSError as exc:
                logger.warning("Could not write status file: %s", exc)

    def clear(self) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# PID lock file — single-instance guard
# ---------------------------------------------------------------------------

class PidLock:
    """Single-instance guard backed by a PID file.

    R12: acquisition uses O_CREAT|O_EXCL so the create-then-check sequence
    is atomic — the old exists()→check→write_text() flow had a TOCTOU gap
    (two workers could both pass the check and overwrite each other), and
    a corrupt/empty lock file was silently overwritten even when a live
    holder might exist.
    """

    def __init__(self, lock_file: Path):
        self._path = lock_file

    def _try_exclusive(self) -> bool:
        """Atomically create the lock file and write our PID.
        Returns True on success, False if the file already exists."""
        try:
            fd = os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        return True

    def acquire(self) -> bool:
        """Write own PID. Returns False if another live process holds the lock."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):  # one retry after reclaiming a stale/empty lock
            if self._try_exclusive():
                return True
            # File exists — inspect the holder.
            try:
                content = self._path.read_text(encoding="utf-8").strip()
            except OSError:
                content = ""
            if not content:
                # Empty placeholder: a previous holder crashed between
                # O_EXCL create and the pid write. Safe to reclaim.
                logger.warning("PidLock %s is empty (previous crash mid-write); reclaiming.", self._path)
                self._path.unlink(missing_ok=True)
                continue
            try:
                pid = int(content)
            except ValueError:
                logger.warning("PidLock %s is corrupt (%r); reclaiming.", self._path, content)
                self._path.unlink(missing_ok=True)
                continue
            if pid == os.getpid():
                # Same process (e.g. re-acquire after release) — refresh.
                try:
                    self._path.write_text(str(os.getpid()), encoding="utf-8")
                except OSError:
                    pass
                return True
            if _pid_is_alive(pid):
                return False
            # Stale — holder is dead; reclaim and retry the exclusive create.
            logger.info("PidLock %s held by dead PID %d; reclaiming.", self._path, pid)
            self._path.unlink(missing_ok=True)
        return False

    def release(self) -> None:
        """Remove the lock file if it is still ours."""
        try:
            content = self._path.read_text(encoding="utf-8").strip()
            if content and int(content) != os.getpid():
                return  # not ours — never unlink a live holder's lock
        except (OSError, ValueError):
            pass
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass

    def read_pid(self) -> Optional[int]:
        try:
            return int(self._path.read_text().strip())
        except (OSError, ValueError):
            return None


def _pid_is_alive(pid: int) -> bool:
    """Cross-platform alive check — also verifies the process is our worker script."""
    try:
        import psutil  # preferred — already in requirements
        if not psutil.pid_exists(pid):
            return False
        try:
            proc = psutil.Process(pid)
            cmdline = " ".join(proc.cmdline())
            return "indexing_worker" in cmdline
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            # Cannot inspect cmdline — conservatively assume it is still our worker
            return True
    except ImportError:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def collection_checkpoint_dir(collection_name: str) -> str:
    """Per-collection checkpoint directory: <APP_DATA_DIR>/checkpoints/<name>.

    Matches the canonical directory used by ``UnifiedIndexService``
    (CHECKPOINTS_DIR/<collection>), so worker auto-resume and the
    service-level checkpoint API agree.
    """
    return str(_DATA_DIR / "checkpoints" / collection_name)


def _build_index_config(collection_name: str) -> IndexConfig:
    config = IndexConfig(collection_name=collection_name)
    config.qdrant_connection_mode = "docker"  # worker always targets the shared Docker Qdrant
    # Apply per-collection embedding model if one has been configured.
    try:
        col = CollectionManager().get_collection(collection_name)
        if col:
            if col.embedding_model:
                config.embedding_model = col.embedding_model
            schema = getattr(col, "metadata_schema", None)
            if schema:
                config.metadata_schema = list(schema)
            pattern = getattr(col, "sidecar_pattern", "") or ""
            if pattern:
                config.sidecar_pattern = pattern
    except Exception as exc:
        logger.warning("Could not read collection config: %s", exc)
    return config


def _get_supported_files(input_dir: str) -> List[str]:
    """Return sorted list of extractable files under *input_dir*."""
    # R21: shared single source of truth (what DocumentExtractor can parse).
    from src.services.document_extractor import SUPPORTED_EXTENSIONS
    supported = SUPPORTED_EXTENSIONS
    result = []
    for p in Path(input_dir).rglob("*"):
        if p.is_file() and p.suffix.lower() in supported:
            result.append(str(p))
    return sorted(result)


def _register_shutdown(event: threading.Event) -> None:
    """Register OS signal handlers to set the shutdown event."""
    def _handler(signum, _frame):
        logger.info("Received signal %s, shutting down gracefully…", signum)
        event.set()

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)

    if sys.platform == "win32":
        try:
            import win32api  # pywin32

            def _ctrl_handler(_ctrl_type):
                event.set()
                return True  # suppress default handler

            win32api.SetConsoleCtrlHandler(_ctrl_handler, True)
        except ImportError:
            pass  # SIGTERM/SIGINT fallback is sufficient


# ---------------------------------------------------------------------------
# Indexing Worker
# ---------------------------------------------------------------------------

class IndexingWorker:
    """
    Main worker class.  Call :meth:`start` to enter the run loop.
    The loop polls the job queue every *_POLL_INTERVAL* seconds and
    processes one job at a time.
    """

    def __init__(self):
        self._queue = JobQueue(_JOBS_FILE)
        self._status_writer = StatusWriter(_STATUS_FILE)
        self._pid_lock = PidLock(_LOCK_FILE)
        self._shutdown = threading.Event()
        self._current_status = WorkerStatusData(
            worker_pid=os.getpid(),
            state="idle",
            current_job_id=None,
            progress={"indexed": 0, "total": 0, "failed": 0},
            last_updated=_now_iso(),
            last_error=None,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _write_status(self, state: str,
                      job_id: Optional[str] = None,
                      progress: Optional[dict] = None,
                      error: Optional[str] = None,
                      force: bool = True) -> None:
        self._current_status.state = state
        self._current_status.current_job_id = job_id
        if progress is not None:
            self._current_status.progress = progress
        if error is not None:
            self._current_status.last_error = error
        self._current_status.last_updated = _now_iso()
        self._status_writer.write(self._current_status, force=force)

    # ------------------------------------------------------------------
    # Startup — auto-resume in-progress checkpoints
    # ------------------------------------------------------------------

    def _on_startup(self) -> None:
        """
        Scan all known collections for an in-progress checkpoint.
        If found, prepend an auto-resume job to the front of the queue
        so it is processed before any new pending jobs.
        """
        try:
            collection_manager = CollectionManager()
            collections = collection_manager.get_collections()
        except Exception as exc:
            logger.warning("Could not load collections for auto-resume scan: %s", exc)
            return

        for collection in collections:
            checkpoint_dir = collection_checkpoint_dir(collection.name)
            try:
                cm = CheckpointManager(checkpoint_dir=checkpoint_dir)
                if not cm.has_checkpoint():
                    continue
                checkpoint = cm.load_checkpoint()
                if checkpoint and checkpoint.status == "in_progress":
                    # Crash-recovery only: auto-resume when the previous
                    # worker died MID-JOB (a job is still marked
                    # 'running' in the queue). An in-progress checkpoint
                    # without a running job is stale residue — resurrecting
                    # it is how one unwanted full run kept re-indexing the
                    # whole library for days (Zotero incident, Nov 2026).
                    if not self._queue.has_running_job(collection.name):
                        logger.info(
                            "Found in-progress checkpoint for '%s' but no "
                            "running job in the queue — leaving it untouched "
                            "(stale; not a crash).",
                            collection.name,
                        )
                        continue
                    logger.info(
                        "Found in-progress checkpoint for '%s' — queuing auto-resume job.",
                        collection.name,
                    )
                    input_dir = (
                        collection.source_folders[0]
                        if collection.source_folders
                        else ""
                    )
                    job = IndexingJob(
                        job_id=str(uuid.uuid4()),
                        collection=collection.name,
                        input_dir=input_dir,
                        options={
                            "new_only": False,
                            "resume": True,
                            "batch_size": 50,
                        },
                        submitted_at=_now_iso(),
                        status="pending",
                    )
                    self._queue.prepend_job(job)
            except Exception as exc:
                logger.warning(
                    "Error checking checkpoint for collection '%s': %s",
                    collection.name, exc,
                )

    # ------------------------------------------------------------------
    # Job processing
    # ------------------------------------------------------------------

    def _process_job(self, job: IndexingJob) -> None:
        self._queue.mark_running(job.job_id)
        prog: dict = {"indexed": 0, "total": 0, "failed": 0}
        self._write_status("running", job_id=job.job_id, progress=prog)
        logger.info(
            "Starting job %s: collection=%s dir=%s",
            job.job_id, job.collection, job.input_dir,
        )

        try:
            config = _build_index_config(job.collection)
            service = UnifiedIndexService(config)

            options = job.options
            resume = options.get("resume", True)
            new_only = options.get("new_only", True)
            batch_size = int(options.get("batch_size", 50))

            # --- Embedding-model-change invalidation ---
            # If the collection's embedding model changed since the sidecar
            # baseline was written, every stored vector AND the mtime/size
            # baselines are stale: a new_only run would skip all files
            # ("0 indexed" right after switching models) and old-model
            # vectors would keep polluting semantic search. Wipe the
            # collection (Qdrant + Tantivy + sidecar + checkpoints) and
            # force a full re-index.
            try:
                saved_meta = service._load_metadata()
                saved_model = (
                    saved_meta.get("embedding_model")
                    if isinstance(saved_meta, dict)
                    else None
                )
                if (
                    isinstance(saved_model, str)
                    and saved_model
                    and saved_model != config.embedding_model
                ):
                    logger.warning(
                        "Job %s: embedding model changed (%s -> %s); "
                        "clearing collection '%s' and re-indexing ALL files",
                        job.job_id, saved_model, config.embedding_model,
                        job.collection,
                    )
                    service.clear()
                    service.clear_checkpoints()
                    new_only = False
            except Exception as exc:
                logger.warning(
                    "Job %s: model-mismatch check failed: %s",
                    job.job_id, exc,
                )

            # --- Build file list ---
            if job.input_dir and os.path.isdir(job.input_dir):
                all_files = _get_supported_files(job.input_dir)
                if new_only:
                    # New OR changed files (sidecar mtime/size baselines)
                    all_files = service.get_new_or_changed_files(all_files)
            else:
                # No valid directory — let durable mode resume from checkpoint's own list
                all_files = []

            checkpoint_config = CheckpointConfig(
                commit_every_documents=batch_size,
                commit_every_seconds=60,
                skip_errors=True,
                # sync_tantivy intentionally left at its default (False):
                # index_document writes Tantivy incrementally per document,
                # so a final full Qdrant->Tantivy resync would just add a
                # multi-minute scroll of the whole collection after every job.
            )

            # Estimate total for progress display
            existing = None
            total = len(all_files)
            if resume:
                existing = service.load_checkpoint()
                if existing and existing.status == "in_progress":
                    total = len(existing.files_to_index)

            # 'New only' wins over resume: the new-or-changed list is
            # sidecar-derived and already contains everything that is not
            # indexed yet, so adopting a stale checkpoint's old file list
            # would silently re-index the whole library (uuid5 upserts are
            # idempotent, so starting fresh from the filtered list is safe).
            effective_resume = bool(resume) and not new_only
            if new_only and resume:
                logger.info("Job %s: new_only=True — ignoring checkpoint resume "
                            "(new-or-changed detection covers missing files)", job.job_id)

            # An auto-resume job has no directory of its own: it resumes the
            # checkpoint it was created for, so pass that checkpoint's own
            # input_dir rather than letting the run start fresh.
            durable_input_dir = job.input_dir or None
            if not durable_input_dir and existing is not None and existing.status == "in_progress":
                durable_input_dir = existing.input_dir

            prog = {"indexed": 0, "total": total, "failed": 0}
            last_status_write = [time.monotonic()]

            def _progress_cb(processed: int, tot: int, _current_file: str) -> None:
                prog["indexed"] = processed
                prog["total"] = tot
                now = time.monotonic()
                if now - last_status_write[0] >= _STATUS_WRITE_INTERVAL:
                    last_status_write[0] = now
                    self._current_status.progress = prog.copy()
                    self._current_status.last_updated = _now_iso()
                    self._status_writer.write(self._current_status, force=False)

                # Honour cancellation requests written by the client
                if self._queue.is_cancelled(job.job_id):
                    raise KeyboardInterrupt("Job cancelled by user")

            result = service.index_documents_durable(
                all_files,
                checkpoint_config=checkpoint_config,
                progress_callback=_progress_cb,
                input_dir=durable_input_dir,
                resume=effective_resume,
            )

            final_status = "completed" if result.failed_files == 0 else "completed_with_errors"
            self._queue.mark_done(job.job_id, final_status)

            # Housekeeping: prune indexed pointers to files that no longer
            # exist on disk (Zotero re-saves/moves items -> dead paths).
            # WP6: FULL jobs only — prune_orphans() scrolls the entire
            # collection and dominated incremental runs on large indexes.
            # New-only jobs leave dead pointers until the next full job or
            # a manual prune (Collections tab / CLI `prune`). Best effort —
            # a prune failure must not fail an indexing job that already
            # succeeded.
            if not new_only:
                try:
                    prune_result = service.prune_orphans()
                    logger.info(
                        "Post-job prune for %s: checked=%s missing=%s "
                        "(duplicate_of_live=%s, gone=%s) deleted=%s failed=%s",
                        job.collection, prune_result["checked"],
                        prune_result["missing"], prune_result["duplicate_of_live"],
                        prune_result["gone"], prune_result["deleted"],
                        prune_result["failed"],
                    )
                except Exception as prune_exc:
                    logger.warning(
                        "Post-job prune for %s failed (non-fatal): %s",
                        job.collection, prune_exc,
                    )
            else:
                logger.info(
                    "Job %s: new_only run — post-job orphan prune skipped "
                    "(full-corpus scroll); run a manual prune after "
                    "bulk deletions", job.job_id,
                )
            final_prog = {
                "indexed": result.successful_files,
                "total": result.total_files,
                "failed": result.failed_files,
            }
            self._write_status("idle", job_id=None, progress=final_prog)
            logger.info(
                "Job %s completed: %d indexed, %d failed",
                job.job_id, result.successful_files, result.failed_files,
            )

        except KeyboardInterrupt:
            self._queue.mark_done(job.job_id, "cancelled")
            self._write_status("idle", job_id=None)
            logger.info("Job %s cancelled.", job.job_id)

        except Exception as exc:
            logger.error("Job %s failed: %s", job.job_id, exc, exc_info=True)
            self._queue.mark_done(job.job_id, "failed")
            self._write_status("error", job_id=None, error=str(exc))

    # ------------------------------------------------------------------
    # Main run loop
    # ------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._shutdown.is_set():
            job = self._queue.peek_next_pending()
            if job:
                self._process_job(job)
            else:
                self._write_status("idle", force=False)
                self._shutdown.wait(timeout=_POLL_INTERVAL)

    def start(self) -> None:
        """Acquire the PID lock and enter the main loop."""
        if not self._pid_lock.acquire():
            logger.warning(
                "Another worker process is already running (PID %s). Exiting.",
                self._pid_lock.read_pid(),
            )
            sys.exit(1)

        _register_shutdown(self._shutdown)
        logger.info("Umberto Indexing Worker started (PID %d)", os.getpid())

        try:
            self._queue.prune_old_jobs(_JOB_RETENTION_HOURS)
            self._on_startup()
            self._run_loop()
        finally:
            self._write_status("idle")
            self._pid_lock.release()
            logger.info("Worker stopped cleanly.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    IndexingWorker().start()
