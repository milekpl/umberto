"""
Worker Client — thin client used by the Streamlit GUI and CLI to interact
with the Umberto Indexing Worker.

The worker is a separate long-running process.  Communication happens via
two JSON files in the data/ directory:

  data/indexing_jobs.json   — job queue  (client writes, worker reads/updates)
  data/worker_status.json   — live status (worker writes, client reads)
  data/.worker.lock         — PID file    (worker owns, client checks)

All operations are non-blocking from the caller's perspective.
"""

import os
import sys
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Resolve project root regardless of cwd
_HERE = Path(__file__).resolve()
_PROJECT_ROOT = _HERE.parents[2]  # src/worker -> src -> project_root

_WORKER_SCRIPT = _HERE.parent / "indexing_worker.py"

# worker_stderr.log grows unbounded across runs (append-mode spawn);
# rotate it once it exceeds this cap, keeping a single .1 generation.
WORKER_LOG_MAX_BYTES = 10 * 1024 * 1024


def _rotate_log_if_large(log_path, max_bytes=WORKER_LOG_MAX_BYTES):
    """Rename an oversized log to <name>.1 (single generation, overwrite).

    No-op when the log is missing or under the cap. Best-effort: never
    raises into the spawn path.
    """
    try:
        if not log_path.exists() or log_path.stat().st_size <= max_bytes:
            return
        rotated = log_path.with_name(log_path.name + ".1")
        log_path.replace(rotated)  # overwrites any previous generation
    except OSError:
        pass

from src.config import JOBS_FILE as _JOBS_FILE, STATUS_FILE as _STATUS_FILE, LOCK_FILE as _LOCK_FILE
from src.config import APP_DATA_DIR as _DATA_DIR
from src.utils.file_lock import file_lock

_SERVICE_NAME = "UmbertoIndexer"


def is_service_installed() -> bool:
    """Return True if the UmbertoIndexer Windows service exists."""
    if sys.platform != "win32":
        return False
    try:
        import win32serviceutil
        return win32serviceutil.QueryServiceStatus(_SERVICE_NAME)[1] != 0
    except Exception:
        return False


def is_service_running() -> bool:
    """Return True if the UmbertoIndexer Windows service is currently running."""
    if sys.platform != "win32":
        return False
    try:
        import win32serviceutil
        status = win32serviceutil.QueryServiceStatus(_SERVICE_NAME)[1]
        # SERVICE_RUNNING == 4
        return status == 4
    except Exception:
        return False


_SERVICE_SCRIPT = str(_PROJECT_ROOT / "scripts" / "service_windows.py")


def install_service() -> tuple[bool, str]:
    """Install and start the UmbertoIndexer Windows service.
    Requires Administrator privileges (elevates via shell).
    Returns (ok, error_message)."""
    if sys.platform != "win32":
        return False, "Not on Windows"
    try:
        subprocess.run(
            [sys.executable, _SERVICE_SCRIPT, "install"],
            check=True, capture_output=True, timeout=30,
        )
        subprocess.run(
            ["net", "start", _SERVICE_NAME],
            check=True, capture_output=True, timeout=30,
        )
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, e.stderr.decode("utf-8", errors="replace").strip() or str(e)
    except Exception as e:
        return False, str(e)


def start_service() -> tuple[bool, str]:
    """Start the UmbertoIndexer service if installed but not running.
    Returns (ok, error_message)."""
    if sys.platform != "win32":
        return False, "Not on Windows"
    try:
        result = subprocess.run(
            ["net", "start", _SERVICE_NAME],
            check=False, capture_output=True, timeout=30,
        )
        stdout = result.stdout.decode("utf-8", errors="replace")
        stderr = result.stderr.decode("utf-8", errors="replace")
        # net start returns 2 when already running — treat as success
        if result.returncode in (0, 2):
            # Give the service a moment to reach SERVICE_RUNNING
            import time
            for _ in range(20):
                if is_service_running():
                    return True, ""
                time.sleep(0.5)
            # Poll exhausted — check one final time
            if is_service_running():
                return True, ""
            # Report the last SCM exit code so the failure is actionable.
            # Status tuple: (type, state, controls_accepted, exit_code, ...).
            detail = ""
            try:
                status = win32serviceutil.QueryServiceStatus(_SERVICE_NAME)
                exit_code = status[3] if len(status) > 3 else 0
                if exit_code == 1077:
                    detail = (
                        " (SCM exit 1077: the registered service binary path "
                        "is invalid — run 'Install service' again as "
                        "Administrator to re-register the current Python path)"
                    )
                elif exit_code:
                    detail = f" (SCM exit code {exit_code})"
            except Exception:
                pass
            return False, (
                "Service did not reach running state. Check the Windows "
                "Event Log." + detail
            )
        return False, (stderr or stdout or f"Exit code {result.returncode}").strip()
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


def stop_service() -> tuple[bool, str]:
    """Stop the UmbertoIndexer service if running.
    Returns (ok, error_message)."""
    if sys.platform != "win32":
        return False, "Not on Windows"
    try:
        result = subprocess.run(
            ["net", "stop", _SERVICE_NAME],
            check=False, capture_output=True, timeout=30,
        )
        stdout = result.stdout.decode("utf-8", errors="replace")
        stderr = result.stderr.decode("utf-8", errors="replace")
        # net stop returns 2 when already stopped — treat as success
        if result.returncode in (0, 2):
            # Give the service a moment to reach SERVICE_STOPPED
            import time
            for _ in range(20):
                if not is_service_running():
                    return True, ""
                time.sleep(0.5)
            return True, ""
        return False, (stderr or stdout or f"Exit code {result.returncode}").strip()
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


def remove_service() -> tuple[bool, str]:
    """Stop and remove the UmbertoIndexer service.
    Requires Administrator privileges.
    Returns (ok, error_message)."""
    if sys.platform != "win32":
        return False, "Not on Windows"
    try:
        subprocess.run(
            ["net", "stop", _SERVICE_NAME],
            check=False, capture_output=True, timeout=30,
        )
        result = subprocess.run(
            [sys.executable, _SERVICE_SCRIPT, "remove"],
            check=False, capture_output=True, timeout=30,
        )
        if result.returncode == 0:
            return True, ""
        return False, result.stderr.decode("utf-8", errors="replace").strip() or f"Exit code {result.returncode}"
    except subprocess.TimeoutExpired:
        return False, "Command timed out"
    except Exception as e:
        return False, str(e)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def submit_job(
    collection: str,
    input_dir: str,
    *,
    new_only: bool = True,
    resume: bool = True,
    batch_size: int = 50,
) -> str:
    """
    Add an indexing job to the queue.

    Returns the new job_id (UUID string).
    """
    # R11: NO unlocked check-then-act here. mkdir is safe without the lock,
    # and the missing-file case is handled by the except branch inside the
    # locked section below. (The old _ensure_jobs_file() checked
    # exists() OUTSIDE the lock and then wrote an empty file INSIDE it —
    # with coarse lock wake latency that stale empty write could land
    # after other threads appended jobs, wiping them.)
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    job_id = str(uuid.uuid4())
    job = {
        "job_id": job_id,
        "collection": collection,
        "input_dir": input_dir,
        "options": {
            "new_only": new_only,
            "resume": resume,
            "batch_size": batch_size,
        },
        "submitted_at": _now_iso(),
        "status": "pending",
        "completed_at": None,
    }
    # R11: read + append + write must happen inside ONE lock acquisition.
    # The old code took the lock separately for _read_jobs() and
    # _write_jobs(), so concurrent submissions interleaved read/write and
    # silently lost jobs (classic read-modify-write race).
    lock_path = str(_JOBS_FILE.with_suffix(".lock"))
    tmp = _JOBS_FILE.with_suffix(".tmp")
    with file_lock(lock_path):
        try:
            with open(_JOBS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            data = {"version": 1, "jobs": []}
        data.setdefault("jobs", []).append(job)
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, _JOBS_FILE)
    return job_id


def get_status() -> dict:
    """
    Read the latest worker status.

    Returns a dict with keys:
        worker_pid, state, current_job_id, progress, last_updated, last_error, cancel_requested
    Returns a default "not running" dict if the status file does not exist.
    """
    lock_path = str(_STATUS_FILE.with_suffix(".lock"))
    try:
        with file_lock(lock_path):
            with open(_STATUS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return {
            "worker_pid": None,
            "state": "not_running",
            "current_job_id": None,
            "progress": {"indexed": 0, "total": 0, "failed": 0},
            "last_updated": None,
            "last_error": None,
            "cancel_requested": False,
        }


def is_worker_running() -> bool:
    """
    Return True if the worker process is alive (PID lock file exists and PID is live).
    """
    if not _LOCK_FILE.exists():
        return False
    try:
        pid = int(_LOCK_FILE.read_text().strip())
        return _pid_is_alive(pid)
    except (OSError, ValueError):
        return False


def ensure_worker_running() -> Optional[subprocess.Popen]:
    """
    Start the worker as a subprocess if it is not already running.

    Returns the Popen object if a new process was launched, else None.
    The subprocess is detached so it survives the parent (GUI) process.
    """
    if is_worker_running():
        return None

    import os

    # Use pythonw.exe to avoid flashing a console window on Windows.
    python = sys.executable
    if sys.platform == "win32":
        pythonw = python.replace("python.exe", "pythonw.exe")
        if os.path.exists(pythonw):
            python = pythonw
    cmd = [python, str(_WORKER_SCRIPT)]

    kwargs: dict = {
        "cwd": str(_PROJECT_ROOT),
        "stdout": subprocess.DEVNULL,
    }

    if sys.platform == "win32":
        # Route stderr to a log file so worker crashes are debuggable.
        # CREATE_NO_WINDOW + DETACHED_PROCESS = no console flash + survives parent.
        log_path = _PROJECT_ROOT / "data" / "worker_stderr.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_log_if_large(log_path)
        kwargs["stderr"] = open(log_path, "a")
        CREATE_NO_WINDOW = 0x08000000
        DETACHED_PROCESS = 0x00000008
        kwargs["creationflags"] = CREATE_NO_WINDOW | DETACHED_PROCESS
    else:
        # On POSIX, start_new_session=True detaches from the parent's process group.
        kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **kwargs)
    return proc


def cancel_current_job() -> bool:
    """
    Cancel the currently running (or next pending) job.

    Marks the job as 'cancelled' in the queue file so the worker's
    progress_callback will raise KeyboardInterrupt on the next tick.

    Returns True if a job was found and marked.

    R11: read + modify + write happen inside ONE lock acquisition.
    The old code took the lock separately for _read_jobs() and
    _write_jobs(), so a concurrent submit_job interleaving between the
    two was silently clobbered.
    """
    lock_path = str(_JOBS_FILE.with_suffix(".lock"))
    tmp = _JOBS_FILE.with_suffix(".tmp")
    found = False
    with file_lock(lock_path):
        try:
            with open(_JOBS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            data = {"version": 1, "jobs": []}
        for j in data["jobs"]:
            if j["status"] in ("running", "pending"):
                j["status"] = "cancelled"
                j["completed_at"] = _now_iso()
                found = True
                break
        if found:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp, _JOBS_FILE)
    return found


def get_job(job_id: str) -> Optional[dict]:
    """Return the job dict for *job_id*, or None if not found."""
    data = _read_jobs()
    for j in data["jobs"]:
        if j["job_id"] == job_id:
            return j
    return None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def get_queue(collection_name: Optional[str] = None, limit: int = 10) -> list:
    """List queued jobs (newest first) for the GUI worker panel.

    Args:
        collection_name: Optional filter by collection.
        limit: Max number of jobs to return (newest first).

    Returns:
        List of job dicts (job_id, collection, status, submitted_at, ...).
    """
    try:
        data = _read_jobs()
    except Exception:
        return []
    jobs = data.get("jobs", [])
    if collection_name:
        jobs = [j for j in jobs if j.get("collection") == collection_name]
    jobs = sorted(jobs, key=lambda j: j.get("submitted_at", ""), reverse=True)
    return jobs[:limit]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jobs() -> dict:
    lock_path = str(_JOBS_FILE.with_suffix(".lock"))
    try:
        with file_lock(lock_path), open(_JOBS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"version": 1, "jobs": []}


def _write_jobs(data: dict) -> None:
    """Atomic write of jobs file."""
    lock_path = str(_JOBS_FILE.with_suffix(".lock"))
    tmp = _JOBS_FILE.with_suffix(".tmp")
    with file_lock(lock_path):
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, _JOBS_FILE)


def _pid_is_alive(pid: int) -> bool:
    """Return True if *pid* appears to be our indexing_worker process.

    When psutil is available the check is reliable (cmdline inspection).
    Without it we fall back to os.kill + staleness heuristic to avoid
    misidentifying a recycled PID as our worker.
    """
    try:
        import psutil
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
        pass

    # Fallback: PID exists but may be recycled. Corroborate with the
    # worker_status.json last_updated timestamp — if it is stale the
    # worker is dead regardless of whether the PID exists.
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False

    # PID exists — double-check against status-file staleness.
    stale = _status_is_stale()
    if stale:
        # PID exists but status is stale → orphaned PID, not our worker.
        # Clean up the lock file so a new worker can start.
        try:
            _LOCK_FILE.unlink(missing_ok=True)
        except Exception:
            pass
        return False
    return True


def _status_is_stale(max_age_seconds: int = 120) -> bool:
    """Return True if the worker status file hasn't been updated recently."""
    try:
        mtime = _STATUS_FILE.stat().st_mtime
        import time
        return (time.time() - mtime) > max_age_seconds
    except (OSError, FileNotFoundError):
        return True
