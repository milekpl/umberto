"""Central configuration -- all runtime paths derived from APP_DATA_DIR."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from platformdirs import user_config_dir, user_data_dir
from src.utils.fs import atomic_write_json

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Settings file — lives in the OS *config* dir (small, roaming on Windows),
# always at a predictable location regardless of what APP_DATA_DIR is.
# ---------------------------------------------------------------------------
_CONFIG_DIR: Path = Path(user_config_dir("Umberto", "Umberto"))
_SETTINGS_FILE: Path = _CONFIG_DIR / "settings.json"


def _read_settings() -> dict:
    try:
        return json.loads(_SETTINGS_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read settings file %s: %s", _SETTINGS_FILE, exc)
        return {}


def _write_settings(settings: dict) -> None:
    # Atomic write: a crash mid-write must not truncate settings.json
    atomic_write_json(_SETTINGS_FILE, settings, ensure_ascii=False)


def save_data_dir(path: str | Path) -> None:
    """Persist a custom data directory to settings.json.

    The in-memory APP_DATA_DIR is NOT updated — the process must be restarted
    for the change to take effect.
    """
    settings = _read_settings()
    settings["data_dir"] = str(path)
    _write_settings(settings)


# ---------------------------------------------------------------------------
# Root data directory — resolution order:
#   1. UMBERTO_DATA_DIR env var  (Docker / CI)
#   2. settings.json "data_dir"  (user set via GUI)
#   3. platformdirs default      (first run)
# ---------------------------------------------------------------------------
def _resolve_data_dir() -> Path:
    env = os.environ.get("UMBERTO_DATA_DIR")
    if env:
        return Path(env)
    saved = _read_settings().get("data_dir")
    if saved:
        return Path(saved)
    return Path(user_data_dir("Umberto", "Umberto"))


APP_DATA_DIR: Path = _resolve_data_dir()

# ---------------------------------------------------------------------------
# Qdrant URL — resolution order:
#   1. QDRANT_URL env var  (Docker Compose sets this)
#   2. settings.json "qdrant_url"
#   3. localhost default
# ---------------------------------------------------------------------------
# 127.0.0.1 (not "localhost"): on Windows + Docker Desktop, "localhost"
# resolves to ::1 first and the IPv6 path to the published port can stall
# for 10s+ or indefinitely; the IPv4 loopback is always instant.
_DEFAULT_QDRANT_URL = "http://127.0.0.1:6333"

QDRANT_URL: str = (
    os.environ.get("QDRANT_URL")
    or _read_settings().get("qdrant_url")
    or _DEFAULT_QDRANT_URL
)


def save_qdrant_url(url: str) -> None:
    """Persist a custom Qdrant URL to settings.json.

    The in-memory QDRANT_URL is NOT updated — the process must be restarted.
    """
    settings = _read_settings()
    settings["qdrant_url"] = url
    _write_settings(settings)


def save_qdrant_api_key(api_key: str) -> None:
    """Persist a Qdrant API key to settings.json (empty clears it).

    The in-memory QDRANT_API_KEY is NOT updated — the process must be
    restarted.
    """
    settings = _read_settings()
    if api_key:
        settings["qdrant_api_key"] = api_key
    else:
        settings.pop("qdrant_api_key", None)
    _write_settings(settings)


# ---------------------------------------------------------------------------
# Qdrant API key — resolution order:
#   1. QDRANT_API_KEY env var  (Docker Compose sets this)
#   2. settings.json "qdrant_api_key"
#   3. empty string (no auth)
# ---------------------------------------------------------------------------
QDRANT_API_KEY: str = (
    os.environ.get("QDRANT_API_KEY")
    or _read_settings().get("qdrant_api_key")
    or ""
)


# ---------------------------------------------------------------------------
# First-run sentinel
# ---------------------------------------------------------------------------
CONFIGURED_SENTINEL: Path = APP_DATA_DIR / ".configured"

# ---------------------------------------------------------------------------
# Derived paths
# ---------------------------------------------------------------------------
COLLECTIONS_FILE: Path = APP_DATA_DIR / "collections.json"
TANTIVY_BASE_DIR: Path = APP_DATA_DIR / "tantivy"
QDRANT_DIR: Path = APP_DATA_DIR / "qdrant"
JOBS_FILE: Path = APP_DATA_DIR / "indexing_jobs.json"
STATUS_FILE: Path = APP_DATA_DIR / "worker_status.json"
LOCK_FILE: Path = APP_DATA_DIR / ".worker.lock"
LOGS_DIR: Path = APP_DATA_DIR / "logs"
CHECKPOINTS_DIR: Path = APP_DATA_DIR / "checkpoints"
INDEX_STATE_DIR: Path = APP_DATA_DIR / ".index_state"
INDEX_METADATA_DIR: Path = APP_DATA_DIR / "qdrant" / "collections"
# Complete, uncapped record of files that failed extraction/indexing. The
# checkpoint's failed_documents list is capped at the most-recent 50 (to keep
# save_checkpoint O(n)); this per-collection JSONL is the full log the GUI
# reads for the "corrupt / unreadable files" view (the Zotero re-download list).
EXTRACTION_ERRORS_DIR: Path = APP_DATA_DIR / "extraction_errors"
# Transient per-page OCR scratch (crash-resilience for huge scans): the OCR
# worker appends each page's markdown here; deleted on success, read back by
# the parent when a worker times out or dies so partial work is not lost.
OCR_PARTIAL_DIR: Path = APP_DATA_DIR / "ocr_partial"

# Expose settings file path so the GUI can show it to the user.
SETTINGS_FILE: Path = _SETTINGS_FILE
