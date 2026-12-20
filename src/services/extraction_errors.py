"""Append-only log of corrupt / unextractable files.

The checkpoint's ``failed_documents`` list is intentionally capped at the most
recent 50 entries (``_FAILED_DOC_DETAIL_KEEP``) so ``save_checkpoint`` stays
O(n) on long runs. That cap makes it unsuitable as the "which files could not
be indexed" list the GUI shows. This module is the complete, uncapped record:
one JSON object per line, appended by the durable indexing loop, one file per
collection under ``data/extraction_errors/``.

Best-effort by design: recording an error must never crash or stall indexing,
so every write/read swallows and logs I/O failures.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from src.config import EXTRACTION_ERRORS_DIR

logger = logging.getLogger(__name__)


def _safe_name(collection: str) -> str:
    """Filesystem-safe stem for a collection name."""
    return "".join(
        c if c.isalnum() or c in "-_" else "_" for c in (collection or "default")
    )


def errors_path(collection: str) -> Path:
    """Per-collection JSONL log path (does not imply the file exists)."""
    return EXTRACTION_ERRORS_DIR / f"{_safe_name(collection)}.jsonl"


def record_extraction_error(
    collection: str,
    file_path: str,
    error_type: str,
    error_message: str,
) -> None:
    """Append one corrupt/unextractable-file record. Never raises.

    Args:
        collection: Target collection name (selects the per-collection file).
        file_path: The file that failed to extract/index.
        error_type: Short classifier, e.g. "indexing" or "exception".
        error_message: Human-readable failure reason.
    """
    try:
        EXTRACTION_ERRORS_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now().isoformat(),
            "collection": collection,
            "file_path": file_path,
            "error_type": error_type,
            "error_message": error_message,
        }
        with open(errors_path(collection), "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:  # noqa: BLE001 - logging must never break indexing
        logger.warning("Could not record extraction error for %s: %s", file_path, e)


def load_extraction_errors(collection: str, dedupe: bool = True) -> List[Dict]:
    """Read records for a collection, oldest first.

    Args:
        collection: Target collection name.
        dedupe: When True (default) keep only the newest record per
            ``file_path``, so the GUI shows one row per corrupt file even
            after repeated failed runs. Malformed lines are skipped.

    Returns:
        List of record dicts (``ts``, ``collection``, ``file_path``,
        ``error_type``, ``error_message``); ``[]`` when none / unreadable.
    """
    path = errors_path(collection)
    if not path.exists():
        return []
    records: List[Dict] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # skip a malformed line, keep the rest
    except OSError as e:
        logger.warning("Could not read extraction errors for %s: %s", collection, e)
        return []

    if dedupe:
        latest: Dict[str, Dict] = {}
        for r in records:
            fp = r.get("file_path")
            if fp is None:
                continue
            prev = latest.get(fp)
            if prev is None or r.get("ts", "") >= prev.get("ts", ""):
                latest[fp] = r
        records = sorted(latest.values(), key=lambda r: r.get("ts", ""))
    return records


def clear_extraction_errors(collection: str) -> None:
    """Delete a collection's log (e.g. after a clean full re-index). Never raises."""
    try:
        errors_path(collection).unlink(missing_ok=True)
    except OSError as e:
        logger.warning("Could not clear extraction errors for %s: %s", collection, e)