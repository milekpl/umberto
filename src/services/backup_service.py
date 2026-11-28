"""Metadata backup/restore for Umberto (zip-based, in-memory).

Scope:
  - collections.json, indexing_jobs.json, worker_status.json (APP_DATA_DIR)
  - settings.json (OS config dir, passed via ``settings_file``)
  - per-collection sidecar metadata under qdrant/collections/<name>/*.json

Deliberately EXCLUDED: Qdrant and Tantivy/Whoosh index data — those are
regenerable artifacts (full-text can be rebuilt from Qdrant; vectors need
reindexing either way). The backup is small enough to download from the GUI.
"""

from __future__ import annotations

import io
import logging
import os
import zipfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Top-level metadata files inside APP_DATA_DIR that belong in a backup.
_DATA_DIR_FILES = ("collections.json", "indexing_jobs.json", "worker_status.json")
_SIDECAR_ROOT = Path("qdrant") / "collections"


def _zip_bytes() -> io.BytesIO:
    return io.BytesIO()


def make_backup_zip(data_dir: Path, settings_file: Path | None = None) -> bytes:
    """Create an in-memory zip of all backupable metadata.

    Returns zip bytes. Missing files are skipped silently (a fresh install
    may not have jobs or status files yet).
    """
    buf = _zip_bytes()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        # data-dir metadata files
        for name in _DATA_DIR_FILES:
            path = Path(data_dir) / name
            if path.is_file():
                zf.write(path, arcname=name)
        # sidecars (everything under qdrant/collections/ — only *.json)
        sidecar_root = Path(data_dir) / _SIDECAR_ROOT
        if sidecar_root.is_dir():
            for f in sorted(sidecar_root.rglob("*.json")):
                arcname = str(f.relative_to(Path(data_dir))).replace("\\", "/")
                zf.write(f, arcname=arcname)
        # settings.json (OS config dir)
        if settings_file is not None and Path(settings_file).is_file():
            zf.write(settings_file, arcname="settings.json")
    return buf.getvalue()


def list_backup_entries(zip_bytes: bytes) -> list[str]:
    """Return the list of paths stored in a backup zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        return zf.namelist()


def restore_from_zip(
    zip_bytes: bytes,
    data_dir: Path,
    settings_file: Path | None = None,
) -> int:
    """Restore a backup zip into ``data_dir`` (and the OS config dir).

    Returns the number of files restored. Raises ValueError if the data
    directory does not exist (refuse to point a restore at a stray path —
    that would silently create a second, empty data dir).
    """
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {data_dir}")

    def _is_allowed(name: str) -> bool:
        """Allowlist: known metadata files, settings.json, and sidecars."""
        if name in _DATA_DIR_FILES or name == "settings.json":
            return True
        return name.startswith(_SIDECAR_ROOT.as_posix() + "/") and name.endswith(".json")

    restored = 0
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not _is_allowed(name):
                logger.warning("Skipping unexpected zip entry: %s", name)
                continue
            # security: never restore path-traversal entries
            target = (data_dir / name).resolve()
            if not str(target).startswith(str(data_dir.resolve()) + os.sep) and target != data_dir.resolve():
                logger.warning("Skipping unsafe zip entry: %s", name)
                continue
            if name == "settings.json":
                if settings_file is not None:
                    dest = Path(settings_file)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(info))
                    restored += 1
                continue
            (data_dir / name).parent.mkdir(parents=True, exist_ok=True)
            (data_dir / name).write_bytes(zf.read(info))
            restored += 1
    return restored
