"""Tests for src/services/backup_service.py (metadata backup/restore, zip-based).

Scope: collections.json, indexing_jobs.json, worker_status.json,
settings.json (OS config dir), and per-collection sidecar metadata under
qdrant/collections/. Vector/full-text indexes are EXCLUDED — they are
regenerable artifacts.
"""

import io
import json
import tempfile
import zipfile
from pathlib import Path

from src.services.backup_service import (
    make_backup_zip,
    restore_from_zip,
    list_backup_entries,
)


def _make_data_dir(tmp: Path) -> Path:
    """Build a realistic (tiny) APP_DATA_DIR plus a settings.json outside it."""
    data = tmp / "data"
    (data / "qdrant" / "collections" / "Zotero").mkdir(parents=True)
    (data / "qdrant" / "collections" / "Interactivism").mkdir(parents=True)
    (data / "tantivy").mkdir(parents=True)
    (data / "whoosh").mkdir(parents=True)

    (data / "collections.json").write_text(
        json.dumps({"collections": [{"name": "Zotero", "active": True}]}),
        encoding="utf-8",
    )
    (data / "indexing_jobs.json").write_text(
        json.dumps({"jobs": [{"job_id": "j1"}]}), encoding="utf-8"
    )
    (data / "worker_status.json").write_text(
        json.dumps({"state": "idle"}), encoding="utf-8"
    )
    (data / "qdrant" / "collections" / "Zotero" / "abc123.json").write_text(
        json.dumps({"fields": {"file_mtime_year": 1999}}), encoding="utf-8"
    )
    (data / "qdrant" / "collections" / "Interactivism" / "def456.json").write_text(
        json.dumps({"fields": {"doi": "10.1000/xyz"}}), encoding="utf-8"
    )
    # A big index file that MUST NOT be in the backup:
    (data / "tantivy" / "store.dat").write_bytes(b"X" * 100_000)
    # config dir (settings.json) — separate from data dir:
    config_dir = tmp / "config"
    config_dir.mkdir()
    (config_dir / "settings.json").write_text(
        json.dumps({"data_dir": str(data)}), encoding="utf-8"
    )
    return data


class TestMakeBackupZip:
    def test_includes_metadata_files(self, tmp_path):
        data = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(data, settings_file=tmp_path / "config" / "settings.json")
        names = set(zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist())
        assert "collections.json" in names
        assert "indexing_jobs.json" in names
        assert "worker_status.json" in names
        assert "settings.json" in names

    def test_includes_sidecars_with_collection_prefix(self, tmp_path):
        data = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(data, settings_file=tmp_path / "config" / "settings.json")
        names = zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist()
        assert "qdrant/collections/Zotero/abc123.json" in names
        assert "qdrant/collections/Interactivism/def456.json" in names

    def test_excludes_indexes(self, tmp_path):
        data = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(data, settings_file=tmp_path / "config" / "settings.json")
        names = zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist()
        assert not any(n.startswith("tantivy/") for n in names)
        assert not any(n.startswith("whoosh/") for n in names)
        assert not any(n.endswith(".dat") and n.startswith("qdrant/") for n in names)

    def test_missing_settings_file_is_ok(self, tmp_path):
        data = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(data, settings_file=tmp_path / "config" / "nope.json")
        names = zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist()
        assert "settings.json" not in names
        assert "collections.json" in names


class TestRestoreFromZip:
    def test_roundtrip_restores_everything(self, tmp_path):
        src = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(src, settings_file=tmp_path / "config" / "settings.json")
        # fresh target data dir:
        target = tmp_path / "data2"
        (target / "qdrant" / "collections").mkdir(parents=True)
        restored = restore_from_zip(zip_bytes, target, settings_file=tmp_path / "config2" / "settings.json")
        assert json.loads((target / "collections.json").read_text(encoding="utf-8")) == \
            json.loads((src / "collections.json").read_text(encoding="utf-8"))
        assert (target / "qdrant" / "collections" / "Zotero" / "abc123.json").exists()
        assert (target / "qdrant" / "collections" / "Interactivism" / "def456.json").exists()
        # settings.json written to the NEW config dir:
        assert (tmp_path / "config2" / "settings.json").exists()
        assert restored >= 5  # files restored

    def test_restore_requires_data_dir(self, tmp_path):
        src = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(src, settings_file=tmp_path / "config" / "settings.json")
        try:
            restore_from_zip(zip_bytes, tmp_path / "does-not-exist")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


class TestListBackupEntries:
    def test_lists_entries(self, tmp_path):
        src = _make_data_dir(tmp_path)
        zip_bytes = make_backup_zip(src, settings_file=tmp_path / "config" / "settings.json")
        entries = list_backup_entries(zip_bytes)
        assert "collections.json" in entries
        assert any(n.startswith("qdrant/collections/") for n in entries)
        assert len(entries) >= 5
