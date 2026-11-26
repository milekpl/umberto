"""R14 tests: indexed-files sidecar backups.

Before a save that REMOVES files from the tracked indexed set, the current
sidecar is copied to a timestamped backup (index_metadata_backup_*.json) so
an accidental mass-delete can be recovered. Backups are pruned to the last
5. Expanding saves (only additions) never create a backup.
"""

import json
from pathlib import Path

import pytest

from tests.conftest import make_fake_index_service

BACKUP_PREFIX = "index_metadata_backup_"
SIDECAR_NAME = "index_metadata.json"


def _sidecar(svc) -> Path:
    return Path(svc.config.qdrant_path) / "collections" / svc.config.collection_name / SIDECAR_NAME


def _files(path: Path) -> set:
    data = json.loads(path.read_text(encoding="utf-8"))
    return set(data.get("indexed_files", []))


@pytest.fixture
def svc(tmp_path):
    s = make_fake_index_service()
    s.config.collection_name = "col_r14"
    s.config.qdrant_path = str(tmp_path / "qdrant")
    s.config.embedding_model = "fake-model"
    s.embedding_dim = 8
    s.config.chunk_size = 512
    s.config.chunk_overlap = 50
    return s


class TestSidecarBackup:
    def test_shrinking_save_backs_up_old_set(self, svc):
        assert svc._save_metadata({"a", "b", "c"})
        assert svc._save_metadata({"a"})  # b, c removed → backup

        sidecar = _sidecar(svc)
        backups = list(sidecar.parent.glob(BACKUP_PREFIX + "*.json"))
        assert len(backups) == 1
        # The backup preserves the pre-shrink set.
        assert _files(backups[0]) == {"a", "b", "c"}
        # The current sidecar has the new set.
        assert _files(sidecar) == {"a"}

    def test_expanding_save_does_not_back_up(self, svc):
        assert svc._save_metadata({"a"})
        assert svc._save_metadata({"a", "b"})  # pure addition
        assert not list(_sidecar(svc).parent.glob(BACKUP_PREFIX + "*.json"))

    def test_first_save_no_backup(self, svc):
        assert svc._save_metadata({"a"})
        assert not list(_sidecar(svc).parent.glob(BACKUP_PREFIX + "*.json"))

    def test_backups_pruned_to_five(self, svc, monkeypatch):
        stamps = iter([f"20261126_12000{i}" for i in range(10)])
        svc._backup_stamp = lambda: next(stamps)  # distinct fake timestamps
        sidecar = _sidecar(svc)
        for i in range(8):
            assert svc._save_metadata({f"keep_{i}", f"gone_{i}"})
            # Force the next save to be a shrink with a fresh baseline.
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            data["indexed_files"] = [f"baseline_{i}"]
            sidecar.write_text(json.dumps(data), encoding="utf-8")
        backups = sorted(sidecar.parent.glob(BACKUP_PREFIX + "*.json"))
        assert len(backups) == 5
        kept = {b.read_text(encoding="utf-8") for b in backups}
        # Newest shrink-backup kept, oldest pruned.
        assert any('"baseline_6"' in t for t in kept)
        assert not any('"baseline_0"' in t for t in kept)
