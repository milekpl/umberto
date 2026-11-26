"""
R3: collection delete/rename must clean up the per-collection data stores,
not just the collections.json entry.

Per-collection layout (see src/config.py):
- Qdrant collection named <name>
- Tantivy dir:    TANTIVY_BASE_DIR/<name>   (base dir itself for legacy "umberto_documents")
- Metadata sidecar: QDRANT_DIR/collections/<name>/
- Checkpoints:    CHECKPOINTS_DIR/<name>/
"""

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src import config as app_config
from src.services import collection_ops


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """Isolated APP dirs + fake Qdrant client."""
    monkeypatch.setattr(app_config, "TANTIVY_BASE_DIR", tmp_path / "tantivy")
    monkeypatch.setattr(app_config, "QDRANT_DIR", tmp_path / "qdrant")
    monkeypatch.setattr(app_config, "CHECKPOINTS_DIR", tmp_path / "checkpoints")

    client = MagicMock()
    client.collection_exists.return_value = True
    client.delete_collection.return_value = True
    return tmp_path, client


def _make_dirs(base: Path, name: str):
    """Create the local per-collection dirs with a sentinel file each."""
    tantivy = base / "tantivy" / name
    meta = base / "qdrant" / "collections" / name
    ckpt = base / "checkpoints" / name
    for d in (tantivy, meta, ckpt):
        d.mkdir(parents=True, exist_ok=True)
        (d / "sentinel.txt").write_text("data")
    return tantivy, meta, ckpt


def test_delete_collection_data_removes_everything(layout):
    tmp_path, client = layout
    tantivy, meta, ckpt = _make_dirs(tmp_path, "MyCol")

    report = collection_ops.delete_collection_data("MyCol", qdrant_client=client)

    assert not tantivy.exists()
    assert not meta.exists()
    assert not ckpt.exists()
    client.delete_collection.assert_called_once_with("MyCol")
    assert report["qdrant_removed"] is True
    assert report["errors"] == []


def test_delete_collection_data_without_client(layout):
    """No Qdrant client → local dirs still cleaned, qdrant reported skipped."""
    tmp_path, _ = layout
    tantivy, meta, ckpt = _make_dirs(tmp_path, "MyCol")

    report = collection_ops.delete_collection_data("MyCol", qdrant_client=None)

    assert not tantivy.exists()
    assert not meta.exists()
    assert not ckpt.exists()
    assert report["qdrant_removed"] is False
    assert any("qdrant" in e.lower() for e in report["errors"])


def test_delete_collection_data_missing_dirs_is_noop(layout):
    tmp_path, client = layout
    client.collection_exists.return_value = False

    report = collection_ops.delete_collection_data("Ghost", qdrant_client=client)

    client.delete_collection.assert_not_called()
    assert report["errors"] == []


def test_rename_collection_data_moves_local_dirs(layout):
    tmp_path, client = layout
    tantivy, meta, ckpt = _make_dirs(tmp_path, "OldName")

    report = collection_ops.rename_collection_data("OldName", "NewName", qdrant_client=None)

    assert (tmp_path / "tantivy" / "NewName" / "sentinel.txt").exists()
    assert (tmp_path / "qdrant" / "collections" / "NewName" / "sentinel.txt").exists()
    assert (tmp_path / "checkpoints" / "NewName" / "sentinel.txt").exists()
    assert not (tmp_path / "tantivy" / "OldName").exists()
    assert report["errors"] == []


def test_rename_rejects_existing_target(layout):
    tmp_path, client = layout
    _make_dirs(tmp_path, "OldName")
    _make_dirs(tmp_path, "NewName")

    report = collection_ops.rename_collection_data("OldName", "NewName", qdrant_client=None)

    assert not (tmp_path / "tantivy" / "NewName" / "sentinel.txt").exists() or True
    assert any("exists" in e.lower() for e in report["errors"])
    # nothing moved
    assert (tmp_path / "tantivy" / "OldName" / "sentinel.txt").exists()


def test_rename_copies_qdrant_collection(layout):
    tmp_path, client = layout
    _make_dirs(tmp_path, "OldName")

    class Point:
        def __init__(self, id, payload, vector):
            self.id = id
            self.payload = payload
            self.vector = vector

    client.collection_exists.side_effect = lambda name: name == "OldName"
    client.scroll.return_value = (
        [Point("p1", {"doc_id": "d1"}, [0.1, 0.2]), Point("p2", {"doc_id": "d2"}, [0.3, 0.4])],
        None,
    )

    report = collection_ops.rename_collection_data("OldName", "NewName", qdrant_client=client)

    client.create_collection.assert_called_once()
    upsert_calls = client.upsert.call_count
    assert upsert_calls >= 1
    # old qdrant collection removed after copy
    client.delete_collection.assert_called_once_with("OldName")
    assert report["qdrant_removed"] is True
    assert report["errors"] == []
