"""CollectionManager metadata semantics.

Rename is intentionally rejected (CODE_REVIEW R3 / 2.13): every data store
(Qdrant collection, Tantivy dir, sidecar dir, checkpoint dir) is keyed by
collection name, so a metadata-only rename would orphan all four. Data-level
delete/rename lives in src/services/collection_ops.py and must be wired by
callers; half-renaming metadata here is the bug, not a feature.
"""

import json

from src.services.collection_manager import CollectionManager


def _make_manager(tmp_path, names=("alpha", "beta")):
    path = tmp_path / "collections.json"
    path.write_text(json.dumps({
        "collections": [{"name": n} for n in names],
        "active_collection": names[0],
    }), encoding="utf-8")
    return CollectionManager(settings_path=str(path)), path


def test_rename_is_rejected(tmp_path):
    mgr, _ = _make_manager(tmp_path)
    assert mgr.update_collection("alpha", {"name": "gamma"}) is False
    # metadata untouched — no orphaned identity
    assert mgr.get_collection("alpha") is not None
    assert mgr.get_collection("gamma") is None
    assert mgr.get_active_collection_name() == "alpha"


def test_same_name_update_not_treated_as_rename(tmp_path):
    mgr, _ = _make_manager(tmp_path)
    assert mgr.update_collection("alpha", {"name": "alpha", "description": "d"}) is True
    assert mgr.get_collection("alpha").description == "d"


def test_other_updates_still_work(tmp_path):
    mgr, _ = _make_manager(tmp_path)
    assert mgr.update_collection("alpha", {"source_folders": ["/x"]}) is True
    assert mgr.get_collection("alpha").source_folders == ["/x"]
