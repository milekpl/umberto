"""Duplicate-aware orphan pruning.

Dead indexed paths (files no longer on disk) are classified before deletion:

- ``duplicate_of_live``: another *live* indexed file with the same basename
  (case-insensitive) exists on disk — the dead pointer's content survives
  through the live duplicate (typical after Zotero re-saves/moves an item).
- ``gone``: no live same-basename duplicate — the content existed only at
  the dead path and is unrecoverable from disk.

Both categories are pruned by default (the dead pointers are what clutter
search results), but ``dry_run=True`` reports the classification without
deleting anything and without touching the sidecar.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

from tests.conftest import make_fake_index_service


def _point(fp: str, doc_id: str):
    return SimpleNamespace(id="p", payload={"file_path": fp, "doc_id": doc_id})


def _service(points):
    svc = make_fake_index_service()
    svc.qdrant = MagicMock()
    svc.qdrant.client.scroll.return_value = (points, None)
    svc.qdrant.delete_by_file_paths.return_value = 2
    svc._get_indexed_files = lambda: {p.payload["file_path"] for p in points}
    svc._save_metadata = MagicMock(return_value=True)
    return svc


class TestDuplicateClassification:
    def test_dead_paths_classified_and_pruned(self, tmp_path):
        live_dir = tmp_path / "live"
        live_dir.mkdir()
        live = live_dir / "paper.pdf"
        live.write_text("x")
        missing_dup = "/definitely/missing/paper.pdf"    # dup of live
        missing_gone = "/definitely/missing/unique.html"  # no live dup

        svc = _service([
            _point(str(live), "d1"),
            _point(missing_dup, "d2"),
            _point(missing_gone, "d3"),
        ])
        result = svc.prune_orphans()

        # Both dead pointers are removed in one batched call...
        svc.qdrant.delete_by_file_paths.assert_called_once_with(
            [missing_dup, missing_gone]
        )
        assert result["deleted"] == 2
        assert result["failed"] == 0
        # ...and the report distinguishes safe dups from truly-gone content.
        assert result["missing"] == 2
        assert result["duplicate_of_live"] == 1
        assert result["gone"] == 1
        assert result["dry_run"] is False

    def test_classification_is_case_insensitive_basename(self, tmp_path):
        live_dir = tmp_path / "live"
        live_dir.mkdir()
        live = live_dir / "Paper.PDF"
        live.write_text("x")
        missing = "/definitely/missing/paper.pdf"

        svc = _service([
            _point(str(live), "d1"),
            _point(missing, "d2"),
        ])
        result = svc.prune_orphans()
        assert result["duplicate_of_live"] == 1
        assert result["gone"] == 0
        assert result["deleted"] == 1

    def test_dry_run_reports_without_deleting(self, tmp_path):
        live_dir = tmp_path / "live"
        live_dir.mkdir()
        live = live_dir / "a.pdf"
        live.write_text("x")
        missing = "/definitely/missing/b.pdf"

        svc = _service([
            _point(str(live), "d1"),
            _point(missing, "d2"),
        ])
        result = svc.prune_orphans(dry_run=True)

        svc.qdrant.delete_by_file_paths.assert_not_called()
        svc.tantivy.delete_by_doc_id.assert_not_called()
        svc._save_metadata.assert_not_called()
        assert result["dry_run"] is True
        assert result["missing"] == 1
        assert result["duplicate_of_live"] == 0
        assert result["gone"] == 1
        assert result["deleted"] == 0
