"""R18 tests: batched orphan pruning.

The old prune_orphans did, per missing file: a Qdrant scroll, then ONE
Qdrant delete RPC + Tantivy delete + sidecar JSON write PER DOCUMENT — O(N)
network round-trips and O(N) fsync'd JSON writes. The batched version does
exactly one Qdrant delete (MatchAny over file_path), local Tantivy deletes,
and a single sidecar save.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.services.qdrant_manager import QdrantManager
from tests.conftest import make_fake_index_service


def _point(fp: str, doc_id: str):
    from types import SimpleNamespace

    return SimpleNamespace(id="p", payload={"file_path": fp, "doc_id": doc_id})


class TestDeleteByFilePaths:
    def test_single_rpc_with_matchany(self):
        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = MagicMock()
        mgr.config.collection_name = "col"
        client = MagicMock()
        client.delete.return_value = MagicMock(affected=7)
        mgr._client = client

        n = mgr.delete_by_file_paths(["/a.txt", "/b.txt"])

        assert n == 7
        assert client.delete.call_count == 1
        sel = client.delete.call_args.kwargs["points_selector"]
        cond = sel.must[0]
        assert cond.key == "file_path"
        assert sorted(cond.match.any) == ["/a.txt", "/b.txt"]

    def test_empty_list_no_rpc(self):
        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = MagicMock()
        client = MagicMock()
        mgr._client = client
        assert mgr.delete_by_file_paths([]) == 0
        mgr.client.delete.assert_not_called()

    def test_many_paths_are_chunked_into_multiple_rpc(self):
        """One MatchAny delete over thousands of values times out at the
        Qdrant client (60s) — delete_by_file_paths must chunk."""
        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = MagicMock()
        mgr.config.collection_name = "col"
        client = MagicMock()
        client.delete.return_value = MagicMock(affected=10)
        mgr._client = client

        paths = [f"/x/{i}.pdf" for i in range(1200)]
        n = mgr.delete_by_file_paths(paths)

        # 1200 paths -> multiple RPCs, each with at most the chunk size
        assert client.delete.call_count >= 3
        all_sent = []
        for c in client.delete.call_args_list:
            sel = c.kwargs["points_selector"]
            all_sent.extend(sel.must[0].match.any)
        assert sorted(all_sent) == sorted(paths)
        assert n == client.delete.call_count * 10


class TestPruneBatched:
    def _service(self, tmp_path):
        svc = make_fake_index_service()
        existing = tmp_path / "exists.txt"
        existing.write_text("x")
        missing = "/definitely/missing/a.txt"

        points = [
            _point(str(existing), "d1"),
            _point(missing, "d2"),
            _point(missing, "d3"),
        ]
        svc.qdrant = MagicMock()
        svc.qdrant.client.scroll.return_value = (points, None)
        svc.qdrant.delete_by_file_paths.return_value = 2
        svc._get_indexed_files = lambda: {str(existing), missing}
        svc._save_metadata = MagicMock(return_value=True)
        return svc, str(existing), missing

    def test_one_qdrant_delete_and_one_sidecar_save(self, tmp_path):
        svc, existing, missing = self._service(tmp_path)
        result = svc.prune_orphans()

        # The whole prune is ONE Qdrant delete call...
        svc.qdrant.delete_by_file_paths.assert_called_once_with([missing])
        # ...never the per-document RPC,
        svc.qdrant.delete_by_doc_id.assert_not_called()
        # Tantivy (local) deletes happen per orphan doc,
        deleted_tantivy = {
            c.args[0] for c in svc.tantivy.delete_by_doc_id.call_args_list
        }
        assert deleted_tantivy == {"d2", "d3"}
        # and the sidecar is saved exactly once.
        assert svc._save_metadata.call_count == 1
        assert result["checked"] == 2
        assert result["deleted"] == 2
        assert result["failed"] == 0

    def test_no_missing_files_no_deletes(self, tmp_path):
        svc = make_fake_index_service()
        existing = tmp_path / "ok.txt"
        existing.write_text("x")
        svc.qdrant = MagicMock()
        svc.qdrant.client.scroll.return_value = ([_point(str(existing), "d1")], None)
        svc._save_metadata = MagicMock(return_value=True)
        result = svc.prune_orphans()
        svc.qdrant.delete_by_file_paths.assert_not_called()
        svc._save_metadata.assert_not_called()
        assert result == {
            "checked": 1,
            "missing": 0,
            "duplicate_of_live": 0,
            "gone": 0,
            "deleted": 0,
            "failed": 0,
            "dry_run": False,
            "errors": [],
        }
