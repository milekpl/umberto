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
        # Hermetic: the sidecar union must not read the developer's real
        # index_metadata.json (default collection "umberto_documents").
        svc._get_indexed_files = lambda: {str(existing)}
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


class TestCountByFilePaths:
    """count_by_file_paths powers prune's timeout reconciliation: when the
    Qdrant client abandons a delete on timeout, the server may still have
    completed it — a chunked exact count over file_path says which."""

    def test_empty_list_no_rpc(self):
        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = MagicMock()
        client = MagicMock()
        mgr._client = client
        assert mgr.count_by_file_paths([]) == 0
        client.count.assert_not_called()

    def test_many_paths_are_chunked_and_summed(self):
        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = MagicMock()
        mgr.config.collection_name = "col"
        client = MagicMock()
        client.count.return_value = MagicMock(count=4)
        mgr._client = client

        paths = [f"/x/{i}.pdf" for i in range(1200)]
        total = mgr.count_by_file_paths(paths)

        assert client.count.call_count >= 3
        all_sent = []
        for c in client.count.call_args_list:
            filt = c.kwargs["count_filter"]
            all_sent.extend(filt.must[0].match.any)
            assert filt.must[0].key == "file_path"
        assert sorted(all_sent) == sorted(paths)
        assert total == client.count.call_count * 4


class TestPruneTimeoutReconciliation:
    """Live incident: Qdrant completed a 25k-point delete server-side but the
    client raised "timed out" after 10s — prune aborted BEFORE Tantivy and
    sidecar cleanup, leaving the three stores inconsistent (170 ghost file
    paths, ~25k Tantivy docs). Prune must verify server state on timeout and
    continue when the delete actually happened."""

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
        svc.qdrant.count_by_file_paths.return_value = 0
        svc._get_indexed_files = lambda: {str(existing), missing}
        svc._save_metadata = MagicMock(return_value=True)
        return svc, str(existing), missing

    def test_timeout_verified_gone_continues(self, tmp_path):
        svc, existing, missing = self._service(tmp_path)
        svc.qdrant.delete_by_file_paths.side_effect = TimeoutError("timed out")

        result = svc.prune_orphans()

        # The delete timed out but the server completed it (count == 0):
        # Tantivy and sidecar cleanup MUST still run.
        assert result["failed"] == 0
        assert result["errors"] == []
        assert result["deleted"] == 2
        svc.qdrant.count_by_file_paths.assert_called_once_with([missing])
        deleted_tantivy = {
            c.args[0] for c in svc.tantivy.delete_by_doc_id.call_args_list
        }
        assert deleted_tantivy == {"d2", "d3"}
        svc._save_metadata.assert_called_once()

    def test_timeout_points_remain_fails(self, tmp_path):
        svc, existing, missing = self._service(tmp_path)
        svc.qdrant.delete_by_file_paths.side_effect = TimeoutError("timed out")
        svc.qdrant.count_by_file_paths.return_value = 5  # still present

        result = svc.prune_orphans()

        # Unverifiable: fail loudly, touch nothing else.
        assert result["failed"] == 1
        assert "timed out" in result["errors"][0]
        svc.tantivy.delete_by_doc_id.assert_not_called()
        svc._save_metadata.assert_not_called()

    def test_non_timeout_error_fails_immediately(self, tmp_path):
        svc, existing, missing = self._service(tmp_path)
        svc.qdrant.delete_by_file_paths.side_effect = RuntimeError("boom")

        result = svc.prune_orphans()

        # Non-timeout errors are not "verified away" — no count RPC.
        assert result["failed"] == 1
        assert "boom" in result["errors"][0]
        svc.qdrant.count_by_file_paths.assert_not_called()
        svc.tantivy.delete_by_doc_id.assert_not_called()
        svc._save_metadata.assert_not_called()

    def test_sidecar_only_orphan_is_repaired(self, tmp_path):
        """Sidecar lists a dead path whose Qdrant points are already gone
        (a previous prune died between the Qdrant delete and the sidecar
        save). Re-running prune must repair Tantivy + sidecar."""
        svc = make_fake_index_service()
        existing = tmp_path / "exists.txt"
        existing.write_text("x")
        missing = "/definitely/missing/gone_from_qdrant.txt"

        # Qdrant scan sees ONLY the live file; the sidecar still lists the dead one.
        svc.qdrant = MagicMock()
        svc.qdrant.client.scroll.return_value = ([_point(str(existing), "d1")], None)
        svc._get_indexed_files = lambda: {str(existing), missing}
        svc._save_metadata = MagicMock(return_value=True)

        result = svc.prune_orphans()

        assert result["failed"] == 0
        assert result["errors"] == []
        assert result["missing"] == 1
        assert result["deleted"] == 1
        # Qdrant delete is a harmless no-op for an already-gone path...
        svc.qdrant.delete_by_file_paths.assert_called_once_with([missing])
        # ...but Tantivy must clean the ghost docs by file_path term
        # (no doc_id is known for them), and the sidecar must drop the path.
        svc.tantivy.delete_by_file_paths.assert_called_once_with([missing])
        svc.tantivy.delete_by_doc_id.assert_not_called()
        saved = svc._save_metadata.call_args.args[0]
        assert missing not in saved
        assert str(existing) in saved


class TestTantivyDeleteByFilePaths:
    """Real-Tantivy backing for sidecar-only orphan repair."""

    def test_deletes_exactly_one_file_docs(self, temp_tantivy_dir):
        pytest.importorskip("tantivy")
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(index_dir=str(temp_tantivy_dir))

        def _doc(doc_id, fp, word):
            return {
                "uuid": f"u-{doc_id}",
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_chunk_0",
                "file_path": fp,
                "title": "T",
                "text": word,
                "metadata": {},
            }

        ts.add_documents([
            _doc("docA", "/corpus/A.txt", "killword alpha"),
            _doc("docB", "/corpus/B.txt", "keepword beta"),
        ])

        deleted = ts.delete_by_file_paths(["/corpus/A.txt"])

        assert ts.search("killword", limit=5) == []
        kept = ts.search("keepword", limit=5)
        assert len(kept) == 1
        assert isinstance(deleted, int)

    def test_empty_and_unavailable(self, temp_tantivy_dir):
        pytest.importorskip("tantivy")
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        assert ts.delete_by_file_paths([]) == 0
