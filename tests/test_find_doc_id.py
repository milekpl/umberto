"""R22: resolve real doc_id from file_path for GUI Remove (no more splitext guess)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from conftest import make_fake_index_service


def _point(doc_id: str, file_path: str):
    return SimpleNamespace(id="p", payload={"doc_id": doc_id, "file_path": file_path})


class TestQdrantGetDocIdsForFilePath:
    def test_returns_doc_ids_from_filtered_scroll(self):
        from src.services.qdrant_manager import QdrantManager

        mgr = QdrantManager.__new__(QdrantManager)
        from src.services.qdrant_manager import QdrantConfig

        mgr.config = QdrantConfig(collection_name="col1")
        client = MagicMock()
        client.scroll.return_value = (
            [_point("doc_a", "/x/a.txt"), _point("doc_b", "/x/a.txt")],
            None,
        )
        mgr._client = client

        out = mgr.get_doc_ids_for_file_path("/x/a.txt")
        assert out == ["doc_a", "doc_b"]

        # scroll must be filtered on file_path (not a full collection scan)
        args, kwargs = client.scroll.call_args
        sf = kwargs.get("scroll_filter") or args[1] if len(args) > 1 else kwargs.get("scroll_filter")
        assert sf is not None
        conds = sf.must
        assert any(
            getattr(c, "key", None) == "file_path"
            and getattr(getattr(c, "match", None), "value", None) == "/x/a.txt"
            for c in conds
        )

    def test_no_match_empty(self):
        from src.services.qdrant_manager import QdrantManager, QdrantConfig

        mgr = QdrantManager.__new__(QdrantManager)
        mgr.config = QdrantConfig(collection_name="col1")
        client = MagicMock()
        client.scroll.return_value = ([], None)
        mgr._client = client
        assert mgr.get_doc_ids_for_file_path("/missing.txt") == []


class TestServiceFindDocIdByFilePath:
    def test_finds_doc_id_via_qdrant(self):
        svc = make_fake_index_service()
        svc.qdrant.get_doc_ids_for_file_path.return_value = ["doc_real", "doc_extra"]
        assert svc.find_doc_id_by_file_path("/x/a.txt") == "doc_real"
        svc.qdrant.get_doc_ids_for_file_path.assert_called_once_with("/x/a.txt")

    def test_no_match_returns_none(self):
        svc = make_fake_index_service()
        svc.qdrant.get_doc_ids_for_file_path.return_value = []
        assert svc.find_doc_id_by_file_path("/x/a.txt") is None

    def test_no_qdrant_returns_none(self):
        svc = make_fake_index_service()
        svc.qdrant = None
        assert svc.find_doc_id_by_file_path("/x/a.txt") is None
