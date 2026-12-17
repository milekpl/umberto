"""
Streamlit-based GUI tests for Umberto.
Drop all Qt-based tests/fixtures; Streamlit UI is used via web interface.
"""

import os
import sys
from pathlib import Path
import pytest

try:
    import streamlit  # noqa: F401
except ImportError:
    pytest.skip("streamlit not installed; skipping GUI tests", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.gui import streamlit_app


def test_import_streamlit_app_module():
    assert hasattr(streamlit_app, "_get_collections_list")
    assert hasattr(streamlit_app, "_get_active_collection")
    assert hasattr(streamlit_app, "_file_exists")


def test_get_collections_list_monkeypatch(monkeypatch):
    class FakeCollectionManager:
        def get_collections_list(self):
            return ["default_collection"]

    monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: FakeCollectionManager())
    # module-level sidebar code warms the lru_cache at import time — clear it
    streamlit_app._get_collections_list.clear()

    assert streamlit_app._get_collections_list() == ["default_collection"]


def test_get_active_collection_monkeypatch(monkeypatch):
    class FakeCollectionManager:
        def get_active_collection_name(self):
            return "default_collection"

    monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: FakeCollectionManager())
    # module-level sidebar code warms the lru_cache at import time — clear it
    streamlit_app._get_active_collection.clear()

    assert streamlit_app._get_active_collection() == "default_collection"


def test_file_exists(tmp_path):
    test_file = tmp_path / "x.txt"
    test_file.write_text("hello")
    assert streamlit_app._file_exists(str(test_file)) is True


def test_extract_preview_success(monkeypatch, tmp_path):
    class StubResult:
        success = True
        text = "hello world"

    def fake_extract(self, file_path):
        return StubResult()

    from src.services.document_extractor import DocumentExtractor
    monkeypatch.setattr(DocumentExtractor, "extract", fake_extract)

    path = tmp_path / "f.txt"
    path.write_text("whatever")

    assert streamlit_app._extract_preview(str(path)) == "hello world"


def test_translation_polish(monkeypatch):
    monkeypatch.setattr(streamlit_app, "_get_ui_language", lambda: "pl")
    assert streamlit_app._t("Search") == "Szukaj"
    assert streamlit_app._t("Settings") == "Ustawienia"
    assert streamlit_app._t("Language") == "Język"


def test_translation_fallback(monkeypatch):
    monkeypatch.setattr(streamlit_app, "_get_ui_language", lambda: "pl")
    assert streamlit_app._t("Untranslated sample") == "Untranslated sample"


def test_translation_formatting(monkeypatch):
    monkeypatch.setattr(streamlit_app, "_get_ui_language", lambda: "en")
    assert streamlit_app._t("Hello {name}", name="World") == "Hello World"


class TestRunSearchRouting:
    """The GUI must route ALL search modes through UnifiedIndexService.search.

    The old inline branches re-implemented search per backend: semantic had
    no doc-level dedup, full-text passed the raw (unparsed) user query
    straight to Tantivy, and pagination counted chunks, not documents.
    """

    def _fake_service(self):
        from unittest.mock import MagicMock

        svc = MagicMock()
        svc.search.return_value = []
        return svc

    def test_fulltext_maps_to_keyword(self):
        svc = self._fake_service()
        streamlit_app._run_search(svc, "my query", "fulltext", 20, 40)
        kwargs = svc.search.call_args.kwargs
        assert kwargs["mode"] == "keyword"
        assert kwargs["top_k"] == 20
        assert kwargs["offset"] == 40
        assert svc.search.call_args.args[0] == "my query"

    def test_hybrid_and_semantic_pass_through(self):
        for gui_mode, service_mode in (("hybrid", "hybrid"), ("semantic", "semantic")):
            svc = self._fake_service()
            streamlit_app._run_search(svc, "q", gui_mode, 10, 0)
            assert svc.search.call_args.kwargs["mode"] == service_mode

    def test_unknown_mode_falls_back_to_hybrid(self):
        svc = self._fake_service()
        streamlit_app._run_search(svc, "q", "bogus", 10, 0)
        assert svc.search.call_args.kwargs["mode"] == "hybrid"

    def test_service_error_propagates(self):
        svc = self._fake_service()
        svc.search.side_effect = RuntimeError("Semantic search requires Qdrant")
        with pytest.raises(RuntimeError, match="requires Qdrant"):
            streamlit_app._run_search(svc, "q", "semantic", 10, 0)

# Run tests with: pytest tests/test_gui.py -v --tb=short
if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# Per-collection metadata schema: GUI helpers (TDD)
# ---------------------------------------------------------------------------

class TestRunSearchQueryFilter:
    def test_run_search_passes_query_filter(self):
        class FakeService:
            def search(self, query, top_k=None, offset=0, mode="hybrid", query_filter=None):
                self.captured = dict(
                    query=query, top_k=top_k, offset=offset, mode=mode,
                    query_filter=query_filter)
                return []
        svc = FakeService()
        streamlit_app._run_search(svc, "q", "hybrid", 10, 0, query_filter={"year": 2020})
        assert svc.captured["query_filter"] == {"year": 2020}

    def test_run_search_no_filter_by_default(self):
        class FakeService:
            def search(self, query, top_k=None, offset=0, mode="hybrid", query_filter=None):
                self.captured = query_filter
                return []
        svc = FakeService()
        streamlit_app._run_search(svc, "q", "fulltext", 10, 0)
        assert svc.captured is None


class TestCollectMetadataFilters:
    def test_integer_parsed_empty_dropped(self):
        from src.models.collection import MetadataField
        schema = [
            MetadataField(key="year", type="integer"),
            MetadataField(key="venue", type="text"),
        ]
        out = streamlit_app._collect_metadata_filters(schema, {"year": "2020", "venue": ""})
        assert out == {"year": 2020}

    def test_bad_integer_skipped(self):
        from src.models.collection import MetadataField
        schema = [MetadataField(key="year", type="integer")]
        assert streamlit_app._collect_metadata_filters(schema, {"year": "not-a-year"}) == {}

    def test_no_schema_no_filters(self):
        assert streamlit_app._collect_metadata_filters([], {"anything": "x"}) == {}


class TestSaveCollectionMetadata:
    def test_save_writes_schema_and_pattern(self, monkeypatch):
        from src.models.collection import MetadataField

        class FakeCol:
            name = "MyCol"
            metadata_schema = []
            sidecar_pattern = ""

        class FakeCM:
            def __init__(self):
                self.col = FakeCol()

            def get_collection(self, name):
                return self.col

            def update_collection(self, name, updates):
                if "metadata_schema" in updates:
                    self.col.metadata_schema = updates["metadata_schema"]
                if "sidecar_pattern" in updates:
                    self.col.sidecar_pattern = updates["sidecar_pattern"]
                return True

        cm = FakeCM()
        monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: cm)
        ok = streamlit_app._save_collection_metadata(
            "MyCol",
            [{"key": "year", "type": "integer", "source": "file_mtime_year", "source_key": ""}],
            "{parent}/{stem}.json",
        )
        assert ok is True
        assert cm.col.sidecar_pattern == "{parent}/{stem}.json"
        assert len(cm.col.metadata_schema) == 1
        assert isinstance(cm.col.metadata_schema[0], MetadataField)
        assert cm.col.metadata_schema[0].key == "year"


class TestGetMetadataSchema:
    def test_returns_schema_for_collection(self, monkeypatch):
        from src.models.collection import MetadataField

        class FakeCol:
            metadata_schema = [MetadataField(key="year", type="integer")]

        class FakeCM:
            def get_collection(self, name):
                return FakeCol()

        monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: FakeCM())
        schema = streamlit_app._get_metadata_schema("MyCol")
        assert schema and schema[0].key == "year"

    def test_missing_collection_gives_empty(self, monkeypatch):
        class FakeCM:
            def get_collection(self, name):
                return None

        monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: FakeCM())
        assert streamlit_app._get_metadata_schema("Nope") == []


# ---------------------------------------------------------------------------
# GUI helpers round 2: Qdrant settings, prune runner, JSON export (TDD)
# ---------------------------------------------------------------------------

class TestSaveQdrantSettings:
    def test_saves_url_and_api_key(self, monkeypatch):
        calls = {}

        def fake_save_url(url):
            calls["url"] = url

        def fake_save_key(key):
            calls["key"] = key

        monkeypatch.setattr(streamlit_app, "_save_qdrant_url", fake_save_url)
        monkeypatch.setattr(streamlit_app, "_save_qdrant_api_key", fake_save_key)
        ok = streamlit_app._save_qdrant_settings("http://127.0.0.1:7000", "sekrit")
        assert ok is True
        assert calls == {"url": "http://127.0.0.1:7000", "key": "sekrit"}


class TestRunPrune:
    def test_passes_dry_run_and_returns_result(self, monkeypatch):
        from unittest.mock import MagicMock

        fake_svc = MagicMock()
        fake_svc.prune_orphans.return_value = {
            "checked": 10, "missing": 2, "duplicate_of_live": 1, "gone": 1,
            "deleted": 0, "failed": 0, "dry_run": True, "errors": [],
        }
        monkeypatch.setattr(
            streamlit_app, "_collection_index_service", lambda name: fake_svc)
        result = streamlit_app._run_prune("Zotero", dry_run=True)
        fake_svc.prune_orphans.assert_called_once_with(dry_run=True)
        assert result["dry_run"] is True
        assert result["missing"] == 2


class TestResultsToJson:
    def test_serializes_search_results(self):
        from src.services.index_service import SearchResult
        results = [
            SearchResult(doc_id="d1", file_path="/a/b.pdf", title="T1",
                         final_score=0.9, source="hybrid"),
            SearchResult(doc_id="d2", file_path="/a/c.pdf", title="T2",
                         final_score=0.5, source="semantic"),
        ]
        out = streamlit_app._results_to_json(results)
        import json as _json
        text = _json.dumps(out)  # must be JSON-serializable
        parsed = _json.loads(text)
        assert parsed[0]["doc_id"] == "d1"
        assert parsed[0]["title"] == "T1"
        assert parsed[1]["final_score"] == 0.5


class TestCollectionStoragePurge:
    """R3/2.13: deleting a collection must purge its data stores, not just
    the collections.json entry. The purge module (src/services/collection_ops.py)
    is covered by tests/test_collection_ops.py; these tests cover the GUI glue.
    """

    def test_purge_passes_client_and_reports_errors(self, monkeypatch):
        seen = {}

        def fake_delete(name, qdrant_client=None):
            seen["name"] = name
            seen["client"] = qdrant_client
            return {"collection": name, "qdrant_removed": False,
                    "errors": ["qdrant down"]}

        monkeypatch.setattr("src.services.collection_ops.delete_collection_data",
                            fake_delete)
        monkeypatch.setattr(streamlit_app, "_build_purge_qdrant_client",
                            lambda: "CLIENT")
        problems = streamlit_app._purge_collection_storage("Zotero")
        assert seen == {"name": "Zotero", "client": "CLIENT"}
        assert problems == ["qdrant down"]

    def test_purge_swallows_unexpected_errors(self, monkeypatch):
        def boom(name, qdrant_client=None):
            raise RuntimeError("disk on fire")

        monkeypatch.setattr("src.services.collection_ops.delete_collection_data",
                            boom)
        monkeypatch.setattr(streamlit_app, "_build_purge_qdrant_client",
                            lambda: None)
        problems = streamlit_app._purge_collection_storage("X")
        assert len(problems) == 1
        assert "disk on fire" in problems[0]

    def test_delete_button_wired_to_storage_purge(self):
        """Regression guard for the glue itself: the button handler only runs
        on interaction, so imports never cover it. The original R3 bug was a
        fully tested purge module that no caller invoked — pin the call site.
        """
        from pathlib import Path
        text = Path(streamlit_app.__file__).read_text(encoding="utf-8")
        assert "_purge_collection_storage(col.name)" in text
