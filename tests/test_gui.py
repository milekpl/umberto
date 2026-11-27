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

    assert streamlit_app._get_collections_list() == ["default_collection"]


def test_get_active_collection_monkeypatch(monkeypatch):
    class FakeCollectionManager:
        def get_active_collection_name(self):
            return "default_collection"

    monkeypatch.setattr(streamlit_app, "_get_collection_manager", lambda: FakeCollectionManager())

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
