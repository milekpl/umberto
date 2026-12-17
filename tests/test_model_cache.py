"""R15 tests: process-wide embedding model cache.

Two UnifiedIndexService instances (e.g. CLI index run + Streamlit app in the
same process, or repeated service creation) must share ONE loaded
SentenceTransformer per (model_name, device) — loading the model twice is the
main "resource hog" of a fresh process.
"""

import sys
import types

import pytest

from src.services.index_service import IndexConfig, UnifiedIndexService
from src.services import index_service as is_module
from tests.conftest import make_fake_index_service


class _FakeModel:
    def __init__(self, name):
        self.name = name

    def get_sentence_embedding_dimension(self):
        return 8

    def parameters(self):
        return iter(())


def _make_stubs(monkeypatch):
    calls = []

    class _ST:
        def __new__(cls, model_name_or_path, device=None, local_files_only=False):
            calls.append((model_name_or_path, device, local_files_only))
            return _FakeModel(model_name_or_path)

    st_mod = types.ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = _ST
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)
    return calls


def _fresh_service():
    # Bare instance: conftest's fake shadows _ensure_embedding_loaded with a
    # no-op, but these tests exercise the REAL method.
    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.embedding_model = None
    svc._embedding_initialized = False
    svc.config.embedding_model = "test-model-a"
    svc.config.embedding_device = "cpu"
    svc.config.embedding_batch_size = 4  # skip GPU-memory auto-compute
    return svc


class TestModelCache:
    @pytest.fixture(autouse=True)
    def _clear_model_cache(self):
        is_module._MODEL_CACHE.clear()
        yield
        is_module._MODEL_CACHE.clear()
    def test_second_service_reuses_loaded_model(self, monkeypatch):
        calls = _make_stubs(monkeypatch)
        s1 = _fresh_service()
        s1._ensure_embedding_loaded()
        s2 = _fresh_service()
        s2._ensure_embedding_loaded()
        assert len(calls) == 1, f"model loaded {len(calls)} times: {calls}"
        assert s2.embedding_model is s1.embedding_model

    def test_different_models_not_shared(self, monkeypatch):
        calls = _make_stubs(monkeypatch)
        s1 = _fresh_service()
        s1._ensure_embedding_loaded()
        s2 = _fresh_service()
        s2.config.embedding_model = "test-model-b"
        s2._ensure_embedding_loaded()
        assert len(calls) == 2
        assert s2.embedding_model is not s1.embedding_model


class TestPrewarm:
    """Construction should start a background load so the first semantic
    search doesn't stall 10-60s on model load."""

    @pytest.fixture(autouse=True)
    def _clear_model_cache(self):
        is_module._MODEL_CACHE.clear()
        yield
        is_module._MODEL_CACHE.clear()

    def test_prewarm_starts_thread_and_loads(self, monkeypatch):
        calls = _make_stubs(monkeypatch)
        svc = _fresh_service()

        thread = svc._prewarm_embedding()

        assert thread is not None
        thread.join(10)
        assert not thread.is_alive(), "prewarm thread did not finish"
        assert svc._embedding_initialized is True
        assert svc.embedding_model is not None
        assert len(calls) == 1  # exactly one load

    def test_prewarm_not_needed_when_skipped(self, monkeypatch):
        _make_stubs(monkeypatch)
        svc = _fresh_service()
        svc.config.skip_embedding = True
        svc._embedding_initialized = True  # as _init_embedding sets it

        assert svc._prewarm_embedding() is None
