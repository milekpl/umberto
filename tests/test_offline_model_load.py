"""WP-C#1 tests: offline-first embedding model load.

When the model is already in the local HF cache, SentenceTransformer must be
constructed with local_files_only=True FIRST — that skips the ~35 s of Hub
round-trips (HEAD checks + redirects) that happen on every process start even
for fully cached models. Any offline failure (cache miss, corrupt cache, or an
old sentence-transformers without the local_files_only kwarg) must fall back
to a normal (online) load whose errors propagate as before.
"""

import sys
import types

import pytest

from src.services.index_service import IndexConfig, UnifiedIndexService
from src.services import index_service as is_module


class _FakeModel:
    def get_sentence_embedding_dimension(self):
        return 8

    def parameters(self):
        return iter(())


def _make_st(monkeypatch, *, offline_ok=True, online_ok=True):
    """Fake sentence_transformers.SentenceTransformer.

    Records (model_name_or_path, device, local_files_only) per construction.
    Raises FileNotFoundError for local_files_only=True when offline_ok=False
    (huggingface_hub raises LocalEntryNotFoundError, a FileNotFoundError
    subclass, for a missing cache entry). Raises RuntimeError for the online
    attempt when online_ok=False.
    """
    calls = []

    class _ST:
        def __new__(cls, model_name_or_path, device=None, local_files_only=False):
            calls.append((model_name_or_path, device, local_files_only))
            if local_files_only and not offline_ok:
                raise FileNotFoundError("cached file not found")
            if not local_files_only and not online_ok:
                raise RuntimeError("hub unreachable")
            return _FakeModel()

    st_mod = types.ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = _ST
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)
    return calls


def _fresh_service():
    # Bare instance: conftest's fake shadows _ensure_embedding_loaded with a
    # no-op; these tests exercise the REAL method (same pattern as
    # tests/test_model_cache.py).
    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.embedding_model = None
    svc._embedding_initialized = False
    svc.config.embedding_model = "test-model-offline"
    svc.config.embedding_device = "cpu"
    svc.config.embedding_batch_size = 4  # skip GPU-memory auto-compute
    return svc


class TestOfflineFirstLoad:
    @pytest.fixture(autouse=True)
    def _clear_model_cache(self):
        is_module._MODEL_CACHE.clear()
        yield
        is_module._MODEL_CACHE.clear()

    def test_cached_model_tries_offline_first(self, monkeypatch):
        calls = _make_st(monkeypatch, offline_ok=True)
        svc = _fresh_service()
        svc._ensure_embedding_loaded()
        assert len(calls) == 1, f"expected exactly one load, got {calls}"
        name, device, offline = calls[0]
        assert name == "test-model-offline"
        assert device == "cpu"
        assert offline is True, "cached model must load with local_files_only=True"
        assert svc.embedding_model is not None
        assert svc._embedding_initialized is True

    def test_missing_cache_falls_back_to_online(self, monkeypatch):
        calls = _make_st(monkeypatch, offline_ok=False)
        svc = _fresh_service()
        svc._ensure_embedding_loaded()
        assert len(calls) == 2, f"expected offline attempt + online fallback, got {calls}"
        assert calls[0][2] is True, "first attempt must be offline"
        assert calls[1][2] is False, "fallback must be a normal (online) load"
        assert svc.embedding_model is not None
        assert (
            is_module._MODEL_CACHE.get(("test-model-offline", "cpu"))
            is svc.embedding_model
        ), "fallback-loaded model must populate the process-wide cache"

    def test_both_attempts_failing_leaves_service_degraded(self, monkeypatch):
        calls = _make_st(monkeypatch, offline_ok=False, online_ok=False)
        svc = _fresh_service()
        svc._ensure_embedding_loaded()  # must not raise
        assert len(calls) == 2
        assert svc.embedding_model is None
        assert svc._embedding_initialized is True  # existing don't-retry contract

    def test_old_sentence_transformers_without_kwarg_falls_back(self, monkeypatch):
        # sentence-transformers versions without local_files_only raise
        # TypeError on the kwarg — the fallback must keep loading work.
        calls = []

        class _STOld:
            def __new__(cls, model_name_or_path, device=None):
                calls.append((model_name_or_path, device))
                return _FakeModel()

        st_mod = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = _STOld
        monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

        svc = _fresh_service()
        svc._ensure_embedding_loaded()
        assert len(calls) == 1
        assert svc.embedding_model is not None