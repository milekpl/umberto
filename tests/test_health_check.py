"""R19 tests: health_check must work before the embedding model is loaded.

UnifiedIndexService health_check() used to reference self.embedding_device,
an attribute that only exists AFTER _ensure_embedding_loaded() ran — calling
health_check() on a fresh service (e.g. `umberto health` before any indexing
in the process) raised AttributeError.
"""

from src.services.index_service import UnifiedIndexService, IndexConfig


class TestHealthCheckBeforeModelLoad:
    def test_health_check_works_without_loaded_model(self):
        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.qdrant = None
        svc.tantivy = None
        svc.extractor = None
        # embedding_device / embedding_model intentionally NOT set — this is
        # the pre-load state.
        health = svc.health_check()
        assert health["embedding"]["device"] is None
        assert health["qdrant"] == {"healthy": False}

    def test_real_init_exposes_embedding_attrs_as_none(self):
        # A normally-constructed service (skip_embedding path) must expose
        # the attributes up front so no caller can hit AttributeError.
        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = IndexConfig()
        svc.config.skip_embedding = True
        svc.qdrant = None
        svc.tantivy = None
        svc.extractor = None
        svc._init_embedding()
        assert svc.embedding_model is None
        assert svc.embedding_device is None
        health = svc.health_check()
        assert health["embedding"]["device"] is None
