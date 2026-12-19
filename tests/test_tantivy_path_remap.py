"""The per-collection Tantivy remap must apply even when collection_name is
assigned AFTER IndexConfig() construction (the CLI/MCP pattern:

    config = IndexConfig()
    config.collection_name = "Zotero"

IndexConfig.__post_init__ runs only once at __init__, so post-construction
assignment previously skipped the remap: search services opened the legacy
base Tantivy index instead of <base>/<collection>, while the worker wrote
the per-collection index — search and indexing diverged.
"""

from src.services.index_service import IndexConfig, UnifiedIndexService


def _endswith(p, suffix):
    return p.replace("\\", "/").endswith(suffix)


class TestPostConstructionRemap:
    def test_service_remaps_tantivy_path_for_post_construction_collection(self, tmp_path):
        cfg = IndexConfig()
        assert not _endswith(cfg.tantivy_path, "tantivy/Zotero")
        cfg.collection_name = "Zotero"
        cfg.skip_embedding = True
        # Isolate Qdrant: default connection mode is "docker" (live server at
        # 127.0.0.1:6333). Point it at a local tmp dir so constructing the
        # service never touches the production Qdrant.
        cfg.qdrant_connection_mode = "local"
        cfg.qdrant_path = str(tmp_path / "qdrant")
        svc = UnifiedIndexService(cfg)
        try:
            assert _endswith(cfg.tantivy_path, "tantivy/Zotero"), (
                f"post-construction collection not remapped: {cfg.tantivy_path}"
            )
        finally:
            svc.close()

    def test_constructor_kwarg_still_remaps(self):
        cfg = IndexConfig(collection_name="Zotero")
        assert _endswith(cfg.tantivy_path, "tantivy/Zotero")

    def test_default_collection_keeps_base_dir(self, tmp_path):
        cfg = IndexConfig()
        cfg.skip_embedding = True
        cfg.qdrant_connection_mode = "local"
        cfg.qdrant_path = str(tmp_path / "qdrant")
        svc = UnifiedIndexService(cfg)
        try:
            # Default collection must NOT be remapped to a subdirectory.
            import src.config as C
            assert str(cfg.tantivy_path).replace("\\", "/") == str(C.TANTIVY_BASE_DIR).replace("\\", "/")
        finally:
            svc.close()

    def test_explicit_custom_path_never_remapped(self, tmp_path):
        custom = str(tmp_path / "mytantivy")
        cfg = IndexConfig()
        cfg.tantivy_path = custom
        cfg.collection_name = "Zotero"
        cfg.skip_embedding = True
        cfg.qdrant_connection_mode = "local"
        cfg.qdrant_path = str(tmp_path / "qdrant")
        svc = UnifiedIndexService(cfg)
        try:
            assert cfg.tantivy_path == custom
        finally:
            svc.close()
