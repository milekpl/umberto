# tests/test_metadata_wiring.py
"""TDD: per-collection metadata schema wired through IndexConfig, both index
paths, dynamic payload indexes, and worker/CLI config construction."""
import os
import sys
import time
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.collection import MetadataField
from src.services.index_service import IndexConfig


class TestIndexConfigSchemaFields:
    def test_config_accepts_schema_and_sidecar_pattern(self):
        cfg = IndexConfig(
            metadata_schema=[MetadataField(key="year", type="integer", source="file_mtime_year")],
            sidecar_pattern="{parent}/{stem}.json",
        )
        assert cfg.metadata_schema[0].key == "year"
        assert cfg.sidecar_pattern == "{parent}/{stem}.json"

    def test_defaults_are_empty(self):
        cfg = IndexConfig()
        assert cfg.metadata_schema == []
        assert cfg.sidecar_pattern == ""


def _real_service(tmp_path, schema, sidecar_pattern=""):
    """Real UnifiedIndexService index logic, low-level persistence stubbed."""
    from src.services.index_service import UnifiedIndexService
    import threading
    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig(
        metadata_schema=schema,
        sidecar_pattern=sidecar_pattern,
        skip_embedding=True,
        embedding_batch_size=8,
    )
    svc.embedding_model = "fake"
    svc.embedding_dim = 384
    svc._embedding_initialized = True
    svc.embedding_device = "cpu"
    svc.embedding_model = "fake"  # model object not needed when skip_embedding
    svc.extractor = type("E", (), {
        "extract": lambda self, fp: type("R", (), {
            "success": True, "text": "word " * 100, "title": "T", "metadata": {},
        })()
    })()
    svc._encode_with_oom_retry = lambda batch, n: [[0.0] * 384 for _ in range(n)]
    # Single-doc path calls _generate_embedding(texts) and does .tolist() on it.
    svc._generate_embedding = lambda texts: type("A", (), {"tolist": lambda self: [[0.0] * 384 for _ in texts]})()
    svc.qdrant = MagicMock()
    svc.qdrant.upsert_embeddings.return_value = 10
    svc.tantivy = MagicMock()
    svc.tantivy.add_documents.return_value = 10
    svc.tantivy_path = str(tmp_path / "tantivy")
    svc.doc_id_counter = 0
    svc.doc_id_counter_lock = threading.Lock()
    svc._save_metadata = lambda *a, **k: None
    svc._get_indexed_files = lambda: set()
    svc._stats = type("S", (), {"total_documents": 0, "total_chunks": 0})()
    return svc


class TestResolverHooks:
    def test_single_path_payload_contains_resolved_mtime_year(self, tmp_path):
        f = tmp_path / "paper.odt"
        f.write_text("odt content")
        st = os.stat(f)
        expected_year = time.localtime(st.st_mtime).tm_year
        svc = _real_service(tmp_path, [MetadataField(key="year", type="integer", source="file_mtime_year")])
        svc.index_document(str(f))
        assert svc.qdrant.upsert_embeddings.called
        payloads = svc.qdrant.upsert_embeddings.call_args[0][1]
        assert any(p.get("year") == expected_year for p in payloads), \
            f"payloads={payloads}"

    def test_batched_payloads_contain_resolved_sidecar_fields(self, tmp_path):
        d = tmp_path / "papers"
        d.mkdir()
        f = d / "report.pdf"
        f.write_text("pdf bytes")
        (d / "report.json").write_text('{"venue": "J. Test", "pages": 42}')
        schema = [
            MetadataField(key="venue", type="text", source="sidecar"),
            MetadataField(key="pages", type="integer", source="sidecar"),
        ]
        svc = _real_service(tmp_path, schema, sidecar_pattern="{parent}/{stem}.json")
        svc._index_documents_batched([str(f)])
        assert svc.qdrant.upsert_embeddings.called
        payloads = svc.qdrant.upsert_embeddings.call_args[0][1]
        assert any(p.get("venue") == "J. Test" for p in payloads), f"payloads={payloads}"
        assert any(p.get("pages") == 42 for p in payloads)


class TestDynamicPayloadIndexes:
    def test_schema_keys_get_payload_indexes(self):
        import uuid as _uuid
        from src.services.qdrant_manager import QdrantManager
        mgr = QdrantManager.__new__(QdrantManager)
        client = MagicMock()
        client.list_payload_indexes.return_value = []
        mgr._client = client
        coll = "meta_idx_test_" + _uuid.uuid4().hex[:8]
        mgr._ensure_payload_indexes(coll, extra_fields={"year": "integer", "venue": "keyword"})
        created = [c.kwargs.get("field_name") or (c.args[1] if len(c.args) > 1 else None)
                   for c in client.create_payload_index.call_args_list]
        assert "year" in created, f"created={created}"
        assert "venue" in created


class TestWorkerCliWiring:
    def test_worker_build_config_pulls_schema_from_collection(self, tmp_path, monkeypatch):
        import src.worker.indexing_worker as iw
        fake_col = type("Col", (), {
            "embedding_model": "fake-model",
            "metadata_schema": [MetadataField(key="year", type="integer", source="file_mtime_year")],
            "sidecar_pattern": "{parent}/{stem}.json",
        })()
        monkeypatch.setattr(iw, "CollectionManager", lambda: type("CM", (), {
            "get_collection": lambda self, name: fake_col if name == "MyCol" else None,
        })())
        config = iw._build_index_config("MyCol")
        assert config.metadata_schema and config.metadata_schema[0].key == "year"
        assert config.sidecar_pattern == "{parent}/{stem}.json"
