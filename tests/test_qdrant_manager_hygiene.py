"""R20: QdrantManager hygiene — no input mutation, no shared config,
no silent :memory: fallback, early dimension-mismatch error."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services.qdrant_manager import QdrantConfig, QdrantManager


def _mgr_with_fake_client(config: QdrantConfig) -> QdrantManager:
    mgr = QdrantManager(config=config)
    mgr._client = MagicMock()
    mgr._collection_initialized = True
    return mgr


class TestUpsertHygiene:
    def test_upsert_does_not_mutate_caller_payloads(self):
        mgr = _mgr_with_fake_client(QdrantConfig(vector_size=8))
        payload = {"doc_id": "d1", "text": "hello"}
        payload_before = dict(payload)

        mgr.upsert_embeddings([[0.1] * 8], [payload], batch_size=8)

        assert payload == payload_before, (
            "upsert_embeddings must not mutate the caller's payload dicts"
        )
        # but the stored point must still carry point_id
        points = mgr._client.upsert.call_args.kwargs["points"]
        assert "point_id" in points[0].payload

    def test_dim_mismatch_raises_before_rpc(self):
        mgr = _mgr_with_fake_client(QdrantConfig(vector_size=8))

        with pytest.raises(ValueError, match="[Dd]imension"):
            mgr.upsert_embeddings([[0.1] * 4], [{"doc_id": "d1"}])

        mgr._client.upsert.assert_not_called()


class TestConfigIsolation:
    def test_default_config_not_shared_across_instances(self):
        m1 = QdrantManager()
        m2 = QdrantManager()
        m1.config.collection_name = "mutated"
        assert m2.config.collection_name == "umberto_documents"


class TestNoSilentMemoryMode:
    def test_no_path_no_url_raises_actionable_error(self):
        mgr = QdrantManager(
            config=QdrantConfig(connection_mode="docker", path=None, url="", api_key="")
        )
        with pytest.raises(RuntimeError, match="[Cc]onfigur"):
            mgr._initialize_client()
        assert mgr._client is None
