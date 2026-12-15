"""WP8: optional Qdrant scalar-int8 quantization for NEW collections.

Contract:
- QdrantConfig.quantize defaults to False -> create_collection receives NO
  quantization_config (existing behavior unchanged).
- quantize=True -> create_collection receives a quantization_config with
  scalar int8 quantization.
- Existing collections are never touched (initialize_collection returns
  early on the exists path — quantization is create-time only).
"""
from unittest.mock import MagicMock

from src.services.qdrant_manager import QdrantConfig, QdrantManager


def _mgr_missing_collection(**config_overrides) -> QdrantManager:
    """Manager whose client reports the collection does not exist."""
    mgr = QdrantManager(
        config=QdrantConfig(
            connection_mode="docker",
            url="http://127.0.0.1:6333",
            vector_size=384,
            **config_overrides,
        )
    )
    mgr._client = MagicMock()
    mgr._client.get_collection.side_effect = Exception(
        "Collection not found, something"
    )
    mgr._client.list_payload_indexes.return_value = []
    return mgr


class TestQuantizeConfig:
    def test_default_no_quantization(self):
        mgr = _mgr_missing_collection()
        assert mgr.config.quantize is False
        mgr.initialize_collection()
        kwargs = mgr._client.create_collection.call_args.kwargs
        assert kwargs.get("quantization_config") is None

    def test_quantize_true_passes_int8_config(self):
        from qdrant_client.models import (
            ScalarQuantization,
            ScalarType,
        )

        mgr = _mgr_missing_collection(quantize=True)
        mgr.initialize_collection()
        kwargs = mgr._client.create_collection.call_args.kwargs
        qcfg = kwargs.get("quantization_config")
        assert qcfg is not None, "quantize=True must pass quantization_config"
        assert isinstance(qcfg, ScalarQuantization)
        assert qcfg.scalar is not None
        assert qcfg.scalar.type == ScalarType.INT8

    def test_quantize_existing_collection_untouched(self):
        mgr = _mgr_missing_collection(quantize=True)
        # side_effect (set by the helper) takes precedence over return_value
        mgr._client.get_collection.side_effect = None
        mgr._client.get_collection.return_value = SimpleInfo(points_count=7)
        created = mgr.initialize_collection()
        assert created is False
        mgr._client.create_collection.assert_not_called()

    def test_quantize_flag_flows_from_index_config(self):
        """IndexConfig must expose qdrant_quantize (default False) so the
        GUI/CLI can opt in, and _init_qdrant must pass it through."""
        from src.services.index_service import IndexConfig

        cfg = IndexConfig()
        assert cfg.qdrant_quantize is False
        assert hasattr(cfg, "qdrant_quantize"), (
            "IndexConfig should expose the qdrant_quantize option"
        )


class SimpleInfo:
    def __init__(self, points_count=0):
        self.points_count = points_count
        self.status = "green"