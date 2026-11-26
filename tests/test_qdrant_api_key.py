"""R25: Qdrant API key flows from the environment into IndexConfig."""

import pytest

from src.services.index_service import IndexConfig


class TestQdrantApiKeyEnv:
    def test_env_key_picked_up(self, monkeypatch):
        monkeypatch.setenv("QDRANT_API_KEY", "sekrit")
        cfg = IndexConfig()
        assert cfg.qdrant_api_key == "sekrit"

    def test_explicit_key_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("QDRANT_API_KEY", "from-env")
        cfg = IndexConfig(qdrant_api_key="explicit")
        assert cfg.qdrant_api_key == "explicit"

    def test_no_env_empty_string(self, monkeypatch):
        monkeypatch.delenv("QDRANT_API_KEY", raising=False)
        cfg = IndexConfig()
        assert cfg.qdrant_api_key == ""
