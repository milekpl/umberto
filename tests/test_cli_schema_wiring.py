"""Tests for per-collection schema wiring in the CLI (commands.py).

Regression: the wiring imported CollectionManager from src.models.collection
(wrong module — the class lives in src.services.collection_manager), so the
exception was swallowed and CLI indexing silently ran without the collection's
metadata_schema / sidecar_pattern.
"""

import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakeConfig:
    def __init__(self):
        self.metadata_schema = []
        self.sidecar_pattern = ""


def _install_fake_cm(monkeypatch, col):
    """Patch src.services.collection_manager.CollectionManager with a fake."""
    import src.services.collection_manager as cm_mod

    class _FakeCM:
        def get_collection(self, name):
            return col

    monkeypatch.setattr(cm_mod, "CollectionManager", _FakeCM)


def test_wiring_applies_schema_and_sidecar(monkeypatch):
    from src.cli.commands import _wire_collection_schema

    col = types.SimpleNamespace(
        metadata_schema=["doi", "journal", "authors", "year"],
        sidecar_pattern="{authors}_{year}",
    )
    _install_fake_cm(monkeypatch, col)
    cfg = _FakeConfig()
    _wire_collection_schema(cfg, "Zotero")
    assert cfg.metadata_schema == ["doi", "journal", "authors", "year"]
    assert cfg.sidecar_pattern == "{authors}_{year}"


def test_wiring_empty_schema_leaves_defaults(monkeypatch):
    from src.cli.commands import _wire_collection_schema

    col = types.SimpleNamespace(metadata_schema=[], sidecar_pattern="")
    _install_fake_cm(monkeypatch, col)
    cfg = _FakeConfig()
    _wire_collection_schema(cfg, "Zotero")
    assert cfg.metadata_schema == []
    assert cfg.sidecar_pattern == ""


def test_wiring_missing_collection_is_noop(monkeypatch):
    from src.cli.commands import _wire_collection_schema

    _install_fake_cm(monkeypatch, None)
    cfg = _FakeConfig()
    _wire_collection_schema(cfg, "Nope")  # must not raise
    assert cfg.metadata_schema == []


def test_wiring_broken_lookup_does_not_raise(monkeypatch):
    from src.cli.commands import _wire_collection_schema

    import src.services.collection_manager as cm_mod

    class _BoomCM:
        def get_collection(self, name):
            raise RuntimeError("boom")

    monkeypatch.setattr(cm_mod, "CollectionManager", _BoomCM)
    cfg = _FakeConfig()
    _wire_collection_schema(cfg, "Zotero")  # best-effort: no raise
    assert cfg.metadata_schema == []