"""
Shared test fixtures for the Umberto test suite.

Run tests with:  pytest tests/          (from the repo root)
Docker E2E:      UMBERTO_E2E=1 pytest tests/ -m e2e

Patterns (kept consistent across the suite):
- Real, small, temp-backed components where cheap (Tantivy index dirs, local Qdrant).
- `UnifiedIndexService.__new__(UnifiedIndexService)` + MagicMock backends for unit
  tests that must not touch disk/network.
- Embeddings are ALWAYS mocked in tests (`_generate_embedding` -> fixed rng vectors).
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

# Ensure the repo root is importable regardless of how pytest is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Temp-backed component dirs
# ---------------------------------------------------------------------------
@pytest.fixture
def temp_tantivy_dir(tmp_path: Path) -> Path:
    """A fresh empty directory for a Tantivy index."""
    d = tmp_path / "tantivy"
    d.mkdir()
    return d


@pytest.fixture
def temp_qdrant_dir(tmp_path: Path) -> Path:
    """A fresh empty directory for local (on-disk) Qdrant storage."""
    d = tmp_path / "qdrant"
    d.mkdir()
    return d


def make_fake_index_service(**overrides):
    """
    Build a UnifiedIndexService instance WITHOUT running __init__ (no Qdrant,
    no Tantivy, no model). qdrant/tantivy are MagicMocks; embedding methods are
    no-ops returning deterministic 384-d vectors.

    Usage:
        svc = make_fake_index_service()
        svc.tantivy.search.return_value = [...]
    """
    from src.services.index_service import UnifiedIndexService, IndexConfig

    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.qdrant = MagicMock(name="qdrant")
    svc.tantivy = MagicMock(name="tantivy")
    rng = np.random.default_rng(42)
    svc._generate_embedding = lambda texts, role="passage": rng.random((len(texts), 384))
    svc._ensure_embedding_loaded = lambda: None
    svc._embedding_initialized = True
    for key, value in overrides.items():
        setattr(svc, key, value)
    return svc
