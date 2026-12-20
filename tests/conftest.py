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

import os
import sys
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

# Ensure the repo root is importable regardless of how pytest is invoked.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# ---------------------------------------------------------------------------
# Live-Qdrant test isolation (safety net)
# ---------------------------------------------------------------------------
# Tests must never leave collections behind in the LIVE Qdrant
# (127.0.0.1:6333). A handful of integration-style tests build managers that
# point at the live server, and a default-constructed QdrantManager falls
# through to the live URL (branch 4 in qdrant_manager.py) whenever something
# triggers initialize_collection()/an upsert. This autouse fixture snapshots
# the live collections around every test and deletes anything the test
# created, so the production DB stays clean even if a test forgets its own
# cleanup. Culprits are appended to tmp_isolation_culprits.txt as they are
# cleaned. E2E tests (UMBERTO_E2E=1) target a dedicated test Qdrant via
# QDRANT_URL and are exempt; the fixture is a no-op when the server is down.

_LIVE_QDRANT_URL = "http://127.0.0.1:6333"
_CULPRIT_FILE = _REPO_ROOT / "tmp_isolation_culprits.txt"
_live_client_cache: dict = {}


def _live_qdrant_client():
    """Cached live-Qdrant client, or None when the server is unreachable."""
    if "client" not in _live_client_cache:
        try:
            from qdrant_client import QdrantClient

            _live_client_cache["client"] = QdrantClient(
                url=_LIVE_QDRANT_URL, timeout=5
            )
        except Exception:
            _live_client_cache["client"] = None
    return _live_client_cache["client"]


def _live_collection_names():
    """Set of live collection names, or None when the server is unreachable."""
    client = _live_qdrant_client()
    if client is None:
        return None
    try:
        return {c.name for c in client.get_collections().collections}
    except Exception:
        return None


@pytest.fixture(autouse=True)
def _isolate_live_qdrant(request):
    """Delete any collection a test created on the live Qdrant (safety net)."""
    if os.environ.get("UMBERTO_E2E"):
        yield
        return
    before = _live_collection_names()
    yield
    if before is None:
        return
    after = _live_collection_names()
    if after is None:
        return
    created = after - before
    if not created:
        return
    client = _live_qdrant_client()
    with open(_CULPRIT_FILE, "a", encoding="utf-8") as f:
        for name in sorted(created):
            try:
                client.delete_collection(name)
                f.write(f"{request.node.nodeid}\t{name}\n")
                # Surface the leak instead of silently masking it: the test
                # touched the LIVE Qdrant even though the safety net removed
                # the collection it created. Fix the test (use local/tmp or a
                # mock) rather than relying on this cleanup.
                warnings.warn(
                    f"Test isolation leak: {request.node.nodeid} created "
                    f"collection '{name}' on the LIVE Qdrant "
                    f"({_LIVE_QDRANT_URL}); it was auto-deleted. See "
                    f"{_CULPRIT_FILE.name}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            except Exception as e:  # pragma: no cover - best-effort cleanup
                f.write(f"{request.node.nodeid}\t{name}\tERROR {e}\n")


@pytest.fixture(autouse=True)
def _isolate_runtime_data_dirs(tmp_path: Path, monkeypatch):
    """Keep test runs from littering the real data/ directories.

    ``record_extraction_error()`` (durable indexing loop) and
    ``OcrService.ocr_file`` (partial-OCR scratch) write under APP_DATA_DIR.
    Without this, tests exercising those paths leave artifacts in
    data/extraction_errors/ (batch-test / chunks-test collections) and stray
    empty files in data/ocr_partial/. Redirect both at a per-test temp dir
    (same safety-net pattern as the live-Qdrant fixture above).
    """
    from src.services import extraction_errors, ocr_service

    monkeypatch.setattr(
        extraction_errors, "EXTRACTION_ERRORS_DIR", tmp_path / "extraction_errors"
    )
    monkeypatch.setattr(ocr_service, "OCR_PARTIAL_DIR", tmp_path / "ocr_partial")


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
