"""UMBERTO_EXTRACT_WORKERS env override for the parallel extraction pool.

Memory-constrained machines (or runs sharing the box with heavy apps) need
to shrink the 8-worker extraction pool; each worker holds rendered pages
and chunk buffers for one file.
"""

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_extract_max_workers_default_and_env_override(monkeypatch):
    import src.services.index_service as mod

    monkeypatch.delenv("UMBERTO_EXTRACT_WORKERS", raising=False)
    importlib.reload(mod)
    try:
        assert mod.UnifiedIndexService.EXTRACT_MAX_WORKERS == 8
    finally:
        monkeypatch.setenv("UMBERTO_EXTRACT_WORKERS", "3")
        importlib.reload(mod)
        try:
            assert mod.UnifiedIndexService.EXTRACT_MAX_WORKERS == 3
        finally:
            monkeypatch.delenv("UMBERTO_EXTRACT_WORKERS", raising=False)
            importlib.reload(mod)
