"""R16/R24 tests: CUDA memory hygiene in the embedding path.

R16: `_generate_embedding` must NOT call torch.cuda.empty_cache() between
every batch — that forces a full CUDA context sync per batch and destroys
throughput. (The empty_cache inside the OOM-retry path is legitimate and
stays.)

R24: the OOM retry loop must trigger ONLY on real out-of-memory errors, not
on any RuntimeError whose message happens to contain "cuda" (e.g. a broken
CUDA context), and a non-OOM error must propagate immediately.
"""

import numpy as np
import pytest

from src.services.index_service import UnifiedIndexService, IndexConfig


class _Model:
    def __init__(self, oom_first=False, always_error=None):
        self.calls = []
        self.oom_first = oom_first
        self.always_error = always_error
        self.moved = []

    def encode(self, texts, batch_size=None, **kw):
        self.calls.append(batch_size)
        if self.always_error:
            raise RuntimeError(self.always_error)
        if self.oom_first and len(self.calls) == 1:
            raise RuntimeError("CUDA out of memory.")
        return np.zeros((len(texts), 8), dtype=np.float32)

    def to(self, device):
        self.moved.append(device)
        return self


def _cuda_service(model):
    # Bare instance so the REAL _generate_embedding / _encode_with_oom_retry
    # run; only the model load is stubbed out.
    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.embedding_model = model
    svc.embedding_device = "cuda:0"
    svc.config.embedding_batch_size = 2  # 6 texts → 3 batches
    svc._ensure_embedding_loaded = lambda: None
    svc._embedding_initialized = True
    return svc


class TestPerBatchEmptyCache:
    def test_no_empty_cache_between_batches(self, monkeypatch):
        import torch

        counter = {"n": 0}
        orig = torch.cuda.empty_cache

        def counting():
            counter["n"] += 1

        monkeypatch.setattr(torch.cuda, "empty_cache", counting)
        svc = _cuda_service(_Model())
        out = svc._generate_embedding([f"t{i}" for i in range(6)])
        assert counter["n"] == 0, (
            f"empty_cache called {counter['n']} times during normal batching — "
            "R16: per-batch empty_cache is a throughput killer"
        )
        assert out.shape == (6, 8)


class TestOOMRetryScope:
    def test_oom_retries_with_smaller_batch(self):
        model = _Model(oom_first=True)
        svc = _cuda_service(model)
        out = svc._generate_embedding([f"t{i}" for i in range(4)])
        # batch1 fails at bs=2, retries at bs=1; batch2 succeeds at bs=2
        assert model.calls == [2, 1, 2]
        assert out.shape == (4, 8)

    def test_non_oom_cuda_error_propagates_immediately(self):
        model = _Model(always_error="CUDA context is broken")
        svc = _cuda_service(model)
        with pytest.raises(RuntimeError, match="CUDA context is broken"):
            svc._generate_embedding(["a", "b"])
        # No pointless retries, and the (possibly shared) model was not
        # bounced to CPU as a "last resort".
        assert len(model.calls) == 1
        assert model.moved == []
