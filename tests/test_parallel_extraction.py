"""
Speed: document extraction (pdf_oxide) is CPU work in Rust that releases
the GIL, but _index_documents_batched extracts files strictly serially —
the biggest wall-clock cost in a batch cycle. The batched path must run
per-file extraction concurrently in a thread pool.
"""

import threading
import time

import numpy as np
from types import SimpleNamespace

from conftest import make_fake_index_service


def _fake_batch_service(tmp_path, extractor):
    service = make_fake_index_service()
    service.config.skip_embedding = True
    service.config.embedding_batch_size = 2
    service.embedding_model = "fake-model"
    service.embedding_dim = 384
    service._encode_with_oom_retry = lambda batch, n: np.zeros((n, 8), dtype=np.float32)
    service.extractor = extractor
    return service


def _concurrency_extractor(sleep: float = 0.05):
    """Extractor that records the peak number of concurrent extract() calls."""
    state = {"active": 0, "max": 0, "lock": threading.Lock()}

    def extract(fp):
        with state["lock"]:
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
        time.sleep(sleep)
        with state["lock"]:
            state["active"] -= 1
        return SimpleNamespace(success=True, text="word " * 100, title="T", metadata={})

    return SimpleNamespace(extract=extract), state


def test_batched_path_extracts_files_in_parallel(tmp_path):
    extractor, state = _concurrency_extractor()
    service = _fake_batch_service(tmp_path, extractor)
    files = [tmp_path / f"f{i}.txt" for i in range(8)]
    for f in files:
        f.write_text("content")

    service._index_documents_batched([str(f) for f in files])

    # Serial extraction would never observe more than 1 concurrent call.
    assert state["max"] > 1


def test_batched_path_wall_time_is_sublinear_in_file_count(tmp_path):
    sleep = 0.20
    n_files = 8
    extractor, _ = _concurrency_extractor(sleep=sleep)
    service = _fake_batch_service(tmp_path, extractor)
    files = [tmp_path / f"f{i}.txt" for i in range(n_files)]
    for f in files:
        f.write_text("content")

    start = time.time()
    service._index_documents_batched([str(f) for f in files])
    elapsed = time.time() - start

    # Serial would be >= n_files * sleep (1.60s). The parallel path pays a
    # fixed thread-pool startup cost (ThreadPoolExecutor spawns workers
    # serially, ~25-40ms each on Windows), so the per-file sleep is
    # deliberately large enough that real parallel speedup dominates that
    # overhead - the assertion then measures sublinearity, not scheduler jitter.
    assert elapsed < n_files * sleep * 0.75
