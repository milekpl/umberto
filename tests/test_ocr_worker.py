"""Tests for subprocess-isolated OCR (ocr_worker.IsolatedOcrService).

The whole point is crash containment: a native pdfium crash on a malformed
PDF must fail ONLY that file and leave the indexer alive. Two layers are
covered:

* deterministic unit tests with fake processes/queues (crash detection,
  restart, engine-load fallback, env escape hatch, caching, drop-in API), and
* one real-subprocess test that drives a worker which ``os._exit``s on a
  "CRASH" path (a faithful native-crash simulation) and asserts the supervisor
  skips that file and keeps serving the next one.

The real Pleias-OCR engine is never loaded here (no model, no numpy in the
child); the worker loop is exercised with a patched OcrService.
"""

from __future__ import annotations

import queue
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# Make the fake worker module importable by bare name (spawn child inherits
# sys.path, so it can pickle/import the target by reference).
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from src.services.ocr_service import OcrResult
from src.services.ocr_worker import (
    IsolatedOcrService,
    _LOAD_ERROR_ID,
    _worker_main,
    get_isolated_ocr,
    reset_isolated_ocr_cache,
)


# --------------------------------------------------------------------- fakes

class FakeProc:
    def __init__(self, alive=True):
        self._alive = alive
        self.terminated = False

    def is_alive(self):
        return self._alive

    def terminate(self):
        self.terminated = True
        self._alive = False

    def join(self, timeout=None):
        self._alive = False


class EmptyQueue:
    def get(self, timeout=None):
        raise queue.Empty

    def put(self, *a, **k):
        pass


class ListQueue:
    def __init__(self, items):
        self._items = list(items)

    def get(self, timeout=None):
        if not self._items:
            raise queue.Empty
        return self._items.pop(0)

    def put(self, *a, **k):
        self._items.append(a)


class FakeOcrSvc:
    """Stand-in for OcrService inside the worker-loop tests."""

    def __init__(self, result=None, raises=None):
        self._result = result or OcrResult(text="ok", success=True, pages_ocr=1)
        self._raises = raises
        self.loaded = False

    def _load_engine(self):
        self.loaded = True

    def ocr_file(self, path):
        if self._raises is not None:
            raise self._raises
        return self._result


# ------------------------------------------------------- worker loop (in-proc)

def test_worker_main_processes_request_and_shuts_down():
    req_q, res_q = queue.Queue(), queue.Queue()
    fake = FakeOcrSvc(result=OcrResult(text="page text", success=True, pages_ocr=2))
    req_q.put((7, "some.pdf"))
    req_q.put(None)  # shutdown sentinel after the request
    with patch("src.services.ocr_worker.OcrService", return_value=fake):
        _worker_main(req_q, res_q, {"dpi": 200})
    assert fake.loaded is True  # engine preloaded once
    req_id, path, res = res_q.get_nowait()
    assert (req_id, path) == (7, "some.pdf")
    assert res.success and res.text == "page text"
    assert res_q.empty()


def test_worker_main_converts_python_exception_to_error_result():
    req_q, res_q = queue.Queue(), queue.Queue()
    fake = FakeOcrSvc(raises=RuntimeError("boom"))
    req_q.put((1, "bad.pdf"))
    req_q.put(None)
    with patch("src.services.ocr_worker.OcrService", return_value=fake):
        _worker_main(req_q, res_q, {})
    _id, path, res = res_q.get_nowait()
    assert res.success is False
    assert "boom" in res.error


def test_worker_main_reports_engine_load_error():
    req_q, res_q = queue.Queue(), queue.Queue()
    with patch(
        "src.services.ocr_worker.OcrService",
        side_effect=RuntimeError("model missing"),
    ):
        _worker_main(req_q, res_q, {})
    req_id, path, res = res_q.get_nowait()
    assert req_id == _LOAD_ERROR_ID
    assert res.success is False and "model missing" in res.error


# ------------------------------------------------- supervisor crash detection

def test_await_result_detects_native_crash():
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=False)      # worker died mid-file
    svc._result_q = EmptyQueue()           # no result ever arrives
    res = svc._await_result(req_id=1, path="corrupt.pdf")
    assert res.success is False
    assert res.metadata.get("ocr_crash") is True
    assert "crashed" in res.error
    assert svc._proc is None               # worker torn down for respawn


def test_await_result_returns_worker_result():
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=True)
    svc._result_q = ListQueue([(1, "a.pdf", OcrResult(text="good", success=True))])
    res = svc._await_result(req_id=1, path="a.pdf")
    assert res.success and res.text == "good"
    assert svc._proc is not None           # healthy worker stays up


def test_await_result_load_error_falls_back_in_process():
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=True)
    svc._result_q = ListQueue([(_LOAD_ERROR_ID, None, OcrResult(error="no model"))])
    calls = {}

    class _Fallback:
        def ocr_file(self, path):
            calls["path"] = path
            return OcrResult(text="in-process", success=True)

    svc._get_fallback = lambda: _Fallback()
    res = svc._await_result(req_id=1, path="a.pdf")
    assert calls.get("path") == "a.pdf"
    assert res.text == "in-process"
    assert svc._worker_broken is True      # don't keep respawning a broken worker


def test_await_result_times_out_hung_worker(monkeypatch):
    # A worker that stays ALIVE but never returns (a huge/pathological PDF
    # spinning inside pdfium) must not block the indexer forever: the
    # wall-clock backstop kills it and skips the file, exactly like a crash.
    # This is the 196 MB DSM case — the pre-fix code polled it indefinitely.
    monkeypatch.setenv("UMBERTO_OCR_FILE_TIMEOUT", "1")
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=True)       # alive but unresponsive
    svc._result_q = EmptyQueue()           # no result ever arrives
    res = svc._await_result(req_id=1, path="huge.pdf")
    assert res.success is False
    assert res.metadata.get("ocr_timeout") is True
    assert "timed out" in res.error
    assert svc._proc is None               # worker torn down for respawn


def test_await_result_timeout_zero_disables_backstop(monkeypatch):
    # UMBERTO_OCR_FILE_TIMEOUT=0 -> deadline None -> no backstop; a result
    # that arrives is still returned (the escape hatch for very large scans).
    monkeypatch.setenv("UMBERTO_OCR_FILE_TIMEOUT", "0")
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=True)
    svc._result_q = ListQueue([(1, "a.pdf", OcrResult(text="ok", success=True))])
    res = svc._await_result(req_id=1, path="a.pdf")
    assert res.success and res.text == "ok"
    assert svc._proc is not None


def test_ocr_file_locked_infra_failure_uses_fallback(monkeypatch):
    svc = IsolatedOcrService()
    calls = {}

    class _Fallback:
        def ocr_file(self, path):
            calls["path"] = path
            return OcrResult(text="fb", success=True)

    svc._get_fallback = lambda: _Fallback()

    # The real _start_worker catches infra errors and returns False; simulate
    # that so _ensure_worker -> False -> _ocr_file_locked takes the fallback.
    monkeypatch.setattr(IsolatedOcrService, "_start_worker", lambda self: False)
    res = svc.ocr_file("x.pdf")
    assert calls.get("path") == "x.pdf"
    assert res.text == "fb"


# ------------------------------------------------------------- env escape hach

def test_env_disable_skips_worker(monkeypatch):
    monkeypatch.setenv("UMBERTO_OCR_ISOLATE", "0")
    svc = IsolatedOcrService()
    calls = {}

    class _Spy:
        def ocr_file(self, path):
            calls["path"] = path
            return OcrResult(text="inproc", success=True)

    svc._get_fallback = lambda: _Spy()
    res = svc.ocr_file("a.pdf")
    assert calls.get("path") == "a.pdf"
    assert res.text == "inproc"
    assert svc._proc is None               # no worker process was spawned


# ------------------------------------------------------------- drop-in + cache

def test_dropin_interface_and_disabled():
    svc = IsolatedOcrService(dpi=150, max_pages=100, enabled=False)
    assert (svc.dpi, svc.max_pages, svc.enabled) == (150, 100, False)
    assert callable(svc.ocr_file)
    assert IsolatedOcrService.is_ocr_candidate("no text layer", ".pdf") is True
    assert IsolatedOcrService.is_ocr_candidate(None, ".pdf") is False
    res = svc.ocr_file("a.pdf")            # disabled -> no spawn, error result
    assert res.success is False


def test_get_isolated_ocr_cached_by_dpi_maxpages():
    reset_isolated_ocr_cache()
    try:
        a = get_isolated_ocr(200, 600)
        b = get_isolated_ocr(200, 600)
        c = get_isolated_ocr(300, 600)
        assert a is b
        assert c is not a
    finally:
        reset_isolated_ocr_cache()


# --------------------------------------------- real subprocess crash isolation

def test_real_subprocess_crash_is_skipped_and_worker_respawns():
    """A worker that os._exit()s on a 'CRASH' path must fail only that file."""
    import fake_ocr_worker_mod

    svc = IsolatedOcrService(worker_target=fake_ocr_worker_mod.crashing_worker_main)
    try:
        r_crash = svc.ocr_file("C:/zotero/CRASH/bad.pdf")
        assert r_crash.success is False
        assert r_crash.metadata.get("ocr_crash") is True

        # The indexer is still alive: the next file is OCR'd by a respawned worker.
        r_ok = svc.ocr_file("C:/zotero/good.pdf")
        assert r_ok.success is True
        assert "fake ocr" in r_ok.text
    finally:
        svc.shutdown()