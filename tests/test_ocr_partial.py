"""Tests for (b) incremental per-page OCR persistence — crash resilience.

A huge/malformed scan that crashes or times out mid-OCR used to lose every
page already recognized. ``ocr_file`` now appends each recognized page to a
deterministic scratch log (``OCR_PARTIAL_DIR``) and the supervisor reads it
back when the worker dies, so partial progress survives. These tests cover:

- the partial helpers (``ocr_partial_path`` / ``read_partial_ocr`` /
  ``_open_partial`` / ``_append_partial`` / ``_close_partial``);
- ``OcrService.ocr_file``: deletes the partial on success, recovers it (partial
  success) when rendering/inference fails mid-document, and still works when
  the scratch dir is unwritable (best-effort);
- ``IsolatedOcrService._await_result``: recovers the partial on native crash
  and on timeout, and still fails cleanly when there is no partial.
"""

import queue
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.services import ocr_service as ocr_svc
from src.services.ocr_service import (
    OcrService,
    ocr_partial_path,
    read_partial_ocr,
    _open_partial,
    _append_partial,
    _close_partial,
)
from src.services.ocr_worker import IsolatedOcrService


# --------------------------------------------------------------------- fakes

class FakeEngine:
    """Returns deterministic markdown, one call per rendered page."""

    def __init__(self):
        self.calls = []

    def predict_image(self, img, page_id="page", include_furniture=False, **kw):
        self.calls.append(page_id)
        return {"markdown": f"text of page {len(self.calls)}", "json": {"elements": []}}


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


@pytest.fixture
def partial_dir(tmp_path, monkeypatch):
    """Redirect the partial-OCR scratch dir at a temp location."""
    d = tmp_path / "ocr_partial"
    monkeypatch.setattr(ocr_svc, "OCR_PARTIAL_DIR", d)
    return d


def _seed_partial(path_str, pages):
    """Write a partial log for ``path_str`` holding the given page markdowns."""
    pp = ocr_partial_path(path_str)
    f = _open_partial(pp)
    for i, md in enumerate(pages):
        _append_partial(f, i, md)
    _close_partial(f, pp, unlink=False)
    return pp


# ------------------------------------------------------- partial helpers

def test_ocr_partial_path_deterministic_and_scoped(partial_dir):
    p1 = ocr_partial_path(r"C:\x\book.pdf")
    p2 = ocr_partial_path(r"C:\x\book.pdf")
    assert p1 == p2                       # deterministic per source file
    assert p1.parent == partial_dir       # scoped to the scratch dir
    assert p1.suffix == ".jsonl"
    assert ocr_partial_path(r"C:\x\other.pdf") != p1


def test_read_partial_joins_in_order_and_skips_malformed(partial_dir):
    pp = _seed_partial(r"C:\x\b.pdf", ["alpha", "beta"])
    text, n = read_partial_ocr(pp)
    assert n == 2
    assert text == "alpha\n\nbeta"
    with open(pp, "a", encoding="utf-8") as f:   # corrupt + blank lines
        f.write("{bad json}\n")
        f.write("\n")
    text2, n2 = read_partial_ocr(pp)
    assert (n2, text2) == (2, "alpha\n\nbeta")   # malformed skipped


def test_read_partial_missing_returns_empty(partial_dir):
    assert read_partial_ocr(ocr_partial_path(r"C:\x\none.pdf")) == ("", 0)


def test_close_partial_unlink_removes_file(partial_dir):
    pp = _seed_partial(r"C:\x\b.pdf", ["x"])
    assert pp.exists()
    _close_partial(None, pp, unlink=True)   # f=None -> skip close, just unlink
    assert not pp.exists()


# ------------------------------------------------ ocr_file partial behavior

def test_ocr_file_success_consumes_partial(partial_dir):
    svc = OcrService()
    engine = FakeEngine()
    pages = [np.zeros((8, 8), dtype=np.uint8) for _ in range(3)]
    with patch.object(svc, "_load_engine", return_value=engine), \
         patch.object(svc, "_render_pdf_pages", return_value=iter(pages)):
        res = svc.ocr_file(r"C:\x\book.pdf")
    assert res.success and res.pages_ocr == 3
    assert not res.metadata.get("ocr_partial")
    assert not ocr_partial_path(r"C:\x\book.pdf").exists()   # consumed on success


def test_ocr_file_recovers_partial_on_mid_document_failure(partial_dir):
    svc = OcrService()
    engine = FakeEngine()

    def gen(_path):
        yield np.zeros((8, 8), dtype=np.uint8)   # page 1 recognized
        yield np.zeros((8, 8), dtype=np.uint8)   # page 2 recognized
        raise RuntimeError("simulated native crash mid-OCR")

    with patch.object(svc, "_load_engine", return_value=engine), \
         patch.object(svc, "_render_pdf_pages", side_effect=gen):
        res = svc.ocr_file(r"C:\x\huge.pdf")
    assert res.success is True
    assert res.metadata.get("ocr_partial") is True
    assert res.pages_ocr == 2
    assert "text of page 1" in res.text and "text of page 2" in res.text
    assert "simulated native crash" in res.metadata.get("ocr_error", "")


def test_ocr_file_failure_without_partial_is_error(partial_dir):
    svc = OcrService()
    engine = FakeEngine()

    def boom(_path):
        raise OSError("corrupt file")     # fails before any page is recognized

    with patch.object(svc, "_load_engine", return_value=engine), \
         patch.object(svc, "_render_pdf_pages", side_effect=boom):
        res = svc.ocr_file(r"C:\x\bad.pdf")
    assert res.success is False
    assert res.metadata.get("ocr_partial") is not True


def test_ocr_file_works_when_partial_dir_unwritable(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("x")               # a FILE where the dir should be
    monkeypatch.setattr(ocr_svc, "OCR_PARTIAL_DIR", blocker / "sub")
    svc = OcrService()
    engine = FakeEngine()
    pages = [np.zeros((8, 8), dtype=np.uint8)]
    with patch.object(svc, "_load_engine", return_value=engine), \
         patch.object(svc, "_render_pdf_pages", return_value=iter(pages)):
        res = svc.ocr_file(r"C:\x\book.pdf")
    assert res.success and res.pages_ocr == 1   # persistence is best-effort


# ------------------------------------------- _await_result partial recovery

def test_await_result_crash_recovers_partial(partial_dir):
    _seed_partial("corrupt.pdf", ["salvaged one", "salvaged two"])
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=False)     # worker died natively on this file
    svc._result_q = EmptyQueue()
    res = svc._await_result(req_id=1, path="corrupt.pdf")
    assert res.success is True
    assert res.metadata.get("ocr_partial") is True
    assert res.metadata.get("ocr_crash") is True
    assert res.pages_ocr == 2
    assert "salvaged one" in res.text


def test_await_result_timeout_recovers_partial(partial_dir, monkeypatch):
    monkeypatch.setenv("UMBERTO_OCR_FILE_TIMEOUT", "1")
    _seed_partial("huge.pdf", ["page before timeout"])
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=True)      # alive but unresponsive (hung)
    svc._result_q = EmptyQueue()
    res = svc._await_result(req_id=1, path="huge.pdf")
    assert res.success is True
    assert res.metadata.get("ocr_partial") is True
    assert res.metadata.get("ocr_timeout") is True
    assert "page before timeout" in res.text


def test_await_result_crash_without_partial_is_failure(partial_dir):
    svc = IsolatedOcrService()
    svc._proc = FakeProc(alive=False)
    svc._result_q = EmptyQueue()
    res = svc._await_result(req_id=1, path="nothing.pdf")
    assert res.success is False           # no partial -> unchanged failure path
    assert res.metadata.get("ocr_crash") is True