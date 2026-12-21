"""Tests for the OCR fallback service (Pleias-OCR on scanned PDFs/DJVUs).

The engine itself (28M-param ONNX model) is NOT loaded in unit tests —
``_load_engine`` is monkeypatched. One real-engine test runs only when the
model bundle is present in the HF cache.
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.services.ocr_service import OcrResult, OcrService

HF_BUNDLE_GLOB = str(
    Path.home()
    / ".cache/huggingface/hub/models--PleIAs--Pleias-OCR/snapshots/*/pleias_ocr"
)
# Machine-local scanned-DJVU fixture for the OCR title-page test (not committed).
# Set UMBERTO_TEST_DJVU_OCR to a real .djvu whose title page names the author and
# publisher; the real-engine test is skipped when unset/absent.
REAL_DJVU = os.environ.get("UMBERTO_TEST_DJVU_OCR") or "<not-set>"


class FakeEngine:
    """Records calls; returns deterministic markdown."""

    def __init__(self):
        self.calls = []

    def predict_image(self, img, page_id="page", include_furniture=False, **kw):
        self.calls.append({"page_id": page_id, "furniture": include_furniture})
        n = len(self.calls)
        return {"markdown": f"text of page {n}", "json": {"elements": []}}


def make_service(**kw):
    return OcrService(**kw)


# ---------------------------------------------------------------- trigger


def test_candidate_djvu_no_text_layer():
    err = "DJVU has no text layer (161 pages are images; OCR required)"
    assert OcrService.is_ocr_candidate(err, ".djvu") is True


def test_candidate_no_content_extracted():
    assert OcrService.is_ocr_candidate("No content extracted", ".pdf") is True


def test_candidate_too_large_only_for_image_formats():
    err = "File too large: 162.0 MB exceeds the 100 MB limit"
    assert OcrService.is_ocr_candidate(err, ".pdf") is True
    assert OcrService.is_ocr_candidate(err, ".djvu") is True
    assert OcrService.is_ocr_candidate(err, ".docx") is False


def test_not_candidate_corrupt_or_stub():
    assert (
        OcrService.is_ocr_candidate(
            "Failed to open PDF: Invalid PDF header: expected '%PDF-', "
            "found 'File is empty (0 bytes)'",
            ".pdf",
        )
        is False
    )
    assert (
        OcrService.is_ocr_candidate("Failed to open PDF: Invalid cross-reference table", ".pdf")
        is False
    )


def test_not_candidate_empty_error():
    assert OcrService.is_ocr_candidate(None) is False
    assert OcrService.is_ocr_candidate("") is False


# ---------------------------------------------------------------- dispatch


def test_ocr_file_pdf_dispatch_joins_pages_and_caps():
    svc = make_service(dpi=150, max_pages=3)
    engine = FakeEngine()
    pages = [np.zeros((8, 8), dtype=np.uint8) for _ in range(5)]
    with patch.object(svc, "_load_engine", return_value=engine), patch.object(
        svc, "_render_pdf_pages", return_value=iter(pages)
    ):
        res = svc.ocr_file(r"C:\x\book.pdf")
    assert res.success is True
    assert res.text == "text of page 1\n\ntext of page 2\n\ntext of page 3"
    assert res.pages_ocr == 3
    assert res.metadata["ocr"] is True
    assert res.metadata["ocr_pages"] == 3
    # furniture must be ON (title-page author/publisher live in header blocks)
    assert all(c["furniture"] is True for c in engine.calls)


def test_ocr_file_djvu_dispatch():
    svc = make_service()
    engine = FakeEngine()
    pages = [np.zeros((8, 8), dtype=np.uint8)]
    with patch.object(svc, "_load_engine", return_value=engine), patch.object(
        svc, "_render_djvu_pages", return_value=iter(pages)
    ):
        res = svc.ocr_file(r"C:\x\scan.djvu")
    assert res.success is True
    assert res.metadata["format"] == "djvu"


def test_ocr_file_rejects_other_formats():
    svc = make_service()
    res = svc.ocr_file(r"C:\x\book.docx")
    assert res.success is False
    assert "unsupported" in (res.error or "").lower()


def test_ocr_file_engine_unavailable():
    svc = make_service()
    with patch.object(svc, "_load_engine", side_effect=RuntimeError("no model")):
        res = svc.ocr_file(r"C:\x\scan.pdf")
    assert res.success is False
    assert "unavailable" in (res.error or "").lower()


def test_ocr_file_render_failure_is_captured():
    svc = make_service()
    engine = FakeEngine()

    def boom(_path):
        raise OSError("corrupt file")

    with patch.object(svc, "_load_engine", return_value=engine), patch.object(
        svc, "_render_pdf_pages", side_effect=boom
    ):
        res = svc.ocr_file(r"C:\x\scan.pdf")
    assert res.success is False
    assert "corrupt file" in (res.error or "")


# ---------------------------------------------------------------- renderers


@pytest.mark.slow  # real pdfium rendering

def test_render_pdf_pages_uses_pdfium_grayscale():
    svc = make_service(dpi=72)

    class FakeBitmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (10, 20), "white")

    class FakePage:
        def render(self, scale):
            assert scale == 1.0
            return FakeBitmap()

    class FakePdf:
        def __init__(self, path):
            self.n = 2

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return FakePage()

        def close(self):
            pass

    with patch("pypdfium2.PdfDocument", FakePdf):
        arrs = list(svc._render_pdf_pages(r"C:\x\scan.pdf"))
    assert len(arrs) == 2
    assert arrs[0].shape == (20, 10)  # grayscale (H, W)
    assert arrs[0].dtype == np.uint8


def test_render_pdf_pages_skips_unrenderable_pages():
    """A page pdfium cannot load must not abort the whole document.

    DSM-5 (195 MB, 955 pages) has several pages that raise
    PdfiumError('Failed to load page.'); the old code let that abort the
    entire OCR run and lose all 951 good pages. _render_pdf_pages must
    skip the bad page and keep yielding the rest.
    """
    import pypdfium2 as pdfium

    svc = make_service(dpi=72)

    class FakeBitmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (10, 20), "white")

    class FakePage:
        def __init__(self, idx):
            self.idx = idx

        def render(self, scale):
            if self.idx == 1:
                raise pdfium.PdfiumError("Failed to load page.")
            return FakeBitmap()

    class FakePdf:
        def __init__(self, path):
            self.n = 4

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return FakePage(i)

        def close(self):
            pass

    with patch("pypdfium2.PdfDocument", FakePdf):
        arrs = list(svc._render_pdf_pages(r"C:\x\dsm.pdf"))
    # pages 0, 2, 3 render; page 1 is skipped -> 3 arrays, no exception
    assert len(arrs) == 3


def test_ocr_file_resilient_to_unrenderable_page():
    """End-to-end: a bad page is skipped, the rest are OCR'd, ocr_file
    succeeds (DSM-5 scenario: 955-page scan, a few corrupt pages)."""
    import pypdfium2 as pdfium

    svc = make_service(dpi=72, max_pages=10)
    engine = FakeEngine()

    class FakeBitmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (10, 20), "white")

    class FakePage:
        def __init__(self, idx):
            self.idx = idx

        def render(self, scale):
            if self.idx == 1:
                raise pdfium.PdfiumError("Failed to load page.")
            return FakeBitmap()

    class FakePdf:
        def __init__(self, path):
            self.n = 4

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return FakePage(i)

        def close(self):
            pass

    with patch("pypdfium2.PdfDocument", FakePdf), patch.object(
        svc, "_load_engine", return_value=engine
    ):
        res = svc.ocr_file(r"C:\x\dsm.pdf")
    assert res.success is True
    # 3 good pages OCR'd (page 1 skipped)
    assert res.pages_ocr == 3
    assert len(engine.calls) == 3


def test_render_pdf_pages_serializes_pdfium_native_calls():
    """pdfium native calls must not overlap across threads.

    WER 2026-12-18: the overnight index run died with c0000409
    (stack-cookie fastfail) inside pdfium.dll while 4 extraction threads
    rendered concurrently. _render_pdf_pages must serialize every native
    section (open/len/render/close) behind a module-level lock.
    """
    import threading
    import time

    svc = make_service(dpi=72)
    events = []
    ev_lock = threading.Lock()

    def record(kind):
        with ev_lock:
            events.append(kind)

    class FakeBitmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (10, 20), "white")

    class FakePage:
        def render(self, scale):
            record("native_begin")
            time.sleep(0.05)  # widen the race window if the lock is missing
            record("native_end")
            return FakeBitmap()

    class FakePdf:
        def __init__(self, path):
            record("native_begin")
            time.sleep(0.05)
            record("native_end")
            self.n = 2

        def __len__(self):
            record("native_begin")
            time.sleep(0.01)
            record("native_end")
            return self.n

        def __getitem__(self, i):
            return FakePage()

        def close(self):
            record("native_begin")
            time.sleep(0.01)
            record("native_end")

    with patch("pypdfium2.PdfDocument", FakePdf):
        threads = [
            threading.Thread(target=lambda p=p: list(svc._render_pdf_pages(p)))
            for p in ("a.pdf", "b.pdf", "c.pdf")
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        assert all(not t.is_alive() for t in threads)

    depth = 0
    for kind in events:
        if kind == "native_begin":
            depth += 1
            assert depth == 1, f"overlapping pdfium native calls: {events}"
        else:
            depth -= 1
            assert depth >= 0
    assert depth == 0
    # 3 docs x (open + len + 2 renders + close) = 15 native sections
    assert events.count("native_begin") == 15


def test_render_pdf_pages_closes_on_early_abandonment():
    """Abandoning the generator mid-iteration must still close the document
    (no leaked pdfium handle, no deadlock on the module lock)."""
    svc = make_service(dpi=72)
    closed = []

    class FakeBitmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (4, 4), "white")

    class FakePage:
        def render(self, scale):
            return FakeBitmap()

    class FakePdf:
        def __init__(self, path):
            pass

        def __len__(self):
            return 5

        def __getitem__(self, i):
            return FakePage()

        def close(self):
            closed.append(True)

    with patch("pypdfium2.PdfDocument", FakePdf):
        gen = svc._render_pdf_pages("big.pdf")
        next(gen)
        gen.close()  # simulate abandonment
    assert closed == [True]


def test_get_ocr_service_returns_cached_instance():
    """get_ocr_service must cache per (dpi, max_pages): engine construction
    (ONNX session) takes seconds and was repeated per scanned PDF
    (330 engine loads / 324 files in the 2026-12-18 rescue run)."""
    from src.services.ocr_service import get_ocr_service, reset_ocr_service_cache

    reset_ocr_service_cache()
    try:
        a = get_ocr_service()
        b = get_ocr_service()
        assert a is b
        c = get_ocr_service(dpi=300)
        assert c is not a
        assert get_ocr_service(dpi=300) is c
    finally:
        reset_ocr_service_cache()


def test_rescue_scanned_reuses_shared_ocr_service(tmp_path):
    """PDFExtractor._rescue_scanned must go through the shared isolated-OCR
    cache (get_isolated_ocr), not construct a fresh service/worker per file
    (which would reload the OCR engine and respawn the worker per scanned PDF).
    """
    from src.services import ocr_worker as ocr_worker_mod
    from src.services.document_extractor import PDFExtractor
    from src.services.ocr_service import OcrResult
    from src.services.ocr_worker import reset_isolated_ocr_cache

    calls = []
    real_get = ocr_worker_mod.get_isolated_ocr

    def spy(*args, **kwargs):
        svc = real_get(*args, **kwargs)
        calls.append(svc)
        return svc

    ok = OcrResult(text="x" * 300, pages_ocr=1, success=True)
    pdf = tmp_path / "scan.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    reset_isolated_ocr_cache()
    try:
        with patch.object(ocr_worker_mod, "get_isolated_ocr", spy), \
                patch.object(ocr_worker_mod.IsolatedOcrService, "ocr_file",
                             return_value=ok):
            ex = PDFExtractor()
            r1 = ex._rescue_scanned(str(pdf), 3)
            r2 = ex._rescue_scanned(str(pdf), 3)
    finally:
        reset_isolated_ocr_cache()
    assert r1 is not None and r1.success
    assert r2 is not None and r2.success
    assert len(calls) == 2
    assert calls[0] is calls[1], (
        "per-file construction reloaded the OCR engine / respawned the worker"
    )


def test_render_djvu_pages_uses_djvu_rs():
    import djvu_rs

    svc = make_service(dpi=100)

    class FakePixmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("L", (30, 40))

    class FakePage:
        def render(self, dpi):
            assert dpi == 100
            return FakePixmap()

    class FakeDoc:
        def page_count(self):
            return 1

        def page(self, i):
            return FakePage()

    with patch.object(djvu_rs.Document, "open", return_value=FakeDoc()):
        arrs = list(svc._render_djvu_pages(r"C:\x\scan.djvu"))
    assert len(arrs) == 1
    assert arrs[0].shape == (40, 30)


def test_render_djvu_pages_skips_unrenderable_pages():
    """Mirror of the PDF resilience test: a single DJVU page that fails
    to render must not abort the whole document."""
    import djvu_rs

    svc = make_service(dpi=72, max_pages=10)

    class FakePixmap:
        def to_pil(self):
            from PIL import Image

            return Image.new("RGB", (10, 20), "white")

    class FakePage:
        def __init__(self, idx):
            self.idx = idx

        def render(self, dpi):
            if self.idx == 1:
                raise RuntimeError("corrupt djvu page")
            return FakePixmap()

    class FakeDoc:
        def page_count(self):
            return 4

        def page(self, i):
            return FakePage(i)

    with patch.object(djvu_rs.Document, "open", return_value=FakeDoc()):
        arrs = list(svc._render_djvu_pages(r"C:\x\scan.djvu"))
    # pages 0, 2, 3 render; page 1 is skipped -> 3 arrays, no exception
    assert len(arrs) == 3


# ---------------------------------------------------------------- real engine


@pytest.mark.skipif(not Path(REAL_DJVU).exists(), reason="sample DJVU not present")
@pytest.mark.slow  # real DJVu rendering

def test_real_djvu_title_page_furniture():
    """End-to-end on a real scanned page, in a SUBPROCESS.

    onnxruntime crashes the host process (access violation) when loaded
    under pytest on this box; it works fine standalone. The subprocess
    keeps the native crash isolated and the suite green.
    """
    import glob
    import subprocess

    bundles = sorted(glob.glob(HF_BUNDLE_GLOB))
    if not bundles:
        pytest.skip("Pleias-OCR bundle not downloaded")
    bundle_root = bundles[0].replace("\\", "/").rsplit("/pleias_ocr", 1)[0]
    script = (
        "import sys; sys.path.insert(0, {repo!r});\n"
        "from src.services.ocr_service import OcrService;\n"
        "svc = OcrService(model_dir={bundle!r}, max_pages=1);\n"
        "res = svc.ocr_file({path!r});\n"
        "print('OK' if res.success else 'FAIL:' + str(res.error));\n"
        "print(res.text[:400])\n"
    ).format(repo=str(REPO_ROOT), bundle=bundle_root, path=REAL_DJVU)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=600, cwd=str(REPO_ROOT),
    )
    out = proc.stdout
    assert proc.returncode == 0, f"subprocess crashed: {proc.stderr[-800:]}"
    assert out.startswith("OK"), out
    assert "GROBLER" in out.upper()  # author line = header furniture
    assert "AUREUS" in out.upper()  # publisher line = footer furniture

# ------------------------------------------------- concurrent engine load


class TestConcurrentEngineLoad:
    """Regression: 8 extraction threads sharing one OcrService used to
    race in ``_load_engine`` — each saw ``_engine is None`` and built its
    own PleiasOCR/ONNX Runtime session. On this box concurrent ORT session
    construction crashes the host process (0xc000001d, silent native exit;
    observed during the 2026-12-18 pilot re-index of scanned Zotero PDFs).

    The engine must be constructed exactly once, and inference on the
    shared engine must not run concurrently (the pleias_ocr wrapper is not
    thread-safe and ORT would oversubscribe the CPU 8x).
    """

    @staticmethod
    def _make_fake_bundle(tmp_path):
        pkg = tmp_path / "pleias_ocr"
        pkg.mkdir()
        (pkg / "__init__.py").write_text(
            "import threading, time\n"
            "CONSTRUCTIONS = []\n"
            "ACTIVE = {'n': 0, 'max': 0}\n"
            "_LOCK = threading.Lock()\n"
            "class PleiasOCR:\n"
            "    def __init__(self, bundle, **kw):\n"
            "        CONSTRUCTIONS.append(threading.current_thread().name)\n"
            "        time.sleep(0.05)  # widen the race window\n"
            "    def predict_image(self, img, page_id='page', include_furniture=False, **kw):\n"
            "        with _LOCK:\n"
            "            ACTIVE['n'] += 1\n"
            "            ACTIVE['max'] = max(ACTIVE['max'], ACTIVE['n'])\n"
            "        time.sleep(0.05)\n"
            "        with _LOCK:\n"
            "            ACTIVE['n'] -= 1\n"
            "        return {'markdown': 'fake page text', 'json': {'elements': []}}\n",
            encoding="utf-8",
        )
        return str(tmp_path)

    def test_engine_built_once_and_inference_serialized(self, tmp_path, monkeypatch):
        import threading

        bundle = self._make_fake_bundle(tmp_path)
        monkeypatch.setattr(OcrService, "_resolve_bundle", lambda self: bundle)
        monkeypatch.delitem(sys.modules, "pleias_ocr", raising=False)

        svc = OcrService()
        pages = [np.zeros((8, 8), dtype=np.uint8)]
        monkeypatch.setattr(
            svc, "_render_pdf_pages", lambda path: iter(pages)
        )

        results = []
        errors = []

        def worker(i):
            try:
                results.append(svc.ocr_file("fake.pdf"))
            except Exception as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        assert not errors, f"ocr_file raised: {errors}"
        assert len(results) == 8
        assert all(r.success for r in results), [r.error for r in results]

        fake = sys.modules["pleias_ocr"]
        assert len(fake.CONSTRUCTIONS) == 1, (
            f"engine constructed {len(fake.CONSTRUCTIONS)}x concurrently: "
            f"{fake.CONSTRUCTIONS}"
        )
        assert fake.ACTIVE["max"] == 1, (
            f"predict_image ran {fake.ACTIVE['max']}x concurrently"
        )
        # cleanup so other tests don't see the fake package
        sys.modules.pop("pleias_ocr", None)
        while bundle.replace("\\", "/") in [p.replace("\\", "/") for p in sys.path]:
            sys.path.remove(next(p for p in sys.path if p.replace("\\", "/") == bundle.replace("\\", "/")))


def test_ocr_fallback_gates_non_ocr_formats():
    """Regression (2026-12-20): .html Zotero web-captures were sent to OCR
    whenever extraction came back empty ("no content extracted" is a trigger
    substring that ignores the extension), and ocr_file rejected them —
    wasting an isolated-worker spawn + engine round-trip per file (~110 such
    files in one re-index pass). The fallback must gate on OCR_ONLY_EXTS
    before ever calling OCR."""
    from src.services.index_service import UnifiedIndexService
    from src.services.ocr_service import OcrResult

    calls = []

    class SpyOcr:
        enabled = True

        def ocr_file(self, path):
            calls.append(path)
            return OcrResult(text="x" * 300, success=True)

    class EmptyExtracted:
        text = ""
        error = "no content extracted"  # trigger substring -> candidate pre-fix

    svc = UnifiedIndexService.__new__(UnifiedIndexService)  # skip heavy __init__
    svc.ocr = SpyOcr()

    # .html with a triggering error + force (the thin path): the ext gate must
    # stop OCR from ever being attempted.
    res = UnifiedIndexService._ocr_fallback(
        svc, EmptyExtracted(), r"C:\z\S0167876011.html", force=True
    )
    assert res is None
    assert calls == [], f"OCR must not be attempted for .html, got {calls}"

    # sanity: a .pdf with the same trigger error IS attempted (gate is ext-only)
    res2 = UnifiedIndexService._ocr_fallback(svc, EmptyExtracted(), r"C:\z\scan.pdf")
    assert calls == [r"C:\z\scan.pdf"]
    assert res2 is not None and res2.success
