"""Regression: scanned PDFs with a messy pre-OCR text layer (JSTOR class)
must not produce interleaved / stray-fragment text.

Real-world bug (Chemero 2000, Philosophy of Science 67 — JSTOR scan):
pdf_oxide emitted JSTOR OCR's stray fragment lines as standalone lines,
splitting "To whatever extent real animals are like his robots" into
"extent real / tions of the environment. To whatever animals are like his".
23 of 24 pages were corrupted. Fixture is the actual PDF (skipped when
absent, e.g. on fresh clones).

Convention from test_ocr_service.py: onnxruntime must NOT be imported
in-process (native access violation under pytest+Qt); real-engine checks
run in a subprocess.
"""
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "chemero_2000_jstor_scan.pdf"

CORRECT_SENTENCE = "To whatever extent real animals are like his robots"
CORRUPT_ARTIFACT = "extent real tions"

requires_fixture = pytest.mark.skipif(
    not FIXTURE.exists(), reason="Chemero JSTOR-scan fixture not present"
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _minimal_native_pdf(lines):
    """Build a tiny valid PDF with a text-only page (no images)."""
    content = ["BT /F1 12 Tf 72 720 Td 14 TL"]
    for ln in lines:
        content.append(f"({ln}) Tj T*")
    content.append("ET")
    stream = "\n".join(content).encode("latin-1")
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n").encode()
    return bytes(out)


def test_scan_detector_and_native_fast_path(tmp_path):
    """Detector fires on the JSTOR scan; born-digital PDFs keep pdf_oxide."""
    from src.services.document_extractor import PDFExtractor, pdf_looks_scanned

    assert pdf_looks_scanned(str(FIXTURE)) or not FIXTURE.exists()

    native = tmp_path / "native.pdf"
    native.write_bytes(_minimal_native_pdf([
        "To whatever extent real animals are like his robots,",
        "the dynamical stance denies representations.",
    ]))
    assert not pdf_looks_scanned(str(native))

    result = PDFExtractor().extract(str(native))
    assert result.success, f"native extraction failed: {result.error}"
    assert "dynamical stance" in result.text
    assert result.metadata.get("extraction_method") is None


@requires_fixture
def test_scanned_routed_to_ocr_then_pdfplumber_fallback():
    """Wiring: scanned+layer doc goes to Pleias-OCR; if that fails,
    pdfplumber reconstructs the layer cleanly (no onnxruntime needed)."""
    from src.services import ocr_service as ocr_mod
    from src.services import ocr_worker as ocr_worker_mod
    from src.services.document_extractor import PDFExtractor

    class FakeOcrOk:
        def __init__(self, *a, **k):
            pass

        def ocr_file(self, path):
            return ocr_mod.OcrResult(
                text="Pleias fake output. " * 40,
                pages_ocr=24, success=True, metadata={"ocr": True},
            )

    with patch.object(ocr_worker_mod, "get_isolated_ocr", lambda *a, **k: FakeOcrOk()):
        r = PDFExtractor().extract(str(FIXTURE))
    assert r.success
    assert r.metadata.get("extraction_method") == "pleias_ocr"

    class FakeOcrDown:
        def __init__(self, *a, **k):
            pass

        def ocr_file(self, path):
            return ocr_mod.OcrResult(success=False, error="engine unavailable")

    with patch.object(ocr_worker_mod, "get_isolated_ocr", lambda *a, **k: FakeOcrDown()):
        r2 = PDFExtractor().extract(str(FIXTURE))
    assert r2.success
    assert r2.metadata.get("extraction_method") == "pdfplumber"
    flat = _flat(r2.text)
    assert CORRUPT_ARTIFACT not in flat, "pdfplumber fallback still mangled"
    assert CORRECT_SENTENCE in flat, "pdfplumber fallback lost the sentence"


@requires_fixture
def test_real_pleias_reextract_quality():
    """End-to-end quality gate with the real engine, in a subprocess
    (onnxruntime must not load in-process under pytest+Qt)."""
    bundle = sorted(
        (Path.home() / ".cache" / "huggingface" / "hub").glob(
            "models--PleIAs--Pleias-OCR*/snapshots/*/pleias_ocr")
    )
    if not bundle:
        pytest.skip("Pleias-OCR bundle not downloaded")

    script = (
        "import sys; sys.path.insert(0, {repo!r})\n"
        "from src.services.document_extractor import PDFExtractor\n"
        "r = PDFExtractor().extract({fixture!r})\n"
        "assert r.success, r.error\n"
        "assert r.metadata.get('extraction_method') == 'pleias_ocr', r.metadata\n"
        "flat = ' '.join(r.text.split())\n"
        "assert {artifact!r} not in flat, 'interleave artifact present'\n"
        "assert {correct!r} in flat, 'sentence mangled by re-OCR'\n"
        "print('OK', r.metadata.get('extraction_method'))\n"
    ).format(repo=str(REPO), fixture=str(FIXTURE),
             artifact=CORRUPT_ARTIFACT, correct=CORRECT_SENTENCE)

    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")
