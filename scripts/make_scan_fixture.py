"""Build the REDISTRIBUTABLE regression fixture for tests/test_pdf_scan_quality.py.

Why this fixture exists
-----------------------
The original fixture (chemero_2000_jstor_scan.pdf) was a real JSTOR scan of a
copyrighted 2000 paper — not redistributable, so it was pulled from the repo.
Real-world open scans do NOT reproduce the pathology: Internet Archive scans are
image-only (OCR kept in a sidecar .abbyy.gz) or carry clean ABBYY layers, and a
public-domain JSTOR scan (William James 1907) extracts byte-identically under
pdf_oxide and pdfplumber.  The "messy pre-OCR text layer that pdf_oxide mangles"
is specific to certain JSTOR/Springer OCR pipelines, so the only robust,
redistributable way to guard the regression is to SYNTHESIZE the layer.

Mechanism reproduced (verified empirically against pdf_oxide + pdfplumber)
--------------------------------------------------------------------------
A scanned page carries an OCR text layer made of MANY small text runs (one per
recognized word/fragment), exactly like real OCR output.  pdf_oxide assembles the
layer in content-stream order and drops the inter-run spaces, fusing words
("real animals" -> "realanimals", "To whatever" -> "Towhatever").  pdfplumber
reconstructs spatially from the run x-positions and restores the spaces, so the
rescue path yields the clean sentence.  Real Pleias re-OCR reads the rendered
page image (clean), independent of the mangled layer.  Hence:

    raw pdf_oxide  : mangled  (contains CORRUPT_ARTIFACT)
    pdfplumber     : clean    (contains CORRECT_SENTENCE, not the artifact)
    Pleias re-OCR  : clean    (contains CORRECT_SENTENCE, not the artifact)

That is precisely the Chemero-2000-class regression the test guards: a scanned
PDF whose pre-OCR layer must not be trusted verbatim; the rescue must fix it.

The text below is ORIGINAL prose authored for this fixture (embodied-cognition
register, matching the collection's topic area).  The committed PDF is freely
redistributable — no JSTOR / Chemero / third-party copyright.
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Fixture body text (original).  TARGET_SENTENCE must survive intact under the
# rescue paths (pdfplumber + real Pleias re-OCR).
# ---------------------------------------------------------------------------
BODY = [
    "An organism does not compute its way through the world; it acts,",
    "and the world answers back in ways no silent inner representation",
    "could capture. To whatever extent a mind is embodied, so too is",
    "the environment that carries its thinking forward, and no account",
    "of cognition that ignores the living body it animates is complete.",
]
TARGET_SENTENCE = "To whatever extent a mind is embodied"

# Page geometry (points) and raster size.  The raster is large enough that
# pdf_looks_scanned's 400_000-pixel threshold trips comfortably.
PAGE_W, PAGE_H = 612, 792
IMG_W, IMG_H = 1400, 1840
FONT_PX = 34              # rendered-text size on the raster (crisp for Pleias)
LINE_H_PX = 56

# Text-layer geometry (points).  Each body line is split into several runs
# (mimicking OCR word/fragment runs); runs advance by their width + one space so
# pdfplumber's spatial pass restores the spaces while pdf_oxide drops them.
FS = 11.0
ASC = FS * 0.75
CW = FS * 0.5             # Helvetica avg advance ~0.5em
LEFT = 54.0
LINE_TOP0 = 70.0
LINE_PITCH = 20.0
RUN_CHAR_BUDGET = 18      # emit a run roughly every this many characters


def _esc(s: str) -> str:
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _split_runs(line: str) -> list[str]:
    """Split a line into several runs at word boundaries (OCR-run mimicry)."""
    words = line.split()
    runs: list[str] = []
    cur = ""
    for w in words:
        cur = (cur + " " + w) if cur else w
        if len(cur) >= RUN_CHAR_BUDGET:
            runs.append(cur)
            cur = ""
    if cur:
        runs.append(cur)
    return runs


def _page_image() -> bytes:
    """Render the clean body text as the scanned page raster (what Pleias OCRs)."""
    img = Image.new("RGB", (IMG_W, IMG_H), "white")
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", FONT_PX)
    except OSError:
        font = ImageFont.load_default()
    y = 150
    for ln in BODY:
        d.text((90, y), ln, fill=(20, 20, 20), font=font)
        y += LINE_H_PX
    # Very light scan texture away from the text block so it reads as a scan but
    # stays trivially OCR-able.
    import random
    random.seed(20261221)
    for _ in range(2500):
        x = random.randint(0, IMG_W - 1)
        yy = random.randint(0, IMG_H - 1)
        if 120 < yy < 150 + LINE_H_PX * len(BODY) + 40 and 60 < x < IMG_W - 60:
            continue  # keep the text band clean
        g = random.randint(235, 255)
        d.point((x, yy), fill=(g, g, g))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _content_stream() -> str:
    """Draw the scan, then an INVISIBLE (Tr 3) multi-run OCR text layer.

    Tr 3 = "text render mode: invisible" — the layer is not painted (so the
    rendered page Pleias OCRs shows only the clean scan) but text extractors
    (pdf_oxide, pdfplumber) still read it.  This mirrors a real JSTOR scan.
    """
    ops = [
        f"q {PAGE_W} 0 0 {PAGE_H} 0 0 cm /Im0 Do Q",
        "3 Tr",  # invisible text render mode (OCR layer)
    ]
    for i, ln in enumerate(BODY):
        top = LINE_TOP0 + i * LINE_PITCH
        y_pdf = PAGE_H - top - ASC
        x = LEFT
        for run in _split_runs(ln):
            ops.append(
                f"BT /F1 {FS:g} Tf 1 0 0 1 {x:.1f} {y_pdf:.1f} Tm "
                f"({_esc(run)}) Tj ET"
            )
            x += len(run) * CW + CW  # run width + one space gap
    ops.append("BT 0 Tr ET")  # reset render mode (harmless)
    return "\n".join(ops)


def build_pdf(out_path: Path) -> None:
    jpeg = _page_image()
    content = _content_stream()

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}

    def write_obj(num: int, body: bytes) -> None:
        offsets[num] = len(out)
        out.extend(f"{num} 0 obj\n".encode())
        out.extend(body)
        out.extend(b"\nendobj\n")

    write_obj(1, b"<< /Type /Catalog /Pages 2 0 R >>")
    write_obj(2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    write_obj(3, (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                  f"/Resources << /XObject << /Im0 4 0 R >> /Font << /F1 5 0 R >> >> "
                  f"/Contents 6 0 R >>").encode())
    # image object (raw JPEG stream)
    offsets[4] = len(out)
    out.extend(b"4 0 obj\n")
    out.extend((f"<< /Type /XObject /Subtype /Image /Width {IMG_W} /Height {IMG_H} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
                f"/Length {len(jpeg)} >>\nstream\n").encode())
    out.extend(jpeg)
    out.extend(b"\nendstream\nendobj\n")
    write_obj(5, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    cbytes = content.encode("latin-1")
    offsets[6] = len(out)
    out.extend(b"6 0 obj\n")
    out.extend(f"<< /Length {len(cbytes)} >>\nstream\n".encode())
    out.extend(cbytes)
    out.extend(b"\nendstream\nendobj\n")
    xref_pos = len(out)
    out.extend(b"xref\n0 7\n")
    out.extend(b"0000000000 65535 f \n")
    for n in range(1, 7):
        out.extend(f"{offsets[n]:010d} 00000 n \n".encode())
    out.extend((f"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref_pos}\n"
                f"%%EOF\n").encode())
    out_path.write_bytes(bytes(out))


if __name__ == "__main__":
    # scripts/ -> repo root is parents[1]; fixture lives in tests/fixtures/.
    dest = (Path(__file__).resolve().parents[1] / "tests" / "fixtures"
            / "synthetic_jstor_scan.pdf")
    build_pdf(dest)
    print("wrote", dest, dest.stat().st_size, "bytes")