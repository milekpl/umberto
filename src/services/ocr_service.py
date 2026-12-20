"""OCR fallback for scanned documents (PleIAs/Pleias-OCR, 28M-param ONNX).

Scanned PDFs and DJVUs carry no text layer: the normal extractors fail with
"No content extracted" / "no text layer" / "File too large" errors even
though the document is perfectly readable for a human. This service renders
pages (pdfium for PDF, djvu-rs for DJVU) and recognizes them with
Pleias-OCR on CPU (~1-1.5 s/page measured on the Zotero collection).

The model bundle (~137 MB ONNX) is resolved from ``UMBERTO_OCR_MODEL_DIR``,
the Hugging Face cache, or downloaded on first use. Recognition keeps
"furniture" (headers/footers): without it the engine silently drops
title-page author/publisher blocks — measured on Grobler 2006 (see
docs/ocr_integration notes); body-page cost is ~0-67 chars/page.

Locale gotcha: the upstream engine reads its vocab JSONs with the locale
default encoding and crashes on cp1250 Windows locales; ``_utf8_read_text``
forces UTF-8 while the engine is constructed.
"""

from __future__ import annotations

import glob
import hashlib
import json
import logging
import os
import sys
import threading
from contextlib import contextmanager
from itertools import islice
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np

from src.config import OCR_PARTIAL_DIR

logger = logging.getLogger(__name__)

HF_MODEL_ID = "PleIAs/Pleias-OCR"

#: Extraction errors that mean "the document has no text layer" (scanned).
OCR_TRIGGER_SUBSTRINGS = ("no text layer", "ocr required", "no content extracted")

#: Extensions the OCR path may render directly (bypasses the 100 MB
#: extractor limit — pdfium/djvu-rs stream large scans fine).
OCR_ONLY_EXTS = {".pdf", ".djvu", ".djv"}

#: Serializes pdfium native calls across extraction threads. Concurrent
#: rendering crashed pdfium.dll natively (WER c0000409 stack-cookie
#: fastfail + 0x80000003 breakpoint, 2026-12-18); Python-side work stays parallel.
_PDFIUM_LOCK = threading.Lock()


# ------------------------------------------------------- partial-OCR scratch

def ocr_partial_path(file_path: str) -> Path:
    """Deterministic per-page OCR scratch path for a source file.

    Shared by the OCR worker (which appends each recognized page here) and the
    supervisor (which reads it back when the worker crashes or times out), so
    partial progress on huge/malformed scans survives instead of being lost.
    Truncated at the start of every ``ocr_file`` run.
    """
    digest = hashlib.sha1(os.path.abspath(file_path).encode("utf-8")).hexdigest()[:16]
    return OCR_PARTIAL_DIR / f"{digest}.jsonl"


def read_partial_ocr(partial_path: Path) -> Tuple[str, int]:
    """Read a partial OCR log; returns ``(joined markdown, page count)``.

    ``("", 0)`` when the partial is missing/empty/unreadable. Pages are joined
    in write order; malformed lines are skipped.
    """
    try:
        if not partial_path.exists():
            return "", 0
        rows = []
        with open(partial_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        rows.sort(key=lambda r: r.get("page", 0))
        parts = [(r.get("markdown") or "") for r in rows]
        parts = [p for p in parts if p.strip()]
        return "\n\n".join(parts), len(parts)
    except OSError:
        return "", 0


def _open_partial(partial_path: Path):
    """Truncate + open the partial log for writing; ``None`` if unavailable."""
    try:
        OCR_PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
        return open(partial_path, "w", encoding="utf-8")
    except OSError:
        return None


def _append_partial(f, page: int, markdown: str) -> None:
    """Append one page to the partial log and flush (best effort)."""
    if f is None:
        return
    try:
        f.write(json.dumps({"page": page, "markdown": markdown}, ensure_ascii=False) + "\n")
        f.flush()
    except (OSError, ValueError):
        pass


def _close_partial(f, partial_path: Path, unlink: bool) -> None:
    """Close the partial handle; delete the file when ``unlink`` (run succeeded)."""
    if f is not None:
        try:
            f.close()
        except OSError:
            pass
    if unlink:
        try:
            partial_path.unlink(missing_ok=True)
        except OSError:
            pass


@dataclass
class OcrResult:
    """Outcome of an OCR run."""

    text: str = ""
    pages_ocr: int = 0
    success: bool = False
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class OcrService:
    """Lazy OCR engine wrapper: resolve model, render pages, recognize."""

    def __init__(
        self,
        dpi: int = 200,
        max_pages: int = 600,
        threads: int = 0,
        model_dir: Optional[str] = None,
        enabled: bool = True,
    ) -> None:
        self.dpi = dpi
        self.max_pages = max_pages
        self.threads = threads
        self.model_dir = model_dir
        self.enabled = enabled
        self._engine = None
        # Guards lazy engine construction: 8 extraction threads share one
        # OcrService; without the lock each raced into _load_engine and
        # built its own ONNX Runtime session (native 0xc000001d crash).
        self._engine_lock = threading.Lock()
        # Serializes inference on the shared engine: the pleias_ocr wrapper
        # is not thread-safe and ORT would oversubscribe the CPU 8x.
        self._infer_lock = threading.Lock()

    # ------------------------------------------------------------ trigger

    @staticmethod
    def is_ocr_candidate(error: Optional[str], ext: str = "") -> bool:
        """True when an extraction failure means "no text layer".

        Corrupt files (invalid header, bad xref, 0-byte stubs) are NOT
        candidates — OCR cannot read what is not there.
        """
        if not error:
            return False
        e = error.lower()
        if any(s in e for s in OCR_TRIGGER_SUBSTRINGS):
            return True
        if "file too large" in e:
            return ext in OCR_ONLY_EXTS
        return False

    # -------------------------------------------------- model resolution

    def _resolve_bundle(self) -> str:
        """Locate the Pleias-OCR bundle (code + onnx/ dir)."""
        candidates = []
        if self.model_dir:
            candidates.append(self.model_dir)
        env = os.environ.get("UMBERTO_OCR_MODEL_DIR")
        if env:
            candidates.append(env)
        cache_root = Path.home() / ".cache" / "huggingface" / "hub"
        candidates += sorted(
            (str(p) for p in cache_root.glob(f"models--{HF_MODEL_ID.replace('/', '--')}*/snapshots/*/pleias_ocr")),
            key=lambda p: Path(p).stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            p = Path(cand)
            if p.name == "pleias_ocr":  # user pointed at the package dir itself
                p = p.parent
            if (p / "pleias_ocr").is_dir() or (p / "onnx").is_dir():
                return str(p)
        # Not cached: try to download (first use, network required).
        from huggingface_hub import snapshot_download

        logger.info("Pleias-OCR bundle not cached; downloading %s ...", HF_MODEL_ID)
        snap = snapshot_download(
            HF_MODEL_ID, allow_patterns=["pleias_ocr/*", "onnx/*"]
        )
        if (Path(snap) / "pleias_ocr").is_dir():
            return snap
        raise RuntimeError(f"Pleias-OCR bundle incomplete after download: {snap}")

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        with self._engine_lock:
            if self._engine is not None:
                return self._engine
            bundle = self._resolve_bundle()
            if bundle not in sys.path:
                sys.path.insert(0, bundle)
            from pleias_ocr import PleiasOCR

            kwargs: Dict[str, Any] = {"device": "cpu"}
            if self.threads > 0:
                kwargs["threads"] = self.threads
            with self._utf8_read_text():
                self._engine = PleiasOCR(bundle, **kwargs)
            logger.info("Pleias-OCR engine loaded from %s", bundle)
            return self._engine

    @staticmethod
    @contextmanager
    def _utf8_read_text():
        """Force UTF-8 for Path.read_text during engine construction.

        Upstream ``pleias_ocr.engine`` calls ``read_text()`` without an
        encoding on its vocab JSONs; on cp1250 locales that raises
        UnicodeDecodeError. Scoped patch, restored afterwards.
        """
        original = Path.read_text

        def patched(self, *args, **kwargs):
            # Inject UTF-8 only when the caller did not name an encoding;
            # forward everything else untouched (signatures differ across
            # Python versions — 3.11 has no `newline` param).
            if len(args) < 1 and "encoding" not in kwargs:
                args = ("utf-8",) + args
            return original(self, *args, **kwargs)

        Path.read_text = patched
        try:
            yield
        finally:
            Path.read_text = original

    # --------------------------------------------------------- rendering

    def _render_pdf_pages(self, path: str) -> Iterator[np.ndarray]:
        """Yield grayscale page bitmaps (pdfium streams huge scans fine).

        Every pdfium native call (open/len/render/close) runs under
        ``_PDFIUM_LOCK``: concurrent rendering from multiple extraction
        threads crashed pdfium.dll natively (WER c0000409, 2026-12-18).
        """
        import pypdfium2 as pdfium

        with _PDFIUM_LOCK:
            pdf = pdfium.PdfDocument(path)
            n_pages = min(len(pdf), self.max_pages)
        try:
            for i in range(n_pages):
                with _PDFIUM_LOCK:
                    try:
                        pil = pdf[i].render(scale=self.dpi / 72).to_pil()
                    except Exception as e:  # noqa: BLE001 - skip corrupt pages
                        # A single unrenderable page (e.g. DSM-5's corrupt
                        # scans) must not abort the whole document: log and
                        # continue so the remaining pages still get OCR'd.
                        logger.warning(
                            "PDF page %d failed to render (%s); skipping", i, e
                        )
                        continue
                yield np.array(pil.convert("L"))
        finally:
            with _PDFIUM_LOCK:
                pdf.close()

    def _render_djvu_pages(self, path: str) -> Iterator[np.ndarray]:
        import djvu_rs

        doc = djvu_rs.Document.open(path)
        for i in range(min(doc.page_count(), self.max_pages)):
            try:
                pil = doc.page(i).render(self.dpi).to_pil()
            except Exception as e:  # noqa: BLE001 - skip corrupt pages
                # Same all-or-nothing trap as the PDF path: a single
                # unrenderable page must not abort the whole document.
                logger.warning(
                    "DJVU page %d failed to render (%s); skipping", i, e
                )
                continue
            yield np.array(pil.convert("L"))

    # ------------------------------------------------------------ driver

    def ocr_file(self, path: str) -> OcrResult:
        """OCR a scanned PDF/DJVU; returns joined markdown page text."""
        ext = Path(path).suffix.lower()
        if ext not in OCR_ONLY_EXTS:
            return OcrResult(error=f"unsupported format for OCR: {ext}")
        try:
            engine = self._load_engine()
        except Exception as e:  # noqa: BLE001 - model missing/broken
            logger.warning("OCR engine unavailable: %s", e)
            return OcrResult(error=f"OCR engine unavailable: {e}")

        partial_path = ocr_partial_path(path)
        partial_f = _open_partial(partial_path)  # truncate stale; None if unwritable
        try:
            render = (
                self._render_pdf_pages
                if ext == ".pdf"
                else self._render_djvu_pages
            )
            parts = []
            for arr in islice(render(path), self.max_pages):
                with self._infer_lock:
                    res = engine.predict_image(arr, page_id=f"p{len(parts)}", include_furniture=True)
                md = (res or {}).get("markdown", "")
                if md.strip():
                    parts.append(md.strip())
                    # Persist each recognized page so a later crash/timeout on
                    # this huge scan does not discard the work already done.
                    _append_partial(partial_f, len(parts) - 1, md.strip())
            text = "\n\n".join(parts)
            _close_partial(partial_f, partial_path, unlink=True)  # success: consume
            partial_f = None
            if not text:
                return OcrResult(error="OCR produced no text", metadata={"format": ext.lstrip(".")})
            return OcrResult(
                text=text,
                pages_ocr=len(parts),
                success=True,
                metadata={
                    "ocr": True,
                    "ocr_pages": len(parts),
                    "ocr_dpi": self.dpi,
                    "format": ext.lstrip("."),
                },
            )
        except Exception as e:  # noqa: BLE001 - render/recognize failure
            logger.warning("OCR failed for %s: %s", path, e)
            _close_partial(partial_f, partial_path, unlink=False)  # keep for recovery
            partial_f = None
            # Crash-resilience: recover the pages recognized before the failure
            # instead of discarding all of them (huge/malformed scans).
            partial_text, partial_pages = read_partial_ocr(partial_path)
            if partial_text.strip():
                return OcrResult(
                    text=partial_text,
                    pages_ocr=partial_pages,
                    success=True,
                    metadata={
                        "ocr": True,
                        "ocr_partial": True,
                        "ocr_pages": partial_pages,
                        "ocr_dpi": self.dpi,
                        "format": ext.lstrip("."),
                        "ocr_error": str(e),
                    },
                )
            return OcrResult(error=f"OCR failed: {e}")


# ---------------------------------------------------------------- cache

_OCR_SERVICE_CACHE: Dict[Tuple[int, int], OcrService] = {}
_OCR_CACHE_LOCK = threading.Lock()


def get_ocr_service(dpi: int = 200, max_pages: int = 600) -> OcrService:
    """Process-wide OcrService cache keyed by (dpi, max_pages).

    Engine construction (ONNX session from the snapshot dir) takes
    seconds; per-file construction repeated that cost on every scanned
    PDF (330 engine loads / 324 files observed in the 2026-12-18
    rescue run). Mirrors the embedding _MODEL_CACHE pattern (R15).
    """
    key = (int(dpi), int(max_pages))
    with _OCR_CACHE_LOCK:
        svc = _OCR_SERVICE_CACHE.get(key)
        if svc is None:
            svc = OcrService(dpi=key[0], max_pages=key[1])
            _OCR_SERVICE_CACHE[key] = svc
        return svc


def reset_ocr_service_cache() -> None:
    """Drop all cached services.

    Tests only: production wants one engine per process, but tests must
    not leak cached services into later tests — onnxruntime must not load
    in-process under pytest (see test_pdf_scan_quality's subprocess rule).
    """
    with _OCR_CACHE_LOCK:
        _OCR_SERVICE_CACHE.clear()