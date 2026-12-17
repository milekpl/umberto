"""Extraction CLI: `umberto extract` — document → plain text.

Reuses the indexing pipeline's extraction (DocumentExtractor) and the OCR
fallback decision (OcrService.is_ocr_candidate + the empty-scan rule the
worker covers with force), so a scanned PDF the indexer would OCR is OCR'd
here too. Writes UTF-8 text; defaults to <input stem>.txt next to the input.
"""

import json
import sys
from pathlib import Path

#: Extensions the OCR engine can render directly (mirrors ocr_service).
_OCR_EXTS = {".pdf", ".djvu", ".djv"}

#: Below this many stripped chars a "successful" extraction of an OCR-capable
#: extension counts as a blank/scanned document (mirrors the worker's thin
#: heuristic in index_service._ocr_fallback).
_THIN_CHARS = 50


def cmd_extract(args) -> int:
    src = Path(args.file)
    if not src.is_file():
        print(f"ERROR: file not found: {src}", file=sys.stderr)
        return 1

    ext = src.suffix.lower()
    out_path = Path(args.output) if args.output else src.with_suffix(".txt")

    from src.services.document_extractor import DocumentExtractor
    from src.services.ocr_service import OcrService

    extracted = DocumentExtractor().extract(str(src))
    text = extracted.text or ""
    method = "text"
    ocr_meta = {}

    want_ocr = bool(getattr(args, "force_ocr", False))
    if not want_ocr and not getattr(args, "no_ocr", False):
        if ext in _OCR_EXTS and extracted.success and len(text.strip()) < _THIN_CHARS:
            # Scanned document that "succeeded" with a blank text layer.
            want_ocr = True
        elif not extracted.success:
            want_ocr = OcrService.is_ocr_candidate(extracted.error, ext)

    if not extracted.success and not want_ocr:
        msg = extracted.error or "extraction failed"
        if getattr(args, "json", False):
            print(json.dumps({"success": False, "file": str(src), "error": msg}))
        else:
            print(f"ERROR: extraction failed for {src}: {msg}", file=sys.stderr)
        return 1

    if want_ocr:
        if getattr(args, "no_ocr", False):
            # --force-ocr/--no-ocr are mutually exclusive in the parser; this
            # is only reachable via a hand-built Namespace.
            print("ERROR: --force-ocr and --no-ocr conflict", file=sys.stderr)
            return 1
        ocr = OcrService(dpi=args.dpi, max_pages=args.max_pages)
        if not ocr.enabled:
            print("ERROR: OCR is disabled (engine/model unavailable)", file=sys.stderr)
            return 1
        if not getattr(args, "json", False):
            print(
                f"OCR running on {src} (can take minutes for large scans)...",
                file=sys.stderr,
            )
        result = ocr.ocr_file(str(src))
        if not result.success:
            msg = result.error or "OCR failed"
            if getattr(args, "json", False):
                print(json.dumps({"success": False, "file": str(src), "error": msg}))
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 1
        text = result.text
        method = "ocr"
        ocr_meta = dict(result.metadata or {})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")

    if getattr(args, "json", False):
        payload = {
            "success": True,
            "file": str(src),
            "output": str(out_path),
            "method": method,
            "chars": len(text),
        }
        payload.update(ocr_meta)
        print(json.dumps(payload))
    else:
        pages = ocr_meta.get("ocr_pages")
        note = f", {pages} pages" if method == "ocr" and pages else ""
        print(f"Extracted {len(text):,} chars ({method}{note}) -> {out_path}")
    return 0


def create_extract_parsers(subparsers) -> None:
    p = subparsers.add_parser(
        "extract",
        help="Extract plain text from a document (PDF/DOCX/EPUB/DJVU/TXT...), "
        "with automatic OCR fallback for scans",
    )
    p.add_argument("file", help="Path to the document to extract")
    p.add_argument(
        "-o", "--output", default=None,
        help="Output .txt path (default: <input stem>.txt next to the input)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--force-ocr", action="store_true",
        help="Skip the text layer and always OCR",
    )
    mode.add_argument(
        "--no-ocr", action="store_true",
        help="Never fall back to OCR",
    )
    p.add_argument(
        "--dpi", type=int, default=200,
        help="OCR render DPI (default: 200)",
    )
    p.add_argument(
        "--max-pages", type=int, default=600,
        help="Maximum pages to OCR (default: 600)",
    )
    p.add_argument(
        "--json", action="store_true",
        help="Machine-readable summary on stdout",
    )
    p.set_defaults(func=cmd_extract)