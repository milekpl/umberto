"""
Document Extractor - No-Binary Document Parsing

Extracts text from various document formats with no external services
or binary tools required for most formats.

Supported formats:
- PDF: pdf_oxide (Rust-based, no external tools required); scanned PDFs
  with a messy pre-OCR text layer are re-extracted via Pleias-OCR
- DOCX: python-docx
- EPUB: ebooklib
- ODT: odfpy
- DJVU: djvu-rs (pure-Rust decoder, cross-platform binary wheels)
- TXT: built-in
- MD: built-in
"""

import os
import re
import json
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
import sys

logger = logging.getLogger(__name__)

# R21: hard cap on file size — huge files used to be read fully into memory
# (e.g. a 2 GB .txt) before any extraction attempt.
MAX_FILE_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB

# --- Scanned-PDF text-layer rescue (JSTOR class) -------------------------
# pdf_oxide reads a PDF's pre-existing text layer but assembles lines in raw
# content-stream order. JSTOR-style scans carry an OCR layer with stray
# fragment lines that then interleave across the page (Chemero 2000: 23/24
# pages corrupted, quotes unreliable). Detect scans by pixel evidence and
# re-extract from the image instead: Pleias-OCR (quality-first, also fixes
# word-level errors in the old layer), pdfplumber as cheap fallback.

_SCAN_SAMPLE_PAGES = 3
_SCAN_MIN_PIXELS = 400_000
_SCAN_RASTER_FILTERS = ("DCTDecode", "JPXDecode", "CCITTFaxDecode", "JBIG2Decode")


def _iter_image_xobjects(resources, depth=0):
    """Yield image XObjects, recursing into Form XObjects.

    JSTOR wraps page scans in Form XObjects, so a top-level-only walk
    misses them entirely (the original detector misclassified Chemero).
    """
    if depth > 3 or resources is None:
        return
    try:
        resources = (resources.get_object()
                     if hasattr(resources, "get_object") else resources)
        xobjects = resources.get("/XObject")
        if xobjects is None:
            return
        xobjects = xobjects.get_object()
        for key in xobjects:
            try:
                obj = xobjects[key].get_object()
            except Exception:
                continue
            subtype = obj.get("/Subtype")
            if subtype == "/Image":
                yield obj
            elif subtype == "/Form":
                yield from _iter_image_xobjects(obj.get("/Resources"), depth + 1)
    except Exception:
        return


def pdf_looks_scanned(file_path: str) -> bool:
    """True when sampled pages carry a large raster image (a page scan).

    Cheap pixel-evidence check, no rendering. Requires >=2 scanned pages
    (or every page of a <=2-page doc) so native PDFs containing a single
    large figure plate keep the fast pdf_oxide path. Any error means
    False — fail open to the normal extractor.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        return False
    try:
        reader = PdfReader(file_path)
        if reader.is_encrypted:
            return False
        checked = scanned = 0
        for i in range(min(_SCAN_SAMPLE_PAGES, len(reader.pages))):
            checked += 1
            try:
                page = reader.pages[i]
                for img in _iter_image_xobjects(page.get("/Resources")):
                    w = int(img.get("/Width", 0) or 0)
                    h = int(img.get("/Height", 0) or 0)
                    filt = str(img.get("/Filter") or "")
                    if (w * h >= _SCAN_MIN_PIXELS
                            and any(f in filt for f in _SCAN_RASTER_FILTERS)):
                        scanned += 1
                        break
            except Exception:
                continue
        return scanned >= 2 or (scanned >= 1 and checked <= 2)
    except Exception:
        return False


@dataclass
class ExtractedDocument:
    """Result of document extraction."""

    file_path: str
    title: str
    text: str
    metadata: Dict[str, Any]
    success: bool
    error: Optional[str] = None


class BaseExtractor(ABC):
    """Base class for document extractors."""

    @abstractmethod
    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from file."""
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> list:
        """List of supported file extensions."""
        pass


class PlainTextExtractor(BaseExtractor):
    """Extract plain text files."""

    @property
    def supported_extensions(self):
        return [".txt", ".md", ".rst", ".json", ".yaml", ".yml", ".xml", ".csv"]

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from plain text file."""
        try:
            title = Path(file_path).stem

            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text=text,
                metadata={
                    "format": "plaintext",
                    "char_count": len(text),
                    "line_count": text.count("\n") + 1,
                },
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "plaintext"},
                success=False,
                error=str(e),
            )


class PDFExtractor(BaseExtractor):
    """Extract text from PDF files using pdf_oxide."""

    @property
    def supported_extensions(self):
        return [".pdf"]

    def __init__(self):
        self._pdf_available = False
        self._PdfDocument = None
        try:
            from pdf_oxide import PdfDocument
            self._PdfDocument = PdfDocument
            self._pdf_available = True
        except ImportError:
            logger.warning("pdf_oxide not installed. PDF extraction disabled. Run: pip install pdf_oxide")

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from PDF file using pdf_oxide."""
        if not self._pdf_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "pdf"},
                success=False,
                error="pdf_oxide not installed. Run: pip install pdf_oxide",
            )

        try:
            doc = self._PdfDocument(file_path)
            page_count = doc.page_count()
            pages = []
            for i in range(page_count):
                page_text = doc.extract_text(i)
                if page_text:
                    pages.append(page_text)
            text = "\n\n".join(pages)
            if text.strip() and pdf_looks_scanned(file_path):
                rescued = self._rescue_scanned(file_path, page_count)
                if rescued is not None:
                    return rescued
                logger.warning("Scan detected but rescue failed; keeping "
                               "pdf_oxide text for %s", file_path)
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text=text,
                metadata={"format": "pdf", "page_count": page_count},
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "pdf"},
                success=False,
                error=str(e),
            )

    def _rescue_scanned(self, file_path: str,
                        page_count: int) -> Optional[ExtractedDocument]:
        """Re-extract a scanned PDF whose pre-OCR text layer pdf_oxide mangles.

        Pleias-OCR from rendered pixels first (quality-first: also fixes
        word-level errors in JSTOR's 2010-vintage layer); pdfplumber's
        coordinate-based reconstruction of the existing layer as fallback.
        Returns None when both fail so the caller keeps the pdf_oxide text.
        """
        title = Path(file_path).stem
        base_meta = {"format": "pdf", "page_count": page_count}
        try:
            from .ocr_worker import get_isolated_ocr
            result = get_isolated_ocr().ocr_file(file_path)
            if getattr(result, "success", False) and len((result.text or "").strip()) > 200:
                meta = dict(base_meta)
                meta.update(result.metadata or {})
                meta["extraction_method"] = "pleias_ocr"
                logger.info("Scanned PDF re-extracted via Pleias-OCR: %s (%s pages)",
                            file_path, result.pages_ocr)
                return ExtractedDocument(file_path=file_path, title=title,
                                         text=result.text, metadata=meta,
                                         success=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("Pleias re-OCR failed for %s: %r", file_path, e)
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                text = "\n\n".join((p.extract_text() or "") for p in pdf.pages)
            if text.strip():
                meta = dict(base_meta)
                meta["extraction_method"] = "pdfplumber"
                logger.info("Scanned PDF re-extracted via pdfplumber: %s", file_path)
                return ExtractedDocument(file_path=file_path, title=title,
                                         text=text, metadata=meta,
                                         success=True)
        except Exception as e:  # noqa: BLE001
            logger.warning("pdfplumber fallback failed for %s: %r", file_path, e)
        return None


class DOCXExtractor(BaseExtractor):
    """Extract text from DOCX files."""

    @property
    def supported_extensions(self):
        return [".docx", ".docm"]

    def __init__(self):
        self._docx_available = True
        try:
            from docx import Document
        except ImportError:
            self._docx_available = False
            logger.warning("python-docx not installed. DOCX extraction disabled.")

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from DOCX file."""
        if not self._docx_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "docx"},
                success=False,
                error="python-docx not installed. Run: pip install python-docx",
            )

        try:
            from docx import Document

            doc = Document(file_path)

            # Extract metadata
            metadata = {"format": "docx", "paragraph_count": len(doc.paragraphs)}

            # Try to get title from first paragraph
            title = Path(file_path).stem
            if doc.paragraphs and doc.paragraphs[0].text.strip():
                title = doc.paragraphs[0].text.strip()[:100]

            # Extract text
            text_parts = []
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)

            # Also extract from tables
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            text_parts.append(cell.text)

            text = "\n\n".join(text_parts)

            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text=text,
                metadata=metadata,
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "docx"},
                success=False,
                error=str(e),
            )


class EPUBExtractor(BaseExtractor):
    """Extract text from EPUB files."""

    @property
    def supported_extensions(self):
        return [".epub"]

    def __init__(self):
        self._epub_available = True
        try:
            from ebooklib import epub
        except ImportError:
            self._epub_available = False
            logger.warning("ebooklib not installed. EPUB extraction disabled.")

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from EPUB file."""
        if not self._epub_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "epub"},
                success=False,
                error="ebooklib not installed. Run: pip install ebooklib",
            )

        try:
            import ebooklib  # package-level constants (ITEM_DOCUMENT)
            from ebooklib import epub
            from bs4 import BeautifulSoup

            book = epub.read_epub(file_path)

            # Extract metadata
            metadata = {"format": "epub", "items": len(list(book.get_items()))}

            # Try to get title from metadata
            title = None
            if book.get_metadata("DC", "title"):
                title = book.get_metadata("DC", "title")[0][0]

            if not title and book.get_metadata("OPF", "title"):
                title = book.get_metadata("OPF", "title")[0][0]

            if not title:
                title = Path(file_path).stem

            metadata["title"] = title

            # Extract text from all document items
            text_parts = []
            for item in book.get_items():
                if item.get_type() == ebooklib.ITEM_DOCUMENT:
                    try:
                        content = item.get_content()
                        soup = BeautifulSoup(content, "html.parser")
                        text = soup.get_text(separator="\n\n")
                        if text.strip():
                            text_parts.append(text)
                    except Exception:
                        pass

            text = "\n\n".join(text_parts)

            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text=text,
                metadata=metadata,
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "epub"},
                success=False,
                error=str(e),
            )


class ODTExtractor(BaseExtractor):
    """Extract text from ODT (OpenDocument Text) files."""

    @property
    def supported_extensions(self):
        return [".odt", ".ods", ".odp"]

    def __init__(self):
        self._odfpy_available = True
        try:
            from odf import text, teletype
        except ImportError:
            self._odfpy_available = False
            logger.warning("odfpy not installed. ODT extraction disabled.")

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from ODT file."""
        if not self._odfpy_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "odt"},
                success=False,
                error="odfpy not installed. Run: pip install odfpy",
            )

        try:
            from odf import text, teletype
            from odf.opendocument import load

            doc = load(file_path)

            # Extract all paragraphs
            paragraphs = doc.getElementsByType(text.P)

            text_parts = []
            for para in paragraphs:
                para_text = teletype.extractText(para)
                if para_text.strip():
                    text_parts.append(para_text)

            text = "\n\n".join(text_parts)

            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text=text,
                metadata={"format": "odt"},
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "odt"},
                success=False,
                error=str(e),
            )


class DjvuExtractor(BaseExtractor):
    """Extract text from DJVU files using djvu-rs (pure-Rust decoder).

    djvu-rs ships binary wheels for Windows/macOS/Linux — no external
    tools (ddjvu/djvulibre) required. Files without a text layer (pure
    scans) fail with a clear "OCR required" error so callers can route
    them to an OCR pipeline instead of treating them as corrupt.
    """

    @property
    def supported_extensions(self):
        return [".djvu", ".djv"]

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from DJVU file."""
        title = Path(file_path).stem
        try:
            import djvu_rs
        except ImportError:
            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text="",
                metadata={"format": "djvu"},
                success=False,
                error="djvu-rs not installed. Install: pip install djvu-rs",
            )

        try:
            doc = djvu_rs.Document.open(file_path)
            page_count = doc.page_count()
            parts = []
            for i in range(page_count):
                page_text = doc.page(i).text()
                if page_text and page_text.strip():
                    parts.append(page_text)
            text = "\n\n".join(parts)
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text="",
                metadata={"format": "djvu"},
                success=False,
                error=str(e),
            )

        if not text.strip():
            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text="",
                metadata={"format": "djvu", "pages": page_count},
                success=False,
                error=(
                    f"DJVU has no text layer ({page_count} pages are images; "
                    "OCR required)"
                ),
            )

        return ExtractedDocument(
            file_path=file_path,
            title=title,
            text=text,
            metadata={
                "format": "djvu",
                "pages": page_count,
                "char_count": len(text),
            },
            success=True,
        )


class HTMLExtractor(BaseExtractor):
    """Extract text from HTML files."""

    @property
    def supported_extensions(self):
        return [".html", ".htm", ".xhtml"]

    def __init__(self):
        self._beautifulsoup_available = True
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            self._beautifulsoup_available = False

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from HTML file."""
        if not self._beautifulsoup_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "html"},
                success=False,
                error="beautifulsoup4 not installed. Run: pip install beautifulsoup4",
            )

        try:
            from bs4 import BeautifulSoup

            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                html = f.read()

            soup = BeautifulSoup(html, "html.parser")

            # Remove script and style elements
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()

            # Get text
            text = soup.get_text(separator="\n\n")

            # Clean up whitespace
            lines = (line.strip() for line in text.splitlines())
            text = "\n".join(line for line in lines if line)

            # Get title
            title = soup.find("title")
            title = title.get_text().strip() if title else Path(file_path).stem
            title = title[:100]

            return ExtractedDocument(
                file_path=file_path,
                title=title,
                text=text,
                metadata={"format": "html"},
                success=True,
            )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "html"},
                success=False,
                error=str(e),
            )


class DocumentExtractor:
    """
    Unified document extractor supporting all formats.

    Usage:
        extractor = DocumentExtractor()
        result = extractor.extract("/path/to/document.pdf")
        if result.success:
            print(result.text)
    """

    # All supported format classes (not instances — instantiated in __init__)
    SUPPORTED_FORMAT_CLASSES = {
        ".pdf": PDFExtractor,
        ".docx": DOCXExtractor,
        ".docm": DOCXExtractor,
        ".epub": EPUBExtractor,
        ".odt": ODTExtractor,
        ".ods": ODTExtractor,
        ".odp": ODTExtractor,
        ".djvu": DjvuExtractor,
        ".djv": DjvuExtractor,
        ".txt": PlainTextExtractor,
        ".md": PlainTextExtractor,
        ".rst": PlainTextExtractor,
        ".html": HTMLExtractor,
        ".htm": HTMLExtractor,
        ".xhtml": HTMLExtractor,
    }

    def __init__(self):
        # Instantiate one extractor per class (shared across extensions of same type)
        _instances: dict = {}
        self.SUPPORTED_FORMATS: dict = {}
        for ext, cls in self.SUPPORTED_FORMAT_CLASSES.items():
            if cls not in _instances:
                _instances[cls] = cls()
            self.SUPPORTED_FORMATS[ext] = _instances[cls]

        self._extractors = {}

        # Probe each extractor with os.devnull (cross-platform, works on Windows)
        # to determine which ones are actually available.
        probe_path = os.devnull  # '/dev/null' on Linux, 'nul' on Windows
        for ext, extractor in self.SUPPORTED_FORMATS.items():
            try:
                test_result = extractor.extract(probe_path)
                # If no "not installed" error, it's available
                if "not installed" not in (test_result.error or ""):
                    self._extractors[ext] = extractor
            except Exception:
                pass

    def get_available_formats(self) -> list:
        """Get list of available (installed) formats."""
        return list(self._extractors.keys())

    def get_available_extractors(self) -> Dict[str, BaseExtractor]:
        """Get all extractors with their availability status."""
        result = {}
        probe_path = os.devnull
        for ext, extractor in self.SUPPORTED_FORMATS.items():
            try:
                test_result = extractor.extract(probe_path)
                result[ext] = {
                    "available": test_result.success
                    or "not installed" not in (test_result.error or ""),
                    "extractor": extractor,
                }
            except Exception:
                result[ext] = {"available": False, "extractor": extractor}
        return result

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from any supported document format."""
        ext = Path(file_path).suffix.lower()

        # R21: reject oversized files before reading them at all.
        try:
            size = os.path.getsize(file_path)
        except OSError:
            size = 0
        if size > MAX_FILE_SIZE_BYTES:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": ext},
                success=False,
                error=(f"File too large: {size / 1024 / 1024:.1f} MB exceeds the "
                       f"{MAX_FILE_SIZE_BYTES / 1024 / 1024:.0f} MB limit"),
            )

        if ext not in self.SUPPORTED_FORMATS:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={},
                success=False,
                error=f"Unsupported format: {ext}",
            )

        extractor = self.SUPPORTED_FORMATS[ext]

        if ext not in self._extractors:
            # Try to extract anyway to get the "not installed" error
            return extractor.extract(file_path)

        return extractor.extract(file_path)

    def extract_batch(
        self, file_paths: list, progress_callback=None
    ) -> Dict[str, ExtractedDocument]:
        """
        Extract text from multiple files.

        Args:
            file_paths: List of file paths
            progress_callback: Optional callback(current, total)

        Returns:
            Dict mapping file_path -> ExtractedDocument
        """
        results = {}
        total = len(file_paths)

        for i, file_path in enumerate(file_paths):
            results[file_path] = self.extract(file_path)

            if progress_callback:
                progress_callback(i + 1, total)

        return results


# Global instance
_document_extractor: Optional[DocumentExtractor] = None


# R21: single source of truth for indexable extensions — derived from the
# actual format classes so the CLI scanner (src/cli/commands.py) can no
# longer drift out of sync with what DocumentExtractor can really parse.
SUPPORTED_EXTENSIONS: frozenset = frozenset(DocumentExtractor.SUPPORTED_FORMAT_CLASSES.keys())


def get_document_extractor() -> DocumentExtractor:
    """Get global document extractor instance."""
    global _document_extractor
    if _document_extractor is None:
        _document_extractor = DocumentExtractor()
    return _document_extractor
