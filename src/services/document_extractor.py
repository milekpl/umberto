"""
Document Extractor - Pure Python Document Parsing

Extracts text from various document formats using pure Python libraries.
No external services required (Tika-free).

Supported formats:
- PDF: pdftotext (from poppler)
- DOCX: python-docx
- EPUB: ebooklib
- ODT: odfpy
- DJVU: djvu (via ddjvu)
- TXT: built-in
- MD: built-in
"""

import os
import re
import shutil
import subprocess
import json
import tempfile
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging
import sys

logger = logging.getLogger(__name__)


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


class SafePDFExtractor:
    """PDF extraction using pdftotext (from poppler)."""

    # Class-level cache: None = not yet probed, "" = probed but not found,
    # any other string = path to pdftotext binary.
    _pdftotext_path_cache: Optional[str] = None
    _pdftotext_probed: bool = False

    def _get_pdftotext_path(self) -> Optional[str]:
        """Find pdftotext executable (result is cached after first call)."""
        if SafePDFExtractor._pdftotext_probed:
            return SafePDFExtractor._pdftotext_path_cache

        possible_paths = [
            "pdftotext",
            "C:\\poppler\\Library\\bin\\pdftotext.exe",
            "C:\\Program Files\\poppler\\Library\\bin\\pdftotext.exe",
        ]
        # Suppress console window on Windows
        import subprocess as _sp
        kwargs = {}
        if hasattr(_sp, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = _sp.CREATE_NO_WINDOW
        for path in possible_paths:
            try:
                # pdftotext -v exits with non-zero on some Poppler builds but
                # still prints version info; treat any non-FileNotFoundError
                # result as "found".
                _sp.run(
                    [path, "-v"],
                    capture_output=True,
                    timeout=5,
                    **kwargs,
                )
                SafePDFExtractor._pdftotext_path_cache = path
                SafePDFExtractor._pdftotext_probed = True
                logger.info(f"pdftotext found at: {path}")
                return path  # If we get here without FileNotFoundError, it exists
            except FileNotFoundError:
                continue
            except _sp.TimeoutExpired:
                continue

        SafePDFExtractor._pdftotext_path_cache = None
        SafePDFExtractor._pdftotext_probed = True
        return None

    def extract_safe(self, file_path: str, timeout: int = 30) -> ExtractedDocument:
        """Extract PDF using pdftotext only (most stable)."""
        # Try pdftotext (most stable)
        pdftotext_path = self._get_pdftotext_path()
        if pdftotext_path:
            result = self._extract_pdftotext(pdftotext_path, file_path, timeout)
            if result.success:
                return result

        # pdftotext not available
        return ExtractedDocument(
            file_path=file_path,
            title=Path(file_path).stem,
            text="",
            metadata={"format": "pdf"},
            success=False,
            error="pdftotext not found. Install poppler: https://github.com/oschwartz10612/poppler-windows"
        )

    def _extract_pdftotext(self, pdftotext_path: str, file_path: str, timeout: int) -> ExtractedDocument:
        """Extract using pdftotext."""
        try:
            # Suppress console window flash on Windows
            kwargs = {}
            if hasattr(subprocess, "CREATE_NO_WINDOW"):
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
            result = subprocess.run(
                [pdftotext_path, file_path, "-"],
                capture_output=True, timeout=timeout, text=True,
                encoding="utf-8", errors="replace",
                **kwargs,
            )
            if result.returncode != 0:
                return ExtractedDocument(
                    file_path=file_path,
                    title=Path(file_path).stem,
                    text="",
                    metadata={"format": "pdf"},
                    success=False,
                    error=f"pdftotext failed: {result.stderr[:200]}"
                )
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text=result.stdout,
                metadata={"format": "pdf"},
                success=True,
                error=""
            )
        except subprocess.TimeoutExpired:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "pdf"},
                success=False,
                error=f"pdftotext timed out after {timeout}s"
            )
        except FileNotFoundError:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "pdf"},
                success=False,
                error="pdftotext not found"
            )


class PDFExtractor(BaseExtractor):
    """Extract text from PDF files using pdftotext."""

    @property
    def supported_extensions(self):
        return [".pdf"]

    def __init__(self):
        self._safe_extractor = SafePDFExtractor()
        self._pdf_available = self._safe_extractor._get_pdftotext_path() is not None
        if not self._pdf_available:
            logger.warning("pdftotext not found. Install poppler for PDF extraction.")

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from PDF file using pdftotext."""
        if not self._pdf_available:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "pdf"},
                success=False,
                error="pdftotext not found. Install poppler: https://github.com/oschwartz10612/poppler-windows",
            )

        return self._safe_extractor.extract_safe(file_path, timeout=30)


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
    """Extract text from DJVU files using ddjvu."""

    @property
    def supported_extensions(self):
        return [".djvu", ".djv"]

    def __init__(self):
        self._ddjvu_available = self._check_ddjvu()

    def _check_ddjvu(self) -> bool:
        """Check if ddjvu is available."""
        return shutil.which("ddjvu") is not None

    def extract(self, file_path: str) -> ExtractedDocument:
        """Extract text from DJVU file."""
        import shutil

        if not self._ddjvu_available:
            # Try alternative: use djvu library
            return self._extract_with_djvu_lib(file_path)

        try:
            import subprocess

            # Use ddjvu to convert DJVU to text
            result = subprocess.run(
                ["ddjvu", "-format=txt", "-page=all", file_path, "-"],
                capture_output=True,
                text=True,
                timeout=60,
            )

            if result.returncode == 0:
                return ExtractedDocument(
                    file_path=file_path,
                    title=Path(file_path).stem,
                    text=result.stdout,
                    metadata={"format": "djvu"},
                    success=True,
                )
            else:
                return ExtractedDocument(
                    file_path=file_path,
                    title=Path(file_path).stem,
                    text="",
                    metadata={"format": "djvu"},
                    success=False,
                    error=f"ddjvu failed: {result.stderr}",
                )
        except Exception as e:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "djvu"},
                success=False,
                error=str(e),
            )

    def _extract_with_djvu_lib(self, file_path: str) -> ExtractedDocument:
        """Try extracting with Python djvu library."""
        try:
            import djvu

            # This is a placeholder - actual djvu library usage
            # would require more complex setup
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "djvu"},
                success=False,
                error="djvu library not configured. Install ddjvu: apt-get install djvulibre-bin",
            )
        except ImportError:
            return ExtractedDocument(
                file_path=file_path,
                title=Path(file_path).stem,
                text="",
                metadata={"format": "djvu"},
                success=False,
                error="No DJVU extractor available. Install: apt-get install djvulibre-bin",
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


def get_document_extractor() -> DocumentExtractor:
    """Get global document extractor instance."""
    global _document_extractor
    if _document_extractor is None:
        _document_extractor = DocumentExtractor()
    return _document_extractor
