"""
Document Processor - GPU-Accelerated Document Processing

Handles document extraction, chunking, and embedding generation
with GPU acceleration and memory-aware processing.
"""

import os
import hashlib
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProcessedDocument:
    """Processed document with metadata."""

    doc_id: str
    file_path: str
    title: str
    content: str
    chunks: List[str]
    chunk_embeddings: Optional[List] = None
    metadata: Dict = None
    processing_time_ms: float = 0.0
    device: str = "cpu"

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class TextExtractor:
    """Extracts text from various document formats."""

    SUPPORTED_FORMATS = {
        ".txt": "text",
        ".pdf": "pdf",
        ".doc": "doc",
        ".docx": "docx",
        ".odt": "odt",
        ".epub": "epub",
        ".djvu": "djvu",
        ".md": "markdown",
        ".rst": "restructuredtext",
    }

    def __init__(self):
        self.extractors = {}
        self._setup_extractors()

    def _setup_extractors(self) -> None:
        """Setup document format extractors."""
        # Text files
        self.extractors["text"] = self._extract_text
        self.extractors["markdown"] = self._extract_text

        # PDF extraction
        try:
            import pdf_oxide  # noqa: F401

            self.extractors["pdf"] = self._extract_pdf
        except ImportError:
            logger.warning("pdf_oxide not available for PDF extraction")

        # DOCX extraction
        try:
            from docx import Document

            self.extractors["docx"] = self._extract_docx
        except ImportError:
            logger.warning("python-docx not available for DOCX extraction")

        # EPUB extraction
        try:
            import ebooklib

            self.extractors["epub"] = self._extract_epub
        except ImportError:
            logger.warning("ebooklib not available for EPUB extraction")

    def extract(self, file_path: str) -> str:
        """Extract text from a document."""
        ext = Path(file_path).suffix.lower()
        format_type = self.SUPPORTED_FORMATS.get(ext, "text")

        extractor = self.extractors.get(format_type, self._extract_text)
        return extractor(file_path)

    def _extract_text(self, file_path: str) -> str:
        """Extract text from plain text files."""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    def _extract_pdf(self, file_path: str) -> str:
        """Extract text from PDF files."""
        try:
            from pdf_oxide import PdfDocument
        except ImportError as exc:
            raise ImportError(
                "pdf_oxide not installed. Run: pip install pdf_oxide"
            ) from exc

        doc = PdfDocument(file_path)
        pages = []
        for i in range(doc.page_count()):
            page_text = doc.extract_text(i)
            if page_text:
                pages.append(page_text)

        return "\n\n".join(pages)

    def _extract_docx(self, file_path: str) -> str:
        """Extract text from DOCX files."""
        from docx import Document

        doc = Document(file_path)
        paragraphs = []

        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        return "\n\n".join(paragraphs)

    def _extract_epub(self, file_path: str) -> str:
        """Extract text from EPUB files."""
        from ebooklib import epub
        from bs4 import BeautifulSoup

        book = epub.read_epub(file_path)
        texts = []

        for item in book.get_items():
            if item.get_type() == ebooklib.ITEM_DOCUMENT:
                soup = BeautifulSoup(item.get_content(), "html.parser")
                text = soup.get_text()
                if text.strip():
                    texts.append(text)

        return "\n\n".join(texts)


class DocumentChunker:
    """Splits documents into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: List[str] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if separators is None:
            separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ","]

        self.separators = separators

    def chunk(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        if not text:
            return []

        chunks = []
        start_idx = 0

        while start_idx < len(text):
            # Get chunk of appropriate size
            end_idx = start_idx + self.chunk_size

            # Try to split at natural boundary
            chunk_text = text[start_idx:end_idx]

            for sep in self.separators:
                sep_idx = chunk_text.rfind(sep)
                if sep_idx > len(chunk_text) * 0.5:  # Split in second half
                    end_idx = start_idx + sep_idx + len(sep)
                    break

            # Add chunk
            chunk = text[start_idx:end_idx].strip()
            if chunk:
                chunks.append(chunk)

            # Move start position (with overlap)
            new_start = end_idx - self.chunk_overlap

            # Prevent infinite loop when remaining text < overlap
            if new_start <= start_idx:
                break

            start_idx = new_start

        return chunks

    def chunk_with_metadata(
        self, text: str, doc_id: str, file_path: str, title: str = ""
    ) -> List[Dict]:
        """Split text into chunks with metadata."""
        chunks = self.chunk(text)

        result = []
        for i, chunk in enumerate(chunks):
            result.append(
                {
                    "chunk_id": f"{doc_id}_chunk_{i}",
                    "doc_id": doc_id,
                    "file_path": file_path,
                    "title": title,
                    "content": chunk,
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                }
            )

        return result


class GPUDocumentProcessor:
    """GPU-accelerated document processing pipeline."""

    def __init__(self, model_loader=None, device_manager=None, batch_manager=None):
        self.model_loader = model_loader
        self.device_manager = device_manager
        self.batch_manager = batch_manager

        # Components
        self.extractor = TextExtractor()
        self.chunker = DocumentChunker()

        # Performance tracking
        self.processing_stats = {
            "total_docs": 0,
            "total_time_ms": 0.0,
            "avg_time_per_doc_ms": 0.0,
            "device": "cpu",
        }

    def process_document(
        self,
        file_path: str,
        title: Optional[str] = None,
        generate_embeddings: bool = True,
    ) -> ProcessedDocument:
        """Process a single document with GPU acceleration."""
        start_time = time.time()

        # Extract text
        content = self.extractor.extract(file_path)

        if not content:
            logger.warning(f"Empty document: {file_path}")
            return None

        # Generate ID
        doc_id = self._generate_doc_id(file_path)

        # Set title
        if title is None:
            title = Path(file_path).stem

        # Chunk content
        chunks = self.chunker.chunk(content)

        # Generate embeddings if requested
        chunk_embeddings = None
        device = "cpu"

        if generate_embeddings and self.model_loader:
            device = self._get_optimal_device()
            batch_size = self._get_optimal_batch_size()

            chunk_embeddings = self._generate_chunk_embeddings(
                chunks, batch_size, device
            )

        # Create result
        processing_time_ms = (time.time() - start_time) * 1000

        result = ProcessedDocument(
            doc_id=doc_id,
            file_path=file_path,
            title=title,
            content=content,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            metadata={
                "file_size": os.path.getsize(file_path),
                "chunk_count": len(chunks),
                "char_count": len(content),
            },
            processing_time_ms=processing_time_ms,
            device=device,
        )

        # Update stats
        self._update_stats(processing_time_ms, device)

        return result

    def process_documents(
        self,
        file_paths: List[str],
        progress_callback=None,
        generate_embeddings: bool = True,
    ) -> List[ProcessedDocument]:
        """Process multiple documents in batch."""
        results = []
        total = len(file_paths)

        for i, file_path in enumerate(file_paths):
            try:
                result = self.process_document(
                    file_path, generate_embeddings=generate_embeddings
                )

                if result:
                    results.append(result)

                # Progress callback
                if progress_callback:
                    progress_callback(i + 1, total, file_path)

            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
                continue

        return results

    def _generate_doc_id(self, file_path: str) -> str:
        """Generate unique document ID."""
        path_hash = hashlib.md5(file_path.encode()).hexdigest()[:8]
        mtime = os.path.getmtime(file_path)
        return f"doc_{path_hash}_{int(mtime)}"

    def _get_optimal_device(self) -> str:
        """Get optimal device for processing."""
        if self.device_manager:
            return self.device_manager.preferred_device
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def _get_optimal_batch_size(self) -> int:
        """Get optimal batch size."""
        if self.batch_manager:
            return self.batch_manager.get_optimal_batch_size()

        if torch.cuda.is_available():
            return 64
        return 8

    def _generate_chunk_embeddings(
        self, chunks: List[str], batch_size: int, device: str
    ) -> List:
        """Generate embeddings for chunks using GPU."""
        if not self.model_loader or not self.model_loader.model:
            return None

        all_embeddings = []

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            embeddings = self.model_loader.encode(
                batch, batch_size=len(batch), normalize_embeddings=True
            )

            all_embeddings.append(embeddings.cpu().numpy())

        return all_embeddings

    def _update_stats(self, processing_time_ms: float, device: str) -> None:
        """Update processing statistics."""
        self.processing_stats["total_docs"] += 1
        self.processing_stats["total_time_ms"] += processing_time_ms
        self.processing_stats["avg_time_per_doc_ms"] = (
            self.processing_stats["total_time_ms"] / self.processing_stats["total_docs"]
        )
        self.processing_stats["device"] = device

    def get_stats(self) -> Dict:
        """Get processing statistics."""
        return self.processing_stats

    def configure_chunking(
        self, chunk_size: int = 512, chunk_overlap: int = 50
    ) -> None:
        """Configure document chunking parameters."""
        self.chunker = DocumentChunker(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )


# Global instance
_document_processor: Optional[GPUDocumentProcessor] = None


def get_document_processor() -> GPUDocumentProcessor:
    """Get global document processor instance."""
    global _document_processor
    if _document_processor is None:
        _document_processor = GPUDocumentProcessor()
    return _document_processor
