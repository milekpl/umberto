"""
Unified Index Service - Ties Everything Together

Orchestrates:
- Document extraction (PDF, DOCX, EPUB, etc.)
- Text chunking
- GPU embedding generation
- Qdrant vector storage (PERSISTENT)
- Whoosh keyword indexing (DISK-BASED)

KEY PRINCIPLE: Index ONCE, search MANY times.
"""

import uuid
import hashlib
import time
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor
import logging

logger = logging.getLogger(__name__)


@dataclass
class IndexConfig:
    """Configuration for indexing."""

    # Paths
    qdrant_path: str = "./data/qdrant"
    whoosh_path: str = "./data/whoosh"

    # Embedding
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "auto"  # "cuda", "cpu", "auto"
    embedding_batch_size: int = 32

    # Chunking
    chunk_size: int = 512  # tokens
    chunk_overlap: int = 50  # tokens

    # Search
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    top_k: int = 10


@dataclass
class IndexedDocument:
    """Result of indexing a document."""

    doc_id: str
    file_path: str
    title: str
    chunk_count: int
    processing_time_ms: float
    success: bool
    error: Optional[str] = None


@dataclass
class SearchResult:
    """Unified search result."""

    doc_id: str
    chunk_id: str
    file_path: str
    title: str
    text: str
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    final_score: float = 0.0
    rank: int = 0
    source: str = "hybrid"  # "semantic", "keyword", "hybrid"


@dataclass
class IndexStats:
    """Index statistics."""

    total_documents: int = 0
    total_chunks: int = 0
    qdrant_points: int = 0
    whoosh_docs: int = 0
    embedding_model: str = ""
    storage_bytes: int = 0
    indexing_time_ms: float = 0.0


class TextChunker:
    """Splits text into overlapping chunks."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Token separators (in order of preference)
        self.separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ",", " "]

    def chunk(self, text: str) -> List[str]:
        """Split text into chunks."""
        if not text:
            return []

        # Simple character-based approximation (1 token ~ 4 chars)
        target_chars = self.chunk_size * 4
        overlap_chars = self.chunk_overlap * 4

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + target_chars, len(text))

            # Try to split at natural boundary
            for sep in self.separators:
                sep_idx = text.rfind(sep, start + int(target_chars * 0.5), end)
                if sep_idx > start + int(target_chars * 0.3):
                    end = sep_idx + len(sep)
                    break

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start (with overlap)
            new_start = end - overlap_chars

            # Prevent infinite loop when remaining text < overlap
            if new_start <= start:
                break

            start = new_start

        return chunks

    def chunk_with_metadata(
        self, text: str, doc_id: str, file_path: str, title: str
    ) -> List[Dict]:
        """Split text into chunks with metadata."""
        chunks = self.chunk(text)

        return [
            {
                "doc_id": doc_id,
                "chunk_id": f"{doc_id}_chunk_{i}",
                "file_path": file_path,
                "title": title,
                "text": chunk,
                "metadata": {"chunk_index": i, "total_chunks": len(chunks)},
            }
            for i, chunk in enumerate(chunks)
        ]


class UnifiedIndexService:
    """
    Unified indexing and search service.

    Orchestrates document extraction, embedding generation,
    Qdrant storage, and Whoosh indexing.
    """

    def __init__(self, config: Optional[IndexConfig] = None):
        self.config = config or IndexConfig()

        # Initialize components
        self._init_qdrant()
        self._init_whoosh()
        self._init_extractor()
        self._init_embedding()

        # Thread pool for parallel processing
        self._executor = ThreadPoolExecutor(max_workers=4)

        # Statistics
        self._stats = IndexStats()

    def _init_qdrant(self) -> None:
        """Initialize Qdrant manager."""
        try:
            from .qdrant_manager import LocalQdrantManager

            self.qdrant = LocalQdrantManager(
                data_dir=self.config.qdrant_path, collection_name="umberto"
            )
            self.qdrant.ensure_ready()
            logger.info("Qdrant initialized")
        except ImportError as e:
            logger.error(f"Qdrant not available: {e}")
            self.qdrant = None

    def _init_whoosh(self) -> None:
        """Initialize Whoosh keyword search."""
        try:
            from .keyword_search import WhooshSearch

            self.whoosh = WhooshSearch(index_dir=self.config.whoosh_path)
            logger.info("Whoosh initialized")
        except ImportError as e:
            logger.error(f"Whoosh not available: {e}")
            self.whoosh = None

    def _init_extractor(self) -> None:
        """Initialize document extractor."""
        try:
            from .document_extractor import DocumentExtractor

            self.extractor = DocumentExtractor()
            logger.info(
                f"Extractor initialized with {len(self.extractor.get_available_formats())} formats"
            )
        except Exception as e:
            logger.error(f"Extractor init failed: {e}")
            self.extractor = None

    def _init_embedding(self) -> None:
        """Initialize embedding service."""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            self.embedding_device = self.config.embedding_device
            if self.embedding_device == "auto":
                self.embedding_device = "cuda" if torch.cuda.is_available() else "cpu"

            logger.info(f"Loading embedding model: {self.config.embedding_model}")

            self.tokenizer = AutoTokenizer.from_pretrained(self.config.embedding_model)
            self.embedding_model = AutoModel.from_pretrained(
                self.config.embedding_model
            )

            self.embedding_model.to(self.embedding_device)
            self.embedding_model.eval()

            # Get embedding dimension
            self.embedding_dim = self.embedding_model.config.hidden_size

            logger.info(
                f"Embedding model loaded: {self.config.embedding_model} ({self.embedding_dim} dims)"
            )

        except Exception as e:
            logger.error(f"Embedding model init failed: {e}")
            self.embedding_model = None

    def _generate_embedding(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts using GPU."""
        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized")

        import torch
        import numpy as np

        device = self.embedding_device
        batch_size = self.config.embedding_batch_size
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            # Tokenize
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)

            # Generate embeddings
            with torch.no_grad():
                outputs = self.embedding_model(**inputs)
                # Mean pooling
                embeddings = outputs.last_hidden_state.mean(dim=1)
                all_embeddings.append(embeddings.cpu().numpy())

        return (
            all_embeddings[0] if len(all_embeddings) == 1 else np.vstack(all_embeddings)
        )

    def index_document(
        self, file_path: str, title: Optional[str] = None
    ) -> IndexedDocument:
        """
        Index a single document.

        Steps:
        1. Extract text
        2. Chunk text
        3. Generate embeddings (GPU)
        4. Store in Qdrant (vectors)
        5. Index in Whoosh (keywords)
        """
        start_time = time.time()

        if not self.extractor:
            return IndexedDocument(
                doc_id="",
                file_path=file_path,
                title=title or Path(file_path).stem,
                chunk_count=0,
                processing_time_ms=0,
                success=False,
                error="Extractor not initialized",
            )

        # 1. Extract text
        extracted = self.extractor.extract(file_path)
        if not extracted.success:
            return IndexedDocument(
                doc_id=hashlib.md5(file_path.encode()).hexdigest()[:8],
                file_path=file_path,
                title=title or Path(file_path).stem,
                chunk_count=0,
                processing_time_ms=0,
                success=False,
                error=extracted.error,
            )

        # 2. Generate doc_id
        doc_id = f"doc_{hashlib.md5(file_path.encode()).hexdigest()[:12]}"

        # 3. Chunk text
        chunker = TextChunker(
            chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap
        )
        chunks = chunker.chunk_with_metadata(
            text=extracted.text,
            doc_id=doc_id,
            file_path=file_path,
            title=title or extracted.title,
        )

        if not chunks:
            return IndexedDocument(
                doc_id=doc_id,
                file_path=file_path,
                title=title or extracted.title,
                chunk_count=0,
                processing_time_ms=0,
                success=False,
                error="No content extracted",
            )

        try:
            # 4. Generate embeddings
            texts = [c["text"] for c in chunks]
            embeddings = self._generate_embedding(texts)

            # 5. Store in Qdrant
            if self.qdrant:
                payloads = [
                    {
                        "doc_id": c["doc_id"],
                        "chunk_id": c["chunk_id"],
                        "file_path": c["file_path"],
                        "title": c["title"],
                        "text": c["text"],
                        "metadata": {**c["metadata"], **extracted.metadata},
                    }
                    for c in chunks
                ]
                self.qdrant.upsert_embeddings(embeddings.tolist(), payloads)

            # 6. Index in Whoosh
            if self.whoosh:
                self.whoosh.add_documents(chunks)

            # Update stats
            self._stats.total_documents += 1
            self._stats.total_chunks += len(chunks)

            processing_time_ms = (time.time() - start_time) * 1000

            return IndexedDocument(
                doc_id=doc_id,
                file_path=file_path,
                title=title or extracted.title,
                chunk_count=len(chunks),
                processing_time_ms=processing_time_ms,
                success=True,
            )

        except Exception as e:
            return IndexedDocument(
                doc_id=doc_id,
                file_path=file_path,
                title=title or extracted.title,
                chunk_count=0,
                processing_time_ms=0,
                success=False,
                error=str(e),
            )

    def index_documents(
        self, file_paths: List[str], progress_callback=None
    ) -> List[IndexedDocument]:
        """
        Index multiple documents.

        Args:
            file_paths: List of file paths to index
            progress_callback: Optional callback(current, total)

        Returns:
            List of IndexedDocument results
        """
        results = []
        total = len(file_paths)

        for i, file_path in enumerate(file_paths):
            result = self.index_document(file_path)
            results.append(result)

            if progress_callback:
                progress_callback(i + 1, total)

            logger.info(f"Indexed {file_path}: {result.success}")

        self._stats.indexing_time_ms += sum(
            r.processing_time_ms for r in results if r.success
        )

        return results

    def search(self, query: str, top_k: Optional[int] = None) -> List[SearchResult]:
        """
        Search across indexed documents.

        Flow:
        1. Generate query embedding
        2. Search Qdrant (semantic)
        3. Search Whoosh (keyword)
        4. Fuse results with weighted scoring

        Args:
            query: Search query
            top_k: Maximum results (default from config)

        Returns:
            List of SearchResult sorted by score
        """
        top_k = top_k or self.config.top_k

        if not self.qdrant and not self.whoosh:
            raise RuntimeError("No search backend available")

        # 1. Generate query embedding
        query_embedding = self._generate_embedding([query])[0].tolist()

        # 2. Semantic search (Qdrant)
        semantic_results = []
        if self.qdrant:
            try:
                semantic_results = self.qdrant.search(
                    query_vector=query_embedding, limit=top_k * 2
                )
            except Exception as e:
                logger.error(f"Semantic search failed: {e}")

        # 3. Keyword search (Whoosh)
        keyword_results = []
        if self.whoosh:
            try:
                keyword_results = self.whoosh.search(query_str=query, limit=top_k * 2)
            except Exception as e:
                logger.error(f"Keyword search failed: {e}")

        # 4. Fuse results
        results = self._fuse_results(semantic_results, keyword_results, top_k)

        return results

    def _fuse_results(
        self, semantic: List, keyword: List, top_k: int
    ) -> List[SearchResult]:
        """Fuse semantic and keyword results."""
        from collections import defaultdict

        # Normalize scores
        max_semantic = max((r.score for r in semantic), default=1)
        max_keyword = max((r.score for r in keyword), default=1)

        # Map by chunk_id
        results_map = {}

        # Process semantic
        for r in semantic:
            chunk_id = r.payload.get("chunk_id", "")
            results_map[chunk_id] = SearchResult(
                doc_id=r.payload.get("doc_id", ""),
                chunk_id=chunk_id,
                file_path=r.payload.get("file_path", ""),
                title=r.payload.get("title", ""),
                text=r.payload.get("text", ""),
                semantic_score=r.score / max_semantic if max_semantic > 0 else 0,
                keyword_score=0,
                final_score=0,
                rank=0,
                source="semantic",
            )

        # Process keyword
        for r in keyword:
            chunk_id = r.chunk_id
            norm_score = r.score / max_keyword if max_keyword > 0 else 0

            if chunk_id in results_map:
                # Merge
                existing = results_map[chunk_id]
                existing.keyword_score = norm_score
                existing.source = "hybrid"
            else:
                results_map[chunk_id] = SearchResult(
                    doc_id=r.doc_id,
                    chunk_id=chunk_id,
                    file_path=r.file_path,
                    title=r.title,
                    text=r.text,
                    semantic_score=0,
                    keyword_score=norm_score,
                    final_score=0,
                    rank=0,
                    source="keyword",
                )

        # Calculate final scores with weights
        sw = self.config.semantic_weight
        kw = self.config.keyword_weight

        for result in results_map.values():
            result.final_score = result.semantic_score * sw + result.keyword_score * kw

        # Sort and rank
        sorted_results = sorted(
            results_map.values(), key=lambda x: x.final_score, reverse=True
        )[:top_k]

        for i, r in enumerate(sorted_results, 1):
            r.rank = i

        return list(sorted_results)

    def delete_document(self, doc_id: str) -> bool:
        """Delete document from all indexes."""
        deleted = False

        if self.qdrant:
            try:
                self.qdrant.delete_by_doc_id(doc_id)
                deleted = True
            except Exception as e:
                logger.error(f"Qdrant delete failed: {e}")

        if self.whoosh:
            try:
                self.whoosh.delete_by_doc_id(doc_id)
                deleted = True
            except Exception as e:
                logger.error(f"Whoosh delete failed: {e}")

        if deleted:
            self._stats.total_documents = max(0, self._stats.total_documents - 1)

        return deleted

    def get_stats(self) -> IndexStats:
        """Get index statistics."""
        if self.qdrant:
            try:
                info = self.qdrant.get_collection_info()
                self._stats.qdrant_points = info.get("points_count", 0)
            except:
                pass

        if self.whoosh:
            try:
                stats = self.whoosh.get_stats()
                self._stats.whoosh_docs = stats.get("document_count", 0)
            except:
                pass

        self._stats.embedding_model = self.config.embedding_model

        return self._stats

    def clear(self) -> bool:
        """Clear all indexes."""
        success = True

        if self.qdrant:
            if not self.qdrant.clear_collection():
                success = False

        if self.whoosh:
            if not self.whoosh.clear():
                success = False

        self._stats = IndexStats()

        return success

    def health_check(self) -> Dict[str, Any]:
        """Check health of all components."""
        return {
            "qdrant": self.qdrant.health_check() if self.qdrant else {"healthy": False},
            "whoosh": self.whoosh.get_stats()
            if self.whoosh
            else {"error": "not available"},
            "extractor": {
                "available": self.extractor is not None,
                "formats": self.extractor.get_available_formats()
                if self.extractor
                else [],
            }
            if self.extractor
            else {"error": "not available"},
            "embedding": {
                "model": self.config.embedding_model,
                "device": self.embedding_device,
                "dimension": getattr(self, "embedding_dim", None),
            },
        }


# Global instance
_index_service: Optional[UnifiedIndexService] = None


def get_index_service(config: Optional[IndexConfig] = None) -> UnifiedIndexService:
    """Get global index service instance."""
    global _index_service
    if _index_service is None:
        _index_service = UnifiedIndexService(config)
    return _index_service
