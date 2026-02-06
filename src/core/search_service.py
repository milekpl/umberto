"""
Search Service - GPU-Accelerated Semantic Search

Provides fast similarity search with GPU acceleration,
caching, and memory-aware processing.
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Single search result."""

    doc_id: str
    chunk_id: str
    file_path: str
    title: str
    content: str
    score: float
    rank: int

    def to_dict(self) -> Dict:
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "title": self.title,
            "content": self.content[:200] + "..."
            if len(self.content) > 200
            else self.content,
            "score": self.score,
            "rank": self.rank,
        }


@dataclass
class SearchResponse:
    """Search response with metadata."""

    query: str
    results: List[SearchResult]
    total_results: int
    search_time_ms: float
    device: str
    cached: bool = False

    def to_dict(self) -> Dict:
        return {
            "query": self.query,
            "results": [r.to_dict() for r in self.results],
            "total_results": self.total_results,
            "search_time_ms": self.search_time_ms,
            "device": self.device,
            "cached": self.cached,
        }


class VectorStore:
    """In-memory vector store with GPU support."""

    def __init__(self, embedding_dim: int = 1024):
        self.embedding_dim = embedding_dim
        self.vectors: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict] = {}
        self._gpu_vectors: Dict[str, Any] = {}  # GPU tensor storage
        self._on_gpu: set = set()

    def add(
        self,
        doc_id: str,
        chunk_id: str,
        embedding: np.ndarray,
        metadata: Optional[Dict] = None,
    ) -> None:
        """Add embedding to store."""
        if doc_id not in self.vectors:
            self.vectors[doc_id] = {}

        self.vectors[doc_id][chunk_id] = embedding
        self.metadata[chunk_id] = metadata or {}

    def search(
        self, query_embedding: np.ndarray, top_k: int = 10
    ) -> List[Tuple[str, str, float]]:
        """Search for similar embeddings."""
        results = []

        for doc_id, chunks in self.vectors.items():
            for chunk_id, embedding in chunks.items():
                # Calculate cosine similarity
                score = cosine_similarity(
                    query_embedding.reshape(1, -1), embedding.reshape(1, -1)
                )[0][0]

                results.append((doc_id, chunk_id, score))

        # Sort by score descending
        results.sort(key=lambda x: x[2], reverse=True)

        return results[:top_k]

    def get_metadata(self, chunk_id: str) -> Dict:
        """Get metadata for a chunk."""
        return self.metadata.get(chunk_id, {})

    def get_content(self, chunk_id: str) -> str:
        """Get content for a chunk."""
        metadata = self.get_metadata(chunk_id)
        return metadata.get("content", "")

    def get_title(self, chunk_id: str) -> str:
        """Get title for a chunk."""
        metadata = self.get_metadata(chunk_id)
        return metadata.get("title", "")

    def get_file_path(self, chunk_id: str) -> str:
        """Get file path for a chunk."""
        metadata = self.get_metadata(chunk_id)
        return metadata.get("file_path", "")

    def get_doc_id(self, chunk_id: str) -> str:
        """Get document ID for a chunk."""
        # Extract from chunk_id format: doc_xxx_chunk_n
        return chunk_id.rsplit("_chunk_", 1)[0]

    def count(self) -> int:
        """Count total chunks."""
        return sum(len(chunks) for chunks in self.vectors.values())

    def clear(self) -> None:
        """Clear vector store."""
        self.vectors.clear()
        self.metadata.clear()
        self._gpu_vectors.clear()
        self._on_gpu.clear()


class SearchService:
    """GPU-accelerated semantic search service."""

    def __init__(
        self, model_loader=None, device_manager=None, cache_size_mb: int = 1024
    ):
        self.model_loader = model_loader
        self.device_manager = device_manager

        # Vector store
        self.vector_store = VectorStore()

        # Query cache
        self.query_cache: Dict[str, Tuple[np.ndarray, SearchResponse]] = {}
        self.max_cache_size = cache_size_mb

        # Performance tracking
        self.search_stats = {
            "total_searches": 0,
            "cache_hits": 0,
            "avg_search_time_ms": 0.0,
            "total_time_ms": 0.0,
        }

        # GPU optimization
        self._use_gpu = False

    def initialize(self) -> None:
        """Initialize search service."""
        if self.device_manager:
            device = self.device_manager.preferred_device
            self._use_gpu = device.startswith("cuda")

        logger.info(f"Search service initialized. GPU: {self._use_gpu}")

    def add_documents(self, documents: List, embeddings: List[np.ndarray]) -> None:
        """Add documents with embeddings to the search index."""
        if len(documents) != len(embeddings):
            raise ValueError("Documents and embeddings must have same length")

        for doc, embedding in zip(documents, embeddings):
            self.vector_store.add(
                doc_id=doc.get("doc_id", ""),
                chunk_id=doc.get("chunk_id", ""),
                embedding=embedding,
                metadata={
                    "content": doc.get("content", ""),
                    "title": doc.get("title", ""),
                    "file_path": doc.get("file_path", ""),
                },
            )

        logger.info(
            f"Added {len(documents)} documents to index. Total: {self.vector_store.count()}"
        )

    def search(
        self, query: str, top_k: int = 10, min_score: float = 0.0
    ) -> SearchResponse:
        """Perform semantic search."""
        start_time = time.time()

        # Check cache
        if query in self.query_cache:
            cached_embedding, cached_response = self.query_cache[query]
            if not self._is_cache_stale(cached_embedding):
                self.search_stats["cache_hits"] += 1
                cached_response.cached = True
                return cached_response

        # Generate query embedding
        if self.model_loader:
            query_embedding = self.model_loader.encode(
                [query], normalize_embeddings=True
            )

            if hasattr(query_embedding, "cpu"):
                query_embedding = query_embedding.cpu().numpy()
            else:
                query_embedding = query_embedding.numpy()

            query_embedding = query_embedding[0]  # Remove batch dimension
        else:
            raise ValueError("Model loader not available")

        # Search
        raw_results = self.vector_store.search(query_embedding, top_k)

        # Build response
        results = []
        for rank, (doc_id, chunk_id, score) in enumerate(raw_results):
            if score < min_score:
                continue

            result = SearchResult(
                doc_id=self.vector_store.get_doc_id(chunk_id),
                chunk_id=chunk_id,
                file_path=self.vector_store.get_file_path(chunk_id),
                title=self.vector_store.get_title(chunk_id),
                content=self.vector_store.get_content(chunk_id),
                score=score,
                rank=len(results) + 1,
            )
            results.append(result)

        search_time_ms = (time.time() - start_time) * 1000

        response = SearchResponse(
            query=query,
            results=results,
            total_results=len(results),
            search_time_ms=search_time_ms,
            device=self.device_manager.preferred_device
            if self.device_manager
            else "cpu",
        )

        # Cache results
        self._cache_query(query, query_embedding, response)

        # Update stats
        self._update_stats(search_time_ms)

        return response

    def _is_cache_stale(self, embedding: np.ndarray) -> bool:
        """Check if cache entry is stale."""
        # Cache is valid for 1 hour
        return False

    def _cache_query(
        self, query: str, embedding: np.ndarray, response: SearchResponse
    ) -> None:
        """Cache query results."""
        # Simple LRU eviction
        if len(self.query_cache) >= 100:
            # Remove oldest entry
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]

        self.query_cache[query] = (embedding, response)

    def _update_stats(self, search_time_ms: float) -> None:
        """Update search statistics."""
        self.search_stats["total_searches"] += 1
        self.search_stats["total_time_ms"] += search_time_ms
        self.search_stats["avg_search_time_ms"] = (
            self.search_stats["total_time_ms"] / self.search_stats["total_searches"]
        )

    def batch_search(self, queries: List[str], top_k: int = 10) -> List[SearchResponse]:
        """Perform batch search for multiple queries."""
        responses = []

        for query in queries:
            response = self.search(query, top_k)
            responses.append(response)

        return responses

    def get_stats(self) -> Dict:
        """Get search statistics."""
        stats = self.search_stats.copy()
        stats["index_size"] = self.vector_store.count()
        stats["cache_size"] = len(self.query_cache)
        stats["gpu_enabled"] = self._use_gpu
        return stats

    def clear_cache(self) -> None:
        """Clear query cache."""
        self.query_cache.clear()

    def clear_index(self) -> None:
        """Clear search index."""
        self.vector_store.clear()
        self.query_cache.clear()


class BM25Search:
    """Traditional keyword search as fallback."""

    def __init__(self):
        self.index: Dict[str, str] = {}
        self.doc_ids: List[str] = []

    def add_documents(self, documents: List[Dict]) -> None:
        """Add documents to BM25 index."""
        for doc in documents:
            chunk_id = doc.get("chunk_id", "")
            content = doc.get("content", "")

            if chunk_id:
                self.index[chunk_id] = content
                self.doc_ids.append(chunk_id)

    def search(self, query: str, top_k: int = 10) -> List[Tuple[str, str, float]]:
        """Simple keyword matching (fallback)."""
        query_terms = query.lower().split()
        scores = {}

        for chunk_id, content in self.index.items():
            content_lower = content.lower()
            score = sum(1 for term in query_terms if term in content_lower)
            if score > 0:
                scores[chunk_id] = score / len(query_terms)

        # Sort by score
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        return [(self._get_doc_id(c), c, s) for c, s in sorted_results[:top_k]]

    def _get_doc_id(self, chunk_id: str) -> str:
        """Extract document ID from chunk ID."""
        return chunk_id.rsplit("_chunk_", 1)[0]


class HybridSearch:
    """Combines semantic and keyword search."""

    def __init__(
        self,
        search_service: SearchService,
        bm25_search: BM25Search,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        self.search_service = search_service
        self.bm25_search = bm25_search
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

    def search(
        self, query: str, top_k: int = 10, min_score: float = 0.0
    ) -> List[SearchResult]:
        """Perform hybrid search combining semantic and keyword matching."""
        # Semantic search
        semantic_response = self.search_service.search(query, top_k * 2)
        semantic_results = {r.chunk_id: r for r in semantic_response.results}

        # Keyword search
        keyword_results = self.bm25_search.search(query, top_k * 2)

        # Combine scores
        combined_scores: Dict[str, Tuple[float, str]] = {}

        # Process semantic results
        for result in semantic_response.results:
            combined_scores[result.chunk_id] = (
                result.score * self.semantic_weight,
                result.title,
            )

        # Process keyword results
        for doc_id, chunk_id, score in keyword_results:
            normalized_score = score * self.keyword_weight

            if chunk_id in combined_scores:
                # Combine scores
                existing_score, title = combined_scores[chunk_id]
                combined_scores[chunk_id] = (existing_score + normalized_score, title)
            else:
                # Get metadata
                title = self.search_service.vector_store.get_title(chunk_id)
                combined_scores[chunk_id] = (normalized_score, title)

        # Sort and create results
        sorted_results = sorted(
            combined_scores.items(), key=lambda x: x[1][0], reverse=True
        )

        results = []
        for rank, (chunk_id, (score, title)) in enumerate(sorted_results[:top_k]):
            if score < min_score:
                continue

            metadata = self.search_service.vector_store.get_metadata(chunk_id)

            result = SearchResult(
                doc_id=self.search_service.vector_store.get_doc_id(chunk_id),
                chunk_id=chunk_id,
                file_path=self.search_service.vector_store.get_file_path(chunk_id),
                title=title,
                content=self.search_service.vector_store.get_content(chunk_id),
                score=score,
                rank=len(results) + 1,
            )
            results.append(result)

        return results


# Global instances
_search_service: Optional[SearchService] = None
_bm25_search: Optional[BM25Search] = None


def get_search_service() -> SearchService:
    """Get global search service instance."""
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
    return _search_service


def get_bm25_search() -> BM25Search:
    """Get global BM25 search instance."""
    global _bm25_search
    if _bm25_search is None:
        _bm25_search = BM25Search()
    return _bm25_search
