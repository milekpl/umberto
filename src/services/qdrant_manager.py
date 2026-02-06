"""
Qdrant Manager - Persistent Vector Storage for Embeddings

Provides persistent storage and retrieval of document embeddings using Qdrant.
Embeddings are computed ONCE during indexing and stored persistently.
Search queries retrieve from storage - NO re-embedding of documents.
"""

import uuid
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class QdrantConfig:
    """Qdrant configuration."""

    collection_name: str = "umberto_documents"
    vector_size: int = 1024  # BGE-m3 dimension
    distance: str = "Cosine"
    path: Optional[str] = None  # Local storage path
    url: Optional[str] = None  # Remote URL
    port: int = 6333
    grpc_port: int = 6334
    prefer_grpc: bool = True
    force_recreate: bool = False


@dataclass
class EmbeddingPoint:
    """Single embedding point stored in Qdrant."""

    point_id: int
    vector: List[float]
    payload: Dict[str, Any]

    def to_dict(self) -> Dict:
        return {"id": self.point_id, "vector": self.vector, "payload": self.payload}


@dataclass
class SearchResult:
    """Search result from Qdrant."""

    point_id: int
    score: float
    payload: Dict[str, Any]

    @property
    def doc_id(self) -> str:
        return self.payload.get("doc_id", "")

    @property
    def chunk_id(self) -> str:
        return self.payload.get("chunk_id", "")

    @property
    def file_path(self) -> str:
        return self.payload.get("file_path", "")

    @property
    def text(self) -> str:
        return self.payload.get("text", "")


class QdrantManager:
    """
    Manages persistent vector storage using Qdrant.

    Key principle: Embeddings are stored once, queried many times.
    No re-embedding of documents during search.
    """

    DEFAULT_CONFIG = QdrantConfig()

    def __init__(self, config: Optional[QdrantConfig] = None):
        self.config = config or self.DEFAULT_CONFIG
        self._client = None
        self._collection_initialized = False
        self._point_counter = 0

    @property
    def client(self):
        """Lazy initialization of Qdrant client."""
        if self._client is None:
            self._initialize_client()
        return self._client

    def _initialize_client(self) -> None:
        """Initialize Qdrant client."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import VectorParams, Distance, HnswConfigDiff

            if self.config.path:
                # Local persistent storage
                self._client = QdrantClient(path=self.config.path)
                logger.info(
                    f"Qdrant initialized with local storage: {self.config.path}"
                )
            elif self.config.url:
                # Remote server
                self._client = QdrantClient(
                    url=self.config.url,
                    port=self.config.port,
                    grpc_port=self.config.grpc_port
                    if self.config.prefer_grpc
                    else None,
                    prefer_grpc=self.config.prefer_grpc,
                )
                logger.info(f"Qdrant connected to remote: {self.config.url}")
            else:
                # In-memory (for testing)
                self._client = QdrantClient(":memory:")
                logger.info("Qdrant initialized in-memory (testing mode)")

        except ImportError as e:
            raise ImportError(
                "Qdrant client not installed. Install with: pip install qdrant-client"
            ) from e

    def initialize_collection(self) -> bool:
        """
        Initialize the collection if it doesn't exist.
        Returns True if collection was created, False if already existed.
        """
        from qdrant_client.models import (
            VectorParams,
            Distance,
            HnswConfigDiff,
            ScalarQuantization,
            ScalarType,
        )

        try:
            collection_name = self.config.collection_name

            # Check if collection exists
            if self.client.collection_exists(collection_name):
                if self.config.force_recreate:
                    logger.warning(f"Recreating collection: {collection_name}")
                    self.client.delete_collection(collection_name)
                else:
                    logger.info(f"Collection already exists: {collection_name}")
                    self._collection_initialized = True
                    # Get current point count
                    info = self.client.get_collection(collection_name)
                    self._point_counter = info.points_count
                    return False

            # Create collection with optimized HNSW config
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.config.vector_size,
                    distance=getattr(Distance, self.config.distance.upper()),
                    hnsw_config=HnswConfigDiff(
                        m=16, ef_construct=200, full_scan_threshold=10000
                    ),
                ),
            )

            # Enable scalar quantization for memory efficiency (newer API)
            try:
                from qdrant_client.models import ScalarQuantizationConfig

                self.client.update_collection(
                    collection_name=collection_name,
                    quantization_config=ScalarQuantizationConfig(
                        scalar=ScalarType.INT8, always_ram=True
                    ),
                )
            except Exception as e:
                logger.warning(
                    f"Quantization config failed (may need newer Qdrant): {e}"
                )

            self._collection_initialized = True
            self._point_counter = 0
            logger.info(f"Collection created: {collection_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize collection: {e}")
            raise

    def _next_point_id(self) -> int:
        """Generate unique point ID."""
        self._point_counter += 1
        return self._point_counter

    def upsert_embeddings(
        self,
        embeddings: List[List[float]],
        payloads: List[Dict[str, Any]],
        batch_size: int = 64,
    ) -> Tuple[int, int]:
        """
        Upsert embeddings with payloads to Qdrant.

        Args:
            embeddings: List of embedding vectors
            payloads: List of metadata payloads (aligned with embeddings)
            batch_size: Batch size for efficient insertion

        Returns:
            Tuple of (point_count, time_ms)
        """
        from qdrant_client.models import PointStruct

        if not self._collection_initialized:
            self.initialize_collection()

        if len(embeddings) != len(payloads):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and payloads ({len(payloads)}) must have same length"
            )

        start_time = time.time()
        total_points = 0

        # Process in batches
        for i in range(0, len(embeddings), batch_size):
            batch_embeddings = embeddings[i : i + batch_size]
            batch_payloads = payloads[i : i + batch_size]

            points = []
            for emb, payload in zip(batch_embeddings, batch_payloads):
                point_id = self._next_point_id()

                # Ensure payload has required fields
                payload["point_id"] = point_id

                points.append(PointStruct(id=point_id, vector=emb, payload=payload))

            # Upsert batch
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points,
                wait=True,  # Wait for confirmation
            )

            total_points += len(points)

        elapsed_ms = (time.time() - start_time) * 1000

        logger.info(f"Upserted {total_points} points in {elapsed_ms:.1f}ms")
        return int(total_points), int(elapsed_ms)

    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        query_filter: Optional[Dict] = None,
    ) -> List[SearchResult]:
        """
        Search for similar vectors.

        Args:
            query_vector: Query embedding vector
            limit: Maximum number of results
            query_filter: Optional Qdrant filter dict

        Returns:
            List of SearchResult objects sorted by score
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        if not self._collection_initialized:
            raise RuntimeError(
                "Collection not initialized. Call initialize_collection() first."
            )

        # Build filter if provided
        qdrant_filter = None
        if query_filter:
            conditions = []
            for key, value in query_filter.items():
                if isinstance(value, list):
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value[0]))
                    )
                else:
                    conditions.append(
                        FieldCondition(key=key, match=MatchValue(value=value))
                    )
            if conditions:
                qdrant_filter = Filter(must=conditions)

        # Execute search
        results = self.client.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            limit=limit,
            query_filter=qdrant_filter,
            with_payload=True,
            with_vectors=False,
        )

        # Convert to SearchResult objects
        search_results = []
        for point in results.points:
            search_results.append(
                SearchResult(
                    point_id=point.id, score=point.score, payload=point.payload or {}
                )
            )

        return search_results

    def search_batch(
        self, query_vectors: List[List[float]], limit: int = 10
    ) -> List[List[SearchResult]]:
        """
        Batch search for multiple query vectors.

        Args:
            query_vectors: List of query vectors
            limit: Max results per query

        Returns:
            List of result lists
        """
        results = []
        for query_vec in query_vectors:
            results.append(self.search(query_vec, limit=limit))
        return results

    def get_points_by_doc_id(self, doc_id: str) -> List[SearchResult]:
        """
        Get all chunks for a specific document.

        Args:
            doc_id: Document ID

        Returns:
            List of SearchResult for all chunks in document
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        results = self.client.query_points(
            collection_name=self.config.collection_name,
            query=[0.0] * self.config.vector_size,  # Dummy query
            query_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            limit=10000,  # Get all chunks for document
            with_payload=True,
            with_vectors=False,
        )

        return [
            SearchResult(point_id=p.id, score=0.0, payload=p.payload or {})
            for p in results.points
        ]

    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all points for a document.

        Args:
            doc_id: Document ID to delete

        Returns:
            Number of points deleted
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        result = self.client.delete(
            collection_name=self.config.collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )

        # Handle different API versions - try both attributes
        return getattr(result, "affected", None) or getattr(
            result, "points_affected", 0
        )

    def get_collection_info(self) -> Dict[str, Any]:
        """Get collection statistics."""
        if not self._collection_initialized:
            return {"status": "not_initialized"}

        try:
            info = self.client.get_collection(self.config.collection_name)
            # Handle different API versions
            points_count = getattr(info, "points_count", 0) or getattr(
                info, "points_count", 0
            )
            vectors_count = getattr(info, "vectors_count", None)
            if vectors_count is None:
                vectors_count = getattr(info, "vectors_count", 0)
            return {
                "status": "ready",
                "points_count": points_count,
                "vectors_count": vectors_count,
                "config": {
                    "vector_size": info.config.params.vectors.size,
                    "distance": str(info.config.params.vectors.distance),
                },
            }
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def get_storage_size(self) -> Dict[str, int]:
        """Get approximate storage size."""
        if self.config.path:
            path = Path(self.config.path)
            if path.exists():
                total_size = sum(
                    f.stat().st_size for f in path.rglob("*") if f.is_file()
                )
                return {"bytes": total_size, "human": f"{total_size / (1024**2):.1f}MB"}
        return {"bytes": 0, "human": "0B"}

    def clear_collection(self) -> bool:
        """Delete all points in collection."""
        if not self._collection_initialized:
            return False

        try:
            self.client.delete_collection(self.config.collection_name)
            self._collection_initialized = False
            self._point_counter = 0
            logger.warning("Collection cleared")
            return True
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            return False

    def health_check(self) -> Dict[str, Any]:
        """Check Qdrant health."""
        try:
            info = self.client.get_collection(self.config.collection_name)
            return {"healthy": True, "status": "ready", "points": info.points_count}
        except Exception as e:
            return {"healthy": False, "status": "error", "error": str(e)}

    def close(self) -> None:
        """Close Qdrant client."""
        if self._client:
            # Qdrant client doesn't have explicit close
            self._client = None


class LocalQdrantManager(QdrantManager):
    """
    QdrantManager with automatic local storage.
    Use this for standalone desktop application.
    """

    def __init__(
        self,
        data_dir: str = "./data/qdrant",
        collection_name: str = "umberto_documents",
    ):
        # Ensure data directory exists
        Path(data_dir).mkdir(parents=True, exist_ok=True)

        config = QdrantConfig(
            collection_name=collection_name,
            path=data_dir,
            vector_size=1024,  # BGE-m3
        )
        super().__init__(config)

    def ensure_ready(self) -> bool:
        """Ensure collection is ready for use."""
        return self.initialize_collection()


# Global instance factory
_qdrant_manager: Optional[LocalQdrantManager] = None


def get_qdrant_manager(
    data_dir: str = "./data/qdrant", collection_name: str = "umberto_documents"
) -> LocalQdrantManager:
    """Get global Qdrant manager instance."""
    global _qdrant_manager
    if _qdrant_manager is None:
        _qdrant_manager = LocalQdrantManager(data_dir, collection_name)
    return _qdrant_manager
