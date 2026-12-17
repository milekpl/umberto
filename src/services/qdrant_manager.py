"""
Qdrant Manager - Persistent Vector Storage for Embeddings

Provides persistent storage and retrieval of document embeddings using Qdrant.
Embeddings are computed ONCE during indexing and stored persistently.
Search queries retrieve from storage - NO re-embedding of documents.
"""

import uuid
import time
import threading
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, asdict
import logging
from src.config import QDRANT_DIR as _QDRANT_DIR
from src.utils.file_lock import remove_lock_file_if_free

logger = logging.getLogger(__name__)

_DEFAULT_QDRANT_DIR = str(_QDRANT_DIR)


@dataclass
class QdrantConfig:
    """Qdrant configuration."""

    collection_name: str = "umberto_documents"
    vector_size: int = 1024  # Default for better quality embeddings (e.g., BGE)
    distance: str = "Cosine"

    # Connection mode: "local", "docker", "cloud"
    connection_mode: str = "local"

    # Local mode
    path: Optional[str] = None  # Local storage path

    # Remote mode (Docker/Cloud)
    url: str = "http://127.0.0.1:6333"  # 127.0.0.1, not localhost (see src/config.py)
    api_key: str = ""  # For Qdrant Cloud

    # Connection settings
    port: int = 6333
    grpc_port: int = 6334
    prefer_grpc: bool = False  # Use HTTP for compatibility
    force_recreate: bool = False

    # WP8: scalar int8 quantization for NEW collections (~3-4x RAM cut,
    # small recall loss on 384-d MiniLM). Default off -> existing
    # collections and default behavior untouched. Create-time only:
    # existing collections are never migrated (would need re-index).
    quantize: bool = False


@dataclass
class EmbeddingPoint:
    """Single embedding point stored in Qdrant."""

    point_id: str
    vector: List[float]
    payload: Dict[str, Any]

    def to_dict(self) -> Dict:
        return {"id": self.point_id, "vector": self.vector, "payload": self.payload}


@dataclass
class SearchResult:
    """Search result from Qdrant."""

    point_id: str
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


def _coerce_range_bound(key: str, value: Any) -> Optional[int]:
    """Coerce a {'min','max'} range bound to int; None if absent/unusable."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def build_qdrant_filter(query_filter: Optional[Dict[str, Any]] = None):
    """Build a Qdrant Filter from a plain dict (CODE_REVIEW.md 2.6, plan R6).

    - scalar string            -> MatchText (text match)
    - int / float / bool       -> MatchValue (exact)
    - list                     -> MatchAny (OR-join); nested lists flattened
    - publication_year/month   -> Range equality (coerced to int);
      {"min": y1, "max": y2} dict -> open/closed Range (WP10)
    - dict on any other field  -> ValueError (never silently dropped)
    - empty / None / all-None  -> None
    """
    from qdrant_client.models import (
        Filter, FieldCondition, MatchAny, MatchText, MatchValue, Range,
    )

    if not query_filter:
        return None

    conditions = []
    for key, value in query_filter.items():
        if value is None:
            continue
        if isinstance(value, dict):
            # WP10: {"min": y1, "max": y2} range spec. Only the integer
            # year/month fields support it; a dict elsewhere is a caller
            # error — raise rather than emit a condition Qdrant rejects
            # opaquely (or, worse, one that silently matches nothing).
            if key not in ("publication_year", "publication_month"):
                raise ValueError(
                    f"Range filter ({{'min': .., 'max': ..}}) is only supported "
                    f"for publication_year/publication_month, got {key!r}"
                )
            gte = _coerce_range_bound(key, value.get("min"))
            lte = _coerce_range_bound(key, value.get("max"))
            if gte is None and lte is None:
                # Neither bound usable — treat like other malformed input:
                # skip the condition (equality path also skips bad ints).
                continue
            conditions.append(
                FieldCondition(key=key, range=Range(gte=gte, lte=lte))
            )
        elif key in ("publication_year", "publication_month"):
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            conditions.append(
                FieldCondition(key=key, range=Range(gte=number, lte=number))
            )
        elif isinstance(value, list):
            flat = []
            for v in value:
                if isinstance(v, (list, tuple, set)):
                    flat.extend(x for x in v if x is not None)
                elif v is not None:
                    flat.append(v)
            if flat:
                conditions.append(
                    FieldCondition(key=key, match=MatchAny(any=flat))
                )
        elif isinstance(value, bool):
            conditions.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )
        elif isinstance(value, str):
            conditions.append(
                FieldCondition(key=key, match=MatchText(text=value))
            )
        else:
            conditions.append(
                FieldCondition(key=key, match=MatchValue(value=value))
            )

    return Filter(must=conditions) if conditions else None


# R17: payload fields fetched by the search hot path. Full chunk "text" is
# intentionally excluded — search snippets come from the Tantivy stored text
# (UnifiedIndexService.search step 7), while doc-get (get_points_by_doc_id)
# keeps fetching the full payload for full-text reconstruction.
SEARCH_PAYLOAD_FIELDS = [
    # "text" is kept in the search payload (re-added after R17): the
    # old bulk-retrieve fallback passed chunk_ids as Qdrant point IDs
    # (400: not a valid point ID) and keyed the map by point ID, so
    # snippet enrichment never worked. One search RPC carrying ~2KB
    # text per top point beats a broken second round-trip.
    "uuid", "doc_id", "chunk_id", "file_path", "title", "metadata",
    "text",
    "doi", "article_title", "journal", "journal_abbrev", "authors",
    "keywords", "publication_year", "mtime", "content_hash",
]

# Collections whose payload indexes have been ensured in this process.
# Service objects are cheap to recreate; 10 blocking index RPCs per init
# are not (each create_payload_index with wait=True stalled ~10s against a
# busy live server — probed in mcp_probe.py).
_PAYLOAD_INDEXES_ENSURED: set = set()

# Shared remote Qdrant clients, keyed by (url, port, api_key).
# One QdrantClient owns one httpx connection pool; creating a client per
# manager (per collection, per service) leaks keep-alive connections until
# NEW connections stall in socket.create_connection (probed: e2e hang).
# Local (embedded, path-based) managers are intentionally NOT shared — each
# path is a distinct engine.
_SHARED_REMOTE_CLIENTS: dict = {}
_SHARED_REMOTE_CLIENTS_LOCK = threading.Lock()


class QdrantManager:
    """
    Manages persistent vector storage using Qdrant.

    Key principle: Embeddings are stored once, queried many times.
    No re-embedding of documents during search.
    """

    # Max file_paths per delete RPC: a single MatchAny over thousands of
    # values times out at the Qdrant client (observed: 5,153 values ->
    # "timed out" on the live Zotero collection).
    _DELETE_PATH_CHUNK = 512

    def __init__(self, config: Optional[QdrantConfig] = None):
        # R20: fresh config per instance — the old class-level DEFAULT_CONFIG
        # was a shared mutable dataclass (mutating one manager's config
        # silently affected every other manager).
        self.config = config if config is not None else QdrantConfig()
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
        """Initialize Qdrant client based on connection mode."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import VectorParams, Distance, HnswConfigDiff

            # HDD-backed Docker volume: a 25k-point delete can exceed 10s
            # while the server still completes it (observed live during
            # prune). 60s keeps connection-refused fast-fails (a dead
            # server raises immediately) but stops abandoning slow deletes.
            _CONNECT_TIMEOUT = 60  # seconds

            if self.config.connection_mode == "local" and self.config.path:
                # Local persistent storage
                self._client = QdrantClient(path=self.config.path)
                logger.info(
                    f"Qdrant initialized with local storage: {self.config.path}"
                )
            elif self.config.connection_mode in ("docker", "cloud"):
                # Remote server (Docker or Cloud)
                if not self.config.url:
                    raise RuntimeError(
                        "Qdrant connection_mode is 'docker' or 'cloud' but no URL "
                        "is configured. Set QdrantConfig.url (e.g. "
                        "http://127.0.0.1:6333) or use connection_mode='local' "
                        "with a storage path."
                    )
                # Force REST API to avoid gRPC version issues
                kwargs = {
                    "url": self.config.url,
                    "port": self.config.port,
                    "prefer_grpc": False,  # Force REST API
                    "timeout": _CONNECT_TIMEOUT,
                }
                # Add API key for cloud mode
                if self.config.connection_mode == "cloud" and self.config.api_key:
                    kwargs["api_key"] = self.config.api_key

                # Share ONE client (and its connection pool) per (url, api_key)
                # across all managers in this process — see
                # _SHARED_REMOTE_CLIENTS above.
                share_key = (
                    self.config.url,
                    kwargs.get("port"),
                    kwargs.get("api_key", ""),
                )
                with _SHARED_REMOTE_CLIENTS_LOCK:
                    shared = _SHARED_REMOTE_CLIENTS.get(share_key)
                    if shared is None:
                        shared = QdrantClient(**kwargs)
                        _SHARED_REMOTE_CLIENTS[share_key] = shared
                    self._client = shared
                logger.info(
                    f"Qdrant connected to {self.config.connection_mode}: {self.config.url} (shared client)"
                )
            elif self.config.path:
                # Fallback: local path
                self._client = QdrantClient(path=self.config.path)
                logger.info(f"Qdrant initialized with local storage: {self.config.path}")
            elif self.config.url:
                # Fallback: remote URL without explicit mode
                kwargs = {"url": self.config.url, "timeout": _CONNECT_TIMEOUT}
                if self.config.api_key:
                    kwargs["api_key"] = self.config.api_key
                self._client = QdrantClient(**kwargs)
                logger.info(f"Qdrant connected to remote: {self.config.url}")
            else:
                # R20: never fall back to a silent in-memory Qdrant — an
                # empty config meant "we lost everything on restart".
                raise RuntimeError(
                    "No Qdrant target configured: set connection_mode + url "
                    "(docker/cloud) or a storage path (local mode). "
                    "In-memory fallback is intentionally disabled."
                )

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
        )

        quantization_config = None
        if getattr(self.config, "quantize", False):
            # WP8: scalar int8 quantization (create-time only). always_ram
            # keeps the quantized vectors resident — the whole point is
            # the RAM cut, not swapping.
            # qdrant-client 1.16: the top-level QuantizationConfig name is
            # a Union alias (not a model); the scalar-int8 model is
            # ScalarQuantization(scalar=ScalarQuantizationConfig(...)) and
            # the enum is ScalarType (QuantizationType does not exist).
            from qdrant_client.models import (
                ScalarQuantization,
                ScalarQuantizationConfig,
                ScalarType,
            )

            quantization_config = ScalarQuantization(
                scalar=ScalarQuantizationConfig(
                    type=ScalarType.INT8, always_ram=True
                )
            )

        try:
            collection_name = self.config.collection_name

            # Check if collection exists
            try:
                info = self.client.get_collection(collection_name)
                # Collection exists
                if self.config.force_recreate:
                    logger.warning(f"Recreating collection: {collection_name}")
                    self.client.delete_collection(collection_name)
                else:
                    logger.info(f"Collection already exists: {collection_name}")
                    self._collection_initialized = True
                    self._point_counter = info.points_count
                    self._ensure_payload_indexes(collection_name)
                    return False
            except Exception as e:
                # Collection doesn't exist, will create it
                if "not found" not in str(e).lower():
                    logger.warning(f"Error checking collection (may not exist): {e}")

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
                quantization_config=quantization_config,
            )

            self._collection_initialized = True
            self._point_counter = 0
            self._ensure_payload_indexes(collection_name)
            logger.info(f"Collection created: {collection_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize collection: {e}")
            raise

    # Payload fields that filters are expected to use (CODE_REVIEW.md 2.6).
    _FILTER_INDEX_FIELDS = {
        "uuid": "keyword",
        "doc_id": "keyword",
        "chunk_id": "keyword",
        "file_path": "keyword",
        "doi": "keyword",
        "journal": "keyword",
        "journal_abbrev": "keyword",
        "authors": "keyword",
        "keywords": "keyword",
        "publication_year": "integer",
        # Search-side duplicate merging scrolls by content_hash (MD5 of the
        # full extracted text); keyword index keeps that scroll O(matching).
        "content_hash": "keyword",
    }

    def _ensure_payload_indexes(self, collection_name: str,
                                 extra_fields: Optional[Dict[str, str]] = None) -> None:
        """Create payload indexes for filter fields (best-effort, idempotent).

        Unfiltered payload scans are O(points); these indexes keep
        filtered search fast on large collections. Failures are logged,
        not raised — indexing must not block collection setup.

        Perf (probed live): each blocking create_payload_index waited ~10s
        against a loaded server, and service objects are recreated often.
        So: once per process per collection, skip indexes that already
        exist, and never wait — the server builds them in the background.

        ``extra_fields`` (e.g. a collection's metadata-schema keys,
        {field: "keyword"|"integer"}) is honoured on every call — the
        once-per-process gate only covers the base _FILTER_INDEX_FIELDS.
        """
        from qdrant_client.models import PayloadSchemaType

        first_time = collection_name not in _PAYLOAD_INDEXES_ENSURED
        _PAYLOAD_INDEXES_ENSURED.add(collection_name)
        extra = extra_fields or {}
        if not first_time and not extra:
            return

        type_map = {
            "keyword": PayloadSchemaType.KEYWORD,
            "integer": PayloadSchemaType.INTEGER,
        }

        existing = set()
        try:
            for idx in self.client.list_payload_indexes(collection_name=collection_name):
                existing.add(idx.field_name)
        except Exception as e:
            logger.debug(f"Could not list payload indexes for {collection_name!r}: {e}")

        fields = dict(self._FILTER_INDEX_FIELDS) if first_time else {}
        for key, kind in extra.items():
            if kind in type_map:
                fields[key] = kind

        for field_name, kind in fields.items():
            if field_name in existing:
                continue
            try:
                self.client.create_payload_index(
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=type_map[kind],
                    wait=False,
                )
            except Exception as e:
                # Already exists or field absent — either is fine.
                logger.debug(f"Payload index for {field_name!r} not (re)created: {e}")

    def _next_point_id(self) -> str:
        """Generate unique point ID using UUID."""
        return str(uuid.uuid4())

    def upsert_embeddings(
        self,
        embeddings: List[List[float]],
        payloads: List[Dict[str, Any]],
        batch_size: int = 512,
        point_ids: Optional[List[str]] = None,
    ) -> Tuple[int, int]:
        """
        Upsert embeddings with payloads to Qdrant.

        Args:
            embeddings: List of embedding vectors
            payloads: List of metadata payloads (aligned with embeddings)
            batch_size: Points per upsert RPC. 512 keeps a 1k-point batch to
                ~2 PUTs instead of ~17 (each PUT is one HTTP round-trip on a
                live server; payload at 384 dims is ~2MB JSON — well within
                Qdrant's limits).
            point_ids: Optional list of point IDs (use chunk_id for deduplication).
                       If None, generates random UUIDs (creates duplicates on re-index).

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

        # R20: fail early on dimension mismatch with an actionable error
        # instead of an opaque Qdrant RPC failure mid-batch.
        if embeddings and len(embeddings[0]) != self.config.vector_size:
            raise ValueError(
                f"Embedding dimension {len(embeddings[0])} does not match "
                f"collection vector_size {self.config.vector_size}. "
                f"The collection was created with a different embedding model — "
                f"recreate the collection or fix the embedding_model config."
            )

        # Use provided point_ids or generate new ones
        if point_ids is None:
            point_ids = [self._next_point_id() for _ in embeddings]
        elif len(point_ids) != len(embeddings):
            raise ValueError(f"point_ids ({len(point_ids)}) must match embeddings ({len(embeddings)})")

        start_time = time.time()
        total_points = 0

        # Process in batches
        for i in range(0, len(embeddings), batch_size):
            batch_embeddings = embeddings[i : i + batch_size]
            batch_payloads = payloads[i : i + batch_size]
            batch_ids = point_ids[i : i + batch_size]

            points = []
            for emb, payload, point_id in zip(batch_embeddings, batch_payloads, batch_ids):
                # R20: copy the payload — the caller's dicts must not be mutated.
                # point_id in the payload enables dedup lookups.
                stored_payload = {**payload, "point_id": point_id}
                points.append(PointStruct(id=point_id, vector=emb, payload=stored_payload))

            # Upsert batch. No wait=True: Qdrant accepts points into its WAL
            # immediately (writes stay durable); wait=True blocks behind the
            # server optimizer on a busy live server (~10s per call, probed).
            self.client.upsert(
                collection_name=self.config.collection_name,
                points=points,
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
        offset: int = 0,
        group_docs: bool = False,
    ) -> List[SearchResult]:
        """
        Search for similar vectors.

        Args:
            query_vector: Query embedding vector
            limit: Maximum number of results
            query_filter: Optional Qdrant filter dict
            offset: Number of results to skip (for pagination)
            group_docs: When True, use server-side grouping
                (query_points_groups with group_by="doc_id", group_size=1)
                so each document contributes at most ONE result (its best
                chunk). This avoids wasting the result window on many
                chunks of the same document and guarantees unique docs.
                Pagination (offset) is not applied in grouped mode —
                callers requesting grouped results must page the flattened
                unique-document list themselves.

        Returns:
            List of SearchResult objects sorted by score
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchText, Range

        if not self._collection_initialized:
            raise RuntimeError(
                "Collection not initialized. Call initialize_collection() first."
            )

        # Build filter if provided (R6: list values OR-joined via MatchAny)
        qdrant_filter = build_qdrant_filter(query_filter)

        # Execute search
        if group_docs:
            grouped = self.client.query_points_groups(
                collection_name=self.config.collection_name,
                query=query_vector,
                group_by="doc_id",
                group_size=1,
                limit=limit,
                query_filter=qdrant_filter,
                with_payload=SEARCH_PAYLOAD_FIELDS,
                with_vectors=False,
            )
            # Flatten: one best chunk per document
            grouped_results = []
            for group in grouped.groups:
                if group.hits:
                    best = group.hits[0]
                    grouped_results.append(
                        SearchResult(
                            point_id=best.id, score=best.score, payload=best.payload or {}
                        )
                    )
            return grouped_results

        results = self.client.query_points(
            collection_name=self.config.collection_name,
            query=query_vector,
            limit=limit,
            offset=offset,
            query_filter=qdrant_filter,
            with_payload=SEARCH_PAYLOAD_FIELDS,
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

        # Use scroll API with filter instead of dummy vector query
        results = []
        scroll_offset = None

        while True:
            try:
                scroll_result = self.client.scroll(
                    collection_name=self.config.collection_name,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                    ),
                    limit=100,
                    offset=scroll_offset,
                    with_payload=True,
                    with_vectors=False,
                )

                points = scroll_result[0]
                scroll_offset = scroll_result[1]

                for p in points:
                    results.append(SearchResult(
                        point_id=str(p.id),
                        score=0.0,
                        payload=p.payload or {}
                    ))

                if scroll_offset is None:
                    break
            except Exception as e:
                logger.warning(f"Scroll error, falling back: {e}")
                break

        return results

    def get_doc_ids_for_file_path(self, file_path: str) -> List[str]:
        """Return the doc_ids of all chunks stored under an exact file_path.

        Used by the GUI Remove button to resolve the real doc_id for a
        document (R22: the old code guessed doc_id = basename without
        extension, which never matches the real doc_{md5} id).

        A filtered scroll on the (indexed) file_path field — cheap, no full
        collection scan.
        """
        if not file_path:
            return []

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        points, _next = self.client.scroll(
            collection_name=self.config.collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(key="file_path", match=MatchValue(value=file_path))
                ]
            ),
            limit=10_000,
            with_payload=True,
        )
        doc_ids = []
        for p in points:
            did = (p.payload or {}).get("doc_id")
            if did and did not in doc_ids:
                doc_ids.append(did)
        return doc_ids

    def retrieve_texts(
        self, chunk_ids: List[str]
    ) -> Dict[str, str]:
        """Bulk-fetch chunk texts for the given chunk_ids.

        Fallback enrichment for results whose search payload lacked text.
        Uses a FILTERED SCROLL on the chunk_id payload field (NOT
        client.retrieve by ID): point IDs in this corpus are mixed-scheme
        (legacy uint auto-IDs alongside uuid5(NAMESPACE_URL, chunk_id)
        from the upsert path), so chunk_id is not a valid point ID and
        retrieve() 400s. Returns {chunk_id: text}; ids with no point (or
        no text) are absent from the dict.
        """
        if not chunk_ids:
            return {}
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchAny

            out: Dict[str, str] = {}
            remaining = set(chunk_ids)
            while remaining:
                batch = list(remaining)
                records, _is_last = self.client.scroll(
                    collection_name=self.config.collection_name,
                    scroll_filter=Filter(
                        must=[
                            FieldCondition(
                                key="chunk_id",
                                match=MatchAny(any=batch),
                            )
                        ]
                    ),
                    limit=min(len(batch) + 16, 512),
                    with_payload=["chunk_id", "text"],
                    with_vectors=False,
                )
                found_any = False
                for rec in records:
                    payload = rec.payload or {}
                    cid = str(payload.get("chunk_id", ""))
                    text = payload.get("text")
                    if cid and text:
                        out[cid] = text
                        found_any = True
                remaining = set(chunk_ids) - set(out)
                if not records or not found_any or not remaining:
                    break
            return out
        except Exception as e:
            logger.warning(f"retrieve_texts failed: {e}")
            return {}

    def delete_by_file_paths(self, file_paths: List[str]) -> int:
        """
        Delete all points whose file_path is in the given set (R18: the old
        prune path deleted per-document, i.e. one round-trip per document).

        Paths are chunked (512 per RPC): a single MatchAny over thousands of
        values times out at the Qdrant client (observed: 5,153 values ->
        client "timed out" on the live Zotero collection).

        Args:
            file_paths: File paths whose chunks should all be removed.

        Returns:
            Number of points deleted.
        """
        if not file_paths:
            return 0

        from qdrant_client.models import Filter, FieldCondition, MatchAny

        total = 0
        for start in range(0, len(file_paths), self._DELETE_PATH_CHUNK):
            chunk = list(file_paths[start:start + self._DELETE_PATH_CHUNK])
            result = self.client.delete(
                collection_name=self.config.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="file_path", match=MatchAny(any=chunk)
                        )
                    ]
                ),
            )
            total += getattr(result, "affected", None) or getattr(
                result, "points_affected", 0
            )
        return total

    def count_by_file_paths(self, file_paths: List[str]) -> int:
        """
        Exact count of points whose file_path is in the given set (chunked
        like delete_by_file_paths).

        Used to reconcile prune after a client-side delete timeout: the
        server may have completed the delete even when the client gave up.

        Args:
            file_paths: File paths to count chunks for.

        Returns:
            Number of matching points.
        """
        if not file_paths:
            return 0

        from qdrant_client.models import Filter, FieldCondition, MatchAny

        total = 0
        for start in range(0, len(file_paths), self._DELETE_PATH_CHUNK):
            chunk = list(file_paths[start:start + self._DELETE_PATH_CHUNK])
            result = self.client.count(
                collection_name=self.config.collection_name,
                count_filter=Filter(
                    must=[
                        FieldCondition(
                            key="file_path", match=MatchAny(any=chunk)
                        )
                    ]
                ),
                exact=True,
            )
            total += getattr(result, "count", 0) or 0
        return total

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

    def find_docs_by_content_hashes(self, hashes: List[str]) -> Dict[str, List[dict]]:
        """Find every indexed doc whose extracted text matches one of `hashes`.

        Returns {content_hash: [{doc_id, file_path, title}, ...]} — one entry
        per distinct doc_id. Used by search-result duplicate merging: several
        Zotero copies of the same paper share content_hash but have distinct
        doc_ids (derived from file_path). Requires the content_hash payload
        index (created best-effort by _ensure_payload_indexes); callers treat
        failures as non-fatal — duplicates are cosmetic metadata.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchAny

        if not hashes:
            return {}
        flt = Filter(must=[FieldCondition(
            key="content_hash", match=MatchAny(any=list(hashes)))])
        out: Dict[str, Dict[str, dict]] = {}
        offset = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.config.collection_name,
                scroll_filter=flt,
                limit=512,
                offset=offset,
                with_payload=["doc_id", "file_path", "title", "content_hash"],
                with_vectors=False,
            )
            for p in page:
                pay = p.payload or {}
                ch = pay.get("content_hash")
                did = pay.get("doc_id")
                if not ch or not did:
                    continue
                docs = out.setdefault(ch, {})
                if did not in docs:
                    docs[did] = {
                        "doc_id": did,
                        "file_path": pay.get("file_path", ""),
                        "title": pay.get("title", ""),
                    }
            if offset is None:
                break
        return {h: list(docs.values()) for h, docs in out.items()}

    def find_content_hashes_by_doc_ids(self, doc_ids: List[str]) -> Dict[str, str]:
        """Backfill content_hash for given docs (one bulk scroll, doc_id-indexed).

        Returns {doc_id: content_hash} for docs having at least one point with
        a non-empty hash. Gives Tantivy-fed search results duplicate-merge
        capability without a keyword-schema rebuild.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchAny

        if not doc_ids:
            return {}
        flt = Filter(must=[FieldCondition(
            key="doc_id", match=MatchAny(any=list(doc_ids)))])
        out: Dict[str, str] = {}
        offset = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.config.collection_name,
                scroll_filter=flt,
                limit=512,
                offset=offset,
                with_payload=["doc_id", "content_hash"],
                with_vectors=False,
            )
            for p in page:
                pay = p.payload or {}
                did = pay.get("doc_id")
                ch = pay.get("content_hash")
                if did and ch and did not in out:
                    out[did] = ch
            if offset is None:
                break
        return out

    def close(self) -> None:
        """Release the Qdrant client handle.

        No explicit flush: Qdrant persists writes through its WAL, and a
        server-wide flush blocks for seconds on a busy live server (probed
        ~10s).
        """
        self._client = None


class LocalQdrantManager(QdrantManager):
    """
    QdrantManager with automatic local storage.
    Use this for standalone desktop application.

    Supports:
    - Local mode: Embedded storage (good for <20K vectors)
    - Docker mode: Connect to Qdrant in Docker
    - Cloud mode: Connect to Qdrant Cloud
    """

    def __init__(
        self,
        data_dir: str = _DEFAULT_QDRANT_DIR,
        collection_name: str = "umberto",
        vector_size: int = 384,
        connection_mode: str = "local",
        server_url: str = "http://127.0.0.1:6333",
        api_key: str = "",
        quantize: bool = False,
    ):
        # For local mode, ensure data directory exists
        if connection_mode == "local":
            Path(data_dir).mkdir(parents=True, exist_ok=True)

        config = QdrantConfig(
            collection_name=collection_name,
            vector_size=vector_size,
            connection_mode=connection_mode,
            path=data_dir if connection_mode == "local" else None,
            url=server_url if connection_mode in ("docker", "cloud") else None,
            api_key=api_key if connection_mode == "cloud" else "",
            quantize=quantize,
        )
        super().__init__(config)

    def ensure_ready(self) -> bool:
        """Ensure collection is ready for use."""
        return self.initialize_collection()

    def close(self) -> None:
        """Close Qdrant and optionally delete lock file."""
        # Only delete lock file in local mode, and only when no other
        # process/context holds it. WP7: the old fcntl probe raised
        # ImportError on Windows (lock never cleaned up); probe-then-delete
        # now goes through src/utils/file_lock.py (msvcrt/flock).
        if self.config.connection_mode == "local" and self.config.path:
            lock_path = Path(self.config.path) / ".lock"
            if remove_lock_file_if_free(lock_path, logger=logger):
                logger.info("Deleted Qdrant lock file")

        # Then close client
        super().close()


# Global instance factory
_qdrant_manager: Optional[LocalQdrantManager] = None


def get_qdrant_manager(
    data_dir: str = _DEFAULT_QDRANT_DIR,
    collection_name: str = "umberto",
    vector_size: int = 384,
    connection_mode: str = "local",
    server_url: str = "http://localhost:6333",
    api_key: str = "",
) -> LocalQdrantManager:
    """Get global Qdrant manager instance."""
    global _qdrant_manager
    if _qdrant_manager is None:
        _qdrant_manager = LocalQdrantManager(
            data_dir=data_dir,
            collection_name=collection_name,
            vector_size=vector_size,
            connection_mode=connection_mode,
            server_url=server_url,
            api_key=api_key,
        )
    return _qdrant_manager


def reset_qdrant_manager() -> None:
    """Reset global Qdrant manager (for testing or reconfiguration)."""
    global _qdrant_manager
    if _qdrant_manager is not None:
        _qdrant_manager.close()
    _qdrant_manager = None
