"""
Unified Index Service - Ties Everything Together

Orchestrates:
- Document extraction (PDF, DOCX, EPUB, etc.)
- Text chunking
- GPU embedding generation
- Qdrant vector storage (PERSISTENT)
- Tantivy full-text indexing (DISK-BASED)

KEY PRINCIPLE: Index ONCE, search MANY times.

Metadata:
- Stores index metadata (model, dimensions, etc.) in sidecar JSON file
- Allows index portability across different disk locations
"""

import os
import re
import threading
import uuid
import hashlib
import time
import json
import traceback
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple, Sequence
from dataclasses import dataclass, field
import logging
from datetime import datetime

# No Qt dependency; settings are managed through files or environment in Streamlit/CLI mode
HAS_QT = False
QSettings = None

# Import durable indexing models and services
from src.services.query_builder import build_tantivy_query, QueryBuildError
from src.utils.file_lock import remove_lock_file_if_free
from src.utils.fs import atomic_write_json, warn_if_slow_disk
from src.models.checkpoint import (
    CheckpointConfig, IndexingCheckpoint, IndexedDocumentInfo,
    FailedDocumentInfo, IndexingStats, DurableIndexingResult,
    resolve_resume
)
from src.models.errors import IndexingError, ErrorPhase, ErrorSeverity
from src.services.checkpoint_manager import CheckpointManager
from src.services.error_logger import ErrorLogger
from src.services.sync_manager import SyncManager
from src.services.metadata_resolver import resolve_document_metadata
from src.config import (
    APP_DATA_DIR as _APP_DATA_DIR,
    QDRANT_DIR as _QDRANT_DIR,
    TANTIVY_BASE_DIR as _TANTIVY_BASE_DIR,
    CHECKPOINTS_DIR as _CHECKPOINTS_DIR,
    QDRANT_URL as _QDRANT_URL,
)

logger = logging.getLogger(__name__)

# Metadata file name
INDEX_METADATA_FILE = "index_metadata.json"
INDEX_METADATA_BACKUP_PREFIX = "index_metadata_backup_"
INDEX_METADATA_BACKUP_KEEP = 5

# R15: process-wide SentenceTransformer cache, keyed by (model_name, device).
# Loading a model is the most expensive part of starting an index service
# (weights download + GPU allocation); CLI/GUI/worker processes that build
# multiple UnifiedIndexService instances must share one loaded model.
_MODEL_CACHE: Dict[Tuple[str, str], Any] = {}
_MODEL_CACHE_LOCK = threading.Lock()

# WP13: hybrid-fusion semantic-score calibration (see _fuse_results).
# Spans below _MIN_SEMANTIC_SPAN are treated as noise and not stretched to
# the full range; spans below _SEMANTIC_SPAN_EPS (or degenerate all-zero
# windows) fall back to legacy max-normalisation.
_MIN_SEMANTIC_SPAN = 0.05
_SEMANTIC_SPAN_EPS = 1e-9

# Embedding dimensions for well-known models.
# Used to initialise the Qdrant collection with the right vector size before the
# model itself is loaded (which is lazy / expensive).
_KNOWN_EMBEDDING_DIMS: Dict[str, int] = {
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-m3": 1024,
    "intfloat/multilingual-e5-small": 384,
    "intfloat/multilingual-e5-large": 1024,
    "jinaai/jina-embeddings-v3": 1024,
}

# WP-B: upper bound for the facet aggregation used by the fast
# list_indexed_documents path. If the facet returns this many (or more)
# hits the answer may be truncated, so we fall back to the legacy scroll.
_LIST_FACET_LIMIT = 1_000_000


def _is_e5_family(model_id: str) -> bool:
    """True for E5-family models, which require role-specific input prefixes.

    Token-exact match on "e5" (split on non-alphanumerics) so e.g.
    "BAAI/bge-small-en-v1.5" (token "en") is NOT matched.
    """
    return "e5" in re.split(r"[^a-zA-Z0-9]+", (model_id or "").lower())


def shape_texts_for_model(model_id: str, texts: Sequence[str], role: str) -> List[str]:
    """Apply the model family's input contract to ``texts``.

    role: "query" (search side) or "passage" (indexing side).
    E5 family: "query: "/"passage: " prefixes (official contract, validated
    by the 2026-12 bake-off — docs/embedding_bakeoff_report.md). Every other
    supported model takes raw text. Always returns a new list.
    """
    if not texts:
        return []
    if _is_e5_family(model_id):
        prefix = "query: " if role == "query" else "passage: "
        return [f"{prefix}{t}" for t in texts]
    return list(texts)


@dataclass
class IndexConfig:
    """Configuration for indexing."""

    # Paths (configurable)
    qdrant_path: str = field(default_factory=lambda: str(_QDRANT_DIR))
    tantivy_path: str = field(default_factory=lambda: str(_TANTIVY_BASE_DIR))
    collection_name: str = "umberto_documents"

    # Connection mode: "docker", "local", "cloud"
    qdrant_connection_mode: str = "docker"
    qdrant_url: str = field(default_factory=lambda: _QDRANT_URL)
    qdrant_api_key: str = ""
    # WP8: scalar int8 quantization for NEW collections (~3-4x RAM cut,
    # small recall loss on 384-d MiniLM). Default off; create-time only —
    # existing collections are not migrated.
    qdrant_quantize: bool = False

    # Embedding
    # intfloat/multilingual-e5-small (384d, multilingual). The E5 input
    # contract ("query: "/"passage: " prefixes) is applied automatically by
    # shape_texts_for_model. Bake-off 2026-12: MRR 0.825 vs 0.188 for the
    # previous MiniLM default (docs/embedding_bakeoff_report.md).
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_device: str = "auto"  # "cuda", "cpu", "auto"
    # Smaller batch size for memory-limited systems (dad's integrated Intel)
    embedding_batch_size: int = 0  # 0 = auto-compute from GPU memory
    # Skip embedding loading (for rebuild-keyword which doesn't need embeddings)
    skip_embedding: bool = False
    # Read-only consumer (MCP server, CLI search): never indexes, so skip the
    # slow-disk probe, the document extractor, and OCR init — pure startup
    # cost for processes that only query (WP-B).
    read_only: bool = False

    # OCR fallback for scanned PDFs/DJVUs (Pleias-OCR ONNX, CPU).
    # Triggered when extraction reports a missing text layer or returns
    # empty text; renders pages and recognizes them (~1-1.5 s/page).
    ocr_enabled: bool = True
    ocr_dpi: int = 200
    ocr_max_pages: int = 600

    @staticmethod
    def _normalize_device(device: str) -> str:
        """Normalize device string to valid values."""
        device_lower = device.lower()
        if "cuda" in device_lower:
            return "cuda:0"
        elif device_lower == "cpu":
            return "cpu"
        else:
            return "auto"

    # Chunking - larger chunks = more efficient GPU batching
    chunk_size: int = 512  # tokens
    # Files per batched embedding/upsert pass in durable indexing.
    # 1 = strict per-file processing (old behavior).
    # 50 amortizes the fixed per-commit I/O cost (measured ~25 s per
    # Tantivy writer commit on HDD vs ~0.05 s on NVMe, 2026-12) over more
    # files; crash recovery re-processes at most one batch (idempotent via
    # uuid5 point IDs). Memory headroom: 50 files x ~50 chunks x 384-d
    # float32 embeddings ~= 4 MB per batch.
    indexing_file_batch: int = 50
    chunk_overlap: int = 50  # tokens

    # Per-collection metadata schema: list of MetadataField (src.models.collection).
    # Each field is resolved at index time into a flattened top-level payload key,
    # so search(query_filter={...}) can filter on it. `sidecar_pattern` is a
    # template ({path}/{stem}/{parent}) locating a per-document JSON sidecar that
    # supplies values for source="sidecar" fields.
    metadata_schema: List[Any] = field(default_factory=list)
    sidecar_pattern: str = ""

    # Search
    semantic_weight: float = 0.7
    keyword_weight: float = 0.3
    top_k: int = 10

    whoosh_path: str = ""  # legacy alias for tantivy_path; leave empty to use tantivy_path

    def __post_init__(self):
        # 1. Legacy whoosh_path → tantivy_path migration.
        if self.whoosh_path:
            self.tantivy_path = self.whoosh_path

        # 2. Isolate Tantivy index per collection.
        #    When tantivy_path is still the base default and a real collection name
        #    has been set, scope the path to a per-collection subdirectory so that
        #    full-text indices are never shared across collections.
        if (Path(self.tantivy_path) == _TANTIVY_BASE_DIR
                and self.collection_name
                and self.collection_name != "umberto_documents"):
            self.tantivy_path = str(_TANTIVY_BASE_DIR / self.collection_name)

        # 3. Keep whoosh_path in sync for any legacy readers.
        self.whoosh_path = self.tantivy_path

        # 4. R25: pick up Qdrant auth from the environment (Docker Compose
        #    sets QDRANT_API_KEY when auth is enabled). An explicitly set
        #    key always wins.
        if not self.qdrant_api_key:
            self.qdrant_api_key = os.environ.get("QDRANT_API_KEY", "")

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for JSON serialization."""
        return {
            "qdrant_path": self.qdrant_path,
            "tantivy_path": self.tantivy_path,
            "whoosh_path": self.whoosh_path,  # deprecated alias for tantivy_path; kept for backward-compat
            "embedding_model": self.embedding_model,
            "embedding_device": self.embedding_device,
            "embedding_batch_size": self.embedding_batch_size,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "semantic_weight": self.semantic_weight,
            "keyword_weight": self.keyword_weight,
            "top_k": self.top_k,
        }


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

    doc_id: str = ""
    chunk_id: str = ""
    file_path: str = ""
    title: str = ""
    text: str = ""
    semantic_score: float = 0.0
    keyword_score: float = 0.0
    final_score: float = 0.0
    rank: int = 0
    source: str = "hybrid"  # "semantic", "keyword", "hybrid"
    # Article-level metadata (populated when available)
    doi: str = ""
    article_title: str = ""
    journal: str = ""
    journal_abbrev: str = ""
    authors: Optional[List[str]] = None
    keywords: Optional[List[str]] = None
    publication_year: Optional[int] = None
    retracted: Optional[bool] = None
    # Duplicate merging: several Zotero copies of the same paper (different
    # storage folders) share identical extracted text but get distinct doc_ids
    # (derived from file_path). content_hash (MD5 of the full extracted text)
    # identifies them; duplicate_count/duplicate_paths enumerate the other
    # copies library-wide (populated best-effort by _annotate_duplicates).
    content_hash: str = ""
    duplicate_count: int = 0
    duplicate_paths: List[str] = field(default_factory=list)


@dataclass
class IndexStats:
    """Index statistics."""

    total_documents: int = 0
    total_chunks: int = 0
    qdrant_points: int = 0
    tantivy_docs: int = 0
    unique_documents: int = 0  # Unique file count (not chunks)
    embedding_model: str = ""
    storage_bytes: int = 0
    indexing_time_ms: float = 0.0


def _collapse_by_content_hash(results: List["SearchResult"]) -> List["SearchResult"]:
    """Merge results whose documents share identical extracted text.

    Copies of the same paper in different Zotero storage folders get distinct
    doc_ids (derived from file_path), so doc_id dedup cannot merge them.
    Keeps the highest-scoring result per content_hash and records how many
    copies were collapsed WITHIN the window; _annotate_duplicates below
    replaces that with the index-wide count. Results without a hash pass
    through untouched.
    """
    best: Dict[str, "SearchResult"] = {}
    collapsed: Dict[str, int] = {}
    kept: List["SearchResult"] = []
    for r in results:
        if not r.content_hash:
            kept.append(r)
            continue
        cur = best.get(r.content_hash)
        if cur is None:
            best[r.content_hash] = r
            collapsed[r.content_hash] = 0
            kept.append(r)
        else:
            collapsed[r.content_hash] += 1
            if r.final_score > cur.final_score:
                kept[kept.index(cur)] = r
                best[r.content_hash] = r
    for h, r in best.items():
        r.duplicate_count = collapsed.get(h, 0)
    return sorted(kept, key=lambda x: x.final_score, reverse=True)


def _fill_missing_hashes(service, results: List["SearchResult"]) -> List["SearchResult"]:
    """Fetch content_hash for results that lack one (keyword-side hits).

    Tantivy-fed SearchResult objects don't carry the Qdrant payload field;
    one bulk scroll by doc_id (payload-indexed) backfills the hashes so
    _collapse_by_content_hash also merges keyword-side duplicates without a
    keyword-schema rebuild. Best-effort: on failure results stay hash-less
    (no merging, no error).
    """
    qdrant = getattr(service, "qdrant", None)
    if qdrant is None:
        return results
    missing = sorted({r.doc_id for r in results if not r.content_hash and r.doc_id})
    if not missing:
        return results
    try:
        mapping = qdrant.find_content_hashes_by_doc_ids(missing)
    except Exception as e:
        logger.warning("content_hash backfill failed (duplicate merging skipped): %s", e)
        return results
    for r in results:
        if not r.content_hash and r.doc_id in mapping:
            r.content_hash = mapping[r.doc_id]
    return results


def _annotate_duplicates(service, results: List["SearchResult"]) -> List["SearchResult"]:
    """Replace window-level duplicate counts with index-wide ones.

    One bulk Qdrant scroll enumerates every indexed doc sharing each result's
    content_hash. Best-effort: on backend failure the window-level counts from
    _collapse_by_content_hash are kept and search continues — duplicate
    metadata is cosmetic and never worth failing a search over.
    """
    qdrant = getattr(service, "qdrant", None)
    if qdrant is None:
        return results
    hashes = sorted({r.content_hash for r in results if r.content_hash})
    if not hashes:
        return results
    try:
        mapping = qdrant.find_docs_by_content_hashes(hashes)
    except Exception as e:
        logger.warning("Duplicate enumeration failed (search continues): %s", e)
        return results
    for r in results:
        docs = mapping.get(r.content_hash) if r.content_hash else None
        if not docs:
            continue
        others = [d for d in docs if d.get("doc_id") != r.doc_id]
        seen_paths: List[str] = []
        seen_docs = set()
        for d in others:
            did = d.get("doc_id", "")
            if did:
                seen_docs.add(did)
            p = d.get("file_path", "")
            if p and p not in seen_paths:
                seen_paths.append(p)
        r.duplicate_count = len(seen_docs)
        r.duplicate_paths = seen_paths
    return results


_NEAR_DUP_TITLE_JAC = 0.60
_NEAR_DUP_TEXT_JAC = 0.65


def _token_set(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _merge_near_duplicates(results: List["SearchResult"]) -> List["SearchResult"]:
    """Merge window results that are near-duplicates of one document.

    Exact content_hash collapsing cannot catch copies of the same paper
    whose extracted text differs slightly (different PDF renderings of one
    work get different hashes). Star clustering over the displayed window:
    each result, in score order, is compared against already-kept
    representatives and merges into one when BOTH normalized-title and
    snippet token-Jaccard clear their thresholds. The dual gate keeps
    distinct same-topic papers apart (titles alone are not enough, snippets
    alone are not enough). Results without snippet text never merge.
    Pure function — no backend calls; counts add on top of what
    _annotate_duplicates recorded index-wide.
    """
    if len(results) < 2:
        return results
    kept: List["SearchResult"] = []
    kept_titles: List[set] = []
    kept_texts: List[set] = []
    for r in sorted(results, key=lambda x: x.final_score, reverse=True):
        rt, rx = _token_set(r.title), _token_set(r.text)
        target = None
        for i in range(len(kept)):
            if (_jaccard(rt, kept_titles[i]) >= _NEAR_DUP_TITLE_JAC
                    and _jaccard(rx, kept_texts[i]) >= _NEAR_DUP_TEXT_JAC):
                target = i
                break
        if target is None:
            kept.append(r)
            kept_titles.append(rt)
            kept_texts.append(rx)
        else:
            rep = kept[target]
            rep.duplicate_count += 1
            p = r.file_path
            if p and p not in rep.duplicate_paths:
                rep.duplicate_paths.append(p)
    return kept


def group_duplicate_clusters(points) -> Tuple[List[dict], Dict[str, int]]:
    """Cluster indexed points by content_hash for the `dupes` report.

    points: iterable of dicts with a "payload" mapping (Qdrant scroll rows).
    Pure function — unit-tested without a backend. Returns (clusters, stats);
    clusters sorted by doc_count descending.
    """
    by_hash: Dict[str, Dict[str, dict]] = {}
    total_points = 0
    doc_ids = set()
    for p in points:
        total_points += 1
        pay = p.get("payload") or {}
        did = pay.get("doc_id") or ""
        if did:
            doc_ids.add(did)
        ch = pay.get("content_hash") or ""
        if not ch:
            continue
        docs = by_hash.setdefault(ch, {})
        if did and did not in docs:
            docs[did] = {
                "doc_id": did,
                "file_path": pay.get("file_path", ""),
                "title": pay.get("title", ""),
            }
    clusters = []
    for ch, docs in by_hash.items():
        if len(docs) >= 2:
            clusters.append({
                "content_hash": ch,
                "doc_count": len(docs),
                "docs": sorted(docs.values(), key=lambda d: d["doc_id"]),
            })
    clusters.sort(key=lambda c: -c["doc_count"])
    stats = {
        "points": total_points,
        "unique_docs": len(doc_ids),
        "unique_hashes": len(by_hash),
        "clusters": len(clusters),
        "redundant_docs": sum(c["doc_count"] - 1 for c in clusters),
    }
    return clusters, stats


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
                "uuid": str(uuid.uuid4()),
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
    Qdrant storage, and Tantivy full-text indexing.
    """

    def __init__(self, config: Optional[IndexConfig] = None):
        self.config = config or IndexConfig()

        # Re-apply the per-collection Tantivy remap here, not only in
        # IndexConfig.__post_init__: CLI/MCP build the config as
        # IndexConfig() and assign collection_name afterwards, which skips
        # __post_init__. Without this the keyword search leg would open the
        # legacy base index while the worker writes the per-collection one.
        if (Path(self.config.tantivy_path) == _TANTIVY_BASE_DIR
                and self.config.collection_name
                and self.config.collection_name != "umberto_documents"):
            self.config.tantivy_path = str(_TANTIVY_BASE_DIR / self.config.collection_name)
            self.config.whoosh_path = self.config.tantivy_path

        # Warn once if the data directory looks like slow storage (WP11):
        # HDD-backed tantivy/qdrant commits are dominated by fsync latency.
        # Read-only consumers skip the probe: they never commit, so fsync
        # latency on the data dir is irrelevant to them (WP-B).
        if not self.config.read_only:
            try:
                _probe_dir = self.config.qdrant_path or str(_APP_DATA_DIR)
                warn_if_slow_disk(_probe_dir)
            except Exception:
                pass  # diagnostics must never break service construction

        # Lazy-load embedding model only when needed (for search/indexing)
        self.embedding_model = None
        self.embedding_device = None  # resolved when the model actually loads
        self.embedding_dim = 384  # Default, will be updated when model loads
        self._embedding_initialized = False

        # Resolve the correct vector dimension *before* initialising Qdrant so that
        # any newly-created Qdrant collection gets the right size.
        # Priority: (1) saved per-collection metadata, (2) known-model table, (3) 384.
        _saved_meta = self._load_metadata()
        if _saved_meta and "embedding_dim" in _saved_meta:
            self.embedding_dim = int(_saved_meta["embedding_dim"])
        elif self.config.embedding_model in _KNOWN_EMBEDDING_DIMS:
            self.embedding_dim = _KNOWN_EMBEDDING_DIMS[self.config.embedding_model]

        # Initialize other components (embedding is lazy)
        self._init_qdrant()
        self._init_tantivy()
        if self.config.read_only:
            # WP-B: search-only consumer — extractor + OCR stack are dead
            # weight here (their imports and capability probes dominate
            # read-only cold start; this process never indexes).
            self.extractor = None
            self.ocr = None
        else:
            self._init_extractor()
            self._init_ocr()
        self._init_embedding()
        # Start the embedding model loading in the background now, so the
        # first semantic search doesn't stall 10-60 s on model load.
        self._prewarm_embedding()

        # Statistics
        self._stats = IndexStats()

    def _init_qdrant(self) -> None:
        """Initialize Qdrant manager based on connection mode."""
        try:
            from .qdrant_manager import LocalQdrantManager

            # Get embedding dimension (384 for MiniLM, 1024 for BGE-m3)
            vector_size = getattr(self, "embedding_dim", 384)

            self.qdrant = LocalQdrantManager(
                data_dir=self.config.qdrant_path,
                collection_name=self.config.collection_name,
                vector_size=vector_size,
                connection_mode=self.config.qdrant_connection_mode,
                server_url=self.config.qdrant_url,
                api_key=self.config.qdrant_api_key,
                quantize=bool(getattr(self.config, "qdrant_quantize", False)),
            )
            self.qdrant.ensure_ready()

            mode = self.config.qdrant_connection_mode
            if mode == "local":
                logger.info(f"Qdrant initialized locally: {self.config.qdrant_path}")
            else:
                logger.info(f"Qdrant connected to {mode}: {self.config.qdrant_url}")

        except ImportError as e:
            logger.error(f"Qdrant not available: {e}")
            self.qdrant = None
        except Exception as e:
            logger.error(f"Qdrant init failed (non-fatal): {e}")
            self.qdrant = None

    def _init_tantivy(self) -> None:
        """Initialize Tantivy keyword search."""
        try:
            from .keyword_search import TantivySearch

            self.tantivy = TantivySearch(index_dir=self.config.tantivy_path)
            logger.info("Tantivy initialized")
        except ImportError as e:
            logger.error(f"Tantivy not available: {e}")
            self.tantivy = None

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

    def _init_ocr(self) -> None:
        """Initialize the OCR fallback service (model loads lazily)."""
        try:
            from .ocr_service import OcrService, get_ocr_service

            if self.config.ocr_enabled:
                # Shared process-wide cache: the extractor's scanned-PDF
                # rescue path uses the same instance, so the engine loads
                # once per process instead of per file.
                self.ocr = get_ocr_service(
                    dpi=self.config.ocr_dpi,
                    max_pages=self.config.ocr_max_pages,
                )
            else:
                self.ocr = OcrService(
                    dpi=self.config.ocr_dpi,
                    max_pages=self.config.ocr_max_pages,
                    enabled=False,
                )
            logger.info("OCR fallback service initialized (lazy model load)")
        except Exception as e:
            logger.error(f"OCR init failed: {e}")
            self.ocr = None

    def _ocr_fallback(self, extracted, file_path: str, force: bool = False):
        """OCR a document whose extraction reported a missing text layer.

        Returns a successful ExtractedDocument, or None when OCR is
        disabled, the error is not a text-layer problem (corrupt files
        stay failed), or the OCR run failed. ``force`` covers the
        succeeded-but-empty case (scanned PDFs whose extractor returned
        blank text). The OCR path bypasses the 100 MB extractor limit:
        pdfium/djvu-rs stream large scans fine.
        """
        ocr = getattr(self, "ocr", None)
        if ocr is None or not ocr.enabled:
            return None
        from .document_extractor import ExtractedDocument
        from .ocr_service import OcrService

        ext = Path(file_path).suffix.lower()
        thin = force and len((extracted.text or "").strip()) < 50
        if not (OcrService.is_ocr_candidate(extracted.error, ext) or thin):
            return None
        result = ocr.ocr_file(file_path)
        if not result.success:
            logger.warning("OCR fallback failed for %s: %s", file_path, result.error)
            return None
        logger.info(
            "OCR extracted %d pages / %d chars from %s",
            result.pages_ocr, len(result.text), file_path,
        )
        return ExtractedDocument(
            file_path=file_path,
            title=Path(file_path).stem,
            text=result.text,
            metadata=dict(result.metadata),
            success=True,
            error=None,
        )

    def _init_embedding(self) -> None:
        """Initialize embedding service (lazy - only loads when needed)."""
        # R19: expose the attributes from the start so health_check() and any
        # introspection work before the model is actually loaded.
        self.embedding_model = None
        self.embedding_device = None
        # Skip embedding if configured to do so (for rebuild-keyword)
        if self.config.skip_embedding:
            logger.info("Skipping embedding model loading (skip_embedding=True)")
            self.embedding_model = None
            self.embedding_dim = 384  # Default dimension
            self._embedding_initialized = True
            return

        # Don't load immediately - just mark as not initialized
        self._embedding_initialized = False

    def _ensure_embedding_loaded(self) -> None:
        """Lazily load embedding model when first needed.

        Thread-safe: the actual load happens under _MODEL_CACHE_LOCK, so at
        most ONE process-wide load runs per (model, device). Concurrent
        callers (e.g. the construction-time pre-warm thread and the first
        search) block until the load finishes instead of double-loading.
        """
        if self._embedding_initialized:
            return

        try:
            import torch

            self.embedding_device = self.config.embedding_device
            if self.embedding_device in ("auto", "Auto"):
                self.embedding_device = "cuda" if torch.cuda.is_available() else "cpu"

            model_name = self.config.embedding_model
            cache_key = (model_name, self.embedding_device)

            with _MODEL_CACHE_LOCK:
                # Another thread may have finished the load while we waited.
                if self._embedding_initialized:
                    return

                # R15: reuse a model another service instance already loaded.
                cached = _MODEL_CACHE.get(cache_key)
                if cached is not None:
                    logger.info(
                        f"Reusing cached embedding model: {model_name} "
                        f"({self.embedding_device})"
                    )
                    self._use_sentence_transformers = True
                    self.embedding_model = cached
                    self.embedding_dim = cached.get_sentence_embedding_dimension()
                    if self.embedding_dim is None:
                        self.embedding_dim = 1024  # Default for Jina v3
                    self._compute_optimal_batch_size()
                    self._embedding_initialized = True
                    return

                logger.info(f"Loading embedding model: {model_name}")

                # Set a download timeout so the process does not hang silently
                # when HuggingFace Hub is unreachable.
                _old = os.environ.pop("HF_HUB_DOWNLOAD_TIMEOUT", None)
                os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
                try:
                    # Use sentence-transformers for all models including Jina v3
                    from sentence_transformers import SentenceTransformer

                    # Offline-first: when the model is already in the local
                    # HF cache, skip the ~35 s of Hub round-trips that happen
                    # on every process start even for fully cached models.
                    # Any offline failure (cache miss, corrupt cache, or an
                    # old sentence-transformers without local_files_only
                    # support) falls back to a normal load whose errors
                    # propagate to the handler below as before.
                    try:
                        model = SentenceTransformer(
                            model_name_or_path=model_name,
                            device=self.embedding_device,
                            local_files_only=True,
                        )
                    except Exception as offline_err:
                        logger.debug(
                            f"Offline model load failed ({offline_err}); "
                            f"falling back to online load"
                        )
                        model = SentenceTransformer(
                            model_name_or_path=model_name,
                            device=self.embedding_device,
                        )
                finally:
                    if _old is not None:
                        os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = _old
                    else:
                        os.environ.pop("HF_HUB_DOWNLOAD_TIMEOUT", None)

                # R15: publish the freshly loaded model for other services.
                _MODEL_CACHE[cache_key] = model
                self._use_sentence_transformers = True
                self.embedding_model = model

                # Get embedding dimension from model
                self.embedding_dim = model.get_sentence_embedding_dimension()
                if self.embedding_dim is None:
                    # Fallback for models that don't expose this
                    self.embedding_dim = 1024  # Default for Jina v3

                # Compute optimal batch size based on GPU memory
                self._compute_optimal_batch_size()
                self._embedding_initialized = True

                logger.info(
                    f"Embedding model loaded: {model_name} ({self.embedding_dim} dims), "
                    f"batch_size={self.config.embedding_batch_size}"
                )
        except Exception as e:
            logger.error(f"Embedding model init failed: {e}")
            self.embedding_model = None
            self._embedding_initialized = True  # Don't retry

    def _prewarm_embedding(self) -> Optional["threading.Thread"]:
        """Start a daemon thread that loads the embedding model now.

        Removes the 10-60 s stall on the first semantic search: by the time
        the caller issues its first query the model is already loading (or
        loaded). The load is idempotent with _ensure_embedding_loaded —
        whichever caller arrives first wins under the cache lock.

        Returns the thread, or None when embeddings are skipped.
        """
        if self.config.skip_embedding or self._embedding_initialized:
            return None
        thread = threading.Thread(
            target=self._ensure_embedding_loaded,
            name="umberto-embed-prewarm",
            daemon=True,
        )
        thread.start()
        return thread

    def _compute_optimal_batch_size(self) -> None:
        """Compute optimal batch size based on available GPU memory."""
        import torch

        # Only compute if batch size is set to auto (0)
        if self.config.embedding_batch_size > 0:
            return

        if self.embedding_device.startswith("cuda") and torch.cuda.is_available():
            try:
                # Get GPU memory info
                total_memory = torch.cuda.get_device_properties(0).total_memory
                reserved = torch.cuda.memory_reserved(0)
                available = total_memory - reserved

                # Estimate model memory from the actual loaded model parameters
                model_bytes = 0
                if hasattr(self, 'embedding_model') and self.embedding_model is not None:
                    for param in self.embedding_model.parameters():
                        model_bytes += param.numel() * param.element_size()
                model_size_estimate_mb = max(model_bytes / (1024 * 1024), 50)

                # Use 50% of available memory for batches (conservative to avoid
                # heap corruption from CUDA allocator overcommit on Windows)
                available_for_batches = (available * 0.5) / (1024 * 1024)

                # Each batch item uses roughly model_size_mb / 2 (activation memory)
                memory_per_item = model_size_estimate_mb * 0.5

                optimal_batch = int(available_for_batches / memory_per_item)
                # Cap at 32 on CUDA: higher values risk STATUS_HEAP_CORRUPTION
                # (0xC0000374) from cuDNN/cuBLAS native allocators on Windows.
                optimal_batch = max(8, min(optimal_batch, 32))

                logger.info(
                    f"GPU memory: {available_for_batches:.0f}MB available, "
                    f"computed optimal batch_size={optimal_batch}"
                )

                self.config.embedding_batch_size = optimal_batch
            except Exception as e:
                logger.warning(f"Could not compute optimal batch size: {e}")
                self.config.embedding_batch_size = 16  # Safe default
        else:
            # CPU: use smaller batches
            self.config.embedding_batch_size = 16

    def _get_metadata_path(self) -> Path:
        """Get path to index metadata file (collection-specific)."""
        collection_dir = Path(self.config.qdrant_path) / "collections" / self.config.collection_name
        collection_dir.mkdir(parents=True, exist_ok=True)
        return collection_dir / INDEX_METADATA_FILE

    def _backup_stamp(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S", time.localtime())

    def _backup_sidecar(self, metadata_path: Path) -> None:
        """R14: copy the current sidecar to a timestamped backup before a
        save that removes tracked files (accidental mass-delete recovery).
        Best-effort — a backup failure never breaks the save."""
        try:
            stamp = self._backup_stamp()
            backup = metadata_path.with_name(
                f"{INDEX_METADATA_BACKUP_PREFIX}{stamp}.json"
            )
            if not backup.exists():
                backup.write_text(
                    metadata_path.read_text(encoding="utf-8"), encoding="utf-8"
                )
            backups = sorted(
                metadata_path.parent.glob(f"{INDEX_METADATA_BACKUP_PREFIX}*.json")
            )
            for old in backups[:-INDEX_METADATA_BACKUP_KEEP]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError as e:
            logger.warning(f"Failed to back up index sidecar: {e}")

    def _save_metadata(self, indexed_files: Optional[set] = None,
                       file_stats: Optional[Dict[str, Dict]] = None) -> bool:
        """Save index metadata to sidecar JSON file.

        file_stats maps file_path -> {"mtime": float, "size": int} for
        incremental detection. When omitted, any stats already in the
        sidecar are preserved (filtered to the surviving file set).
        """
        try:
            metadata_path = self._get_metadata_path()
            metadata_path.parent.mkdir(parents=True, exist_ok=True)

            old_meta: Dict = {}
            if indexed_files is not None and metadata_path.exists():
                try:
                    old_meta = json.loads(
                        metadata_path.read_text(encoding="utf-8")
                    )
                except (OSError, json.JSONDecodeError):
                    old_meta = {}

            # R14: if this save SHRINKS the tracked set (files removed),
            # back up the current sidecar first so the removed entries can
            # be recovered. Pure additions never back up.
            old_files = set(old_meta.get("indexed_files", []))
            if old_files and old_files - set(indexed_files):
                self._backup_sidecar(metadata_path)

            metadata = {
                "version": "1.0",
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "embedding_model": self.config.embedding_model,
                "embedding_dim": self.embedding_dim,
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                # qdrant_path intentionally omitted: meaningless for Docker users
            }

            # Include indexed files tracking if provided
            if indexed_files is not None:
                metadata["indexed_files"] = sorted(list(indexed_files))

            # Per-file mtime/size baselines for incremental detection.
            if file_stats is not None:
                metadata["indexed_file_stats"] = {
                    k: file_stats[k] for k in sorted(file_stats)
                }
            else:
                existing_stats = old_meta.get("indexed_file_stats") or {}
                if indexed_files is not None:
                    existing_stats = {
                        k: v for k, v in existing_stats.items() if k in indexed_files
                    }
                if existing_stats:
                    metadata["indexed_file_stats"] = existing_stats

            atomic_write_json(metadata_path, metadata, indent=2, ensure_ascii=False)

            logger.debug(f"Saved index metadata to: {metadata_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
            return False

    def _load_metadata(self) -> Optional[Dict]:
        """Load index metadata from sidecar JSON file."""
        try:
            metadata_path = self._get_metadata_path()
            if metadata_path.exists():
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            # Backward compat: fall back to old shared metadata path
            old_metadata_path = Path(self.config.qdrant_path) / INDEX_METADATA_FILE
            if old_metadata_path.exists():
                with open(old_metadata_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return None
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            return None

    def _get_indexed_files(self) -> set:
        """Get set of indexed file paths from metadata (no Qdrant scroll needed)."""
        metadata = self._load_metadata()
        if metadata and "indexed_files" in metadata:
            return set(metadata["indexed_files"])
        logger.warning(
            "Indexed-files sidecar missing for '%s'. "
            "Will re-index (chunk-level dedup prevents duplication). "
            "One pass regenerates the sidecar.",
            self.config.collection_name,
        )
        return set()

    def _file_content_hash(self, path: str) -> str:
        """md5 of the raw file bytes, streamed (1 MiB blocks).

        Used to prove that a file whose mtime/size changed is still
        byte-identical (touch/copy), avoiding a full re-index. Raises
        OSError on unreadable files; callers treat that as "changed".
        """
        h = hashlib.md5()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()

    def get_new_or_changed_files(self, files: List[str]) -> List[str]:
        """Return the subset of *files* that is new or changed since the
        last index, based on the per-file baselines stored in the sidecar
        (`indexed_file_stats`: mtime, size, and — since WP3 — an md5 of
        the raw file bytes).

        When mtime/size differ but a stored hash exists, the current
        content hash decides: identical bytes -> skip and refresh the
        baseline; differing bytes (or unreadable file, or legacy baseline
        without a hash) -> re-index (safe default).

        Legacy sidecars (path list only, no stats) are bootstrapped from
        the filesystem on first use: existing files are treated as
        unchanged, so the first incremental run after an upgrade does NOT
        re-index the whole library.
        """
        metadata = self._load_metadata() or {}
        indexed = set(metadata.get("indexed_files", []))
        stats = metadata.get("indexed_file_stats")

        if not indexed and self.qdrant is not None:
            # Sidecar missing/empty: fall back to the file paths Qdrant
            # already holds. Without this, "new only" with a lost sidecar
            # treats the ENTIRE library as new (Zotero full-reindex
            # incident, Nov 2026).
            try:
                qdrant_paths = self._scroll_indexed_files()
            except Exception as exc:
                logger.warning("Qdrant file-path fallback failed: %s", exc)
                qdrant_paths = set()
            if qdrant_paths:
                logger.info(
                    "Indexed-files sidecar empty — falling back to %d file "
                    "paths already in Qdrant", len(qdrant_paths)
                )
                bootstrapped = {}
                for f in qdrant_paths:
                    try:
                        st = os.stat(f)
                    except OSError:
                        continue
                    bootstrapped[f] = {"mtime": st.st_mtime, "size": st.st_size}
                indexed = set(qdrant_paths)
                stats = bootstrapped
                self._save_metadata(set(qdrant_paths), file_stats=bootstrapped)

        if indexed and stats is None:
            # One-time bootstrap for pre-incremental sidecars.
            bootstrapped = {}
            for f in indexed:
                try:
                    st = os.stat(f)
                except OSError:
                    continue
                bootstrapped[f] = {"mtime": st.st_mtime, "size": st.st_size}
            logger.info(
                "Bootstrapping indexed_file_stats for %d existing files "
                "(legacy sidecar without stats)", len(bootstrapped)
            )
            self._save_metadata(set(indexed), file_stats=bootstrapped)
            stats = bootstrapped
        stats = stats or {}

        result = []
        refreshed = False
        for f in files:
            if f not in indexed:
                result.append(f)
                continue
            try:
                st = os.stat(f)
            except OSError:
                continue  # vanished from disk; prune handles its chunks
            info = stats.get(f)
            if info is None:
                result.append(f)  # indexed but no baseline — re-index to be safe
                continue
            if st.st_size == info.get("size") and st.st_mtime == info.get("mtime"):
                continue  # untouched — fast path, no hashing
            # mtime/size differ: consult the content hash when available.
            stored_hash = info.get("hash")
            if stored_hash:
                try:
                    current_hash = self._file_content_hash(f)
                except OSError:
                    current_hash = None
                if current_hash == stored_hash:
                    # Byte-identical; only mtime (or size-preserving copy)
                    # changed. Refresh the baseline so the next run takes
                    # the fast path without re-hashing.
                    stats[f] = {
                        "mtime": st.st_mtime,
                        "size": st.st_size,
                        "hash": stored_hash,
                    }
                    refreshed = True
                    continue
            result.append(f)
        if refreshed:
            self._save_metadata(set(indexed), file_stats=stats)
        return result

    def _scroll_indexed_files(self) -> set:
        """Scroll Qdrant for unique file_path values (slow, use only for sidecar recovery)."""
        indexed: set = set()
        if not self.qdrant:
            return indexed
        try:
            offset = None
            while True:
                scroll_result = self.qdrant.client.scroll(
                    collection_name=self.config.collection_name,
                    limit=10000,
                    with_payload=["file_path"],  # R17: narrow read
                    with_vectors=False,
                    offset=offset,
                )
                points = scroll_result[0]
                if not points:
                    break
                for p in points:
                    fp = (p.payload or {}).get("file_path", "")
                    if fp:
                        indexed.add(fp)
                offset = scroll_result[1]
                if offset is None:
                    break
            logger.info("Reconstructed %d indexed files from Qdrant scroll", len(indexed))
        except Exception as e:
            logger.warning("Failed to scroll Qdrant for indexed file list: %s", e)
        return indexed

    def get_indexed_files_count(self) -> int:
        """Get count of unique indexed files without loading the full list."""
        metadata = self._load_metadata()
        if metadata and "indexed_files" in metadata:
            return len(metadata["indexed_files"])
        return 0

    def get_indexed_files_fast(self) -> List[Tuple[str, str, int, float]]:
        """
        Get indexed files from metadata (FAST - no Qdrant scroll).
        Returns list of (file_path, title, chunk_count, mtime) tuples.
        Note: chunk_count and mtime may be approximate since we don't track them in metadata.
        """
        indexed_files = self._get_indexed_files()
        results = []
        for file_path in sorted(indexed_files):
            title = os.path.splitext(os.path.basename(file_path))[0]
            # Return placeholder values for chunk_count and mtime
            results.append((file_path, title, 0, 0.0))
        return results

    def find_doc_id_by_file_path(self, file_path: str) -> Optional[str]:
        """Resolve the real doc_id for an exact file_path (R22).

        The GUI Remove button needs the doc_id to call delete_document();
        doc_ids are doc_{md5(path)[:12]} and cannot be derived from the
        filename, so we ask Qdrant (filtered scroll on file_path).
        """
        if not self.qdrant:
            return None
        doc_ids = self.qdrant.get_doc_ids_for_file_path(file_path)
        return doc_ids[0] if doc_ids else None

    def get_index_info(self) -> Dict[str, Any]:
        """Get information about the current index."""
        metadata = self._load_metadata()
        stats = self.get_stats()

        return {
            "metadata": metadata,
            "stats": {
                "total_documents": stats.total_documents,
                "total_chunks": stats.total_chunks,
                "qdrant_points": stats.qdrant_points,
                "storage_bytes": stats.storage_bytes,
            },
            "config": self.config.to_dict() if self.config else None,
            "embedding_dim": getattr(self, 'embedding_dim', None),
        }

    def _generate_embedding(self, texts: List[str], role: str = "passage") -> List[List[float]]:
        """Generate embeddings for texts.

        role: "passage" for indexed chunks (default) or "query" for search-side
        text — E5-family models require the matching input prefix (see
        shape_texts_for_model); other model families are unaffected.

        Uses a CUDA OOM retry loop: if the batch causes an out-of-memory error
        (which can escalate to native heap corruption on Windows), the batch size
        is halved and the encode is retried until it succeeds or reaches size 1.
        """
        # Lazy load embedding model on first use
        self._ensure_embedding_loaded()

        if not self.embedding_model:
            raise RuntimeError("Embedding model not initialized")

        import numpy as np

        texts = shape_texts_for_model(self.config.embedding_model, texts, role)
        batch_size = self.config.embedding_batch_size
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            embeddings = self._encode_with_oom_retry(batch, batch_size)
            all_embeddings.append(embeddings)
            # R16: no per-batch torch.cuda.empty_cache() here — releasing the
            # allocator cache between every batch forces a full CUDA sync each
            # time and destroys throughput. The CUDA caching allocator
            # reuses blocks; empty_cache in the OOM-retry path below is the
            # only place a release is actually useful.

        return (
            all_embeddings[0] if len(all_embeddings) == 1 else np.vstack(all_embeddings)
        )

    def _encode_with_oom_retry(self, texts: List[str], batch_size: int):
        """Encode texts with automatic batch-size halving on CUDA OOM."""
        import numpy as np

        current_batch_size = batch_size
        while True:
            try:
                return self.embedding_model.encode(
                    texts,
                    batch_size=current_batch_size,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                )
            except RuntimeError as e:
                # R24: retry ONLY on genuine out-of-memory. The old check
                # (`"cuda" in err_str`) treated any CUDA-related RuntimeError
                # (broken context, illegal memory access, ...) as OOM and
                # retried pointlessly — and eventually bounced the (shared,
                # cached) model to CPU as a "last resort".
                err_str = str(e).lower()
                is_oom = "out of memory" in err_str
                if not is_oom:
                    try:
                        import torch

                        is_oom = isinstance(e, torch.cuda.OutOfMemoryError)
                    except Exception:
                        pass
                if is_oom:
                    # Free cached CUDA memory before retrying
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    if current_batch_size <= 1:
                        logger.error(
                            "CUDA OOM even at batch_size=1; falling back to CPU encode"
                        )
                        # Last resort: move to CPU for this batch
                        try:
                            import torch
                            original_device = self.embedding_device
                            self.embedding_model.to("cpu")
                            result = self.embedding_model.encode(
                                texts,
                                batch_size=1,
                                normalize_embeddings=True,
                                convert_to_numpy=True,
                            )
                            self.embedding_model.to(original_device)
                            return result
                        except Exception as cpu_e:
                            raise RuntimeError(
                                f"Embedding failed on both CUDA and CPU: {cpu_e}"
                            ) from e
                    new_size = max(1, current_batch_size // 2)
                    logger.warning(
                        f"CUDA OOM during encode (batch_size={current_batch_size}), "
                        f"retrying with batch_size={new_size}"
                    )
                    current_batch_size = new_size
                else:
                    raise

    def index_document(
        self, file_path: str, title: Optional[str] = None, track_metadata: bool = True,
        article_metadata: Optional[Dict[str, Any]] = None,
    ) -> IndexedDocument:
        """
        Index a single document.

        Steps:
        1. Extract text
        2. Chunk text
        3. Generate embeddings (GPU)
        4. Store in Qdrant (vectors)
        5. Index in Tantivy (keywords)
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
        logger.debug(f"Processing file: {file_path}")
        extracted = self.extractor.extract(file_path)
        if not extracted.success:
            ocr_doc = self._ocr_fallback(extracted, file_path)
            if ocr_doc is not None:
                extracted = ocr_doc
            else:
                return IndexedDocument(
                    doc_id=hashlib.md5(file_path.encode()).hexdigest()[:8],
                    file_path=file_path,
                    title=title or Path(file_path).stem,
                    chunk_count=0,
                    processing_time_ms=0,
                    success=False,
                    error=extracted.error,
                )

        # 2. Generate doc_id and content hash
        doc_id = f"doc_{hashlib.md5(file_path.encode()).hexdigest()[:12]}"
        content_hash = hashlib.md5(extracted.text.encode("utf-8", errors="replace")).hexdigest()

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
            # Extraction succeeded but text is empty/thin: scanned PDF.
            ocr_doc = self._ocr_fallback(extracted, file_path, force=True)
            if ocr_doc is not None:
                extracted = ocr_doc
                chunks = chunker.chunk_with_metadata(
                    text=ocr_doc.text,
                    doc_id=doc_id,
                    file_path=file_path,
                    title=title or ocr_doc.title,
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

        # Resolve the collection's metadata schema (file-mtime year, JSON
        # sidecar fields) into flattened payload keys. Explicitly supplied
        # article_metadata wins per key (see metadata_resolver).
        if self.config.metadata_schema:
            article_metadata = resolve_document_metadata(
                file_path, self.config.metadata_schema,
                self.config.sidecar_pattern, article_metadata)
            self._ensure_schema_payload_indexes()

        # Inject article-level metadata into every chunk dict so both
        # Qdrant payloads and Tantivy documents carry it.
        if article_metadata:
            for c in chunks:
                c["article_metadata"] = article_metadata
        # Also carry content hash
        for c in chunks:
            c["content_hash"] = content_hash

        try:
            # 4. Generate embeddings
            texts = [c["text"] for c in chunks]
            embeddings = self._generate_embedding(texts)

            # 5. Store in Qdrant (without text - Tantivy handles full-text)
            if self.qdrant:
                # Get file modification time
                file_mtime = os.path.getmtime(file_path)
                payloads = [
                    {
                        "uuid": c["uuid"],
                        "doc_id": c["doc_id"],
                        "chunk_id": c["chunk_id"],
                        "file_path": c["file_path"],
                        "title": c["title"],
                        "text": c["text"],
                        "mtime": file_mtime,
                        "content_hash": content_hash,
                        "metadata": {**c["metadata"], **extracted.metadata},
                        # Article-level metadata (top-level for direct filtering)
                        **(article_metadata or {}),
                    }
                    for c in chunks
                ]
                # Use deterministic UUIDs derived from chunk_id for deduplication
                # Qdrant requires valid UUID for point ID in current versions.
                point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])) for c in chunks]
                self.qdrant.upsert_embeddings(embeddings.tolist(), payloads, point_ids=point_ids)

            # 6. Index in Tantivy
            if self.tantivy:
                self.tantivy.add_documents(chunks)

            # 7. Track indexed file and save metadata (skipped in durable batch mode)
            if track_metadata:
                indexed_files = self._get_indexed_files()
                indexed_files.add(file_path)
                self._save_metadata(indexed_files)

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
        Index multiple documents with batching for GPU efficiency.

        Args:
            file_paths: List of file paths to index
            progress_callback: Optional callback(current, total)

        Returns:
            List of IndexedDocument results
        """
        if not file_paths:
            return []

        # For single document, use existing method
        if len(file_paths) == 1:
            result = self.index_document(file_paths[0])
            if progress_callback:
                progress_callback(1, 1)
            return [result]

        # Batched indexing for multiple documents
        return self._index_documents_batched(file_paths, progress_callback)

    # Parallel extraction worker count. PDF/text extraction releases the GIL
    # (pdf_oxide is Rust), so a small thread pool overlaps I/O-bound and
    # native extraction across files. Measured ~3.3x on 4 real PDFs.
    # Overridable via UMBERTO_EXTRACT_WORKERS for memory-constrained
    # machines: each worker holds rendered pages + chunk buffers of one file.
    EXTRACT_MAX_WORKERS = int(os.environ.get("UMBERTO_EXTRACT_WORKERS", "8"))

    def _extract_one_file(self, file_path: str):
        """
        Extract + chunk a single file. Runs in a worker thread.

        Returns (file_path, doc_result, chunks, extracted, doc_id).
        ``chunks``/``extracted``/``doc_id`` are None unless extraction fully
        succeeded (chunks non-empty). All exceptions are captured into the
        IndexedDocument result — workers never raise.
        """
        stem = Path(file_path).stem
        try:
            extracted = self.extractor.extract(file_path)
            if not extracted.success:
                ocr_doc = self._ocr_fallback(extracted, file_path)
                if ocr_doc is not None:
                    extracted = ocr_doc
                else:
                    logger.warning(f"Failed to extract: {file_path} - {extracted.error}")
                    return file_path, IndexedDocument(
                    doc_id=hashlib.md5(file_path.encode()).hexdigest()[:8],
                    file_path=file_path,
                    title=stem,
                    chunk_count=0,
                    processing_time_ms=0,
                    success=False,
                    error=extracted.error,
                ), None, None, None

            doc_id = f"doc_{hashlib.md5(file_path.encode()).hexdigest()[:12]}"

            chunker = TextChunker(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
            chunks = chunker.chunk_with_metadata(
                text=extracted.text,
                doc_id=doc_id,
                file_path=file_path,
                title=extracted.title or stem,
            )

            if not chunks:
                # Extraction succeeded but text is empty/thin: scanned PDF.
                ocr_doc = self._ocr_fallback(extracted, file_path, force=True)
                if ocr_doc is not None:
                    extracted = ocr_doc
                    chunks = chunker.chunk_with_metadata(
                        text=ocr_doc.text,
                        doc_id=doc_id,
                        file_path=file_path,
                        title=extracted.title or stem,
                    )

            if not chunks:
                return file_path, IndexedDocument(
                    doc_id=doc_id,
                    file_path=file_path,
                    title=extracted.title or stem,
                    chunk_count=0,
                    processing_time_ms=0,
                    success=False,
                    error="No content extracted",
                ), None, None, None

            # Content hash for dedup
            content_hash = hashlib.md5(extracted.text.encode("utf-8", errors="replace")).hexdigest()
            for c in chunks:
                c["content_hash"] = content_hash

            # Collection metadata schema -> flattened payload keys per chunk
            # (the batched path merges these into Qdrant payloads and Tantivy docs).
            if self.config.metadata_schema:
                resolved = resolve_document_metadata(
                    file_path, self.config.metadata_schema,
                    self.config.sidecar_pattern, None)
                if resolved:
                    for c in chunks:
                        c["article_metadata"] = resolved

            result = IndexedDocument(
                doc_id=doc_id,
                file_path=file_path,
                title=extracted.title or stem,
                chunk_count=len(chunks),
                processing_time_ms=0,
                success=True,
            )
            return file_path, result, chunks, extracted, doc_id

        except Exception as e:
            return file_path, IndexedDocument(
                doc_id=hashlib.md5(file_path.encode()).hexdigest()[:8],
                file_path=file_path,
                title=stem,
                chunk_count=0,
                processing_time_ms=0,
                success=False,
                error=str(e),
            ), None, None, None

    def _ensure_schema_payload_indexes(self) -> None:
        """Create Qdrant payload indexes for the collection's metadata-schema keys.

        Best-effort and cheap: the manager dedupes per process/collection and
        skips fields that already have an index.
        """
        if not self.config.metadata_schema:
            return
        kind_map = {"text": "keyword", "integer": "integer"}
        extra = {}
        for f in self.config.metadata_schema:
            kind = kind_map.get(getattr(f, "type", "text"), "keyword")
            key = getattr(f, "key", None)
            if key:
                extra[key] = kind
        try:
            self.qdrant._ensure_payload_indexes(
                self.config.collection_name, extra_fields=extra)
        except Exception as e:
            logger.debug("Schema payload indexes not created: %s", e)

    def _index_documents_batched(
        self, file_paths: List[str], progress_callback=None
    ) -> List[IndexedDocument]:
        """
        Index multiple documents in batches for better GPU utilization.

        Flow:
        1. Extract text from all documents (parallel thread pool)
        2. Chunk all documents
        3. Generate embeddings for ALL chunks in one batch
        4. Store in Qdrant/Tantivy
        """
        import numpy as np
        import traceback
        from concurrent.futures import ThreadPoolExecutor, as_completed

        try:
            results = []
            total = len(file_paths)
            start_time = time.time()

            all_chunks = []
            all_extracted = []
            doc_results = {}
            self._ensure_schema_payload_indexes()

            logger.info(f"Starting batch indexing of {total} documents")

            # Step 1: Extract and chunk all documents (parallel — extraction
            # releases the GIL; results merged in the main thread).
            if not self.extractor:
                for i, file_path in enumerate(file_paths):
                    doc_results[file_path] = IndexedDocument(
                        doc_id="",
                        file_path=file_path,
                        title=Path(file_path).stem,
                        chunk_count=0,
                        processing_time_ms=0,
                        success=False,
                        error="Extractor not initialized",
                    )
                    if progress_callback:
                        progress_callback(i + 1, total)
            else:
                max_workers = min(self.EXTRACT_MAX_WORKERS, total)
                completed = 0
                with ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="extract"
                ) as pool:
                    futures = [pool.submit(self._extract_one_file, fp) for fp in file_paths]
                    for fut in as_completed(futures):
                        file_path, doc_result, chunks, extracted, doc_id = fut.result()
                        doc_results[file_path] = doc_result
                        if chunks is not None:
                            all_chunks.extend(chunks)
                            all_extracted.append((file_path, extracted, doc_id))
                        completed += 1
                        if progress_callback:
                            progress_callback(completed, total)

            if not all_chunks:
                return [doc_results[f] for f in file_paths]

            logger.info(f"Extracted {len(all_chunks)} chunks from {len(all_extracted)} documents")

            # Step 2: Generate embeddings for ALL chunks in one batch
            # Filter out chunks with empty or invalid text
            valid_chunks = []
            for c in all_chunks:
                text = c.get("text")
                if text and isinstance(text, str) and text.strip():
                    valid_chunks.append(c)

            if not valid_chunks:
                logger.warning("No valid text chunks to index")
                return []

            texts = [c["text"] for c in valid_chunks]
            logger.info(f"Processing {len(texts)} valid text chunks")

            # Ensure the embedding model is loaded before encoding
            self._ensure_embedding_loaded()
            if not self.embedding_model:
                raise RuntimeError("Embedding model not initialized")

            batch_size = self.config.embedding_batch_size
            all_embeddings = []

            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                # Use OOM-safe encode (halves batch on CUDA OOM)
                embeddings = self._encode_with_oom_retry(batch, len(batch))
                all_embeddings.append(embeddings)

            embeddings_matrix = np.vstack(all_embeddings)
            logger.info(f"Generated embeddings: {embeddings_matrix.shape}")

            # Step 3: Store in Qdrant and Tantivy
            if self.qdrant:
                # Extract embeddings and payloads separately for upsert_embeddings
                # Use valid_chunks since we filtered out invalid ones
                # Qdrant only stores: uuid + metadata (no text - Tantivy handles full-text)
                # Per-row tolist measured at par with (and faster than) one
                # bulk embeddings_matrix.tolist() (0.62x at 60k rows, 2026-12
                # benchmark). Do not "simplify" to a single .tolist() without
                # re-measuring.
                embeddings = [embeddings_matrix[idx].tolist() for idx in range(len(valid_chunks))]
                payloads = []
                # Build per-doc metadata lookup (instead of using first doc for all)
                doc_meta: Dict[str, dict] = {}
                for _, extracted, doc_id in all_extracted:
                    doc_meta[doc_id] = extracted.metadata
                for idx, chunk in enumerate(valid_chunks):
                    extracted_meta = doc_meta.get(chunk["doc_id"], {})
                    payloads.append({
                        "uuid": chunk["uuid"],
                        "doc_id": chunk["doc_id"],
                        "chunk_id": chunk["chunk_id"],
                        "file_path": chunk["file_path"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "content_hash": chunk.get("content_hash", ""),
                        "metadata": {**chunk.get("metadata", {}), **extracted_meta},
                    })

                # Merge article_metadata from chunk dicts into payloads
                for idx, chunk in enumerate(valid_chunks):
                    am = chunk.get("article_metadata")
                    if am and idx < len(payloads):
                        payloads[idx].update(am)

                logger.info(f"Storing {len(embeddings)} embeddings to Qdrant...")
                # Deterministic UUIDs derived from chunk_id for deduplication,
                # matching the single-document path (upsert updates existing points).
                point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, c["chunk_id"])) for c in valid_chunks]
                self.qdrant.upsert_embeddings(embeddings, payloads, point_ids=point_ids)
                logger.info(f"Stored {len(embeddings)} points in Qdrant")

            if self.tantivy:
                # Tantivy stores full text + uuid for keyword search
                tantivy_docs = [
                    {
                        "uuid": chunk["uuid"],
                        "doc_id": chunk["doc_id"],
                        "chunk_id": chunk["chunk_id"],
                        "file_path": chunk["file_path"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "metadata": chunk.get("metadata", {}),
                        "article_metadata": chunk.get("article_metadata", {}),
                    }
                    for chunk in valid_chunks
                ]
                self.tantivy.add_documents(tantivy_docs)
                logger.info(f"Indexed {len(tantivy_docs)} documents in Tantivy")

            # Track indexed files (for fast --new-only filtering without Qdrant scroll)
            indexed_files = self._get_indexed_files()
            for file_path, extracted, doc_id in all_extracted:
                if file_path in doc_results and doc_results[file_path].success:
                    indexed_files.add(file_path)
            self._save_metadata(indexed_files)

            # Calculate processing times proportionally
            total_time_ms = (time.time() - start_time) * 1000
            # Single-pass per-file chunk counts (the previous per-file scan
            # of valid_chunks was O(files x chunks) per batch).
            chunk_counts: Dict[str, int] = {}
            for c in valid_chunks:
                chunk_counts[c["doc_id"]] = chunk_counts.get(c["doc_id"], 0) + 1
            for file_path, extracted, doc_id in all_extracted:
                if file_path in doc_results and doc_results[file_path].success:
                    chunk_count = chunk_counts.get(doc_id, 0)
                    doc_results[file_path] = IndexedDocument(
                        doc_id=doc_id,
                        file_path=file_path,
                        title=extracted.title or Path(file_path).stem,
                        chunk_count=chunk_count,
                        processing_time_ms=total_time_ms,
                        success=True,
                    )

            logger.info(f"Batch indexing complete: {total} docs, {len(valid_chunks)} chunks in {total_time_ms/1000:.1f}s")

            return [doc_results[f] for f in file_paths]

        except Exception as e:
            logger.error(f"Batched indexing failed: {e}\n{traceback.format_exc()}")
            # Fall back to individual indexing
            results = []
            for i, file_path in enumerate(file_paths):
                try:
                    result = self.index_document(file_path)
                    results.append(result)
                    if progress_callback:
                        progress_callback(i + 1, total)
                except Exception as e2:
                    logger.error(f"Error indexing {file_path}: {e2}")
            return results

    def search(self, query: str, top_k: Optional[int] = None, offset: int = 0,
               query_filter: Optional[Dict[str, Any]] = None,
               mode: str = "hybrid") -> List[SearchResult]:
        """
        Search across indexed documents.

        Strategy: fetch a wide window from each backend, fuse everything,
        then slice for pagination.  This ensures hybrid mode returns a true
        superset — documents that rank high in one backend but not the other
        still appear at the correct position.

        Args:
            query: Search query
            top_k: Maximum results (default from config)
            offset: Number of results to skip (for pagination)
            query_filter: Optional dict of metadata fields to filter by.
                          Example: {"journal_abbrev": "sensors", "publication_year": 2023}
            mode: "hybrid" (both backends, default), "semantic" (Qdrant only)
                  or "keyword" (Tantivy only; no embedding generation, so it
                  works with skip_embedding services)

        Returns:
            List of SearchResult sorted by score
        """
        if mode not in ("hybrid", "semantic", "keyword"):
            raise ValueError(f"Invalid search mode: {mode!r} (expected hybrid, semantic or keyword)")

        top_k = top_k or self.config.top_k

        if not self.qdrant and not self.tantivy:
            raise RuntimeError("No search backend available")
        if mode == "semantic" and not self.qdrant:
            raise RuntimeError("Semantic search requires Qdrant")
        if mode == "keyword" and not self.tantivy:
            raise RuntimeError("Keyword search requires Tantivy")

        # 1. Generate query embedding (not needed for pure keyword search)
        query_embedding = None
        if mode in ("hybrid", "semantic"):
            query_embedding = self._generate_embedding([query], role="query")[0].tolist()

        # 2. Semantic search (Qdrant) — server-side per-document grouping:
        #    each document contributes at most ONE hit (its best chunk), so
        #    the window needs exactly offset+top_k groups instead of a wide
        #    chunk window that long documents would consume.
        semantic_results = []
        if mode in ("hybrid", "semantic") and self.qdrant:
            try:
                semantic_results = self.qdrant.search(
                    query_vector=query_embedding,
                    limit=offset + top_k,
                    offset=0,
                    query_filter=query_filter,
                    group_docs=True,
                )
            except Exception as e:
                logger.error(f"Semantic search failed: {e}")

        # 3. Keyword search (Tantivy) — wide window
        keyword_results = []
        if mode in ("hybrid", "keyword") and self.tantivy:
            # Safe query building (CODE_REVIEW.md 2.7): no f-string
            # interpolation of user input / filter values.
            try:
                keyword_query_str = build_tantivy_query(query, query_filter)
            except QueryBuildError as e:
                logger.error(f"Could not build keyword query: {e}")
                keyword_query_str = None
            if keyword_query_str:
                try:
                    keyword_results = self.tantivy.search(
                        query_str=keyword_query_str,
                        limit=(offset + top_k) * 4,
                        offset=0,
                    )
                except Exception as e:
                    logger.error(f"Keyword search failed: {e}")

        # 4. Fuse the full window
        fused = self._fuse_results(semantic_results, keyword_results, (offset + top_k) * 4)

        # In single-backend modes the weighted score is monotonic in the raw
        # score, so only its scale is off — normalize it for clarity.
        if mode == "semantic":
            # WP-A: honest display calibration. The WP13 floor normalisation
            # is correct for HYBRID RANKING (it stops compressed-window
            # noise from burying keyword evidence), but in semantic-only
            # mode it displayed crushed scores (observed top hit 0.09 for a
            # 0.90 cosine) because e5 windows on this corpus span below
            # _MIN_SEMANTIC_SPAN. Remap the window to the full 0..1 range:
            # monotone linear in the semantic scores, so the ranking is
            # unchanged; only the displayed relevance scale becomes honest.
            # Degenerate (all-equal) windows display 1.0.
            _sems = [r.semantic_score for r in fused]
            if _sems:
                _lo = min(_sems)
                _hi = max(_sems)
                _span = _hi - _lo
                for r in fused:
                    r.final_score = (
                        (r.semantic_score - _lo) / _span if _span > 1e-12 else 1.0
                    )
        elif mode == "keyword":
            for r in fused:
                r.final_score = r.keyword_score

        # 5. Deduplicate by doc_id — keep only the best chunk per document.
        #    This ensures each result is a unique document, and the snippet
        #    shown is the highest-scoring chunk for that document.
        seen: Dict[str, SearchResult] = {}
        for r in fused:
            if r.doc_id not in seen or r.final_score > seen[r.doc_id].final_score:
                seen[r.doc_id] = r
        deduped = sorted(seen.values(), key=lambda x: x.final_score, reverse=True)

        # 5b. Backfill hashes for keyword-side hits, then merge text-identical
        # documents (multiple Zotero copies of the same paper share
        # content_hash but have distinct doc_ids). Collapse within the window;
        # step 6b below annotates index-wide counts.
        deduped = _fill_missing_hashes(self, deduped)
        deduped = _collapse_by_content_hash(deduped)
        for _i, _r in enumerate(deduped, 1):  # re-rank after collapse (no gaps)
            _r.rank = _i

        # 6. Slice for pagination
        results = deduped[offset:offset + top_k]

        # 6b. Index-wide duplicate annotation (best-effort, one bulk RPC).
        results = _annotate_duplicates(self, results)

        # 7. Fill missing snippet texts (R17 dropped "text" from the search
        #    payload) with ONE bulk Qdrant retrieve for the displayed chunks.
        #    Tantivy-fed results already carry text; only Qdrant-only results
        #    need enrichment.
        missing = [r for r in results if not r.text and r.chunk_id]
        if missing and self.qdrant:
            try:
                text_map = self.qdrant.retrieve_texts(
                    [r.chunk_id for r in missing]
                )
                for r in missing:
                    t = text_map.get(r.chunk_id)
                    if t:
                        r.text = t
            except Exception as e:
                logger.warning(f"Snippet enrichment failed: {e}")

        # 7b. Near-duplicate merge within the displayed window (needs the
        # enriched snippet texts; runs after annotate so index-wide exact
        # counts are preserved and near-merge counts add on top).
        results = _merge_near_duplicates(results)
        for _i, _r in enumerate(results, 1):  # re-rank after merge (no gaps)
            _r.rank = _i

        return results

    def close(self) -> None:
        """Close all services properly to ensure data persistence and release lock."""
        if self.qdrant:
            self.qdrant.close()
        if self.tantivy:
            if hasattr(self.tantivy, 'close'):
                self.tantivy.close()

        # Delete lock file to allow clean restart — but only when no other
        # process/context holds it (WP7: the old unconditional unlink raced
        # with a live worker; probe-then-delete uses the platform-correct
        # msvcrt/flock locking).
        remove_lock_file_if_free(
            Path(self.config.qdrant_path) / ".lock", logger=logger
        )

    def _fuse_results(
        self, semantic: List, keyword: List, top_k: int
    ) -> List[SearchResult]:
        """Fuse semantic and keyword results."""
        from collections import defaultdict

        # Normalize scores
        max_keyword = max((r.score for r in keyword), default=1)

        # WP13: semantic scores are min-max normalised across the fetched
        # window, NOT divided by the max. Embedding cosines are compressed
        # into a narrow band (MiniLM top-40 spans ~0.51-0.60); with max
        # normalisation rank-40 junk still shows ~0.84 relevance and
        # 0.7*0.84 = 0.59 buries every keyword-only match (max final =
        # keyword_weight) below hundreds of semantically weak results —
        # hybrid silently degraded to semantic-only. Min-max stretching:
        # window tail -> 0, top -> 1. Spans below _MIN_SEMANTIC_SPAN are
        # noise and not amplified; degenerate windows (all-equal, all-zero,
        # single result) fall back to legacy max-normalisation so the best
        # match is never zeroed.
        sem_scores = [r.score for r in semantic]
        if sem_scores:
            _lo = min(sem_scores)
            _hi = max(sem_scores)
        else:
            _lo = _hi = 0.0
        _span = _hi - _lo
        if _hi > 0 and _span >= _SEMANTIC_SPAN_EPS:
            _denom = max(_span, _MIN_SEMANTIC_SPAN)

            def _norm_semantic(score: float) -> float:
                return max(0.0, (score - _lo) / _denom)
        else:
            def _norm_semantic(score: float) -> float:
                return score / _hi if _hi > 0 else 0.0

        # WP-A: map by doc_id, NOT chunk_id. A doc whose semantic best chunk
        # differs from its keyword best chunk (the common case — keyword hits
        # often land on a different chunk than the embedding-similar one)
        # must combine BOTH evidence sources into one result. Chunk-keyed
        # merging kept them as two entries, so the semantic-side hit carried
        # semantic_score but lost keyword evidence (Retkoceri case: semantic
        # #1 showed keyword_score=0, final below keyword-only noise) and the
        # keyword-side hit showed semantic_score=0. Doc-level combining also
        # matches search()'s step-5 doc_id dedup contract.
        results_map = {}

        # Helper: extract metadata from Qdrant payload
        def _meta(payload: dict) -> dict:
            return {
                "doi": payload.get("doi", ""),
                "article_title": payload.get("article_title", ""),
                "journal": payload.get("journal", ""),
                "journal_abbrev": payload.get("journal_abbrev", ""),
                "authors": payload.get("authors"),
                "keywords": payload.get("keywords"),
                "publication_year": payload.get("publication_year"),
                "retracted": payload.get("retracted"),
            }

        # Process semantic (one entry per doc; best chunk wins on collision)
        for r in semantic:
            chunk_id = r.payload.get("chunk_id", "")
            doc_id = r.payload.get("doc_id", "")
            existing = results_map.get(doc_id)
            if existing is not None:
                # Keep the stronger semantic chunk for this doc.
                if _norm_semantic(r.score) > existing.semantic_score:
                    existing.semantic_score = _norm_semantic(r.score)
                    existing.chunk_id = chunk_id
                    if not existing.text:
                        existing.text = r.payload.get("text", "")
                continue
            results_map[doc_id] = SearchResult(
                doc_id=doc_id,
                chunk_id=chunk_id,
                file_path=r.payload.get("file_path", ""),
                title=r.payload.get("title", ""),
                text=r.payload.get("text", ""),
                semantic_score=_norm_semantic(r.score),
                keyword_score=0,
                final_score=0,
                rank=0,
                source="semantic",
                content_hash=r.payload.get("content_hash", ""),
                **_meta(r.payload),
            )

        # Process keyword (raise the doc's existing entry or create one)
        for r in keyword:
            chunk_id = r.chunk_id
            norm_score = r.score / max_keyword if max_keyword > 0 else 0

            existing = results_map.get(r.doc_id)
            if existing is not None:
                # Merge: keep the best keyword chunk score per doc; the
                # doc now has evidence on both backends.
                if norm_score > existing.keyword_score:
                    existing.keyword_score = norm_score
                    if not existing.text:
                        existing.text = r.text
                existing.source = "hybrid"
            else:
                results_map[r.doc_id] = SearchResult(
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

    def find_duplicate_clusters(self, progress_callback=None):
        """Scan the whole collection (payload-only) and group documents whose
        extracted text is identical (same content_hash).

        Backs the Streamlit Duplicates tab. Returns (clusters, stats) in the
        same shape as the `dupes` CLI report (group_duplicate_clusters).
        Best-effort: a missing backend or a failing scroll returns empty
        results instead of raising.
        """
        empty = group_duplicate_clusters([])
        if not self.qdrant:
            return empty
        try:
            points: List[Dict[str, Any]] = []
            offset = None
            while True:
                page, offset = self.qdrant.client.scroll(
                    collection_name=self.qdrant.config.collection_name,
                    limit=10000,
                    offset=offset,
                    with_payload=["doc_id", "file_path", "title", "content_hash"],
                    with_vectors=False,
                )
                points.extend({"payload": p.payload or {}} for p in page)
                if progress_callback:
                    progress_callback(len(points))
                if offset is None:
                    break
            return group_duplicate_clusters(points)
        except Exception as e:
            logger.error(f"Duplicate scan failed: {e}")
            return empty

    def delete_document(self, doc_id: str) -> bool:
        """Delete document from all indexes."""
        deleted = False

        if self.qdrant:
            try:
                self.qdrant.delete_by_doc_id(doc_id)
                deleted = True
            except Exception as e:
                logger.error(f"Qdrant delete failed: {e}")

        if self.tantivy:
            try:
                self.tantivy.delete_by_doc_id(doc_id)
                deleted = True
            except Exception as e:
                logger.error(f"Tantivy delete failed: {e}")

        if deleted:
            self._stats.total_documents = max(0, self._stats.total_documents - 1)

        return deleted

    def get_stats(self) -> IndexStats:
        """Get index statistics."""
        # Get Qdrant points count
        if self.qdrant:
            try:
                info = self.qdrant.get_collection_info()
                self._stats.qdrant_points = info.get("points_count", 0)
            except:
                pass

        # Get unique document count from metadata sidecar (fast)
        try:
            indexed_files = self._get_indexed_files()
            if indexed_files:
                self._stats.unique_documents = len(indexed_files)
            elif self._stats.qdrant_points > 0:
                # No sidecar — estimate from Qdrant points
                self._stats.unique_documents = max(1, self._stats.qdrant_points // 50)
        except Exception as e:
            logger.debug(f"Could not get unique doc count: {e}")
            if self._stats.qdrant_points > 0:
                self._stats.unique_documents = max(1, self._stats.qdrant_points // 50)

        # Compute total_documents from unique_documents
        if self._stats.total_documents == 0:
            if self._stats.unique_documents > 0:
                self._stats.total_documents = self._stats.unique_documents
            elif self._stats.qdrant_points > 0:
                # Fallback: estimate from Qdrant points
                self._stats.total_documents = max(1, self._stats.qdrant_points // 50)

        self._stats.embedding_model = self.config.embedding_model

        # total_chunks == qdrant_points (each Qdrant point is one chunk)
        if self._stats.total_chunks == 0:
            self._stats.total_chunks = self._stats.qdrant_points

        return self._stats

    def list_indexed_documents(self) -> List[Tuple[str, str, int, float]]:
        """
        List all indexed documents.

        Fast path (WP-B): one exact Qdrant facet aggregation
        (doc_id -> chunk count) joined with the sidecar metadata. The
        legacy path scrolls every point of the collection — ~30 s on the
        1.5M-point Zotero collection, bound by per-page RPC round trips;
        the facet answers the same question in ~0.5 s. Titles come from
        the file-path stem (~98% payload-title parity; listing-only).
        Any facet problem (missing client, error, truncation) falls back
        to the legacy scroll untouched.

        Returns:
            List of (file_path, title, chunk_count, mtime) tuples
        """
        if not self.qdrant:
            return self._list_indexed_documents_scroll()

        try:
            resp = self.qdrant.client.facet(
                collection_name=self.config.collection_name,
                key="doc_id",
                exact=True,
                limit=_LIST_FACET_LIMIT,
            )
            hits = list(getattr(resp, "hits", None) or [])
        except Exception as e:
            logger.warning(
                f"Facet listing failed, falling back to full scroll: {e}"
            )
            return self._list_indexed_documents_scroll()

        if len(hits) >= _LIST_FACET_LIMIT:
            logger.warning(
                f"Facet returned {len(hits)} hits (>= limit) — answer may be "
                "truncated; falling back to full scroll"
            )
            return self._list_indexed_documents_scroll()

        # Join facet doc_ids with sidecar stats: doc_id is the md5 of the
        # file path (indexing code: f"doc_{hashlib.md5(file_path)[:12]}"),
        # and the sidecar stats are keyed by path — recompute the mapping.
        try:
            stats = (self._load_metadata() or {}).get("indexed_file_stats", {}) or {}
        except Exception:
            stats = {}
        id_to_path = {
            f"doc_{hashlib.md5(fp.encode()).hexdigest()[:12]}": fp
            for fp in stats
        }

        rows: List[Tuple[str, str, int, float]] = []
        for hit in hits:
            doc_id = getattr(hit, "value", None) or ""
            if not doc_id:
                continue
            try:
                count = int(getattr(hit, "count", 0) or 0)
            except (TypeError, ValueError):
                count = 0
            file_path = id_to_path.get(doc_id, "")
            if file_path:
                title = Path(file_path).stem
                mtime = float(stats[file_path].get("mtime", 0.0) or 0.0)
            else:
                # Qdrant has the doc but the sidecar doesn't (e.g. interrupted
                # indexing) — keep the legacy placeholder convention.
                title = doc_id
                mtime = 0.0
            rows.append((file_path, title, count, mtime))

        logger.info(f"Facet listing found {len(rows)} unique documents")
        return rows

    def _list_indexed_documents_scroll(self) -> List[Tuple[str, str, int, float]]:
        """Legacy full-scroll listing — fallback for the facet fast path.

        Returns:
            List of (file_path, title, chunk_count, mtime) tuples
        """
        from collections import defaultdict

        doc_chunks = defaultdict(int)
        doc_info = {}  # doc_id -> (file_path, title, mtime)

        # Query all payloads from Qdrant to get unique documents
        if self.qdrant:
            try:
                logger.info("Scanning Qdrant for indexed documents...")

                # Get all points with payloads (R17: only the fields listing needs)
                scroll_result = self.qdrant.client.scroll(
                    collection_name=self.config.collection_name,
                    limit=10000,
                    with_payload=["doc_id", "file_path", "title", "mtime"]
                )

                points = list(scroll_result[0])
                logger.info(f"Retrieved {len(points)} points from Qdrant")

                for point in points:
                    payload = point.payload or {}
                    doc_id = payload.get("doc_id", "")
                    if doc_id:
                        doc_chunks[doc_id] += 1
                        # Store file_path/title/mtime info
                        if doc_id not in doc_info:
                            doc_info[doc_id] = (
                                payload.get("file_path", ""),
                                payload.get("title", doc_id),
                                payload.get("mtime", 0.0)
                            )

                # Handle pagination if more points exist
                offset = scroll_result[1]
                while offset is not None:
                    scroll_result = self.qdrant.client.scroll(
                        collection_name=self.config.collection_name,
                        limit=10000,
                        with_payload=["doc_id", "file_path", "title", "mtime"],
                        offset=offset
                    )
                    points = list(scroll_result[0])
                    for point in points:
                        payload = point.payload or {}
                        doc_id = payload.get("doc_id", "")
                        if doc_id:
                            doc_chunks[doc_id] += 1
                            if doc_id not in doc_info:
                                doc_info[doc_id] = (
                                    payload.get("file_path", ""),
                                    payload.get("title", doc_id),
                                    payload.get("mtime", 0.0)
                                )
                    offset = scroll_result[1]

                logger.info(f"Found {len(doc_chunks)} unique documents")

            except Exception as e:
                import traceback
                logger.warning(f"Could not list Qdrant documents: {e}\n{traceback.format_exc()}")

        # If no Qdrant, try Tantivy
        if not doc_chunks and self.tantivy:
            try:
                # Tantivy doesn't easily give doc_ids, skip for now
                logger.info("No Qdrant data, skipping Tantivy document listing")
            except Exception as e:
                logger.warning(f"Could not list Tantivy documents: {e}")

        # Return list of (file_path, title, chunk_count, mtime)
        result = []
        for doc_id, chunk_count in doc_chunks.items():
            file_path, title, mtime = doc_info.get(doc_id, ("", doc_id, 0.0))
            result.append((file_path, title, chunk_count, mtime))

        return result

    def rebuild_keyword_index(self) -> int:
        """
        Rebuild keyword search index (Tantivy) from existing Qdrant data.

        This method queries all documents from Qdrant and populates the Tantivy
        keyword index with doc_id, title, file_path, and text. It does NOT
        re-compute embeddings - it only rebuilds the keyword index.

        Use case: User has documents already embedded in Qdrant but wants to
        add/enable keyword search without re-embedding everything.

        Returns:
            Number of documents/chunks indexed in Tantivy
        """
        if not self.qdrant:
            logger.warning("Qdrant not available, cannot rebuild keyword index")
            return 0

        if not self.tantivy:
            logger.warning("Tantivy/Tantivy not available, cannot rebuild keyword index")
            return 0

        try:
            logger.info("Starting keyword index rebuild from Qdrant data...")

            # Query all points from Qdrant with payloads FIRST,
            # then clear Tantivy only after scroll succeeds (avoid data loss on scroll failure)
            logger.info(f"Querying Qdrant collection: {self.config.collection_name}")
            all_chunks = []
            offset = None

            while True:
                scroll_result = self.qdrant.client.scroll(
                    collection_name=self.config.collection_name,
                    limit=10000,
                    with_payload=True,
                    offset=offset
                )

                points = list(scroll_result[0])
                logger.info(f"Got {len(points)} points from Qdrant")
                if not points:
                    break

                for point in points:
                    payload = point.payload or {}

                    # Generate UUID if not present (migration)
                    chunk_uuid = payload.get("uuid")
                    if not chunk_uuid:
                        chunk_uuid = str(uuid.uuid4())

                    # Extract required fields for Tantivy
                    chunk_data = {
                        "uuid": chunk_uuid,
                        "doc_id": payload.get("doc_id", ""),
                        "chunk_id": payload.get("chunk_id", ""),
                        "file_path": payload.get("file_path", ""),
                        "title": payload.get("title", ""),
                        "text": payload.get("text", ""),
                        "metadata": payload.get("metadata", {}),
                        # Article-level metadata from Qdrant payload top-level keys
                        "doi": payload.get("doi", ""),
                        "article_title": payload.get("article_title", ""),
                        "journal": payload.get("journal", ""),
                        "journal_abbrev": payload.get("journal_abbrev", ""),
                        "authors": payload.get("authors", []),
                        "keywords": payload.get("keywords", []),
                        "publication_year": payload.get("publication_year"),
                    }

                    # Only add if we have text (required for Tantivy)
                    if chunk_data["text"] and chunk_data["doc_id"]:
                        all_chunks.append(chunk_data)

                offset = scroll_result[1]
                if offset is None:
                    break

            if not all_chunks:
                logger.warning("No chunks found in Qdrant to index")
                # Scroll succeeded — clear the empty/rebuilt Tantivy index
                if self.tantivy:
                    self.tantivy.clear()
                    logger.info("Cleared existing Tantivy index (scroll empty)")
                return 0

            logger.info(f"Retrieved {len(all_chunks)} chunks from Qdrant")

            # Clear existing Tantivy index now that scroll succeeded
            self.tantivy.clear()
            logger.info("Cleared existing Tantivy index")

            # Add chunks to Tantivy in batches
            batch_size = 10000
            total_indexed = 0

            for i in range(0, len(all_chunks), batch_size):
                batch = all_chunks[i:i + batch_size]
                batch_num = i // batch_size + 1
                total_batches = (len(all_chunks) + batch_size - 1) // batch_size

                logger.info(f"Adding batch {batch_num}/{total_batches} ({len(batch)} chunks)...")
                indexed = self.tantivy.add_documents(batch)
                total_indexed += indexed

            logger.info(f"Rebuilt keyword index with {total_indexed} documents")
            return total_indexed

        except Exception as e:
            import traceback
            logger.error(f"Failed to rebuild keyword index: {e}\n{traceback.format_exc()}")
            return 0

    def clear(self) -> bool:
        """Clear all indexes and metadata."""
        success = True

        if self.qdrant:
            if not self.qdrant.clear_collection():
                success = False

        if self.tantivy:
            if not self.tantivy.clear():
                success = False

        # Delete metadata file
        metadata_path = self._get_metadata_path()
        if metadata_path.exists():
            try:
                metadata_path.unlink()
                logger.info(f"Deleted metadata file: {metadata_path}")
            except Exception as e:
                logger.warning(f"Failed to delete metadata file: {e}")

        self._stats = IndexStats()

        return success

    def deduplicate_by_filepath(self) -> Dict[str, Any]:
        """
        Remove duplicate chunks from Qdrant and Tantivy, keeping only one set per file_path.
        Uses file_path + chunk_id to identify unique chunks; for each (file_path, chunk_id)
        pair that has multiple points, the one with the highest mtime is kept.
        """
        result = {"qdrant_deleted": 0, "tantivy_deleted": 0, "files_processed": 0, "errors": []}

        if not self.qdrant:
            result["errors"].append("Qdrant not available")
            return result

        try:
            # Collect ALL candidates per (file_path, chunk_id): (point_id, mtime)
            chunk_candidates = {}  # (file_path, chunk_id) -> [(point_id, mtime)]

            logger.info("Scanning for duplicates...")
            offset = None
            while True:
                scroll_result = self.qdrant.client.scroll(
                    collection_name=self.config.collection_name,
                    limit=1000,
                    offset=offset,
                    with_payload=["file_path", "chunk_id", "mtime"],  # R17: narrow read
                    with_vectors=False
                )
                points = scroll_result[0]
                if not points:
                    break

                for point in points:
                    payload = point.payload or {}
                    file_path = payload.get("file_path", "")
                    chunk_id = payload.get("chunk_id", "")
                    mtime = payload.get("mtime", 0)

                    if not file_path or not chunk_id:
                        continue

                    key = (file_path, chunk_id)
                    if key not in chunk_candidates:
                        chunk_candidates[key] = []
                    chunk_candidates[key].append((point.id, mtime))

                offset = scroll_result[1]
                if offset is None:
                    break

            # Determine what to delete: for each key with >1 candidate,
            # keep the highest-mtime point_id and delete the rest.
            point_ids_to_delete = []   # Qdrant UUIDs
            chunk_ids_to_delete = []   # Tantivy chunk_id strings
            files_with_dupes = set()

            for (file_path, chunk_id), candidates in chunk_candidates.items():
                if len(candidates) > 1:
                    candidates.sort(key=lambda x: x[1], reverse=True)  # highest mtime first
                    for point_id, _ in candidates[1:]:
                        point_ids_to_delete.append(point_id)
                        chunk_ids_to_delete.append(chunk_id)
                    files_with_dupes.add(file_path)

            result["files_processed"] = len(files_with_dupes)

            # Delete duplicate points from Qdrant in one batch call
            if point_ids_to_delete:
                from qdrant_client.models import PointIdsList
                logger.info(f"Deleting {len(point_ids_to_delete)} duplicate points from Qdrant...")
                try:
                    self.qdrant.client.delete(
                        collection_name=self.config.collection_name,
                        points_selector=PointIdsList(points=point_ids_to_delete)
                    )
                    result["qdrant_deleted"] = len(point_ids_to_delete)
                except Exception as e:
                    logger.error(f"Batch delete failed, trying individual deletes: {e}")
                    for point_id in point_ids_to_delete:
                        try:
                            self.qdrant.client.delete(
                                collection_name=self.config.collection_name,
                                points_selector=PointIdsList(points=[point_id])
                            )
                            result["qdrant_deleted"] += 1
                        except Exception as ex:
                            logger.warning(f"Failed to delete point {point_id}: {ex}")

            # Delete duplicate chunks from Tantivy in one batch call
            if self.tantivy and chunk_ids_to_delete:
                logger.info(f"Removing {len(chunk_ids_to_delete)} duplicate docs from Tantivy...")
                try:
                    result["tantivy_deleted"] = self.tantivy._delete_by_chunks(chunk_ids_to_delete)
                except Exception as e:
                    logger.warning(f"Tantivy deduplication failed: {e}")
                    result["errors"].append(f"Tantivy: {e}")

            # Only update metadata when no errors occurred
            if not result["errors"]:
                all_files = set(fp for (fp, _) in chunk_candidates)
                self._save_metadata(all_files)

            logger.info(f"Deduplication complete: {result}")

        except Exception as e:
            result["errors"].append(str(e))
            logger.error(f"Deduplication failed: {e}")

        return result

    def health_check(self) -> Dict[str, Any]:
        """Check health of all components."""
        return {
            "qdrant": self.qdrant.health_check() if self.qdrant else {"healthy": False},
            "tantivy": self.tantivy.get_stats()
            if self.tantivy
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
                "device": getattr(self, "embedding_device", None),
                "dimension": getattr(self, "embedding_dim", None),
            },
        }

    # ==================== Durable Indexing Methods ====================

    @property
    def _checkpoint_manager(self) -> CheckpointManager:
        if not hasattr(self, '_checkpoint_manager_instance'):
            cdir = str(_CHECKPOINTS_DIR / self.config.collection_name)
            self._checkpoint_manager_instance = CheckpointManager(checkpoint_dir=cdir)
        return self._checkpoint_manager_instance

    def save_checkpoint(self, checkpoint: IndexingCheckpoint) -> bool:
        """Save current indexing state to checkpoint."""
        return self._checkpoint_manager.save_checkpoint(checkpoint)

    def load_checkpoint(self) -> Optional[IndexingCheckpoint]:
        """Load existing checkpoint if available."""
        return self._checkpoint_manager.load_checkpoint()

    def clear_checkpoints(self) -> bool:
        """Delete all checkpoints to start fresh."""
        return self._checkpoint_manager.clear_checkpoints()

    def get_index_health(self) -> dict:
        """Get comprehensive index health status."""
        if not hasattr(self, '_sync_manager'):
            self._sync_manager = SyncManager(
                qdrant_manager=self.qdrant,
                tantivy_search=self.tantivy
            )
        return self._sync_manager.get_health_status()

    @staticmethod
    def _is_timeout_error(exc: Exception) -> bool:
        """True for client-side timeouts (httpx/urllib3/qdrant-client phrasing)."""
        if isinstance(exc, TimeoutError):
            return True
        msg = str(exc).lower()
        return "timed out" in msg or "timeout" in msg

    def _delete_verified_gone(self, missing: List[str], exc: Exception) -> bool:
        """After a timed-out delete, ask the server whether the points are
        actually gone — the server may have completed the delete before the
        client gave up (observed live: 25k points removed while the client
        raised "timed out"). Any doubt returns False; prune must then fail
        loudly instead of pretending cleanup succeeded."""
        if not self._is_timeout_error(exc):
            return False
        try:
            return self.qdrant.count_by_file_paths(missing) == 0
        except Exception:
            return False

    def prune_orphans(
        self, progress_callback=None, dry_run: bool = False
    ) -> Dict[str, Any]:
        """
        Remove chunks for files that no longer exist on disk.

        R18 batched flow: ONE Qdrant scroll collects file_path + doc_id,
        all missing files are removed with a SINGLE batched Qdrant delete
        (MatchAny over file_path), local Tantivy deletes happen per orphan
        doc, and the sidecar is saved exactly once. The old implementation
        did one Qdrant delete RPC + one fsync'd sidecar write PER document.

        Dead paths are classified before deletion:
        - ``duplicate_of_live``: a live indexed file with the same basename
          (case-insensitive) still exists on disk, so the dead pointer's
          content survives through the live duplicate (typical after Zotero
          re-saves/moves an item).
        - ``gone``: no live same-basename duplicate — the content existed
          only at the dead path (unrecoverable from disk).

        ``dry_run=True`` reports the classification without deleting anything
        and without touching the sidecar.

        Returns dict with {checked, missing, duplicate_of_live, gone, deleted,
        failed, dry_run, errors}.
        """
        result = {
            "checked": 0,
            "missing": 0,
            "duplicate_of_live": 0,
            "gone": 0,
            "deleted": 0,
            "failed": 0,
            "dry_run": bool(dry_run),
            "errors": [],
        }
        if not self.qdrant:
            result["errors"].append("Qdrant not available")
            return result

        # Collect file_path -> {doc_id, ...} in a single scroll pass
        file_docs: Dict[str, set] = {}
        try:
            offset = None
            while True:
                scroll_result = self.qdrant.client.scroll(
                    collection_name=self.config.collection_name,
                    limit=10000,
                    with_payload=["file_path", "doc_id"],
                    with_vectors=False,
                    offset=offset,
                )
                points = scroll_result[0]
                if not points:
                    break
                for p in points:
                    payload = p.payload or {}
                    fp = payload.get("file_path", "")
                    if not fp:
                        continue
                    doc_ids = file_docs.setdefault(fp, set())
                    did = payload.get("doc_id", "")
                    if did:
                        doc_ids.add(did)
                offset = scroll_result[1] if len(scroll_result) > 1 else None
                if not offset:
                    break
        except Exception as e:
            result["errors"].append(f"Scroll failed: {e}")
            return result

        result["checked"] = len(file_docs)
        qdrant_missing = [fp for fp in sorted(file_docs) if not os.path.exists(fp)]
        # Sidecar-only orphans: listed in index_metadata.json but already gone
        # from Qdrant (a previous prune can die between the Qdrant delete and
        # the sidecar save — e.g. a client timeout after the server completed).
        # Re-running prune must repair Tantivy + sidecar for these too.
        try:
            sidecar_paths = self._get_indexed_files()
        except Exception:
            sidecar_paths = set()
        qdrant_missing_set = set(qdrant_missing)
        extra_missing = sorted(
            fp for fp in sidecar_paths
            if not os.path.exists(fp) and fp not in qdrant_missing_set
        )
        missing = sorted(qdrant_missing + extra_missing)
        result["missing"] = len(missing)
        if not missing:
            return result

        if progress_callback:
            progress_callback(len(missing), len(missing))

        # Classify dead paths: a live indexed file with the same basename
        # (case-insensitive) means the content survives via the duplicate.
        missing_set = set(missing)
        live_basenames = {
            os.path.basename(fp).lower()
            for fp in file_docs
            if fp not in missing_set and os.path.exists(fp)
        }
        result["duplicate_of_live"] = sum(
            1 for fp in missing if os.path.basename(fp).lower() in live_basenames
        )
        result["gone"] = len(missing) - result["duplicate_of_live"]

        if dry_run:
            return result

        try:
            # One batched delete in Qdrant (single round-trip). The server may
            # COMPLETE the delete even when the client abandons it on timeout;
            # in that case verify server state and continue instead of leaving
            # Tantivy/sidecar behind with ghost records.
            try:
                self.qdrant.delete_by_file_paths(missing)
            except Exception as e:
                if self._delete_verified_gone(missing, e):
                    logger.warning(
                        f"Qdrant delete timed out but server-side state verified "
                        f"({len(missing)} path(s) absent); continuing cleanup"
                    )
                else:
                    raise

            # Local Tantivy deletes (no network cost). Paths known from the
            # Qdrant scan delete by doc_id; sidecar-only orphans (points
            # already gone) delete by file_path term in ONE writer session.
            orphan_docs: set = set()
            for fp in missing:
                orphan_docs |= file_docs.get(fp, set())
            sidecar_only = [fp for fp in missing if fp not in file_docs]
            if self.tantivy:
                for did in orphan_docs:
                    self.tantivy.delete_by_doc_id(did)
                if sidecar_only:
                    self.tantivy.delete_by_file_paths(sidecar_only)
            result["deleted"] += len(orphan_docs) + len(sidecar_only)

            # Single sidecar update for all pruned files
            indexed = self._get_indexed_files()
            indexed.difference_update(missing)
            self._save_metadata(indexed)
        except Exception as e:
            result["errors"].append(
                f"Failed to delete {len(missing)} files: {e}"
            )
            result["failed"] += len(missing)

        return result

    def sync_tantivy(self) -> dict:
        """Sync Tantivy to match Qdrant state."""
        if not hasattr(self, '_sync_manager'):
            self._sync_manager = SyncManager(
                qdrant_manager=self.qdrant,
                tantivy_search=self.tantivy
            )
        return self._sync_manager.sync_tantivy()

    def _process_single_document(self, file_path: str) -> IndexedDocument:
        """Process a single document for indexing.

        This is a helper method used by index_documents_durable.
        Metadata tracking is skipped here; the durable loop manages it in bulk.
        """
        return self.index_document(file_path, track_metadata=False)

    def index_corpus_articles(
        self,
        articles: List[Any],
        checkpoint_config: Optional[CheckpointConfig] = None,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """
        Index peer-review corpus articles with metadata.

        Each article (a CorpusArticle from src.corpus.scanner) carries a
        metadata.json file.  Its sub-article .txt files are indexed
        individually with the article metadata attached to every chunk.

        Args:
            articles: List of CorpusArticle objects
            checkpoint_config: Checkpoint configuration
            progress_callback: Optional callback(processed, total, current)

        Returns:
            dict with {"successful": int, "failed": int, "total": int}
        """
        from src.corpus.scanner import CorpusArticle
        from src.models.metadata import ArticleMetadata

        total = len(articles)
        indexed_dirs: set = set()
        result = {"successful": 0, "failed": 0, "total": total}

        for idx, article in enumerate(articles):
            if not isinstance(article, CorpusArticle):
                continue
            if not article.sub_article_paths:
                result["failed"] += 1
                continue

            # Convert metadata to payload dict once
            meta_payload = article.metadata.to_payload_dict() if isinstance(article.metadata, ArticleMetadata) else {}

            success = True
            for txt_path in article.sub_article_paths:
                file_path = str(txt_path)
                try:
                    doc_result = self.index_document(
                        file_path,
                        track_metadata=False,
                        article_metadata=meta_payload,
                    )
                    if not doc_result.success:
                        success = False
                except Exception as e:
                    logger.error(f"Failed to index {file_path}: {e}")
                    success = False

            if success:
                indexed_dirs.add(str(article.dir_path))
                result["successful"] += 1
            else:
                result["failed"] += 1

            if progress_callback:
                progress_callback(idx + 1, total, str(article.article_id))

            # Checkpoint after each article if configured
            if checkpoint_config and (result["successful"] + result["failed"]) % max(checkpoint_config.commit_every_documents, 50) == 0:
                self._save_metadata(indexed_dirs)

        # Final metadata save
        if indexed_dirs:
            existing = self._get_indexed_files()
            existing.update(indexed_dirs)
            self._save_metadata(existing)

        return result

    def index_documents_durable(
        self,
        file_paths: List[str],
        checkpoint_config: Optional[CheckpointConfig] = None,
        progress_callback=None,
        error_callback=None,
        input_dir: Optional[str] = None,
        resume: bool = True
    ) -> DurableIndexingResult:
        """
        Index documents with checkpointing for durability.

        Commits after N documents or N seconds, logs all errors,
        and allows resume from checkpoint.

        Resume is gated: an existing in-progress checkpoint is only picked
        up when its recorded ``input_dir`` matches the ``input_dir`` passed
        here (see ``resolve_resume``). Callers that don't know the input
        directory cannot resume.

        Args:
            file_paths: List of file paths to index
            checkpoint_config: Checkpoint configuration (uses defaults if None)
            progress_callback: Optional callback(processed, total, current_file)
            error_callback: Optional callback(error: IndexingError)
            input_dir: The directory these files were scanned from; recorded
                in the checkpoint and required for resume.

        Returns:
            DurableIndexingResult with stats
        """
        import uuid

        config = checkpoint_config or CheckpointConfig()
        start_time = time.time()

        # Resolve checkpoint storage: an explicit checkpoint_dir in the config
        # (per-run isolation, e.g. tests or per-collection worker jobs) takes
        # precedence over the service-level default (canonical
        # CHECKPOINTS_DIR/<collection>).
        if config.checkpoint_dir:
            cp_mgr = CheckpointManager(checkpoint_dir=config.checkpoint_dir)
        else:
            cp_mgr = self._checkpoint_manager

        # Initialize error logger
        error_logger = ErrorLogger(
            log_dir=config.error_log_path,
            run_id=str(uuid.uuid4())[:8]
        )

        # Try to load checkpoint for resume
        checkpoint = cp_mgr.load_checkpoint()
        start_index = 0

        # resume=False: the caller's file list wins over any stale
        # in-progress checkpoint (e.g. a new-only run — the sidecar-derived
        # list already contains everything not indexed yet).
        should_resume, remaining = resolve_resume(checkpoint, resume, input_dir or "")
        if should_resume:
            # Resume from checkpoint (input_dir match verified by resolve_resume)
            logger.info(f"Resuming from checkpoint: {checkpoint.run_id}")
            start_index = checkpoint.current_file_index
            files_to_index = checkpoint.files_to_index
        else:
            if checkpoint and checkpoint.status == "in_progress":
                logger.warning(
                    "Ignoring existing in-progress checkpoint "
                    f"({checkpoint.run_id}): input_dir mismatch or no input_dir "
                    "recorded. Starting fresh."
                )
            # Start fresh
            files_to_index = file_paths
            checkpoint = IndexingCheckpoint(
                run_id=str(uuid.uuid4()),
                config_snapshot=config,
                status="in_progress",
                input_dir=input_dir,
                files_to_index=file_paths,
                started_at=datetime.now().isoformat(),
                last_updated_at=datetime.now().isoformat(),
                last_checkpoint_at=datetime.now().isoformat(),
                stats=IndexingStats()
            )

        # Track timing for time-based checkpointing
        last_checkpoint_time = time.time()
        docs_since_checkpoint = 0

        # Pre-warm the embedding model once before processing any files.
        # Without this, the lazy loader triggers on the first document, and on
        # some safetensors/accelerate configurations the "Materializing weights"
        # progress bar can appear to repeat if the first encode is slow.
        if not self.config.skip_embedding:
            self._ensure_embedding_loaded()

        # Load the current indexed-file set ONCE into memory.  Updating this
        # set in-memory and flushing only at checkpoint boundaries avoids the
        # O(n²) pattern of reading+writing a growing JSON file after each doc.
        _tracked_indexed_files: set = self._get_indexed_files()
        # Per-file mtime/size baselines for incremental detection; starts
        # from whatever the sidecar already has so untouched files keep
        # their baselines across runs.
        _tracked_file_stats: Dict[str, Dict] = (
            (self._load_metadata() or {}).get("indexed_file_stats") or {}
        )

        # Process files
        #
        # Files are run in groups of `indexing_file_batch` through the
        # batched path: one embedding pass, one Qdrant upsert, one Tantivy
        # writer session per group instead of per file. Point IDs are
        # deterministic (uuid5 of chunk_id), so a re-processed batch after a
        # partial failure is idempotent. Checkpoint granularity stays
        # per-file.
        file_batch = max(1, int(getattr(self.config, "indexing_file_batch", 10) or 10))

        # Monotonic progress reporting. The batched pass reports
        # intra-group progress (mapped to global indices) while extraction
        # runs, and the per-file recording loop below re-reports the same
        # files afterwards; the guard makes each value fire exactly once
        # and keeps the UI bar from moving backwards on the happy path.
        _last_reported = [start_index]

        def _report_progress(processed: int, current_file=None) -> None:
            if progress_callback is None or processed <= _last_reported[0]:
                return
            _last_reported[0] = processed
            progress_callback(processed, len(files_to_index), current_file)

        group_start = start_index
        while group_start < len(files_to_index):
            group = files_to_index[group_start:group_start + file_batch]

            batch_results = None
            if file_batch > 1:
                try:
                    # Forward intra-group progress mapped to global indices
                    # so the progress bar advances DURING long groups
                    # (extraction of a 50-file batch takes minutes) instead
                    # of jumping only at the group's end.
                    def _batch_progress(
                        completed: int, _grp_total: int, _gs: int = group_start
                    ) -> None:
                        _report_progress(_gs + completed)

                    batch_results = {
                        r.file_path: r
                        for r in self._index_documents_batched(
                            group, progress_callback=_batch_progress
                        )
                    }
                except Exception as e:
                    logger.warning(
                        f"Batched indexing failed for a group of {len(group)} "
                        f"files; falling back to per-file processing: {e}"
                    )
                    # The batched pass may have reported intra-group
                    # progress before failing; rewind the guard to the
                    # group start so the per-file fallback can re-emit
                    # this group's progress instead of the bar freezing
                    # at the group end during slow per-file reprocessing.
                    _last_reported[0] = min(_last_reported[0], group_start)

            for i in range(group_start, group_start + len(group)):
                file_path = files_to_index[i]

                if batch_results is not None and file_path in batch_results:
                    result = batch_results[file_path]
                else:
                    try:
                        # Process document (use existing index logic)
                        result = self._process_single_document(file_path)
                    except Exception as e:
                        # Log ALL exceptions (not just crashes)
                        error = error_logger.log_exception(
                            phase="indexing",
                            file_path=file_path,
                            exception=e,
                            severity="error",
                            recoverable=True,
                            suggested_action="skip"
                        )
                        if error_callback:
                            error_callback(error)

                        checkpoint.stats.failed_files += 1
                        checkpoint.failed_documents.append(FailedDocumentInfo(
                            file_path=file_path,
                            error_type="exception",
                            error_message=str(e),
                            error_traceback=traceback.format_exc(),
                            attempted_at=datetime.now().isoformat()
                        ))
                        result = None

                if result is not None:
                    if result.success:
                        checkpoint.stats.successful_files += 1
                        # Accumulate chunk counts (batched path never did;
                        # DurableIndexingResult reads this at the end).
                        checkpoint.stats.total_chunks += int(
                            getattr(result, "chunk_count", 0) or 0
                        )

                        # Track indexed file in memory (flushed to disk at checkpoints)
                        _tracked_indexed_files.add(file_path)

                        # Record the mtime/size baseline used for
                        # incremental change detection.
                        try:
                            _st = os.stat(file_path)
                            _entry = {"mtime": _st.st_mtime, "size": _st.st_size}
                            try:
                                # Content hash lets future runs prove that
                                # a touched file is byte-identical (WP3).
                                _entry["hash"] = self._file_content_hash(file_path)
                            except OSError:
                                pass  # legacy-style entry: touch => re-index
                            _tracked_file_stats[file_path] = _entry
                        except OSError:
                            pass

                        checkpoint.indexed_documents.append(IndexedDocumentInfo(
                            doc_id=result.doc_id,
                            file_path=file_path,
                            title=result.title,
                            chunk_count=result.chunk_count,
                            indexed_at=datetime.now().isoformat(),
                            qdrant_point_ids=[]
                        ))
                    else:
                        checkpoint.stats.failed_files += 1
                        checkpoint.failed_documents.append(FailedDocumentInfo(
                            file_path=file_path,
                            error_type="indexing",
                            error_message=result.error or "Unknown error",
                            error_traceback="",
                            attempted_at=datetime.now().isoformat()
                        ))

                    checkpoint.stats.processed_files += 1
                    checkpoint.stats.last_file_processed = file_path

                docs_since_checkpoint += 1
                checkpoint.current_file_index = i + 1
                checkpoint.last_updated_at = datetime.now().isoformat()
                # Keep the serialized checkpoint bounded on long runs (O(n^2)
                # save I/O otherwise); totals stay in checkpoint.stats.
                checkpoint.prune_detail_lists()

                # Progress callback (monotonic — the batched pass may have
                # already reported this file; on batch failure the guard
                # was rewound so the fallback re-emits this group).
                _report_progress(i + 1, file_path)

                # Checkpoint triggers (either docs OR time)
                should_checkpoint = False
                if docs_since_checkpoint >= config.commit_every_documents:
                    should_checkpoint = True
                if time.time() - last_checkpoint_time >= config.commit_every_seconds:
                    should_checkpoint = True

                if should_checkpoint:
                    checkpoint.last_checkpoint_at = datetime.now().isoformat()
                    # Flush the in-memory indexed-files set to disk at each checkpoint
                    self._save_metadata(_tracked_indexed_files, file_stats=_tracked_file_stats)
                    cp_mgr.save_checkpoint(checkpoint)
                    logger.info(f"Checkpoint saved at {i + 1}/{len(files_to_index)} files")
                    last_checkpoint_time = time.time()
                    docs_since_checkpoint = 0

            group_start += len(group)

        # Final checkpoint
        checkpoint.status = "completed"
        checkpoint.last_checkpoint_at = datetime.now().isoformat()
        # Final flush of the in-memory indexed-files set
        self._save_metadata(_tracked_indexed_files, file_stats=_tracked_file_stats)
        cp_mgr.save_checkpoint(checkpoint)

        # Merge all deferred Tantivy segments now that indexing is complete.
        # Disabled optimize due to stack overflow risk with large indices.
        # Users can manually optimize via CLI if needed.
        # if self.tantivy and hasattr(self.tantivy, '_tantivy'):
        #     try:
        #         logger.info("Optimizing Tantivy index (merging deferred segments)...")
        #         self.tantivy._tantivy.optimize()
        #         logger.info("Tantivy index optimized")
        #     except Exception as opt_e:
        #         logger.warning(f"Tantivy optimize failed (non-fatal): {opt_e}")
        # elif self.tantivy and hasattr(self.tantivy, 'optimize'):
        #     try:
        #         logger.info("Optimizing Tantivy index (merging deferred segments)...")
        #         self.tantivy.optimize()
        #         logger.info("Tantivy index optimized")
        #     except Exception as opt_e:
        #         logger.warning(f"Tantivy optimize failed (non-fatal): {opt_e}")

        # Sync Tantivy if configured
        if config.sync_tantivy:
            logger.info("Syncing Tantivy index...")
            self.sync_tantivy()

        # Save error log
        error_log_path = error_logger.save_error_log()
        logger.info(f"Error log saved to: {error_log_path}")

        duration = time.time() - start_time

        return DurableIndexingResult(
            success=checkpoint.stats.failed_files == 0,
            total_files=len(files_to_index),
            successful_files=checkpoint.stats.successful_files,
            failed_files=checkpoint.stats.failed_files,
            total_chunks=checkpoint.stats.total_chunks,
            errors=error_logger.get_errors(),
            duration_seconds=duration
        )



