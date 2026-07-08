"""
Umberto Services - Storage, Search, and Extraction

Core services for persistent vector storage and keyword search.
"""

# Qdrant Vector Storage
from .qdrant_manager import (
    QdrantConfig,
    QdrantManager,
    LocalQdrantManager,
    EmbeddingPoint,
    SearchResult,
)

# Full-text Search (Tantivy)
from .keyword_search import (
    TantivySearch,
    TantivyResult,
)

# Document Extraction
from .document_extractor import (
    DocumentExtractor,
    ExtractedDocument,
    PlainTextExtractor,
    PDFExtractor,
    DOCXExtractor,
    EPUBExtractor,
    ODTExtractor,
    DjvuExtractor,
    HTMLExtractor,
)

# Unified Index Service
from .index_service import (
    IndexConfig,
    IndexStats,
    IndexedDocument,
    SearchResult as UnifiedSearchResult,
    TextChunker,
    UnifiedIndexService,
)

# Sync Manager
from .sync_manager import (
    SyncManager,
)

__all__ = [
    # Qdrant
    "QdrantConfig",
    "QdrantManager",
    "LocalQdrantManager",
    "EmbeddingPoint",
    "SearchResult",
    # Full-text Search (Tantivy)
    "TantivySearch",
    "TantivyResult",
    # Document Extraction
    "DocumentExtractor",
    "ExtractedDocument",
    "PlainTextExtractor",
    "PDFExtractor",
    "DOCXExtractor",
    "EPUBExtractor",
    "ODTExtractor",
    "DjvuExtractor",
    "HTMLExtractor",
    # Unified Service
    "IndexConfig",
    "IndexStats",
    "IndexedDocument",
    "SearchResult",
    "TextChunker",
    "UnifiedIndexService",
    # Sync Manager
    "SyncManager",
]

