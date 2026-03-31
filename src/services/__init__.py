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
    get_qdrant_manager,
)

# Full-text Search (Tantivy)
from .keyword_search import (
    TantivySearch,
    TantivyResult,
    WhooshSearch,
    WhooshResult,
    HybridLuceneWhoosh,
    LuceneSearch,  # Backward compatibility alias
    LuceneResult,  # Backward compatibility alias
    get_keyword_search,
    reset_keyword_search,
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
    get_document_extractor,
)

# Unified Index Service
from .index_service import (
    IndexConfig,
    IndexStats,
    IndexedDocument,
    SearchResult as UnifiedSearchResult,
    TextChunker,
    UnifiedIndexService,
    get_index_service,
)

# Sync Manager
from .sync_manager import (
    SyncManager,
    get_sync_manager,
)

__all__ = [
    # Qdrant
    "QdrantConfig",
    "QdrantManager",
    "LocalQdrantManager",
    "EmbeddingPoint",
    "SearchResult",
    "get_qdrant_manager",
    # Full-text Search (Tantivy)
    "TantivySearch",
    "TantivyResult",
    "WhooshSearch",
    "WhooshResult",
    "HybridLuceneWhoosh",
    "LuceneSearch",  # Backward compatibility
    "LuceneResult",  # Backward compatibility
    "get_keyword_search",
    "reset_keyword_search",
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
    "get_document_extractor",
    # Unified Service
    "IndexConfig",
    "IndexStats",
    "IndexedDocument",
    "SearchResult",
    "TextChunker",
    "UnifiedIndexService",
    "get_index_service",
    # Sync Manager
    "SyncManager",
    "get_sync_manager",
]
