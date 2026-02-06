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

# Keyword Search (Whoosh/Lucene)
from .keyword_search import (
    WhooshSearch,
    WhooshResult,
    HybridLuceneWhoosh,
    get_keyword_search,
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

__all__ = [
    # Qdrant
    "QdrantConfig",
    "QdrantManager",
    "LocalQdrantManager",
    "EmbeddingPoint",
    "SearchResult",
    "get_qdrant_manager",
    # Keyword Search
    "WhooshSearch",
    "WhooshResult",
    "HybridLuceneWhoosh",
    "get_keyword_search",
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
]
