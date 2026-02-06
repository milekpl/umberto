"""
Whoosh-based Keyword Search with Disk Persistence

Production-grade keyword search with persistent disk-based indexing.
10K documents = ~100MB on disk, not in memory.

Whoosh features:
- Persistent disk-based index
- Fielded search
- BM25F scoring
- Pure Python (no JVM needed)

For Lucene power users, PyLucene can be used instead.
"""

import shutil
from pathlib import Path
from typing import List, Dict, Optional, Any, Generator
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class WhooshResult:
    """Search result from Whoosh."""

    doc_id: str
    chunk_id: str
    file_path: str
    title: str
    text: str
    score: float
    rank: int


class WhooshSearch:
    """
    Whoosh-based keyword search with disk persistence.

    Index is stored on disk, not in memory.
    Suitable for 10K+ documents.
    """

    def __init__(
        self,
        index_dir: str = "./data/whoosh_index",
        schema_fields: Optional[Dict] = None,
    ):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Default schema - store fields that need to be returned in results
        # Use TEXT(stored=True) for fields that need both searchability AND storage
        self.schema_fields = schema_fields or {
            "doc_id": WhooshSearch._TEXT_FIELD(stored=True),
            "chunk_id": WhooshSearch._TEXT_FIELD(stored=True),
            "file_path": WhooshSearch._TEXT_FIELD(stored=True),
            "title": WhooshSearch._TEXT_FIELD(stored=True),
            "text": WhooshSearch._TEXT_FIELD(stored=True),
            "metadata": WhooshSearch._TEXT_FIELD(stored=True),
        }

        self._index = None
        self._searcher = None
        self._writer = None

    @staticmethod
    def _ID_FIELD(stored: bool = False):
        """Create ID field (unique identifier)."""
        from whoosh.fields import ID, STORED

        return ID(stored=stored) if not stored else STORED

    @staticmethod
    def _TEXT_FIELD(stored: bool = False, analyzer=None):
        """Create text field (searchable)."""
        from whoosh.fields import TEXT

        return TEXT(analyzer=analyzer, stored=stored)

    @staticmethod
    def _STORED_FIELD():
        """Create stored field (returned but not searchable)."""
        from whoosh.fields import STORED

        return STORED()

    def _get_schema(self):
        """Get Whoosh schema from fields."""
        from whoosh.fields import Schema, ID, TEXT, STORED

        schema = Schema()

        for field_name, field in self.schema_fields.items():
            schema.add(field_name, field)

        return schema

    def _get_index(self):
        """Get or create Whoosh index."""
        from whoosh import index

        if self._index is None:
            schema = self._get_schema()

            if index.exists_in(str(self.index_dir)):
                self._index = index.open_dir(str(self.index_dir))
            else:
                self._index = index.create_in(str(self.index_dir), schema)

        return self._index

    def add_document(self, doc: Dict[str, Any]) -> bool:
        """
        Add single document to index.

        Args:
            doc: {chunk_id, doc_id, file_path, title, text, metadata}

        Returns:
            True if added successfully
        """
        try:
            index = self._get_index()
            writer = index.writer()

            # Add document (Whoosh expects strings, not bytes)
            writer.add_document(
                doc_id=doc.get("doc_id", ""),
                chunk_id=doc.get("chunk_id", ""),
                file_path=doc.get("file_path", ""),
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                metadata=str(doc.get("metadata", {})),
            )

            writer.commit()
            return True

        except Exception as e:
            logger.error(f"Failed to add document: {e}")
            return False

    def add_documents(self, docs: List[Dict[str, Any]]) -> int:
        """
        Add multiple documents (batched for efficiency).

        Args:
            docs: List of document dictionaries

        Returns:
            Number of documents added
        """
        if not docs:
            return 0

        try:
            index = self._get_index()
            writer = index.writer()

            batch_size = 1000
            added = 0

            for i in range(0, len(docs), batch_size):
                batch = docs[i : i + batch_size]

                for doc in batch:
                    writer.add_document(
                        doc_id=doc.get("doc_id", ""),
                        chunk_id=doc.get("chunk_id", ""),
                        file_path=doc.get("file_path", ""),
                        title=doc.get("title", ""),
                        text=doc.get("text", ""),
                        metadata=str(doc.get("metadata", {})),
                    )
                    added += 1

                # Commit batch
                writer.commit()
                writer = index.writer()

            logger.info(f"Added {added} documents to Whoosh index")
            return added

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return 0

    def search(
        self, query_str: str, limit: int = 10, doc_filter: Optional[List[str]] = None
    ) -> List[WhooshResult]:
        """
        Search documents.

        Args:
            query_str: Search query
            limit: Maximum results
            doc_filter: Optional list of doc_ids to filter

        Returns:
            List of WhooshResult sorted by score
        """
        try:
            index = self._get_index()

            with index.searcher() as searcher:
                # Parse query
                from whoosh.qparser import QueryParser

                parser = QueryParser("text", index.schema)
                query = parser.parse(query_str)

                # Build filter
                filter_q = None
                if doc_filter:
                    from whoosh.qparser import OrGroup
                    from whoosh.fields import ID

                    doc_queries = [ID(doc_id) for doc_id in doc_filter]
                    if doc_queries:
                        filter_q = OrGroup.query(doc_queries)

                # Search
                results = searcher.search(
                    query,
                    limit=limit * 2,  # Get more for filtering
                    filter=filter_q,
                )

                # Convert to results
                whoosh_results = []
                seen_docs = set()

                for i, hit in enumerate(results, 1):
                    doc_id = hit.get("doc_id", "")

                    if doc_id in seen_docs:
                        continue
                    seen_docs.add(doc_id)

                    whoosh_results.append(
                        WhooshResult(
                            doc_id=doc_id,
                            chunk_id=hit.get("chunk_id", ""),
                            file_path=hit.get("file_path", ""),
                            title=hit.get("title", ""),
                            text=hit.get("text", ""),
                            score=hit.score,
                            rank=i,
                        )
                    )

                return whoosh_results[:limit]

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def search_generator(
        self, query_str: str, batch_size: int = 100
    ) -> Generator[WhooshResult, None, None]:
        """
        Generator for streaming search results.

        Useful for large result sets.
        """
        try:
            index = self._get_index()

            with index.searcher() as searcher:
                from whoosh.qparser import QueryParser

                parser = QueryParser("text", index.schema)
                query = parser.parse(query_str)

                results = searcher.search(
                    query,
                    limit=10000,  # Max results
                    paginated=True,
                    page=1,
                )

                for hit in results:
                    yield WhooshResult(
                        doc_id=hit.get("doc_id", ""),
                        chunk_id=hit.get("chunk_id", ""),
                        file_path=hit.get("file_path", ""),
                        title=hit.get("title", ""),
                        text=hit.get("text", ""),
                        score=hit.score,
                        rank=hit.rank,
                    )

        except Exception as e:
            logger.error(f"Generator search failed: {e}")

    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all chunks for a document.

        Args:
            doc_id: Document ID to delete

        Returns:
            Number of chunks deleted
        """
        try:
            index = self._get_index()
            writer = index.writer()

            from whoosh.fields import ID
            from whoosh.qparser import query_parser

            # Delete all chunks for this document
            deleted = writer.delete_by_term("doc_id", doc_id)
            writer.commit()

            return deleted

        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return 0

    def optimize(self) -> None:
        """Optimize index for better search performance."""
        try:
            index = self._get_index()
            index.optimize()
            logger.info("Whoosh index optimized")
        except Exception as e:
            logger.error(f"Optimization failed: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        try:
            index = self._get_index()

            doc_count = index.doc_count()
            storage_size = sum(
                f.stat().st_size for f in self.index_dir.rglob("*") if f.is_file()
            )

            return {
                "document_count": doc_count,
                "storage_bytes": storage_size,
                "storage_human": f"{storage_size / (1024**2):.1f}MB",
                "index_dir": str(self.index_dir),
            }
        except Exception as e:
            return {"error": str(e)}

    def clear(self) -> bool:
        """Clear all documents from index."""
        try:
            # Delete and recreate
            shutil.rmtree(self.index_dir, ignore_errors=True)
            self.index_dir.mkdir(parents=True, exist_ok=True)
            self._index = None
            self._searcher = None
            self._writer = None
            logger.info("Whoosh index cleared")
            return True
        except Exception as e:
            logger.error(f"Clear failed: {e}")
            return False

    def repair(self) -> bool:
        """
        Repair corrupted index.

        Whoosh can usually recover from minor corruption.
        """
        try:
            from whoosh import index
            from whoosh.filedb.filestore import FileStorage

            storage = FileStorage(str(self.index_dir))

            # Try to open
            try:
                self._index = index.open_dir(str(self.index_dir))
                logger.info("Index repaired successfully")
                return True
            except:
                # Try to create new
                schema = self._get_schema()
                self._index = index.create_in(str(self.index_dir), schema)
                logger.info("Index recreated (was corrupted)")
                return True

        except Exception as e:
            logger.error(f"Repair failed: {e}")
            return False


class LuceneSearch:
    """
    PyLucene-based keyword search.

    Use this for maximum search quality and performance.
    Requires: pip install pylucene (requires JVM)

    This is a STUB - full implementation requires JVM setup.
    """

    def __init__(self, index_dir: str = "./data/lucene_index"):
        self.index_dir = Path(index_dir)
        self._available = self._check_availability()

        if not self._available:
            logger.warning(
                "PyLucene not available. Install with: "
                "pip install pylucene (requires Java JDK)"
            )

    def _check_availability(self) -> bool:
        """Check if PyLucene is available."""
        try:
            import lucene

            lucene.initVM()
            return True
        except ImportError:
            return False

    def is_available(self) -> bool:
        """Check if Lucene is available."""
        return self._available

    def create_index(self) -> bool:
        """Create Lucene index directory structure."""
        if not self._available:
            return False

        self.index_dir.mkdir(parents=True, exist_ok=True)
        return True

    # Full Lucene implementation would go here
    # Requires: SimpleFSDirectory, IndexWriter, Document, Field, etc.
    # Based on Apache Lucene Java API


class HybridLuceneWhoosh:
    """
    Hybrid search using Lucene when available, Whoosh as fallback.

    Automatically uses Lucene if available, falls back to Whoosh.
    """

    def __init__(self, index_dir: str = "./data/keyword_index"):
        self.index_dir = Path(index_dir)
        self._use_lucene = False
        self._lucene = None
        self._whoosh = None

        # Try Lucene first
        try:
            self._lucene = LuceneSearch(index_dir)
            if self._lucene.is_available():
                self._use_lucene = True
                logger.info("Using Lucene for keyword search")
                return
        except:
            pass

        # Fallback to Whoosh
        self._whoosh = WhooshSearch(index_dir)
        logger.info("Using Whoosh for keyword search (Lucene not available)")

    @property
    def use_lucene(self) -> bool:
        return self._use_lucene

    def add_document(self, doc: Dict[str, Any]) -> bool:
        """Add document to index."""
        if self._use_lucene and self._lucene:
            return (
                self._lucene.add_document(doc)
                if hasattr(self._lucene, "add_document")
                else False
            )
        elif self._whoosh:
            return self._whoosh.add_document(doc)
        return False

    def add_documents(self, docs: List[Dict[str, Any]]) -> int:
        """Add multiple documents."""
        if self._use_lucene and self._lucene:
            return (
                self._lucene.add_documents(docs)
                if hasattr(self._lucene, "add_documents")
                else 0
            )
        elif self._whoosh:
            return self._whoosh.add_documents(docs)
        return 0

    def search(
        self, query_str: str, limit: int = 10, doc_filter: Optional[List[str]] = None
    ) -> List[WhooshResult]:
        """Search documents."""
        if self._use_lucene and self._lucene:
            # Lucene search implementation would go here
            pass
        elif self._whoosh:
            return self._whoosh.search(query_str, limit, doc_filter)
        return []

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete document."""
        if self._whoosh:
            return self._whoosh.delete_by_doc_id(doc_id)
        return 0

    def optimize(self) -> None:
        """Optimize index."""
        if self._whoosh:
            self._whoosh.optimize()

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics."""
        if self._whoosh:
            stats = self._whoosh.get_stats()
            stats["backend"] = "Lucene" if self._use_lucene else "Whoosh"
            return stats
        return {"backend": "none"}

    def clear(self) -> bool:
        """Clear index."""
        if self._whoosh:
            return self._whoosh.clear()
        return False


# Global instance
_keyword_search: Optional[HybridLuceneWhoosh] = None


def get_keyword_search(index_dir: str = "./data/keyword_index") -> HybridLuceneWhoosh:
    """Get global keyword search instance."""
    global _keyword_search
    if _keyword_search is None:
        _keyword_search = HybridLuceneWhoosh(index_dir)
    return _keyword_search


# Simple Whoosh-based implementation (no hybrid wrapper)
def simple_whoosh_search(
    query: str,
    documents: List[Dict],
    index_dir: str = "./data/whoosh_simple",
    limit: int = 10,
) -> List[WhooshResult]:
    """
    Simple Whoosh search for quick prototyping.

    Creates temporary index, searches, then cleans up.
    """
    searcher = WhooshSearch(index_dir)

    # Add documents
    searcher.add_documents(documents)

    # Search
    results = searcher.search(query, limit=limit)

    # Clear temporary index
    searcher.clear()

    return results
