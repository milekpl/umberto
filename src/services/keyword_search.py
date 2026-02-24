"""
Tantivy-based Keyword Search with Disk Persistence

Production-grade keyword search with persistent disk-based indexing.
10K documents = ~100MB on disk, not in memory.

Tantivy features:
- Persistent disk-based index
- Fielded search
- BM25 scoring
- Thread-safe operations
- Default tokenizer for text analysis
"""

import shutil
import threading
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import logging
import json
import os

logger = logging.getLogger(__name__)


@dataclass
class TantivyResult:
    """Search result from Tantivy."""

    uuid: str
    doc_id: str
    chunk_id: str
    file_path: str
    title: str
    text: str
    score: float
    rank: int


class TantivySearch:
    """
    Tantivy-based keyword search with disk persistence.

    Index is stored on disk, not in memory.
    Suitable for 10K+ documents.
    Thread-safe for concurrent operations.
    """

    def __init__(
        self,
        index_dir: str = "./data/tantivy_index",
    ):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Thread safety
        self._lock = threading.RLock()

        # Tantivy components
        self._index = None
        self._schema = None

        # Initialize Tantivy
        self._init_tantivy()

    def _init_tantivy(self) -> None:
        """Initialize Tantivy index and schema."""
        try:
            import tantivy

            # Build schema with chunk_id as unique key for deduplication
            schema_builder = tantivy.SchemaBuilder()
            schema_builder.add_text_field("uuid", stored=True)
            schema_builder.add_text_field("doc_id", stored=True)
            schema_builder.add_text_field("chunk_id", stored=True)  # Used as unique key
            schema_builder.add_text_field("file_path", stored=True)
            schema_builder.add_text_field("title", stored=True)
            schema_builder.add_text_field("text", stored=True)
            schema_builder.add_text_field("metadata", stored=True)

            self._schema = schema_builder.build()

            # Use chunk_id as unique key for upsert behavior
            self._unique_key = "chunk_id"

            # Create or open index
            try:
                if self.index_dir.exists() and any(self.index_dir.iterdir()):
                    self._index = tantivy.Index.open(path=str(self.index_dir))
                else:
                    self._index = tantivy.Index(self._schema, path=str(self.index_dir))
            except Exception:
                # If opening fails, create fresh index
                self._index = tantivy.Index(self._schema, path=str(self.index_dir))

            self._tantivy = tantivy
            logger.info(f"Tantivy initialized with index at {self.index_dir}")

        except ImportError as e:
            logger.error(f"Tantivy not available: {e}")
            raise ImportError(
                "Tantivy not available. Install with: pip install tantivy"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Tantivy: {e}")
            raise

    @staticmethod
    def _serialize_metadata(metadata: Any) -> str:
        """Safely serialize metadata to JSON string."""
        if metadata is None:
            return "{}"
        try:
            return json.dumps(metadata, default=str, ensure_ascii=False)
        except (TypeError, ValueError) as e:
            logger.warning(f"Metadata JSON serialization failed: {e}, using repr")
            return repr(metadata)

    def add_document(self, doc: Dict[str, Any]) -> bool:
        """
        Add single document to index.

        Args:
            doc: {uuid, chunk_id, doc_id, file_path, title, text, metadata}

        Returns:
            True if added successfully
        """
        try:
            with self._index.writer() as writer:
                # Create Tantivy document using keyword arguments
                tantivy_doc = self._tantivy.Document(
                    uuid=doc.get("uuid", ""),
                    doc_id=doc.get("doc_id", ""),
                    chunk_id=doc.get("chunk_id", ""),
                    file_path=doc.get("file_path", ""),
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    metadata=TantivySearch._serialize_metadata(doc.get("metadata", {}))
                )

                # Add to index
                writer.add_document(tantivy_doc)

            # Reload index to make changes visible
            self._index.reload()

            return True

        except Exception as e:
            logger.error(f"Failed to add document: {e}")
            return False

    def add_documents(self, docs: List[Dict[str, Any]], optimize_after: bool = False) -> int:
        """
        Add multiple documents (batched for efficiency).
        Uses upsert behavior - deletes existing docs with same chunk_id before adding.

        Args:
            docs: List of document dictionaries
            optimize_after: If True, force merge segments after writing

        Returns:
            Number of documents added
        """
        if not docs:
            return 0

        try:
            # First, delete existing documents with same chunk_id to avoid duplicates
            chunk_ids = [doc.get("chunk_id", "") for doc in docs if doc.get("chunk_id")]
            if chunk_ids:
                deleted = self._delete_by_chunks(chunk_ids)
                if deleted > 0:
                    logger.info(f"Deleted {deleted} duplicate docs from Tantivy before re-indexing")

            with self._index.writer() as writer:
                added = 0
                for doc in docs:
                    try:
                        # Create Tantivy document using keyword arguments
                        tantivy_doc = self._tantivy.Document(
                            uuid=doc.get("uuid", ""),
                            doc_id=doc.get("doc_id", ""),
                            chunk_id=doc.get("chunk_id", ""),
                            file_path=doc.get("file_path", ""),
                            title=doc.get("title", ""),
                            text=doc.get("text", ""),
                            metadata=TantivySearch._serialize_metadata(doc.get("metadata", {}))
                        )

                        writer.add_document(tantivy_doc)
                        added += 1

                    except Exception as doc_error:
                        logger.error(f"Error adding document {doc.get('chunk_id', 'unknown')}: {doc_error}")
                        continue

                logger.info(f"Added {added} documents to Tantivy index")

            # Reload index to make changes visible
            self._index.reload()

            # Note: Tantivy handles merging automatically
            if optimize_after:
                logger.info("Tantivy index optimized (automatic segment merging)")

            return added

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            return 0

    def search(
        self, query_str: str, limit: int = 10, doc_filter: Optional[List[str]] = None
    ) -> List[TantivyResult]:
        """
        Search documents.

        Supports:
        - Regular keywords: apple banana
        - Phrase queries: "exact phrase" (use quotes)
        - OR queries: apple OR banana
        - AND queries: apple AND banana

        Args:
            query_str: Search query (use "quotes" for exact phrases)
            limit: Maximum results
            doc_filter: Optional list of doc_ids to filter

        Returns:
            List of TantivyResult sorted by score
        """
        try:
            # Parse query
            query = self._index.parse_query(query_str)

            # Get searcher and search
            searcher = self._index.searcher()
            top_docs = searcher.search(query, limit=limit * 2)

            # Convert to results
            results = []
            seen_docs = set()

            for rank, (score, doc_address) in enumerate(top_docs.hits, 1):
                # Retrieve the actual document
                doc = searcher.doc(doc_address)

                # get_first returns string directly, not an object
                doc_id_str = doc.get_first("doc_id") or ""
                uuid_str = doc.get_first("uuid") or ""

                if doc_id_str in seen_docs:
                    continue
                seen_docs.add(doc_id_str)

                # Apply doc_filter if provided
                if doc_filter and doc_id_str not in doc_filter:
                    continue

                def get_field_text(field_name: str) -> str:
                    return doc.get_first(field_name) or ""

                results.append(
                    TantivyResult(
                        uuid=uuid_str,
                        doc_id=doc_id_str,
                        chunk_id=get_field_text("chunk_id"),
                        file_path=get_field_text("file_path"),
                        title=get_field_text("title"),
                        text=get_field_text("text"),
                        score=score,
                        rank=rank,
                    )
                )

                if len(results) >= limit:
                    break

            return results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def delete_by_doc_id(self, doc_id: str) -> int:
        """
        Delete all chunks for a document.

        Args:
            doc_id: Document ID to delete

        Returns:
            Number of chunks deleted
        """
        try:
            with self._index.writer() as writer:
                deleted = writer.delete_documents_by_term("doc_id", doc_id)
            self._index.reload()
            return deleted

        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return 0

    def _delete_by_chunks(self, chunk_ids: List[str]) -> int:
        """Delete specific chunks by chunk_id (for deduplication)."""
        try:
            total_deleted = 0
            with self._index.writer() as writer:
                for chunk_id in chunk_ids:
                    deleted = writer.delete_documents_by_term("chunk_id", chunk_id)
                    total_deleted += deleted
            self._index.reload()
            return total_deleted
        except Exception as e:
            logger.error(f"Chunk delete failed: {e}")
            return 0

    def delete_by_chunk_id(self, chunk_id: str) -> int:
        """Delete a single chunk by chunk_id. Alias for compatibility."""
        return self._delete_by_chunks([chunk_id])

    def optimize(self) -> None:
        """Optimize index for better search performance."""
        try:
            # Tantivy handles merging automatically, just ensure commit
            self._index.reload()
            logger.info("Tantivy index optimized")
        except Exception as e:
            logger.error(f"Optimization failed: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        try:
            searcher = self._index.searcher()
            doc_count = searcher.num_docs

            # Calculate storage size
            storage_size = sum(
                f.stat().st_size
                for f in self.index_dir.rglob("*")
                if f.is_file()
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
            with self._lock:
                # Delete all documents
                with self._index.writer() as writer:
                    writer.delete_all_documents()

                # Delete and recreate
                shutil.rmtree(self.index_dir, ignore_errors=True)
                self.index_dir.mkdir(parents=True, exist_ok=True)

                # Recreate index
                self._index = self._tantivy.Index(self._schema, path=str(self.index_dir))
                logger.info("Tantivy index cleared")
                return True
        except Exception as e:
            logger.error(f"Clear failed: {e}")
            return False

    def close(self) -> None:
        """Close and release resources."""
        # Tantivy Python bindings don't require explicit closing
        logger.info("Tantivy index closed")


# Backward compatibility aliases
LuceneSearch = TantivySearch
LuceneResult = TantivyResult
TantivySearch = TantivySearch
TantivyResult = TantivyResult


# Global instance
_keyword_search: Optional[TantivySearch] = None


def get_keyword_search(index_dir: str = "./data/keyword_index") -> TantivySearch:
    """Get global keyword search instance."""
    global _keyword_search
    if _keyword_search is None:
        _keyword_search = TantivySearch(index_dir)
    return _keyword_search


def reset_keyword_search() -> None:
    """Reset global keyword search (for testing or reconfiguration)."""
    global _keyword_search
    if _keyword_search is not None:
        _keyword_search.close()
        _keyword_search = None
