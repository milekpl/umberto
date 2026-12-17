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
from src.config import TANTIVY_BASE_DIR as _TANTIVY_BASE_DIR

logger = logging.getLogger(__name__)

_DEFAULT_TANTIVY_DIR = str(_TANTIVY_BASE_DIR)

# Bump when the schema changes in a way old indices can't use.  On mismatch the
# index dir is wiped and rebuilt from scratch (the keyword index is derived
# data; `umberto rebuild-keyword` / the worker re-creates it from Qdrant).
# v3 (WP10, 2026-12): publication_year became indexed=True. Tantivy 0.25's
# add_integer_field defaults to indexed=False, so v2 indexes could NOT parse
# any query referencing publication_year — year-filtered keyword searches
# silently returned []. Old indexes are wiped by the marker mechanism below;
# rebuild_keyword_index() restores them from Qdrant without re-embedding.
INDEX_SCHEMA_VERSION = 3
_SCHEMA_MARKER = ".umberto_schema_version"


def _coerce_year(value) -> int:
    """publication_year is an integer field; coerce int/str input safely."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


@dataclass
class TantivyResult:
    """Search result from Tantivy."""

    uuid: str = ""
    doc_id: str = ""
    chunk_id: str = ""
    file_path: str = ""
    title: str = ""
    text: str = ""
    score: float = 0.0
    rank: int = 0


class TantivySearch:
    """
    Tantivy-based keyword search with disk persistence.

    Index is stored on disk, not in memory.
    Suitable for 10K+ documents.
    Thread-safe for concurrent operations.
    """

    # Max chunk_ids per OR-query delete. One query op scales with matched
    # docs, not terms, so batching keeps the write path off the per-term
    # storm; 512 keeps each TQL string well under parser limits.
    _DELETE_QUERY_CHUNK = 512

    def __init__(
        self,
        index_dir: str = _DEFAULT_TANTIVY_DIR,
    ):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Thread safety
        self._lock = threading.RLock()

        # Tantivy components
        self._index = None
        self._schema = None
        self._use_tantivy = True
        self._in_memory_docs = []

        # Initialize Tantivy
        self._init_tantivy()

    def _init_tantivy(self) -> None:
        """Initialize Tantivy index and schema.

        Schema design (CODE_REVIEW.md 2.1):
        - ID-ish fields (uuid, doc_id, chunk_id, file_path, doi, journal,
          journal_abbrev, authors, keywords, metadata) use the built-in `raw`
          tokenizer: the whole value is ONE term.  This makes
          `delete_documents_by_term` / `parse_query("k:v")` work as exact-match
          operations on values like `doc_a1b2c3d4e5f6_chunk_0`.
        - `publication_year` is a real integer field.
        - `title` / `text` / `article_title` stay default-tokenized for full-text
          search.
        """
        try:
            import tantivy

            # Build schema — see docstring for the field-type rationale.
            schema_builder = tantivy.SchemaBuilder()
            schema_builder.add_text_field("uuid", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("doc_id", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("chunk_id", stored=True, tokenizer_name="raw")  # Unique key
            schema_builder.add_text_field("file_path", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("title", stored=True)
            schema_builder.add_text_field("text", stored=True)
            schema_builder.add_text_field("metadata", stored=True, tokenizer_name="raw")
            # Structured metadata fields
            schema_builder.add_text_field("doi", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("journal", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("journal_abbrev", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("authors", stored=True, tokenizer_name="raw")
            schema_builder.add_text_field("keywords", stored=True, tokenizer_name="raw")
            # indexed=True is REQUIRED for queries (WP10): tantivy 0.25
            # defaults to indexed=False; without it, parse_query on any
            # publication_year term/range raises "field not declared as
            # indexed" and the search silently returns [].
            schema_builder.add_integer_field(
                "publication_year", stored=True, indexed=True
            )
            schema_builder.add_text_field("article_title", stored=True)

            self._schema = schema_builder.build()

            # Use chunk_id as unique key for upsert behavior
            self._unique_key = "chunk_id"

            # Schema is baked at index-creation time.  If an existing index was
            # built with an older (all-text) schema, delete-terms on IDs are
            # broken — wipe and start fresh rather than serve a corrupt index.
            if self.index_dir.exists() and any(self.index_dir.iterdir()):
                marker = self.index_dir / _SCHEMA_MARKER
                stored_version = None
                if marker.exists():
                    try:
                        stored_version = int(marker.read_text(encoding="utf-8").strip())
                    except (ValueError, OSError):
                        stored_version = None
                if stored_version is not None and stored_version != INDEX_SCHEMA_VERSION:
                    logger.warning(
                        "Tantivy index at %s has schema version %s (need %s); "
                        "wiping and rebuilding the keyword index.",
                        self.index_dir, stored_version, INDEX_SCHEMA_VERSION,
                    )
                    shutil.rmtree(self.index_dir, ignore_errors=True)
                    self.index_dir.mkdir(parents=True, exist_ok=True)
                elif stored_version is None:
                    # No marker at all (e.g. left behind by a clear() path that
                    # predates the marker). Never wipe an existing NON-EMPTY
                    # index on a missing marker — that destroyed a 1.3M-doc
                    # production index on 2026-11-28. The marker is stamped
                    # below; genuinely legacy indexes get a loud warning
                    # instead of silent data loss.
                    logger.warning(
                        "Tantivy index at %s has no schema marker; keeping "
                        "existing data and stamping the current schema version.",
                        self.index_dir,
                    )

            if self.index_dir.exists() and any(self.index_dir.iterdir()):
                try:
                    self._index = tantivy.Index.open(path=str(self.index_dir))
                except Exception:
                    logger.warning("Could not open existing Tantivy index; creating fresh.")
                    shutil.rmtree(self.index_dir, ignore_errors=True)
                    self.index_dir.mkdir(parents=True, exist_ok=True)
                    self._index = tantivy.Index(self._schema, path=str(self.index_dir))
            else:
                self._index = tantivy.Index(self._schema, path=str(self.index_dir))

            (self.index_dir / _SCHEMA_MARKER).write_text(
                str(INDEX_SCHEMA_VERSION), encoding="utf-8"
            )

            self._tantivy = tantivy
            logger.info(f"Tantivy initialized with index at {self.index_dir}")

        except ImportError as e:
            logger.warning(f"Tantivy not available: {e}. Falling back to in-memory store.")
            self._use_tantivy = False
            self._index = None
            self._schema = None
            self._in_memory_docs = []
            self._unique_key = "chunk_id"
            return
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

    @staticmethod
    def _list_to_text(values: Any) -> str:
        """Convert a list or other value to a comma-separated text string."""
        if not values:
            return ""
        if isinstance(values, list):
            return ", ".join(str(v) for v in values if v)
        return str(values)

    def add_document(self, doc: Dict[str, Any]) -> bool:
        """
        Add single document to index.

        Args:
            doc: {uuid, chunk_id, doc_id, file_path, title, text, metadata}

        Returns:
            True if added successfully
        """
        try:
            if not self._use_tantivy:
                self._in_memory_docs.append(doc)
                return True

            with self._index.writer() as writer:
                # Create Tantivy document using keyword arguments
                tantivy_doc = self._tantivy.Document(
                    uuid=doc.get("uuid", ""),
                    doc_id=doc.get("doc_id", ""),
                    chunk_id=doc.get("chunk_id", ""),
                    file_path=doc.get("file_path", ""),
                    title=doc.get("title", ""),
                    text=doc.get("text", ""),
                    metadata=TantivySearch._serialize_metadata(doc.get("metadata", {})),
                    # Structured metadata (from article_metadata or top-level keys)
                    doi=doc.get("doi", ""),
                    journal=doc.get("journal", ""),
                    journal_abbrev=doc.get("journal_abbrev", ""),
                    authors=TantivySearch._list_to_text(doc.get("authors", [])),
                    keywords=TantivySearch._list_to_text(doc.get("keywords", [])),
                    publication_year=_coerce_year(doc.get("publication_year", "")),
                    article_title=doc.get("article_title", ""),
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
            if not self._use_tantivy:
                # In-memory fallback
                added = 0
                for doc in docs:
                    self._in_memory_docs.append(doc)
                    added += 1
                return added

            # First, delete existing documents with same chunk_id to avoid
            # duplicates. Delete + insert share a single writer so there is
            # only one commit instead of two.
            #
            # Deletion strategy (WP9): batched OR-queries via the shared
            # _delete_chunk_ids_batched helper — the SAME path _delete_by_chunks
            # now uses, so the two deletion paths cannot drift apart.
            with self._index.writer() as writer:
                chunk_ids = [doc.get("chunk_id", "") for doc in docs if doc.get("chunk_id")]
                deleted = self._delete_chunk_ids_batched(writer, chunk_ids)
                if deleted > 0:
                    logger.info(f"Removed {deleted} stale docs for {len(chunk_ids)} chunk_ids before re-indexing")

                added = 0
                for doc in docs:
                    try:
                        # Resolve metadata: prefer article_metadata if present, otherwise top-level keys
                        am = doc.get("article_metadata", {})
                        if isinstance(am, dict) and am:
                            m_doi = am.get("doi", "")
                            m_journal = am.get("journal", "")
                            m_j_abbrev = am.get("journal_abbrev", "")
                            m_title = am.get("title", "")
                            m_authors = TantivySearch._list_to_text(am.get("authors", []))
                            m_keywords = TantivySearch._list_to_text(am.get("keywords", []))
                            m_year = str(am.get("publication_year", ""))
                        else:
                            m_doi = doc.get("doi", "")
                            m_journal = doc.get("journal", "")
                            m_j_abbrev = doc.get("journal_abbrev", "")
                            m_title = doc.get("article_title", "")
                            m_authors = TantivySearch._list_to_text(doc.get("authors", []))
                            m_keywords = TantivySearch._list_to_text(doc.get("keywords", []))
                            m_year = _coerce_year(doc.get("publication_year", ""))

                        # Create Tantivy document using keyword arguments
                        tantivy_doc = self._tantivy.Document(
                            uuid=doc.get("uuid", ""),
                            doc_id=doc.get("doc_id", ""),
                            chunk_id=doc.get("chunk_id", ""),
                            file_path=doc.get("file_path", ""),
                            title=doc.get("title", ""),
                            text=doc.get("text", ""),
                            metadata=TantivySearch._serialize_metadata(doc.get("metadata", {})),
                            doi=m_doi,
                            journal=m_journal,
                            journal_abbrev=m_j_abbrev,
                            authors=m_authors,
                            keywords=m_keywords,
                            publication_year=m_year,
                            article_title=m_title,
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
        self, query_str: str, limit: int = 10, doc_filter: Optional[List[str]] = None, offset: int = 0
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
            offset: Number of results to skip (for pagination)

        Returns:
            List of TantivyResult sorted by score
        """
        try:
            if not self._use_tantivy:
                # Simple in-memory search fallback
                lower_query = query_str.lower()
                filtered = []
                for doc in self._in_memory_docs:
                    text = str(doc.get("text", "")).lower()
                    title = str(doc.get("title", "")).lower()
                    if lower_query in text or lower_query in title:
                        filtered.append(doc)

                results = []
                seen_docs = set()
                for idx, doc in enumerate(filtered):
                    doc_id_str = doc.get("doc_id", "")
                    if doc_id_str in seen_docs:
                        continue
                    seen_docs.add(doc_id_str)
                    if doc_filter and doc_id_str not in doc_filter:
                        continue
                    results.append(
                        TantivyResult(
                            uuid=doc.get("uuid", ""),
                            doc_id=doc_id_str,
                            chunk_id=doc.get("chunk_id", ""),
                            file_path=doc.get("file_path", ""),
                            title=doc.get("title", ""),
                            text=doc.get("text", ""),
                            score=1.0,
                            rank=len(results) + 1,
                        )
                    )
                    if len(results) >= offset + limit:
                        break
                return results[offset:]

            # Parse query
            query = self._index.parse_query(query_str)

            # Get searcher and search
            # Fetch many more raw chunk hits than needed because deduplication by
            # doc_id can collapse hits heavily when a document has many chunks.
            # Must cover offset + limit after deduplication.
            collect_limit = offset + limit
            fetch_limit = max(collect_limit * 50, 1000)
            searcher = self._index.searcher()
            top_docs = searcher.search(query, limit=fetch_limit)

            # Convert to results, collecting offset + limit deduplicated entries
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

                if len(results) >= collect_limit:
                    break

            return results[offset:]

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
            if not self._use_tantivy:
                before = len(self._in_memory_docs)
                self._in_memory_docs = [d for d in self._in_memory_docs if d.get("doc_id") != doc_id]
                return before - len(self._in_memory_docs)

            with self._index.writer() as writer:
                deleted = writer.delete_documents_by_term("doc_id", doc_id)
            self._index.reload()
            return deleted

        except Exception as e:
            logger.error(f"Delete failed: {e}")
            return 0

    def delete_by_file_paths(self, file_paths) -> int:
        """
        Delete all docs whose file_path matches (raw tokenizer: the whole
        path is one term).

        Used by prune repair for sidecar-only orphans whose Qdrant points
        are already gone, so no doc_id is known. One writer session, one
        reload.

        Args:
            file_paths: File paths whose chunks should all be removed.

        Returns:
            Number of file paths deleted (tantivy's per-term delete count
            is unreliable — never use it for bookkeeping).
        """
        try:
            if not file_paths:
                return 0
            if not self._use_tantivy:
                before = len(self._in_memory_docs)
                paths = set(file_paths)
                self._in_memory_docs = [
                    d for d in self._in_memory_docs
                    if d.get("file_path") not in paths
                ]
                return before - len(self._in_memory_docs)

            with self._index.writer() as writer:
                for fp in file_paths:
                    writer.delete_documents_by_term("file_path", fp)
            self._index.reload()
            return len(file_paths)
        except Exception as e:
            logger.error(f"Delete by file_path failed: {e}")
            return 0

    def _delete_by_chunks(self, chunk_ids: List[str]) -> int:
        """
        Delete chunks by chunk_id (used by deduplicate_by_filepath).

        Args:
            chunk_ids: List of chunk_id strings to delete

        Returns:
            Number of chunks deleted
        """
        if not chunk_ids:
            return 0
        try:
            if not self._use_tantivy:
                id_set = set(chunk_ids)
                before = len(self._in_memory_docs)
                self._in_memory_docs = [d for d in self._in_memory_docs if d.get("chunk_id") not in id_set]
                return before - len(self._in_memory_docs)

            # delete_documents_by_query's binding return value is UNRELIABLE
            # (verified 2026-12: returned 3 for a non-existent id, 4 on a
            # 1-doc index) — derive the exact count from a num_docs delta
            # around the writer instead.
            self._index.reload()
            before = self._index.searcher().num_docs
            with self._index.writer() as writer:
                self._delete_chunk_ids_batched(writer, chunk_ids)
            self._index.reload()
            after = self._index.searcher().num_docs
            return max(0, before - after)
        except Exception as e:
            logger.error(f"_delete_by_chunks failed: {e}")
            return 0

    def _delete_chunk_ids_batched(self, writer, chunk_ids: List[str]) -> int:
        """Delete docs whose chunk_id is in *chunk_ids*, batched as OR-queries.

        WP9: single deletion implementation shared by add_documents (stale-doc
        cleanup before re-index) and _delete_by_chunks (orphan pruning). One
        OR-query per _DELETE_QUERY_CHUNK ids instead of one delete op per
        chunk_id: on a large index the per-term storm (3,500+ ops per batch)
        dominated the write path; a query op scales with matched docs, not
        with the number of terms.

        WARNING: the returned count is the binding's raw sum and is
        UNRELIABLE (see tests/test_keyword_search.py docstring and
        _delete_by_chunks, which measures num_docs deltas instead).
        Callers needing an exact count must not trust this value.
        """
        deleted = 0
        for start in range(0, len(chunk_ids), self._DELETE_QUERY_CHUNK):
            group = chunk_ids[start : start + self._DELETE_QUERY_CHUNK]
            # Quote each value so any future special characters in a
            # chunk_id can't break the TQL parse.
            query = " OR ".join(f'chunk_id:"{cid}"' for cid in group)
            deleted += writer.delete_documents_by_query(
                self._index.parse_query(query)
            )
        return deleted

    def optimize(self) -> None:
        """Optimize index for better search performance."""
        try:
            if not self._use_tantivy:
                logger.info("In-memory index optimized (no-op)")
                return
            # Tantivy handles merging automatically, just ensure commit
            self._index.reload()
            logger.info("Tantivy index optimized")
        except Exception as e:
            logger.error(f"Optimization failed: {e}")

    def repair(self) -> bool:
        """Repair Tantivy index if needed (compatibility with legacy Whoosh API)."""
        try:
            if not self._use_tantivy:
                # For in-memory fallback, there is nothing to repair.
                logger.info("In-memory index repair requested (no-op)")
                return True

            # For Tantivy (or in disk-based mode), reloading is enough as a lightweight repair.
            # If there is a real repair API in tantivy python binding, this is where to call it.
            self._index.reload()
            logger.info("Tantivy index repair completed")
            return True

        except Exception as e:
            logger.error(f"Repair failed: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        try:
            if not self._use_tantivy:
                return {
                    "document_count": len(self._in_memory_docs),
                    "storage_bytes": 0,
                    "storage_human": "0MB",
                    "index_dir": str(self.index_dir),
                    "backend": "in-memory",
                }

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
                "backend": "tantivy",
            }
        except Exception as e:
            return {"error": str(e)}

    def clear(self) -> bool:
        """Clear all documents from index."""
        try:
            with self._lock:
                if not self._use_tantivy:
                    self._in_memory_docs = []
                    logger.info("In-memory index cleared")
                    return True

                # Delete all documents
                with self._index.writer() as writer:
                    writer.delete_all_documents()

                # Delete and recreate
                shutil.rmtree(self.index_dir, ignore_errors=True)
                self.index_dir.mkdir(parents=True, exist_ok=True)

                # Recreate index
                self._index = self._tantivy.Index(self._schema, path=str(self.index_dir))
                # Stamp the schema marker so the next open does not treat the
                # freshly cleared index as "no marker" (see wipe logic above).
                (self.index_dir / _SCHEMA_MARKER).write_text(
                    str(INDEX_SCHEMA_VERSION), encoding="utf-8"
                )
                logger.info("Tantivy index cleared")
                return True
        except Exception as e:
            logger.error(f"Clear failed: {e}")
            return False

    def close(self) -> None:
        """Close and release resources."""
        # Tantivy Python bindings don't require explicit closing
        logger.info("Tantivy index closed")



