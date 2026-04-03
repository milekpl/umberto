"""
Sync Manager - Incremental Tantivy Sync

Manages incremental synchronization of documents from Qdrant to Tantivy.
Tracks indexed documents in a registry to enable efficient incremental updates.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from src.config import INDEX_STATE_DIR as _INDEX_STATE_DIR

logger = logging.getLogger(__name__)

_DEFAULT_REGISTRY_PATH = str(_INDEX_STATE_DIR / "indexed_documents.json")


class SyncManager:
    """
    Manages incremental synchronization between Qdrant and Tantivy indexes.

    The registry tracks which documents have been synced to Tantivy,
    allowing efficient incremental updates when new documents are added to Qdrant.
    """

    def __init__(
        self,
        qdrant_manager,
        tantivy_search,
        registry_path: str = _DEFAULT_REGISTRY_PATH
    ):
        """
        Initialize SyncManager.

        Args:
            qdrant_manager: QdrantManager instance for vector storage
            tantivy_search: TantivySearch instance for keyword indexing
            registry_path: Path to the document registry JSON file
        """
        self.qdrant = qdrant_manager
        self.tantivy = tantivy_search
        self.whoosh = tantivy_search  # Backward compatibility
        self.registry_path = Path(registry_path)
        self._batch_size = 100  # Batch size for indexing to Tantivy

    def load_registry(self) -> dict:
        """
        Load document registry from registry_path.

        Returns:
            Dictionary mapping doc_id to document metadata,
            or empty dict if registry doesn't exist
        """
        try:
            if self.registry_path.exists():
                with open(self.registry_path, 'r', encoding='utf-8') as f:
                    registry = json.load(f)
                logger.info(f"Loaded registry with {len(registry)} documents")
                return registry
            else:
                logger.info("Registry file does not exist, starting fresh")
                return {}
        except json.JSONDecodeError as e:
            logger.error(f"Registry JSON decode error: {e}, starting fresh")
            return {}
        except Exception as e:
            logger.error(f"Failed to load registry: {e}")
            return {}

    def save_registry(self, registry: dict) -> bool:
        """
        Save registry to registry_path.

        Creates directory if needed.

        Args:
            registry: Dictionary of document metadata to save

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            # Create directory if it doesn't exist
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)

            with open(self.registry_path, 'w', encoding='utf-8') as f:
                json.dump(registry, f, indent=2, ensure_ascii=False)

            logger.info(f"Saved registry with {len(registry)} documents")
            return True
        except Exception as e:
            logger.error(f"Failed to save registry: {e}")
            return False

    def get_qdrant_documents(self) -> List[dict]:
        """
        Query Qdrant for all unique documents.

        Returns:
            List of documents with doc_id, file_path, title, chunk_count
        """
        from collections import defaultdict

        if not self.qdrant:
            logger.warning("Qdrant manager not available")
            return []

        try:
            doc_chunks = defaultdict(int)
            doc_info = {}  # doc_id -> (file_path, title)

            # Get collection info first
            collection_name = self.qdrant.config.collection_name
            logger.info(f"Scanning Qdrant collection: {collection_name}")

            # Use scroll API to get all points
            scroll_offset = None
            total_points = 0

            while True:
                try:
                    scroll_result = self.qdrant.client.scroll(
                        collection_name=collection_name,
                        limit=1000,
                        offset=scroll_offset,
                        with_payload=True,
                        with_vectors=False,
                    )

                    points = list(scroll_result[0])
                    if not points:
                        break

                    total_points += len(points)

                    for point in points:
                        payload = point.payload or {}
                        doc_id = payload.get("doc_id", "")
                        if doc_id:
                            doc_chunks[doc_id] += 1
                            if doc_id not in doc_info:
                                doc_info[doc_id] = {
                                    "doc_id": doc_id,
                                    "file_path": payload.get("file_path", ""),
                                    "title": payload.get("title", doc_id),
                                }

                    scroll_offset = scroll_result[1]
                    if scroll_offset is None:
                        break

                except Exception as e:
                    logger.warning(f"Scroll error during Qdrant document scan: {e}")
                    break

            logger.info(f"Scanned {total_points} points, found {len(doc_chunks)} unique documents")

            # Build result list
            documents = []
            for doc_id, chunk_count in doc_chunks.items():
                doc_data = doc_info.get(doc_id, {})
                documents.append({
                    "doc_id": doc_id,
                    "file_path": doc_data.get("file_path", ""),
                    "title": doc_data.get("title", doc_id),
                    "chunk_count": chunk_count,
                })

            return documents

        except Exception as e:
            logger.error(f"Failed to get Qdrant documents: {e}")
            return []

    def get_tantivy_count(self) -> int:
        """
        Get total document count from Tantivy.

        Returns:
            Number of documents in Tantivy index, 0 if unavailable
        """
        if not self.tantivy:
            logger.warning("Tantivy search not available")
            return 0

        try:
            stats = self.tantivy.get_stats()
            return stats.get("document_count", 0)
        except Exception as e:
            logger.error(f"Failed to get Tantivy count: {e}")
            return 0

    def get_whoosh_count(self) -> int:
        """Backward compatibility method for Getting Whoosh docs count."""
        return self.get_tantivy_count()

    def sync_tantivy(self) -> dict:
        """
        Main sync method - compare Qdrant with registry and index missing documents.

        Returns:
            Dictionary with sync results:
            {
                "synced": int,        # Number of documents synced
                "qdrant_count": int,  # Total documents in Qdrant
                "tantivy_count": int,  # Total documents in Tantivy
                "status": str         # Status message
            }
        """
        if not self.qdrant or not self.tantivy:
            logger.error("Qdrant or Tantivy not available for sync")
            return {
                "synced": 0,
                "qdrant_count": 0,
                "tantivy_count": 0,
                "status": "error: Qdrant or Tantivy not available"
            }

        try:
            # Load registry and get current Qdrant documents
            registry = self.load_registry()
            qdrant_docs = self.get_qdrant_documents()
            qdrant_count = len(qdrant_docs)

            logger.info(f"Registry has {len(registry)} documents, Qdrant has {qdrant_count}")

            # Find documents that need to be synced (in Qdrant but not in registry)
            docs_to_sync = []
            for doc in qdrant_docs:
                doc_id = doc["doc_id"]
                if doc_id not in registry:
                    docs_to_sync.append(doc)

            if not docs_to_sync:
                logger.info("No documents to sync - Qdrant and registry are in sync")
                tantivy_count = self.get_tantivy_count()
                return {
                    "synced": 0,
                    "qdrant_count": qdrant_count,
                    "tantivy_count": tantivy_count,
                    "status": "already_synced"
                }

            logger.info(f"Found {len(docs_to_sync)} documents to sync to Tantivy")

            # Get all chunks from Qdrant for documents to sync
            synced_count = 0
            collection_name = self.qdrant.config.collection_name

            for doc in docs_to_sync:
                doc_id = doc["doc_id"]
                try:
                    # Get all chunks for this document from Qdrant
                    from qdrant_client.models import Filter, FieldCondition, MatchValue

                    chunks = []
                    scroll_offset = None

                    while True:
                        scroll_result = self.qdrant.client.scroll(
                            collection_name=collection_name,
                            scroll_filter=Filter(
                                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                            ),
                            limit=1000,
                            offset=scroll_offset,
                            with_payload=True,
                            with_vectors=False,
                        )

                        points = list(scroll_result[0])
                        if not points:
                            break

                        for point in points:
                            payload = point.payload or {}
                            chunks.append({
                                "doc_id": payload.get("doc_id", ""),
                                "chunk_id": payload.get("chunk_id", ""),
                                "file_path": payload.get("file_path", ""),
                                "title": payload.get("title", ""),
                                "text": payload.get("text", ""),
                                "metadata": payload.get("metadata", {}),
                            })

                        scroll_offset = scroll_result[1]
                        if scroll_offset is None:
                            break

                    if chunks:
                        # Add chunks to Tantivy in batches
                        for i in range(0, len(chunks), self._batch_size):
                            batch = chunks[i:i + self._batch_size]
                            self.tantivy.add_documents(batch)

                        synced_count += 1
                        logger.debug(f"Synced document {doc_id} with {len(chunks)} chunks")

                except Exception as e:
                    logger.error(f"Failed to sync document {doc_id}: {e}")
                    continue

            # Update registry with synced documents
            self.update_registry(qdrant_docs)

            tantivy_count = self.get_tantivy_count()

            return {
                "synced": synced_count,
                "qdrant_count": qdrant_count,
                "tantivy_count": tantivy_count,
                "status": "completed" if synced_count > 0 else "already_synced"
            }

        except Exception as e:
            logger.error(f"Sync failed: {e}")
            return {
                "synced": 0,
                "qdrant_count": 0,
                "tantivy_count": 0,
                "status": f"error: {str(e)}"
            }

    def sync_whoosh(self) -> dict:
        """Backward compatibility method for sync_whoosh."""
        return self.sync_tantivy()

    def update_registry(self, documents: List[dict]) -> None:
        """
        Update registry with current Qdrant state.

        Args:
            documents: List of document dictionaries from get_qdrant_documents()
        """
        registry = {}
        for doc in documents:
            doc_id = doc["doc_id"]
            registry[doc_id] = {
                "doc_id": doc_id,
                "file_path": doc.get("file_path", ""),
                "title": doc.get("title", ""),
                "chunk_count": doc.get("chunk_count", 0),
            }

        self.save_registry(registry)
        logger.info(f"Updated registry with {len(registry)} documents")

    def get_health_status(self) -> dict:
        """
        Return health information about Qdrant and Tantivy sync status.

        Returns:
            Dictionary with:
            {
                "qdrant_points": int,   # Total points in Qdrant
                "tantivy_documents": int, # Total documents in Tantivy
                "delta": int,           # Difference between Qdrant and Tantivy
                "status": str           # Health status
            }
        """
        try:
            # Get Qdrant points count
            qdrant_points = 0
            if self.qdrant:
                try:
                    info = self.qdrant.client.get_collection(self.qdrant.config.collection_name)
                    qdrant_points = info.points_count
                except Exception as e:
                    logger.warning(f"Could not get Qdrant points: {e}")

            # Get Tantivy document count
            tantivy_docs = self.get_tantivy_count()

            # Calculate delta
            delta = qdrant_points - tantivy_docs

            # Determine status
            if qdrant_points == 0 and tantivy_docs == 0:
                status = "empty"
            elif delta == 0:
                status = "synced"
            elif delta > 0:
                status = "out_of_sync"
            else:
                status = "over_indexed"  # More in Tantivy than Qdrant

            return {
                "qdrant_points": qdrant_points,
                "tantivy_documents": tantivy_docs,
                "delta": delta,
                "status": status
            }

        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "qdrant_points": 0,
                "tantivy_documents": 0,
                "delta": 0,
                "status": f"error: {str(e)}"
            }


# Global instance factory
_sync_manager: Optional[SyncManager] = None


def get_sync_manager(
    qdrant_manager=None,
    tantivy_search=None,
    registry_path: str = "./data/.index_state/indexed_documents.json"
) -> SyncManager:
    """
    Get or create a SyncManager instance.

    Args:
        qdrant_manager: QdrantManager instance (optional, creates if not provided)
        tantivy_search: TantivySearch instance (optional, creates if not provided)
        registry_path: Path to registry file

    Returns:
        SyncManager instance
    """
    global _sync_manager

    if _sync_manager is None:
        # Create managers if not provided
        if qdrant_manager is None:
            from .qdrant_manager import LocalQdrantManager
            qdrant_manager = LocalQdrantManager()

        if tantivy_search is None:
            from .keyword_search import TantivySearch
            tantivy_search = TantivySearch()

        _sync_manager = SyncManager(
            qdrant_manager=qdrant_manager,
            tantivy_search=tantivy_search,
            registry_path=registry_path
        )

    return _sync_manager


def reset_sync_manager() -> None:
    """Reset global sync manager (for testing or reconfiguration)."""
    global _sync_manager
    _sync_manager = None
