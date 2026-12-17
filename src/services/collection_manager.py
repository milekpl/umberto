"""
Collection Manager Service for Umberto.

Manages collection CRUD operations and persistence to collections.json.
"""

import json
import logging
from pathlib import Path
from typing import List, Optional
from ..models.collection import Collection
from src.config import COLLECTIONS_FILE as _DEFAULT_COLLECTIONS_FILE
from src.utils.fs import atomic_write_json

logger = logging.getLogger(__name__)


class CollectionManager:
    """
    Manages document collections with CRUD operations and persistence.
    """

    DEFAULT_COLLECTIONS_FILE = str(_DEFAULT_COLLECTIONS_FILE)

    def __init__(self, settings_path: Optional[str] = None):
        """
        Initialize the CollectionManager.

        Args:
            settings_path: Optional custom path to collections.json
        """
        self.settings_path = Path(settings_path) if settings_path else Path(self.DEFAULT_COLLECTIONS_FILE)
        self._collections: List[Collection] = []
        self._active_collection_name: Optional[str] = None
        self._load()

    def _load(self) -> None:
        """Load collections from JSON file."""
        if self.settings_path.exists():
            try:
                with open(self.settings_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self._collections = [Collection.from_dict(c) for c in data.get("collections", [])]
                    self._active_collection_name = data.get("active_collection")
                logger.info(f"Loaded {len(self._collections)} collections from {self.settings_path}")
            except Exception as e:
                logger.error(f"Failed to load collections: {e}")
                self._collections = []
                self._active_collection_name = None
        else:
            logger.info("No collections file found, starting fresh")
            self._collections = []
            self._active_collection_name = None

    def reload(self) -> None:
        """Reload collections from disk (public method for external refresh)."""
        self._load()

    def _save(self) -> None:
        """Save collections to JSON file (atomic)."""
        try:
            atomic_write_json(self.settings_path, {
                "collections": [c.to_dict() for c in self._collections],
                "active_collection": self._active_collection_name
            }, indent=2)
            logger.info(f"Saved {len(self._collections)} collections to {self.settings_path}")
        except Exception as e:
            logger.error(f"Failed to save collections: {e}")
            raise

    def get_collections(self) -> List[Collection]:
        """Get all collections."""
        return self._collections.copy()

    def get_collection(self, name: str) -> Optional[Collection]:
        """Get a collection by name."""
        for c in self._collections:
            if c.name == name:
                return c
        return None

    def get_active_collection(self) -> Optional[Collection]:
        """Get the currently active collection."""
        if not self._active_collection_name:
            return self._collections[0] if self._collections else None
        return self.get_collection(self._active_collection_name)

    def get_active_collection_name(self) -> Optional[str]:
        """Get the name of the active collection."""
        return self._active_collection_name

    def set_active(self, name: str) -> bool:
        """
        Set the active collection by name.

        Args:
            name: The collection name to set as active

        Returns:
            True if successful, False if collection not found
        """
        collection = self.get_collection(name)
        if collection:
            self._active_collection_name = name
            self._save()
            logger.info(f"Set active collection to: {name}")
            return True
        logger.warning(f"Cannot set active collection: collection '{name}' not found")
        return False

    def add_collection(self, collection: Collection) -> bool:
        """
        Add a new collection.

        Args:
            collection: The Collection to add

        Returns:
            True if added successfully, False if name already exists
        """
        if self.get_collection(collection.name):
            logger.warning(f"Collection '{collection.name}' already exists")
            return False

        self._collections.append(collection)

        # If this is the first collection, make it active
        if len(self._collections) == 1:
            self._active_collection_name = collection.name

        self._save()
        logger.info(f"Added collection: {collection.name}")
        return True

    def update_collection(self, name: str, updates: dict) -> bool:
        """
        Update an existing collection.

        Args:
            name: The collection name to update
            updates: Dictionary of fields to update

        Returns:
            True if successful, False if collection not found
        """
        collection = self.get_collection(name)
        if not collection:
            logger.warning(f"Cannot update: collection '{name}' not found")
            return False

        # Update allowed fields
        if 'source_folders' in updates:
            collection.source_folders = updates['source_folders']
        if 'description' in updates:
            collection.description = updates['description']
        if 'embedding_model' in updates:
            collection.embedding_model = updates['embedding_model']
        if 'metadata_schema' in updates:
            collection.metadata_schema = updates['metadata_schema']
        if 'sidecar_pattern' in updates:
            collection.sidecar_pattern = updates['sidecar_pattern']

        # Rename is rejected on purpose (CODE_REVIEW R3 / 2.13): every data
        # store (Qdrant collection, Tantivy dir, sidecar dir, checkpoint dir)
        # is keyed by collection name, and no caller renames through this API.
        # A metadata-only rename would orphan all four. Data-level rename is
        # available in src/services/collection_ops.rename_collection_data for
        # a future, fully wired flow; delete + re-create covers the need now.
        if 'name' in updates and updates['name'] != name:
            logger.error(
                "Rename rejected: '%s' -> '%s' would orphan index data "
                "(stores are keyed by name); delete and re-create instead",
                name, updates['name'])
            return False

        self._save()
        logger.info(f"Updated collection: {name}")
        return True

    def delete_collection(self, name: str) -> bool:
        """
        Delete a collection.

        Args:
            name: The collection name to delete

        Returns:
            True if deleted, False if not found or last collection
        """
        collection = self.get_collection(name)
        if not collection:
            logger.warning(f"Cannot delete: collection '{name}' not found")
            return False

        # Prevent deletion of default collection
        if collection.is_default_collection:
            logger.warning(f"Cannot delete the default collection '{name}'")
            return False

        if len(self._collections) <= 1:
            logger.warning("Cannot delete the last collection")
            return False

        self._collections.remove(collection)

        # If we deleted the active collection, switch to first available
        if self._active_collection_name == name:
            self._active_collection_name = self._collections[0].name if self._collections else None

        self._save()
        logger.info(f"Deleted collection: {name}")
        return True

    def create_default_collection(self) -> Collection:
        """
        Create a default collection if none exist.

        Returns:
            The created default collection
        """
        default = Collection(
            name="Default",
            description="Default document collection",
            source_folders=[],
            is_default=True  # Mark as default collection
        )
        self.add_collection(default)
        return default

    def ensure_collection_exists(self) -> Collection:
        """
        Ensure at least one collection exists, creating one if needed.

        Returns:
            The active collection
        """
        if not self._collections:
            self.create_default_collection()
        return self.get_active_collection()

    def get_collections_list(self) -> List[str]:
        """Get list of collection names."""
        return [c.name for c in self._collections]
