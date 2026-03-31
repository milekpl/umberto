"""
Collection data model for Umberto.

Represents a document collection with its own index storage.
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Optional
import json
import re


def _sanitize_name(name: str) -> str:
    """Sanitize collection name for use in Qdrant/Tantivy identifiers."""
    # Replace spaces and special chars with underscores, keep only alphanumeric
    sanitized = re.sub(r'[^a-zA-Z0-9_]', '_', name)
    # Remove consecutive underscores
    sanitized = re.sub(r'_+', '_', sanitized)
    # Remove leading/trailing underscores
    return sanitized.strip('_').lower()


@dataclass
class Collection:
    """
    Represents a document collection with its own index.

    Each collection has isolated Qdrant vector store and Tantivy keyword index.
    """

    name: str
    source_folders: List[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    description: str = ""
    embedding_model: Optional[str] = None
    is_default: bool = False  # Mark the default collection

    def __post_init__(self):
        """Validate and sanitize fields after initialization."""
        if not self.name or not self.name.strip():
            raise ValueError("Collection name cannot be empty")
        self.name = self.name.strip()

    @property
    def is_default_collection(self) -> bool:
        """Check if this is the default collection."""
        # Collection is default if marked or if name is 'default' (case-insensitive)
        return self.is_default or self.name.lower() == "default"

    @property
    def qdrant_collection_name(self) -> str:
        """Get the Qdrant collection name for this collection."""
        sanitized = _sanitize_name(self.name)
        return f"umberto_{sanitized}" if sanitized else "umberto_default"

    @property
    def tantivy_index_name(self) -> str:
        """Get the Tantivy index name for this collection."""
        return _sanitize_name(self.name) or "default"

    @property
    def whoosh_index_name(self) -> str:
        """Legacy alias for Tantivy index name (backward compatibility)."""
        return self.tantivy_index_name

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'Collection':
        """Create Collection from dictionary."""
        return cls(**data)

    def __str__(self) -> str:
        return f"Collection({self.name}, folders={len(self.source_folders)})"

    def __repr__(self) -> str:
        return self.__str__()
