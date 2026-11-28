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


METADATA_FIELD_TYPES = ("text", "integer")
METADATA_FIELD_SOURCES = ("payload", "file_mtime_year", "sidecar")


@dataclass
class MetadataField:
    """
    One filterable metadata field declared by a collection.

    key:        payload key the value is stored under (top-level Qdrant key),
                e.g. "publication_year" or "year".
    label:      human-friendly label for GUI widgets (defaults to key).
    type:       "text" or "integer" — drives the GUI widget and payload index.
    source:     how the value is resolved at index time:
                  "payload"         — passthrough: already present in the
                                      document's article metadata (Zotero
                                      sidecars, corpus metadata.json, ...).
                  "file_mtime_year" — year of the file's mtime (for
                                      metadata-less corpora such as loose
                                      Word/ODT files).
                  "sidecar"         — read from a JSON sidecar file (see
                                      Collection.sidecar_pattern) under
                                      source_key (defaults to key).
    source_key: JSON key inside the sidecar (sidecar source only).
    """

    key: str
    label: str = ""
    type: str = "text"
    source: str = "payload"
    source_key: str = ""

    def __post_init__(self):
        if not self.key or not str(self.key).strip():
            raise ValueError("MetadataField.key must be non-empty")
        self.key = str(self.key).strip()
        if not self.label:
            self.label = self.key
        if self.type not in METADATA_FIELD_TYPES:
            raise ValueError(
                f"MetadataField.type must be one of {METADATA_FIELD_TYPES}, got {self.type!r}"
            )
        if self.source not in METADATA_FIELD_SOURCES:
            raise ValueError(
                f"MetadataField.source must be one of {METADATA_FIELD_SOURCES}, got {self.source!r}"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> 'MetadataField':
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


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
    # Per-collection metadata schema: which payload keys are filterable,
    # their types, and how values are resolved at index time. Empty = no
    # filterable metadata (plain corpus).
    metadata_schema: List[MetadataField] = field(default_factory=list)
    # Template locating a per-file JSON sidecar, e.g. "{path}.json" or
    # "sidecars/{stem}.json". Placeholders: {path} = full file path,
    # {stem} = file name without extension, {parent} = parent directory.
    # Empty = no sidecar.
    sidecar_pattern: str = ""

    def __post_init__(self):
        """Validate and sanitize fields after initialization."""
        if not self.name or not self.name.strip():
            raise ValueError("Collection name cannot be empty")
        self.name = self.name.strip()
        if not isinstance(self.metadata_schema, list):
            self.metadata_schema = []
        self.metadata_schema = [
            f if isinstance(f, MetadataField) else MetadataField.from_dict(f)
            for f in self.metadata_schema
        ]

    @property
    def is_default_collection(self) -> bool:
        """Check if this is the default collection."""
        # Collection is default if marked or if name is 'default' (case-insensitive)
        return self.is_default or self.name.lower() == "default"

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
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> 'Collection':
        """Create Collection from dictionary (tolerant of legacy dicts)."""
        d = dict(data)
        schema = d.get("metadata_schema") or []
        d["metadata_schema"] = [
            f if isinstance(f, MetadataField) else MetadataField.from_dict(f)
            for f in schema
        ]
        d.setdefault("sidecar_pattern", "")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def __str__(self) -> str:
        return f"Collection({self.name}, folders={len(self.source_folders)})"

    def __repr__(self) -> str:
        return self.__str__()
