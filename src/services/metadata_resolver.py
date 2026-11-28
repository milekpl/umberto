"""
Metadata resolution for per-collection metadata schemas.

Given a collection's declared ``metadata_schema`` (list of
``MetadataField``) and an optional ``sidecar_pattern``, resolve the
filterable payload values for one file at index time.

Sources:
  payload          — value already present in the document's article
                     metadata (passthrough; nothing to resolve).
  file_mtime_year  — year component of the file's modification time.
  sidecar          — a JSON sidecar file located via the pattern
                     (placeholders {path}, {stem}, {parent}), read from
                     ``source_key`` (defaults to the field key).

Precedence: explicit article metadata wins; the resolver only fills keys
that are absent or None. Missing/malformed sidecars are ignored (logged,
never raised) so one bad file cannot fail a batch.
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.models.collection import MetadataField

logger = logging.getLogger(__name__)


def render_sidecar_path(pattern: str, file_path: str) -> str:
    """Render a sidecar pattern against a concrete file path.

    Placeholders:
      {path}   — the full file path
      {stem}   — file name without its extension
      {parent} — the parent directory of the file
    """
    p = Path(file_path)
    rendered = pattern.format(path=file_path, stem=p.stem, parent=str(p.parent))
    return os.path.normpath(rendered)


def _load_json_dict(path: str) -> Optional[Dict[str, Any]]:
    """Load a JSON sidecar; return a dict, or None if missing/invalid."""
    try:
        if not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.debug("Sidecar %s not usable: %s", path, exc)
        return None
    if isinstance(data, dict):
        return data
    logger.debug("Sidecar %s is not a JSON object; ignoring", path)
    return None


def resolve_document_metadata(
    file_path: str,
    schema: List[MetadataField],
    sidecar_pattern: str = "",
    article_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve declared metadata fields into a flat payload dict.

    Args:
        file_path: the indexed file.
        schema: the collection's declared metadata fields.
        sidecar_pattern: pattern locating the JSON sidecar ("" disables).
        article_metadata: already-known article metadata (passthrough wins).

    Returns:
        A NEW dict: article_metadata plus any resolved values. Never
        mutates ``article_metadata``.
    """
    result: Dict[str, Any] = dict(article_metadata or {})
    if not schema:
        return result

    sidecar: Optional[Dict[str, Any]] = None
    sidecar_loaded = False

    for f in schema:
        if not isinstance(f, MetadataField):
            continue
        # Explicit/known value always wins.
        if result.get(f.key) is not None:
            continue

        if f.source == "payload":
            continue

        if f.source == "file_mtime_year":
            try:
                st = os.stat(file_path)
            except OSError:
                continue
            year = datetime.fromtimestamp(st.st_mtime).year
            result[f.key] = int(year)
            continue

        if f.source == "sidecar":
            if not sidecar_pattern:
                continue
            if not sidecar_loaded:
                sidecar = _load_json_dict(render_sidecar_path(sidecar_pattern, file_path))
                sidecar_loaded = True
            if sidecar is not None:
                key = f.source_key or f.key
                if key in sidecar and sidecar[key] is not None:
                    result[f.key] = sidecar[key]

    return result
