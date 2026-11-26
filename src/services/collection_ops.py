"""
Collection data operations (CODE_REVIEW.md R3).

CollectionManager is intentionally JSON-only metadata. The per-collection
DATA lives in four stores, all keyed by collection name:

1. Qdrant collection named <name>
2. Tantivy index dir:   TANTIVY_BASE_DIR/<name>
   (legacy name "umberto_documents" uses the Tantivy base dir itself)
3. Metadata sidecar dir: QDRANT_DIR/collections/<name>/
4. Checkpoint dir:       CHECKPOINTS_DIR/<name>/

These operations keep data stores consistent with collections.json when a
collection is deleted or renamed. Callers (GUI, CLI) are responsible for
policy decisions (refusing to delete the default/last collection).

Config paths are read from src.config at call time so tests can redirect
them with monkeypatch.
"""

import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import src.config as app_config

logger = logging.getLogger(__name__)

# The legacy single-collection layout put its Tantivy index directly in the
# base dir (see IndexConfig.__post_init__). Never rmtree/move the base dir —
# it would destroy every other collection's index.
_LEGACY_COLLECTION_NAME = "umberto_documents"

_QDRANT_SCROLL_BATCH = 10_000


def _tantivy_dir(name: str) -> Path:
    return Path(app_config.TANTIVY_BASE_DIR) / name


def _metadata_dir(name: str) -> Path:
    return Path(app_config.QDRANT_DIR) / "collections" / name


def _checkpoint_dir(name: str) -> Path:
    return Path(app_config.CHECKPOINTS_DIR) / name


def _remove_dir(path: Path, label: str, errors: List[str]) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
        logger.info(f"Removed {label} dir for collection: {path}")
    except Exception as e:
        errors.append(f"Failed to remove {label} dir {path}: {e}")


def delete_collection_data(collection_name: str, qdrant_client=None) -> Dict[str, Any]:
    """
    Remove all per-collection data for a collection.

    Args:
        collection_name: name as stored in collections.json
        qdrant_client: qdrant_client.QdrantClient or None (local-only cleanup)

    Returns:
        {"collection", "qdrant_removed": bool, "errors": [str]}
    """
    errors: List[str] = []
    qdrant_removed = False

    # 1. Qdrant collection
    if qdrant_client is None:
        errors.append(
            f"No Qdrant client provided: collection '{collection_name}' may "
            "still exist in Qdrant"
        )
    else:
        try:
            if qdrant_client.collection_exists(collection_name):
                qdrant_client.delete_collection(collection_name)
                qdrant_removed = True
        except Exception as e:
            errors.append(f"Qdrant delete_collection failed: {e}")

    # 2. Local dirs
    _remove_dir(_tantivy_dir(collection_name), "tantivy", errors)
    _remove_dir(_metadata_dir(collection_name), "metadata", errors)
    _remove_dir(_checkpoint_dir(collection_name), "checkpoints", errors)

    return {"collection": collection_name, "qdrant_removed": qdrant_removed, "errors": errors}


def rename_collection_data(old_name: str, new_name: str, qdrant_client=None) -> Dict[str, Any]:
    """
    Move all per-collection data from old_name to new_name.

    Qdrant has no collection rename: the old collection is copied (points
    with vectors) to a freshly created collection under the new name, then
    deleted. Aborts without moving anything if the target already exists.

    Returns:
        {"collection_old", "collection_new", "qdrant_removed": bool, "errors": [str]}
    """
    errors: List[str] = []
    report = {
        "collection_old": old_name,
        "collection_new": new_name,
        "qdrant_removed": False,
        "errors": errors,
    }

    # Refuse to clobber an existing target.
    target_dirs = [_tantivy_dir(new_name), _metadata_dir(new_name), _checkpoint_dir(new_name)]
    target_exists = any(d.exists() for d in target_dirs)
    qdrant_target_exists = False
    if qdrant_client is not None:
        try:
            qdrant_target_exists = bool(qdrant_client.collection_exists(new_name))
        except Exception as e:
            errors.append(f"Qdrant collection_exists failed: {e}")
    if target_exists or qdrant_target_exists:
        errors.append(
            f"Target collection '{new_name}' already exists (local dirs or Qdrant); "
            "rename aborted, nothing moved"
        )
        return report

    # Move local dirs.
    if old_name == _LEGACY_COLLECTION_NAME:
        errors.append(
            f"Legacy collection '{old_name}' keeps its Tantivy index in the base dir; "
            "tantivy dir untouched (re-index after rename to migrate)"
        )
        old_tantivy = None
    else:
        old_tantivy = _tantivy_dir(old_name)

    moves: List[tuple] = [
        (_metadata_dir(old_name), _metadata_dir(new_name)),
        (_checkpoint_dir(old_name), _checkpoint_dir(new_name)),
    ]
    if old_tantivy is not None:
        moves.insert(0, (old_tantivy, _tantivy_dir(new_name)))

    for old_path, new_path in moves:
        if not old_path.exists():
            continue
        try:
            new_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_path), str(new_path))
            logger.info(f"Moved collection dir: {old_path} -> {new_path}")
        except Exception as e:
            errors.append(f"Failed to move {old_path} -> {new_path}: {e}")

    # Copy the Qdrant collection (no rename API).
    if qdrant_client is not None:
        try:
            if qdrant_client.collection_exists(old_name):
                old_info = qdrant_client.get_collection(old_name)
                qdrant_client.create_collection(new_name, vectors_config=old_info.config.params.vectors)

                offset = None
                while True:
                    points, offset = qdrant_client.scroll(
                        old_name,
                        limit=_QDRANT_SCROLL_BATCH,
                        offset=offset,
                        with_payload=True,
                        with_vectors=True,
                    )
                    if points:
                        qdrant_client.upsert(new_name, points=points)
                    if offset is None or not points:
                        break

                qdrant_client.delete_collection(old_name)
                report["qdrant_removed"] = True
        except Exception as e:
            errors.append(
                f"Qdrant collection copy failed (new collection may be partial; "
                f"old collection kept): {e}"
            )

    return report
