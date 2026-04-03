"""
Checkpoint Manager Service for durable indexing.

Provides functionality to save, load, and manage indexing checkpoints
for resumable indexing operations.
"""

import json
import logging
import os
import glob
from datetime import datetime
from typing import List, Optional

from src.models.checkpoint import IndexingCheckpoint
from src.config import CHECKPOINTS_DIR as _CHECKPOINTS_DIR

logger = logging.getLogger(__name__)

_DEFAULT_CHECKPOINTS_DIR = str(_CHECKPOINTS_DIR)


class CheckpointManager:
    """Manages indexing checkpoints for durable indexing operations."""

    def __init__(self, checkpoint_dir: str = _DEFAULT_CHECKPOINTS_DIR):
        """
        Initialize the CheckpointManager.

        Args:
            checkpoint_dir: Directory to store checkpoint files.
        """
        self.checkpoint_dir = checkpoint_dir
        self.active_checkpoint_path = os.path.join(checkpoint_dir, "active_checkpoint.json")
        self._ensure_checkpoint_dir()

    def _ensure_checkpoint_dir(self) -> None:
        """Create checkpoint directory if it doesn't exist."""
        try:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            logger.debug(f"Checkpoint directory ensured: {self.checkpoint_dir}")
        except OSError as e:
            logger.error(f"Failed to create checkpoint directory: {e}")
            raise

    def save_checkpoint(self, checkpoint: IndexingCheckpoint) -> bool:
        """
        Save checkpoint to active_checkpoint.json and create timestamped backup.

        Args:
            checkpoint: The IndexingCheckpoint to save.

        Returns:
            True on success, False on failure.
        """
        try:
            # Update timestamp before saving
            checkpoint.last_updated_at = datetime.now().isoformat()
            checkpoint.last_checkpoint_at = datetime.now().isoformat()

            # Save to active checkpoint
            with open(self.active_checkpoint_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint.to_dict(), f, indent=2, ensure_ascii=False)
            logger.info(f"Saved active checkpoint to {self.active_checkpoint_path}")

            # Create timestamped backup
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_filename = f"checkpoint_{timestamp}.json"
            backup_path = os.path.join(self.checkpoint_dir, backup_filename)
            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(checkpoint.to_dict(), f, indent=2, ensure_ascii=False)
            logger.info(f"Created timestamped backup: {backup_filename}")

            return True

        except IOError as e:
            logger.error(f"Failed to save checkpoint: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error saving checkpoint: {e}")
            return False

    def load_checkpoint(self) -> Optional[IndexingCheckpoint]:
        """
        Load checkpoint from active_checkpoint.json.

        Returns:
            The loaded IndexingCheckpoint, or None if not exists.
        """
        try:
            if not os.path.exists(self.active_checkpoint_path):
                logger.debug("No active checkpoint found")
                return None

            with open(self.active_checkpoint_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            checkpoint = IndexingCheckpoint.from_dict(data)
            logger.info(f"Loaded checkpoint: run_id={checkpoint.run_id}, status={checkpoint.status}")
            return checkpoint

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse checkpoint JSON: {e}")
            return None
        except IOError as e:
            logger.error(f"Failed to read checkpoint file: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error loading checkpoint: {e}")
            return None

    def clear_checkpoints(self) -> bool:
        """
        Delete all checkpoint files in the checkpoint directory.

        Returns:
            True on success, False on failure.
        """
        try:
            checkpoint_files = glob.glob(os.path.join(self.checkpoint_dir, "*.json"))

            for file_path in checkpoint_files:
                try:
                    os.remove(file_path)
                    logger.debug(f"Deleted checkpoint file: {file_path}")
                except OSError as e:
                    logger.warning(f"Failed to delete {file_path}: {e}")

            logger.info(f"Cleared {len(checkpoint_files)} checkpoint files")
            return True

        except Exception as e:
            logger.error(f"Failed to clear checkpoints: {e}")
            return False

    def get_checkpoint_info(self) -> Optional[dict]:
        """
        Get info about the active checkpoint.

        Returns:
            Dictionary with checkpoint info, or None if no checkpoint exists.
        """
        checkpoint = self.load_checkpoint()
        if checkpoint is None:
            return None

        return {
            "run_id": checkpoint.run_id,
            "status": checkpoint.status,
            "progress": {
                "current_file_index": checkpoint.current_file_index,
                "total_files": len(checkpoint.files_to_index),
                "indexed_count": len(checkpoint.indexed_documents),
                "failed_count": len(checkpoint.failed_documents),
            },
            "last_updated": checkpoint.last_updated_at,
            "started_at": checkpoint.started_at,
        }

    def has_checkpoint(self) -> bool:
        """
        Check if an active checkpoint exists.

        Returns:
            True if active checkpoint exists, False otherwise.
        """
        return os.path.exists(self.active_checkpoint_path)

    def list_checkpoints(self) -> List[dict]:
        """
        List all checkpoint files with their info.

        Returns:
            List of dictionaries containing checkpoint info.
        """
        checkpoints = []

        try:
            checkpoint_files = glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_*.json"))
            checkpoint_files.extend(
                glob.glob(os.path.join(self.checkpoint_dir, "active_checkpoint.json"))
            )

            for file_path in checkpoint_files:
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    info = {
                        "filename": os.path.basename(file_path),
                        "run_id": data.get("run_id"),
                        "status": data.get("status"),
                        "started_at": data.get("started_at"),
                        "last_updated": data.get("last_updated_at"),
                        "files_count": len(data.get("files_to_index", [])),
                        "indexed_count": len(data.get("indexed_documents", [])),
                    }
                    checkpoints.append(info)

                except (json.JSONDecodeError, IOError) as e:
                    logger.warning(f"Failed to read checkpoint file {file_path}: {e}")
                    continue

            # Sort by last_updated, most recent first
            checkpoints.sort(key=lambda x: x.get("last_updated", ""), reverse=True)

        except Exception as e:
            logger.error(f"Failed to list checkpoints: {e}")

        return checkpoints
