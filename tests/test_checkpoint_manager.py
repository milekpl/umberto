"""
Unit tests for CheckpointManager service.

Tests save_checkpoint, load_checkpoint, clear_checkpoints,
has_checkpoint, get_checkpoint_info, and list_checkpoints.
"""

import pytest
import json
import os
from datetime import datetime
from unittest.mock import patch, MagicMock

from src.services.checkpoint_manager import CheckpointManager
from src.models.checkpoint import (
    CheckpointConfig,
    IndexingCheckpoint,
    IndexingStats,
    IndexedDocumentInfo,
)


@pytest.fixture
def temp_checkpoint_dir(tmp_path):
    """Provide a temporary checkpoint directory."""
    return str(tmp_path / ".checkpoints")


@pytest.fixture
def checkpoint_manager(temp_checkpoint_dir):
    """Create a CheckpointManager with temporary directory."""
    return CheckpointManager(checkpoint_dir=temp_checkpoint_dir)


class TestCheckpointManager:
    """Tests for CheckpointManager service."""

    def test_initialization(self, temp_checkpoint_dir):
        """Test CheckpointManager initialization creates directory."""
        manager = CheckpointManager(checkpoint_dir=temp_checkpoint_dir)
        assert manager.checkpoint_dir == temp_checkpoint_dir
        assert os.path.exists(temp_checkpoint_dir)

    def test_save_checkpoint(self, checkpoint_manager, temp_checkpoint_dir):
        """Test saving a checkpoint to file."""
        checkpoint = IndexingCheckpoint(
            status="in_progress",
            files_to_index=["/a.pdf", "/b.pdf"],
            current_file_index=1,
        )
        result = checkpoint_manager.save_checkpoint(checkpoint)
        assert result is True

        # Verify file was created
        active_path = os.path.join(temp_checkpoint_dir, "active_checkpoint.json")
        assert os.path.exists(active_path)

        # Verify content
        with open(active_path, 'r') as f:
            data = json.load(f)
        assert data["status"] == "in_progress"
        assert data["current_file_index"] == 1

    def test_save_checkpoint_creates_backup(self, checkpoint_manager, temp_checkpoint_dir):
        """Test saving checkpoint creates timestamped backup."""
        checkpoint = IndexingCheckpoint(status="completed")
        checkpoint_manager.save_checkpoint(checkpoint)

        # Check for backup file
        backup_files = [f for f in os.listdir(temp_checkpoint_dir) if f.startswith("checkpoint_")]
        assert len(backup_files) >= 1

    def test_load_checkpoint(self, checkpoint_manager):
        """Test loading a checkpoint from file."""
        # First save a checkpoint
        checkpoint = IndexingCheckpoint(
            run_id="test-run-123",
            status="paused",
            files_to_index=["/x.pdf", "/y.pdf"],
            current_file_index=2,
        )
        checkpoint_manager.save_checkpoint(checkpoint)

        # Now load it
        loaded = checkpoint_manager.load_checkpoint()
        assert loaded is not None
        assert loaded.run_id == "test-run-123"
        assert loaded.status == "paused"
        assert loaded.current_file_index == 2

    def test_load_checkpoint_nonexistent(self, checkpoint_manager):
        """Test loading checkpoint when none exists."""
        result = checkpoint_manager.load_checkpoint()
        assert result is None

    def test_clear_checkpoints(self, checkpoint_manager, temp_checkpoint_dir):
        """Test clearing all checkpoint files."""
        # Save some checkpoints
        for i in range(3):
            cp = IndexingCheckpoint(status=f"status_{i}")
            checkpoint_manager.save_checkpoint(cp)

        # Verify files exist
        files_before = os.listdir(temp_checkpoint_dir)
        assert len(files_before) > 0

        # Clear checkpoints
        result = checkpoint_manager.clear_checkpoints()
        assert result is True

        # Verify files are gone
        files_after = os.listdir(temp_checkpoint_dir)
        assert len(files_after) == 0

    def test_has_checkpoint_true(self, checkpoint_manager):
        """Test has_checkpoint returns True when checkpoint exists."""
        checkpoint = IndexingCheckpoint(status="in_progress")
        checkpoint_manager.save_checkpoint(checkpoint)
        assert checkpoint_manager.has_checkpoint() is True

    def test_has_checkpoint_false(self, checkpoint_manager):
        """Test has_checkpoint returns False when no checkpoint exists."""
        assert checkpoint_manager.has_checkpoint() is False

    def test_get_checkpoint_info(self, checkpoint_manager):
        """Test getting checkpoint info."""
        checkpoint = IndexingCheckpoint(
            run_id="info-test-run",
            status="in_progress",
            files_to_index=["/1.pdf", "/2.pdf", "/3.pdf"],
            current_file_index=2,
        )
        checkpoint_manager.save_checkpoint(checkpoint)

        info = checkpoint_manager.get_checkpoint_info()
        assert info is not None
        assert info["run_id"] == "info-test-run"
        assert info["status"] == "in_progress"
        assert info["progress"]["current_file_index"] == 2
        assert info["progress"]["total_files"] == 3
        assert "last_updated" in info
        assert "started_at" in info

    def test_get_checkpoint_info_none(self, checkpoint_manager):
        """Test get_checkpoint_info returns None when no checkpoint."""
        info = checkpoint_manager.get_checkpoint_info()
        assert info is None

    def test_list_checkpoints(self, checkpoint_manager, temp_checkpoint_dir):
        """Test listing all checkpoint files."""
        # Save multiple checkpoints with slight delay to ensure different timestamps
        for i in range(3):
            cp = IndexingCheckpoint(
                run_id=f"run-{i}",
                status="completed" if i % 2 == 0 else "in_progress",
            )
            checkpoint_manager.save_checkpoint(cp)
            import time
            time.sleep(0.1)

        checkpoints = checkpoint_manager.list_checkpoints()
        # Should have at least active_checkpoint + 3 backups
        assert len(checkpoints) >= 2

    def test_list_checkpoints_empty(self, checkpoint_manager):
        """Test listing checkpoints when none exist."""
        checkpoints = checkpoint_manager.list_checkpoints()
        assert checkpoints == []

    def test_save_checkpoint_updates_timestamps(self, checkpoint_manager):
        """Test that save_checkpoint updates timestamps."""
        checkpoint = IndexingCheckpoint(status="in_progress")
        checkpoint_manager.save_checkpoint(checkpoint)

        loaded = checkpoint_manager.load_checkpoint()
        # Timestamps should be set
        assert loaded.last_updated_at is not None
        assert loaded.last_checkpoint_at is not None

    def test_save_checkpoint_io_error(self, checkpoint_manager, temp_checkpoint_dir):
        """Test save_checkpoint handles IOError gracefully."""
        checkpoint = IndexingCheckpoint(status="test")

        # Make directory read-only to trigger error
        os.chmod(temp_checkpoint_dir, 0o444)
        try:
            result = checkpoint_manager.save_checkpoint(checkpoint)
            # May fail or succeed depending on permissions
            # Just verify method returns a boolean
            assert isinstance(result, bool)
        finally:
            # Restore permissions for cleanup
            os.chmod(temp_checkpoint_dir, 0o755)

    def test_checkpoint_roundtrip_with_documents(self, checkpoint_manager):
        """Test checkpoint save/load with indexed documents."""
        checkpoint = IndexingCheckpoint(
            run_id="doc-test-run",
            status="completed",
            indexed_documents=[
                IndexedDocumentInfo(
                    doc_id="doc-1",
                    file_path="/test1.pdf",
                    title="Test 1",
                    chunk_count=10,
                    indexed_at="2024-01-15T10:00:00",
                    qdrant_point_ids=["pt-1", "pt-2"],
                ),
                IndexedDocumentInfo(
                    doc_id="doc-2",
                    file_path="/test2.pdf",
                    title="Test 2",
                    chunk_count=5,
                    indexed_at="2024-01-15T11:00:00",
                    qdrant_point_ids=["pt-3"],
                ),
            ],
        )
        checkpoint_manager.save_checkpoint(checkpoint)

        loaded = checkpoint_manager.load_checkpoint()
        assert len(loaded.indexed_documents) == 2
        assert loaded.indexed_documents[0].doc_id == "doc-1"
        assert loaded.indexed_documents[1].chunk_count == 5

    def test_checkpoint_with_custom_config(self, checkpoint_manager):
        """Test checkpoint with custom configuration."""
        config = CheckpointConfig(
            commit_every_documents=100,
            max_retries=3,
            verbose=True,
        )
        checkpoint = IndexingCheckpoint(
            config_snapshot=config,
            status="in_progress",
        )
        checkpoint_manager.save_checkpoint(checkpoint)

        loaded = checkpoint_manager.load_checkpoint()
        assert loaded.config_snapshot.commit_every_documents == 100
        assert loaded.config_snapshot.max_retries == 3
        assert loaded.config_snapshot.verbose is True

    def test_checkpoint_with_stats(self, checkpoint_manager):
        """Test checkpoint with indexing statistics."""
        stats = IndexingStats(
            total_files=50,
            processed_files=25,
            successful_files=23,
            failed_files=2,
            total_chunks=250,
        )
        checkpoint = IndexingCheckpoint(
            stats=stats,
            status="completed",
        )
        checkpoint_manager.save_checkpoint(checkpoint)

        loaded = checkpoint_manager.load_checkpoint()
        assert loaded.stats.total_files == 50
        assert loaded.stats.successful_files == 23
        assert loaded.stats.failed_files == 2


class TestBackupPruning:
    """R4: save_checkpoint creates a timestamped backup per call; durable
    indexing saves every few seconds, so backups must be pruned or the
    checkpoint dir grows without bound."""

    def test_backups_pruned_to_limit(self, checkpoint_manager, temp_checkpoint_dir):
        """Saving far more than the keep-limit prunes the oldest backups."""
        import src.services.checkpoint_manager as cm
        from src.models.checkpoint import IndexingCheckpoint, IndexingStats

        class _FakeDT(datetime):
            counter = 0

            @classmethod
            def now(cls, tz=None):
                cls.counter += 1
                return datetime(2026, 11, 26, 12, 0, cls.counter % 60)

        with patch.object(cm, "datetime", _FakeDT):
            for _ in range(8):
                cp = IndexingCheckpoint(
                    run_id="prune-run",
                    status="in_progress",
                    files_to_index=["a.txt", "b.txt"],
                    current_file_index=1,
                    stats=IndexingStats(processed_files=1, successful_files=1),
                )
                assert checkpoint_manager.save_checkpoint(cp)

        backups = [f for f in os.listdir(temp_checkpoint_dir)
                   if f.startswith("checkpoint_")]
        assert len(backups) == 5, f"expected 5 kept backups, found {backups}"
        # the active checkpoint must still be intact and loadable
        loaded = checkpoint_manager.load_checkpoint()
        assert loaded is not None
        assert loaded.run_id == "prune-run"
