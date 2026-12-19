"""
E2E tests for incremental/durable indexing.

Tests:
1. Incremental commits - documents saved after each N docs
2. Crash simulation - failed docs don't break subsequent indexing
3. Resume functionality - indexing can resume from checkpoint after crash

These tests use a temporary directory and test collection to avoid
interfering with production data.
"""

import os
import pytest
import shutil
import tempfile
import hashlib
from pathlib import Path
from typing import List
from unittest.mock import patch, MagicMock

# E2E suite: real extraction/indexing pipeline with temp collections.
# Excluded from the fast loop via `pytest -m "not slow"`.
pytestmark = [pytest.mark.e2e, pytest.mark.slow]

try:
    import qdrant_client  # noqa: F401
except ImportError:
    pytest.skip("qdrant_client not installed; skipping incremental indexing tests", allow_module_level=True)

try:
    import sentence_transformers  # noqa: F401
except ImportError:
    pytest.skip("sentence_transformers not installed; skipping incremental indexing tests", allow_module_level=True)

from src.services.index_service import UnifiedIndexService, IndexConfig
from src.services.checkpoint_manager import CheckpointManager
from src.services.document_extractor import ExtractedDocument
from src.models.checkpoint import CheckpointConfig


# Create simple text files for testing (avoiding actual PDF processing)
def create_test_files(temp_dir: Path, count: int, content_prefix: str = "doc") -> List[str]:
    """Create test text files in temp directory."""
    files = []
    for i in range(count):
        file_path = temp_dir / f"{content_prefix}_{i}.txt"
        # Create content that will generate multiple chunks
        content = f"""
Document {i} Title
==================

This is the content of document {i}.

Section 1: Introduction
This is the introduction section for document {i}.
It contains multiple sentences to ensure we get meaningful chunks.

Section 2: Details
Here are some details about document {i}.
- Point A: Information about {content_prefix} {i} point A
- Point B: Information about {content_prefix} {i} point B
- Point C: Information about {content_prefix} {i} point C

Section 3: Conclusion
This concludes document {i}.
The content is designed to produce multiple text chunks.
"""
        file_path.write_text(content, encoding='utf-8')
        files.append(str(file_path))
    return files


def get_doc_ids_from_qdrant(index_service: UnifiedIndexService) -> set:
    """Get all doc_ids currently in Qdrant."""
    if not index_service.qdrant:
        return set()

    doc_ids = set()
    try:
        # Scroll through all points to get unique doc_ids
        scroll_result = index_service.qdrant.client.scroll(
            collection_name=index_service.config.collection_name,
            limit=10000,
            with_payload=True
        )
        points = list(scroll_result[0])
        for point in points:
            payload = point.payload or {}
            doc_id = payload.get("doc_id", "")
            if doc_id:
                doc_ids.add(doc_id)

        # Handle pagination
        offset = scroll_result[1]
        while offset is not None:
            scroll_result = index_service.qdrant.client.scroll(
                collection_name=index_service.config.collection_name,
                limit=10000,
                with_payload=True,
                offset=offset
            )
            points = list(scroll_result[0])
            for point in points:
                payload = point.payload or {}
                doc_id = payload.get("doc_id", "")
                if doc_id:
                    doc_ids.add(doc_id)
            offset = scroll_result[1]
    except Exception as e:
        pytest.fail(f"Failed to get doc_ids from Qdrant: {e}")

    return doc_ids


@pytest.fixture
def temp_dirs(tmp_path):
    """Create temporary directories for testing."""
    test_dir = tmp_path / "test_index"
    qdrant_dir = tmp_path / "qdrant_test"
    checkpoint_dir = tmp_path / "checkpoints_test"
    tantivy_dir = tmp_path / "tantivy_test"

    for d in [test_dir, qdrant_dir, checkpoint_dir, tantivy_dir]:
        d.mkdir(parents=True, exist_ok=True)

    return {
        "test_dir": test_dir,
        "qdrant_dir": qdrant_dir,
        "checkpoint_dir": checkpoint_dir,
        "tantivy_dir": tantivy_dir,
    }


@pytest.fixture
def test_index_service(temp_dirs):
    """Create an IndexService instance for testing with a test collection."""
    config = IndexConfig(
        qdrant_path=str(temp_dirs["qdrant_dir"]),
        tantivy_path=str(temp_dirs["tantivy_dir"]),
        collection_name="test_incremental",
        embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        embedding_device="cpu",
        embedding_batch_size=4,
        chunk_size=200,
        chunk_overlap=20,
    )

    service = UnifiedIndexService(config)

    # Ensure clean state
    service.clear()
    service.clear_checkpoints()

    yield service

    # Cleanup
    service.close()


class TestIncrementalCommits:
    """Tests for incremental commit functionality."""

    def test_documents_committed_incrementally(self, temp_dirs):
        """Test that documents are committed after N documents (commit_every_documents=1)."""
        # Create 5 test files
        test_files = create_test_files(temp_dirs["test_dir"], 5)

        # Create index service
        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
            chunk_size=200,
            chunk_overlap=20,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Configure checkpoint to commit after each document
        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,  # Commit after EACH document
            commit_every_seconds=3600,  # Don't time out
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        # Process files
        result = service.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        # Verify results
        assert result.successful_files == 5
        assert result.failed_files == 0

        # Verify all documents are in Qdrant
        doc_ids = get_doc_ids_from_qdrant(service)
        assert len(doc_ids) == 5, f"Expected 5 docs in Qdrant, got {len(doc_ids)}"

        # Verify checkpoint was saved after each document
        # IndexService saves checkpoints to {qdrant_path}/.checkpoints
        checkpoint_manager = CheckpointManager(checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"))
        checkpoint = checkpoint_manager.load_checkpoint()

        assert checkpoint is not None
        assert checkpoint.status == "completed"
        assert checkpoint.current_file_index == 5
        assert len(checkpoint.indexed_documents) == 5

        service.close()

    def test_partial_batch_committed(self, temp_dirs):
        """Test that partial batches are committed even if indexing is interrupted."""
        # Create 10 test files
        test_files = create_test_files(temp_dirs["test_dir"], 10)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
            chunk_size=200,
            chunk_overlap=20,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Configure checkpoint to commit after every 3 documents
        checkpoint_config = CheckpointConfig(
            commit_every_documents=3,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        # Index all files
        result = service.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        assert result.successful_files == 10

        # Verify all docs are in Qdrant
        doc_ids = get_doc_ids_from_qdrant(service)
        assert len(doc_ids) == 10

        service.close()

    def test_time_based_checkpoint(self, temp_dirs):
        """Test that checkpoints are saved based on time interval."""
        test_files = create_test_files(temp_dirs["test_dir"], 3)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Use time-based checkpoint (commit every 0 seconds = always checkpoint)
        checkpoint_config = CheckpointConfig(
            commit_every_documents=100,  # High number so time triggers first
            commit_every_seconds=0,  # Force checkpoint after each doc
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        result = service.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        assert result.successful_files == 3

        # Verify checkpoint exists
        # IndexService saves checkpoints to {qdrant_path}/.checkpoints
        checkpoint_manager = CheckpointManager(checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"))
        checkpoint = checkpoint_manager.load_checkpoint()
        assert checkpoint is not None

        service.close()


class TestCrashSimulation:
    """Tests for crash simulation and error handling."""

    def test_failed_documents_dont_break_subsequent(self, temp_dirs):
        """Test that failed documents don't break indexing of subsequent documents."""
        test_files = create_test_files(temp_dirs["test_dir"], 5)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Mock extractor to fail on file 2
        original_extract = service.extractor.extract

        def mock_extract(file_path):
            if "doc_2.txt" in file_path:
                return ExtractedDocument(
                    file_path=file_path,
                    title=Path(file_path).stem,
                    text="",
                    metadata={},
                    success=False,
                    error="Simulated extraction failure"
                )
            return original_extract(file_path)

        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        # Patch extractor
        with patch.object(service.extractor, 'extract', side_effect=mock_extract):
            result = service.index_documents_durable(
                file_paths=test_files,
                checkpoint_config=checkpoint_config,
                input_dir=str(Path(temp_dirs["test_dir"])),
            )

        # Verify: 4 successful, 1 failed
        assert result.successful_files == 4, f"Expected 4 successful, got {result.successful_files}"
        assert result.failed_files == 1, f"Expected 1 failed, got {result.failed_files}"

        # Verify failed doc is recorded in checkpoint
        # IndexService saves checkpoints to {qdrant_path}/.checkpoints
        checkpoint_manager = CheckpointManager(checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"))
        checkpoint = checkpoint_manager.load_checkpoint()

        assert len(checkpoint.failed_documents) == 1
        assert "doc_2.txt" in checkpoint.failed_documents[0].file_path

        # Verify other docs are in Qdrant
        doc_ids = get_doc_ids_from_qdrant(service)
        assert len(doc_ids) == 4, f"Expected 4 docs in Qdrant, got {len(doc_ids)}"

        service.close()

    def test_extractor_crash_mid_way(self, temp_dirs):
        """Test that if extractor crashes mid-way, already indexed docs are persisted."""
        test_files = create_test_files(temp_dirs["test_dir"], 5)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Save original extract method
        original_extract = service.extractor.extract

        # Crash on doc 3 (raise exception)
        call_count = [0]

        def crashing_extract(file_path):
            call_count[0] += 1
            if call_count[0] == 3:  # Crash on 3rd file
                raise RuntimeError("Simulated extractor crash!")
            return original_extract(file_path)

        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        with patch.object(service.extractor, 'extract', side_effect=crashing_extract):
            result = service.index_documents_durable(
                file_paths=test_files,
                checkpoint_config=checkpoint_config,
                input_dir=str(Path(temp_dirs["test_dir"])),
            )

        # 2 successful before crash, 1 failed (crash), 2 remaining skipped or failed
        assert result.successful_files >= 2, f"Expected at least 2 successful, got {result.successful_files}"

        # Verify checkpoint has the crash recorded
        # IndexService saves checkpoints to {qdrant_path}/.checkpoints
        checkpoint_manager = CheckpointManager(checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"))
        checkpoint = checkpoint_manager.load_checkpoint()

        # Check that some docs were indexed before crash
        assert len(checkpoint.indexed_documents) >= 2

        # Verify those docs are in Qdrant
        doc_ids = get_doc_ids_from_qdrant(service)
        assert len(doc_ids) >= 2, f"Expected at least 2 docs in Qdrant, got {len(doc_ids)}"

        service.close()


class TestResumeFunctionality:
    """Tests for resume from checkpoint functionality."""

    def test_resume_from_checkpoint(self, temp_dirs):
        """Test that indexing can resume from checkpoint after interruption."""
        # First indexing run: index 3 out of 5 files, then simulate stop
        test_files = create_test_files(temp_dirs["test_dir"], 5)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # First run: index only first 3 files, save checkpoint at index 3
        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        # Manually index first 3 files and save checkpoint
        files_to_index = test_files[:3]
        for i, file_path in enumerate(files_to_index):
            result = service.index_document(file_path)
            assert result.success, f"Failed to index {file_path}: {result.error}"

            # Manually create checkpoint after each
            from src.models.checkpoint import IndexingCheckpoint, IndexingStats
            checkpoint = IndexingCheckpoint(
                status="in_progress",
                input_dir=str(Path(temp_dirs["test_dir"])),
                files_to_index=test_files,  # Full list for resume
                current_file_index=i + 1,
                stats=IndexingStats(processed_files=i+1, successful_files=i+1)
            )
            CheckpointManager(
                checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints")
            ).save_checkpoint(checkpoint)

        # Verify 3 docs are in Qdrant
        doc_ids_1 = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_1) == 3, f"Expected 3 docs after first run, got {len(doc_ids_1)}"

        # Second run: resume from checkpoint
        result = service.index_documents_durable(
            file_paths=test_files,  # Full list
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        # Should process remaining 2 files
        assert result.successful_files == 5, f"Expected 5 successful after resume, got {result.successful_files}"

        # Verify all 5 docs are in Qdrant
        doc_ids_2 = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_2) == 5, f"Expected 5 docs after resume, got {len(doc_ids_2)}"

        # Verify checkpoint is completed
        # IndexService saves checkpoints to {qdrant_path}/.checkpoints
        checkpoint_manager = CheckpointManager(checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"))
        checkpoint = checkpoint_manager.load_checkpoint()
        assert checkpoint.status == "completed"
        assert checkpoint.current_file_index == 5

        service.close()

    def test_resume_after_crash_with_partial_indexing(self, temp_dirs):
        """Test resume after a crash that happened mid-document processing."""
        test_files = create_test_files(temp_dirs["test_dir"], 4)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Simulate crash after 2 files by saving checkpoint manually
        files_indexed = test_files[:2]
        for file_path in files_indexed:
            result = service.index_document(file_path)
            assert result.success

        # Save checkpoint at index 2 (status in_progress)
        from src.models.checkpoint import IndexingCheckpoint, IndexingStats
        checkpoint = IndexingCheckpoint(
            run_id="crash-test-run",
            status="in_progress",
            input_dir=str(Path(temp_dirs["test_dir"])),
            files_to_index=test_files,
            current_file_index=2,
            stats=IndexingStats(processed_files=2, successful_files=2)
        )
        CheckpointManager(
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints")
        ).save_checkpoint(checkpoint)

        # Verify only 2 docs in Qdrant
        doc_ids_before = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_before) == 2

        # Now resume (simulate restarting the app)
        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        result = service.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        # Should resume and index remaining 2 files
        assert result.successful_files == 4

        # Verify all 4 docs in Qdrant
        doc_ids_after = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_after) == 4

        service.close()

    def test_resume_skips_already_indexed(self, temp_dirs):
        """Test that resume correctly skips already-indexed documents."""
        test_files = create_test_files(temp_dirs["test_dir"], 5)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
            embedding_batch_size=4,
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        # Pre-index first 2 files directly
        for file_path in test_files[:2]:
            result = service.index_document(file_path)
            assert result.success

        # Create checkpoint at index 2 (already processed)
        from src.models.checkpoint import IndexingCheckpoint, IndexingStats
        checkpoint = IndexingCheckpoint(
            status="in_progress",
            input_dir=str(Path(temp_dirs["test_dir"])),
            files_to_index=test_files,
            current_file_index=2,
            indexed_documents=[
                # Add info about already indexed docs
            ],
            stats=IndexingStats(processed_files=2, successful_files=2)
        )
        CheckpointManager(
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints")
        ).save_checkpoint(checkpoint)

        # Verify 2 docs in Qdrant
        doc_ids_before = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_before) == 2

        # Resume
        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            commit_every_seconds=3600,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
            skip_errors=True,
        )

        result = service.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        # All 5 should be successful (2 pre-indexed + 3 newly indexed)
        assert result.successful_files == 5

        # Verify 5 docs in Qdrant
        doc_ids_after = get_doc_ids_from_qdrant(service)
        assert len(doc_ids_after) == 5

        service.close()


class TestDurabilityEdgeCases:
    """Test edge cases for durable indexing."""

    def test_empty_file_list(self, temp_dirs):
        """Test that empty file list is handled gracefully."""
        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
        )

        service = UnifiedIndexService(config)
        service.clear()
        service.clear_checkpoints()

        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
        )

        result = service.index_documents_durable(
            file_paths=[],
            checkpoint_config=checkpoint_config,
        )

        assert result.total_files == 0
        assert result.successful_files == 0
        assert result.failed_files == 0

        service.close()

    def test_checkpoint_persists_after_service_close(self, temp_dirs):
        """Test that checkpoint persists after service is closed and reopened."""
        test_files = create_test_files(temp_dirs["test_dir"], 2)

        config = IndexConfig(
            qdrant_path=str(temp_dirs["qdrant_dir"]),
            tantivy_path=str(temp_dirs["tantivy_dir"]),
            collection_name="test_incremental",
            embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            embedding_device="cpu",
        )

        # First service: index 1 file, save checkpoint
        service1 = UnifiedIndexService(config)
        service1.clear()
        service1.clear_checkpoints()

        result1 = service1.index_document(test_files[0])
        assert result1.success

        # Save checkpoint
        from src.models.checkpoint import IndexingCheckpoint, IndexingStats
        checkpoint = IndexingCheckpoint(
            status="paused",
            input_dir=str(Path(temp_dirs["test_dir"])),
            files_to_index=test_files,
            current_file_index=1,
            stats=IndexingStats(processed_files=1, successful_files=1)
        )
        CheckpointManager(
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints")
        ).save_checkpoint(checkpoint)
        service1.close()

        # Verify checkpoint file exists
        checkpoint_path = Path(temp_dirs["qdrant_dir"]) / ".checkpoints" / "active_checkpoint.json"
        assert checkpoint_path.exists()

        # Verify doc is in Qdrant
        doc_ids_before = set()
        service2 = UnifiedIndexService(config)
        doc_ids_before = get_doc_ids_from_qdrant(service2)
        assert len(doc_ids_before) == 1

        # Resume with new service instance
        checkpoint_config = CheckpointConfig(
            commit_every_documents=1,
            checkpoint_dir=str(Path(temp_dirs["qdrant_dir"]) / ".checkpoints"),
        )

        result2 = service2.index_documents_durable(
            file_paths=test_files,
            checkpoint_config=checkpoint_config,
            input_dir=str(Path(temp_dirs["test_dir"])),
        )

        assert result2.successful_files == 2

        doc_ids_after = get_doc_ids_from_qdrant(service2)
        assert len(doc_ids_after) == 2

        service2.close()
