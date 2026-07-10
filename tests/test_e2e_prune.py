import os
import sys
import tempfile
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("UMBERTO_E2E"),
    reason="Set UMBERTO_E2E=1 to run end-to-end tests (requires Docker Qdrant)",
)


class TestPruneOrphansE2E:
    """End-to-end prune_orphans test against real Docker Qdrant."""

    def _test_collection(self, prefix: str = "test_prune") -> str:
        """Return a unique collection name per test."""
        return f"{prefix}_{uuid.uuid4().hex[:8]}"

    def test_prune_removes_deleted_file(self):
        """Index a real file, delete it, run prune, verify chunks are gone."""
        from src.services.index_service import UnifiedIndexService, IndexConfig

        collection = self._test_collection()
        with tempfile.NamedTemporaryFile(
            suffix=".txt", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("This is a test document for prune e2e test.")
            tmp_path = f.name

        svc = None
        try:
            config = IndexConfig()
            config.collection_name = collection
            config.skip_embedding = True  # skip for speed; we only test prune
            config.qdrant_connection_mode = "docker"

            svc = UnifiedIndexService(config)
            # Skip embedding by patching
            import numpy as np
            svc._generate_embedding = lambda texts: np.array([[0.1]*384]*len(texts))
            svc._ensure_embedding_loaded = lambda: None

            result = svc.index_document(tmp_path)
            assert result.success, f"Index failed: {result.error}"
            q = svc.qdrant.get_points_by_doc_id(result.doc_id)
            assert len(q) >= 1, "Document not found in Qdrant after indexing"

            # Delete the file from disk
            os.unlink(tmp_path)
            assert not os.path.exists(tmp_path)

            # Run prune
            prune_result = svc.prune_orphans()
            assert prune_result["checked"] >= 1
            assert prune_result["deleted"] >= 1, f"Prune deleted 0: {prune_result}"

            q2 = svc.qdrant.get_points_by_doc_id(result.doc_id)
            assert len(q2) == 0, f"Expected 0 chunks after prune, got {len(q2)}"
            svc.close()

        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            if svc:
                try:
                    svc.qdrant.client.delete_collection(collection)
                except Exception:
                    pass

    def test_prune_keeps_existing_file(self):
        """Index a real file, keep it on disk, run prune, verify it stays."""
        from src.services.index_service import UnifiedIndexService, IndexConfig

        collection = self._test_collection("test_prune_keep")
        with tempfile.NamedTemporaryFile(
            suffix=".txt", mode="w", delete=False, encoding="utf-8"
        ) as f:
            f.write("This file stays on disk. Prune should not touch it.")
            tmp_path = f.name

        svc = None
        try:
            config = IndexConfig()
            config.collection_name = collection
            config.skip_embedding = True
            config.qdrant_connection_mode = "docker"

            svc = UnifiedIndexService(config)
            import numpy as np
            svc._generate_embedding = lambda texts: np.array([[0.1]*384]*len(texts))
            svc._ensure_embedding_loaded = lambda: None

            result = svc.index_document(tmp_path)
            assert result.success
            q = svc.qdrant.get_points_by_doc_id(result.doc_id)
            assert len(q) >= 1

            # File remains on disk
            prune_result = svc.prune_orphans()
            assert prune_result["checked"] >= 1
            assert prune_result["deleted"] == 0, f"Prune should not delete existing files: {prune_result}"

            q2 = svc.qdrant.get_points_by_doc_id(result.doc_id)
            assert len(q2) >= 1
            svc.close()

        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            if svc:
                try:
                    svc.qdrant.client.delete_collection(collection)
                except Exception:
                    pass
