"""
E2E tests for the Umberto MCP Server.

These tests use the MCP SDK's in-memory transport to test the full
request/response cycle through the MCP protocol — no mocking.

Requires:
  - A Qdrant reachable at QDRANT_URL (env) — by default
    http://127.0.0.1:6333. For a fast, isolated run use the compose test
    profile: `docker compose --profile test up -d qdrant-test` and then
    `QDRANT_URL=http://127.0.0.1:16333 UMBERTO_E2E=1 pytest tests/ -m e2e`
  - Set UMBERTO_E2E=1 to run

Each test creates a unique collection, indexes small .txt files,
and verifies MCP tool responses end-to-end.
"""

import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.anyio,
    pytest.mark.skipif(
        not os.environ.get("UMBERTO_E2E"),
        reason="Set UMBERTO_E2E=1 to run end-to-end MCP tests (requires Docker Qdrant)",
    ),
]

try:
    import anyio  # noqa: F401
    from mcp.client.session import ClientSession
    from mcp.shared.memory import create_connected_server_and_client_session
except ImportError:
    pytest.skip("mcp not installed; skipping MCP server tests", allow_module_level=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _test_collection(prefix: str = "test_mcp") -> str:
    """Unique collection name per test."""
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _create_test_files(directory: Path, count: int = 3) -> list[str]:
    """Create small .txt files for indexing."""
    files = []
    for i in range(count):
        path = directory / f"doc_{i}.txt"
        path.write_text(
            f"Document {i}: Machine Learning Advances\n"
            f"\n"
            f"Introduction to document {i} about neural networks and deep learning.\n"
            f"This section covers convolutional architectures and transformer models.\n"
            f"\n"
            f"Results: The proposed method achieves 95% accuracy on the benchmark.\n"
            f"Conclusion: We demonstrate significant improvements over baselines.\n",
            encoding="utf-8",
        )
        files.append(str(path))
    return files


def _index_files(collection: str, file_paths: list[str], tantivy_dir=None) -> None:
    """Index files into a collection (with mock embeddings for speed)."""
    import numpy as np
    from src.services.index_service import UnifiedIndexService, IndexConfig

    config = IndexConfig()
    config.collection_name = collection
    config.qdrant_connection_mode = "docker"
    config.skip_embedding = True  # Skip model loading — we mock embeddings
    config.chunk_size = 200
    config.chunk_overlap = 20
    # Keep test documents OUT of the real Tantivy indices. Without an
    # explicit temp dir these tests historically leaked docs into the
    # legacy base index (post-construction collection_name skipped the
    # per-collection remap).
    if tantivy_dir is not None:
        config.tantivy_path = str(tantivy_dir)

    svc = UnifiedIndexService(config)
    # Mock embeddings for speed — 384d for the default model
    svc._generate_embedding = lambda texts, role="passage": np.random.default_rng(42).random((len(texts), 384))
    svc._ensure_embedding_loaded = lambda: None

    for fp in file_paths:
        result = svc.index_document(fp)
        assert result.success, f"Failed to index {fp}: {result.error}"

    svc.close()


def _get_doc_id(collection: str, title_substring: str = "doc_0") -> str:
    """Find a doc_id by title substring from Qdrant."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    from src.config import QDRANT_URL

    client = QdrantClient(url=QDRANT_URL)
    # Scroll to find a point with matching title
    offset = None
    while True:
        result = client.scroll(
            collection_name=collection,
            limit=100,
            offset=offset,
            with_payload=True,
        )
        for point in result[0]:
            payload = point.payload or {}
            title = payload.get("title", "")
            if title_substring in title:
                return payload.get("doc_id", "")
        offset = result[1]
        if offset is None:
            break
    pytest.fail(f"No doc_id found with title containing '{title_substring}'")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def indexed_collection(tmp_path):
    """Create a collection with indexed test files. Returns (collection_name, file_paths)."""
    from src.services.collection_manager import CollectionManager
    from src.models.collection import Collection

    collection = _test_collection()
    test_dir = tmp_path / "mcp_test_docs"
    test_dir.mkdir()
    files = _create_test_files(test_dir, count=3)
    _index_files(collection, files, tantivy_dir=tmp_path / "tantivy")

    # Register in CollectionManager so list_collections finds it
    mgr = CollectionManager()
    mgr.add_collection(Collection(name=collection, source_folders=[str(test_dir)]))

    yield collection, files

    # Cleanup: drop the Qdrant collection
    try:
        from qdrant_client import QdrantClient
        from src.config import QDRANT_URL
        client = QdrantClient(url=QDRANT_URL)
        client.delete_collection(collection)
    except Exception:
        pass
    # Cleanup: remove from CollectionManager
    try:
        mgr.delete_collection(collection)
    except Exception:
        pass
    # Cleanup: remove local sidecar + tantivy + checkpoint dirs so e2e
    # runs don't accumulate test_* collections in the real data dir.
    try:
        import os, shutil
        from src.config import INDEX_METADATA_DIR, TANTIVY_BASE_DIR, CHECKPOINTS_DIR
        for base in (INDEX_METADATA_DIR, TANTIVY_BASE_DIR, CHECKPOINTS_DIR):
            d = os.path.join(base, collection)
            if os.path.isdir(d):
                shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass


@pytest.fixture
def mcp_app():
    """Create a fresh FastMCP server instance with mock embeddings."""
    import numpy as np
    from unittest.mock import patch
    from src.services.index_service import UnifiedIndexService

    original_ensure = UnifiedIndexService._ensure_embedding_loaded
    original_generate = UnifiedIndexService._generate_embedding

    def mock_ensure(self):
        self._embedding_initialized = True
        self.embedding_device = "cpu"

    def mock_generate(self, texts):
        return np.random.default_rng(42).random((len(texts), 384))

    with patch.object(UnifiedIndexService, "_ensure_embedding_loaded", mock_ensure), \
         patch.object(UnifiedIndexService, "_generate_embedding", mock_generate):
        from src.mcp.server import create_app
        yield create_app()


@pytest.fixture
def mcp_session(mcp_app):
    """Factory for connected MCP client sessions.

    The anyio cancel scope of ``create_connected_server_and_client_session``
    must be entered AND exited within a single task. pytest-asyncio runs
    fixture setup, the test body, and fixture teardown in separate tasks, so
    an async generator fixture cannot hold the context across the yield
    (teardown fails with "Attempted to exit cancel scope in a different
    task"). Tests therefore do:

        async with mcp_session() as mcp_client:
            await mcp_client.call_tool(...)
    """
    return lambda: create_connected_server_and_client_session(
        mcp_app, raise_exceptions=True
    )


# ---------------------------------------------------------------------------
# Tests: list_collections
# ---------------------------------------------------------------------------

class TestListCollections:
    """list_collections tool."""

    async def test_returns_collections(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns at least the indexed collection."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool("list_collections", {})
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert isinstance(data, list)
            names = [c["name"] for c in data]
            assert collection in names

    async def test_collection_has_fields(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Each collection has required fields."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool("list_collections", {})
            data = json.loads(result.content[0].text)
            coll = next(c for c in data if c["name"] == collection)
            assert "name" in coll
            assert "source_folders" in coll
            assert "description" in coll


# ---------------------------------------------------------------------------
# Tests: get_stats
# ---------------------------------------------------------------------------

class TestGetStats:
    """get_stats tool."""

    async def test_returns_stats(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns valid statistics after indexing."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool("get_stats", {"collection": collection})
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data["unique_documents"] >= 3
            assert data["total_chunks"] >= 3

    async def test_nonexistent_collection(self, mcp_session):
        async with mcp_session() as mcp_client:
            """Nonexistent collection returns empty stats (Qdrant auto-creates)."""
            result = await mcp_client.call_tool("get_stats", {"collection": "no_such_collection_xyz"})
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data["unique_documents"] == 0
            assert data["total_chunks"] == 0


# ---------------------------------------------------------------------------
# Tests: list_documents
# ---------------------------------------------------------------------------

class TestListDocuments:
    """list_documents tool."""

    async def test_returns_documents(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns indexed documents."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool("list_documents", {"collection": collection})
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert isinstance(data, list)
            assert len(data) >= 3

    async def test_document_has_fields(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Each document has required fields."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool("list_documents", {"collection": collection})
            data = json.loads(result.content[0].text)
            doc = data[0]
            assert "file_path" in doc
            assert "title" in doc
            assert "chunks" in doc

    async def test_filter_by_title(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Filter by title substring."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "list_documents", {"collection": collection, "query": "doc_1"}
            )
            data = json.loads(result.content[0].text)
            assert len(data) >= 1
            assert any("doc_1" in d["title"] for d in data)


# ---------------------------------------------------------------------------
# Tests: search (all modes)
# ---------------------------------------------------------------------------

class TestSearch:
    """search tool — hybrid, semantic, keyword modes."""

    async def test_hybrid_returns_results(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Hybrid search returns results with scores."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {"query": "neural networks", "collection": collection, "mode": "hybrid"},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert isinstance(data, list)
            assert len(data) >= 1
            r = data[0]
            assert "doc_id" in r
            assert "title" in r
            assert "text" in r
            assert "score" in r
            assert r["score"] > 0

    async def test_semantic_mode(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Semantic-only mode returns results with source=semantic."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {"query": "deep learning", "collection": collection, "mode": "semantic"},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert len(data) >= 1
            assert data[0]["source"] == "semantic"

    async def test_keyword_mode(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Keyword-only mode returns results with source=keyword."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {"query": "transformer", "collection": collection, "mode": "keyword"},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert len(data) >= 1
            assert data[0]["source"] == "keyword"

    async def test_search_content_full_text(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """content=full_text returns reconstructed multi-chunk text."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {
                    "query": "neural networks",
                    "collection": collection,
                    "mode": "hybrid",
                    "content": "full_text",
                },
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert len(data) >= 1
            # Full text should be longer than a single snippet
            assert len(data[0]["text"]) > 100

    async def test_search_content_metadata_only(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """content=metadata_only returns no text field."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {
                    "query": "neural networks",
                    "collection": collection,
                    "mode": "hybrid",
                    "content": "metadata_only",
                },
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert len(data) >= 1
            # text should be empty or absent
            r = data[0]
            assert r.get("text", "") == "" or "text" not in r

    async def test_search_empty_results(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Query that matches nothing returns empty list."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {"query": "xyzzy_no_match_at_all_12345", "collection": collection, "mode": "keyword"},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data == []

    async def test_search_with_filter(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Metadata filter narrows results."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "search",
                {
                    "query": "machine learning",
                    "collection": collection,
                    "mode": "keyword",
                    "filter": {"publication_year": 2024},
                },
            )
            # Should either return filtered results or empty — but not error
            assert not result.isError

    async def test_search_pagination(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """offset parameter works for pagination."""
            collection, _ = indexed_collection
            result1 = await mcp_client.call_tool(
                "search",
                {"query": "learning", "collection": collection, "mode": "keyword", "top_k": 2, "offset": 0},
            )
            result2 = await mcp_client.call_tool(
                "search",
                {"query": "learning", "collection": collection, "mode": "keyword", "top_k": 2, "offset": 2},
            )
            data1 = json.loads(result1.content[0].text)
            data2 = json.loads(result2.content[0].text)
            # Results should be different (or second page empty)
            if data1 and data2:
                assert data1[0]["doc_id"] != data2[0]["doc_id"]


# ---------------------------------------------------------------------------
# Tests: get_document
# ---------------------------------------------------------------------------

class TestGetDocument:
    """get_document tool."""

    async def test_returns_full_text(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns reconstructed text by doc_id."""
            collection, _ = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            result = await mcp_client.call_tool(
                "get_document", {"doc_id": doc_id, "collection": collection}
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data["doc_id"] == doc_id
            assert len(data["text"]) > 50
            assert data["chunks"] >= 1

    async def test_as_file_reads_disk(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """as_file=true reads the original .txt file from disk."""
            collection, file_paths = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            result = await mcp_client.call_tool(
                "get_document",
                {"doc_id": doc_id, "collection": collection, "as_file": True},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            # The file should exist on disk and be readable
            assert data.get("exists", True) is True
            assert "file_contents" in data
            assert len(data["file_contents"]) > 50

    async def test_as_file_missing(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """as_file=true with deleted file returns exists=false."""
            collection, file_paths = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            # Delete the file from disk
            os.unlink(file_paths[0])
            result = await mcp_client.call_tool(
                "get_document",
                {"doc_id": doc_id, "collection": collection, "as_file": True},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data.get("exists") is False

    async def test_nonexistent_doc(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Error for nonexistent doc_id."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "get_document", {"doc_id": "no_such_doc_xyz", "collection": collection}
            )
            data = json.loads(result.content[0].text)
            assert "error" in data
            assert "not found" in data["error"]


# ---------------------------------------------------------------------------
# Tests: get_file_path
# ---------------------------------------------------------------------------

class TestGetFilePath:
    """get_file_path tool."""

    async def test_returns_path(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns file path by doc_id."""
            collection, _ = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            result = await mcp_client.call_tool(
                "get_file_path", {"doc_id": doc_id, "collection": collection}
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data["doc_id"] == doc_id
            assert "file_path" in data
            assert data["exists"] is True

    async def test_read_file(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """read_file=true returns file contents."""
            collection, _ = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            result = await mcp_client.call_tool(
                "get_file_path",
                {"doc_id": doc_id, "collection": collection, "read_file": True},
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert "file_contents" in data
            assert len(data["file_contents"]) > 50

    async def test_missing_file(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Deleted file returns exists=false."""
            collection, file_paths = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            os.unlink(file_paths[0])
            result = await mcp_client.call_tool(
                "get_file_path", {"doc_id": doc_id, "collection": collection}
            )
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert data["exists"] is False

    async def test_nonexistent_doc(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Error for nonexistent doc_id."""
            collection, _ = indexed_collection
            result = await mcp_client.call_tool(
                "get_file_path", {"doc_id": "no_such_doc_xyz", "collection": collection}
            )
            data = json.loads(result.content[0].text)
            assert "error" in data


# ---------------------------------------------------------------------------
# Tests: get_context
# ---------------------------------------------------------------------------

class TestGetContext:
    """get_context tool."""

    async def test_returns_surrounding_chunks(self, mcp_session, indexed_collection):
        async with mcp_session() as mcp_client:
            """Returns surrounding chunks from same document."""
            collection, _ = indexed_collection
            doc_id = _get_doc_id(collection, "doc_0")
            # First get the document to find a chunk_id
            doc_result = await mcp_client.call_tool(
                "get_document", {"doc_id": doc_id, "collection": collection}
            )
            doc_data = json.loads(doc_result.content[0].text)
            # Use doc_id as chunk_id since we don't expose chunk_ids directly
            # For now, just verify the tool works with the doc_id
            result = await mcp_client.call_tool(
                "get_context",
                {"doc_id": doc_id, "chunk_id": f"{doc_id}_chunk_0", "collection": collection},
            )
            # Should succeed (may return just the one chunk if chunk_id isn't found)
            assert not result.isError
            data = json.loads(result.content[0].text)
            assert isinstance(data, dict)
            assert "chunks" in data
            assert len(data["chunks"]) >= 1
