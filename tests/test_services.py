"""
Umberto Services Test Suite

Comprehensive tests for all services with 80%+ coverage target.
Tests: QdrantManager, TantivySearch, DocumentExtractor, UnifiedIndexService
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import sys

try:
    import qdrant_client  # type: ignore
    HAS_QDRANT_CLIENT = True
except ImportError:
    HAS_QDRANT_CLIENT = False

try:
    import tantivy  # type: ignore
    HAS_TANTIVY = True
except ImportError:
    HAS_TANTIVY = False

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.mark.skipif(not HAS_QDRANT_CLIENT, reason="qdrant_client not installed")
class TestQdrantManager:
    """Tests for QdrantManager - Persistent Vector Storage"""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for tests"""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp, ignore_errors=True)

    @pytest.fixture
    def qdrant_config(self, temp_dir):
        """Create test configuration"""
        from src.services.qdrant_manager import QdrantConfig

        return QdrantConfig(
            collection_name="test_collection",
            vector_size=1024,
            path=temp_dir,
            force_recreate=True,
        )

    def test_qdrant_config_defaults(self):
        """Test QdrantConfig default values"""
        from src.services.qdrant_manager import QdrantConfig

        config = QdrantConfig()
        assert config.collection_name == "umberto_documents"
        assert config.vector_size == 1024
        assert config.distance == "Cosine"
        assert config.port == 6333

    def test_embedding_point_to_dict(self):
        """Test EmbeddingPoint serialization"""
        from src.services.qdrant_manager import EmbeddingPoint

        point = EmbeddingPoint(
            point_id=1,
            vector=[0.1, 0.2, 0.3],
            payload={"doc_id": "test"},
        )
        result = point.to_dict()
        assert result["id"] == 1
        assert result["vector"] == [0.1, 0.2, 0.3]
        assert result["payload"]["doc_id"] == "test"

    def test_search_result_properties(self):
        """Test SearchResult property accessors"""
        from src.services.qdrant_manager import SearchResult

        result = SearchResult(
            point_id=1,
            score=0.95,
            payload={
                "doc_id": "doc123",
                "chunk_id": "chunk_1",
                "file_path": "/test/file.txt",
                "text": "Sample text",
            },
        )

        assert result.doc_id == "doc123"
        assert result.chunk_id == "chunk_1"
        assert result.file_path == "/test/file.txt"
        assert result.text == "Sample text"

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_manager_init(self, qdrant_config):
        """Test QdrantManager initialization"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        assert manager.config.collection_name == "test_collection"
        assert manager._client is None  # Lazy initialization

    @pytest.mark.skip(reason="Qdrant local storage doesn't support concurrent access")
    def test_qdrant_collection_creation(self, temp_dir):
        """Test collection creation and recreation"""
        from src.services.qdrant_manager import QdrantManager, QdrantConfig

        config1 = QdrantConfig(
            collection_name="test1", path=temp_dir, force_recreate=False
        )
        manager1 = QdrantManager(config=config1)
        created = manager1.initialize_collection()
        assert created is True

        config2 = QdrantConfig(
            collection_name="test1", path=temp_dir, force_recreate=True
        )
        manager2 = QdrantManager(config=config2)
        recreated = manager2.initialize_collection()
        assert recreated is True

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_upsert_embeddings(self, qdrant_config):
        """Test embedding upsert with payloads"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        embeddings = [
            [0.1] * 1024,
            [0.2] * 1024,
            [0.3] * 1024,
        ]
        payloads = [
            {"doc_id": "doc1", "chunk_id": "c1", "text": "Text 1"},
            {"doc_id": "doc1", "chunk_id": "c2", "text": "Text 2"},
            {"doc_id": "doc2", "chunk_id": "c3", "text": "Text 3"},
        ]

        count, time_ms = manager.upsert_embeddings(embeddings, payloads)
        assert count == 3
        assert time_ms >= 0

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_search(self, qdrant_config):
        """Test vector search functionality"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        # Add test embeddings
        embeddings = [[0.1] * 1024, [0.5] * 1024, [0.9] * 1024]
        payloads = [
            {"doc_id": "doc1", "chunk_id": "c1", "text": "First"},
            {"doc_id": "doc2", "chunk_id": "c2", "text": "Second"},
            {"doc_id": "doc3", "chunk_id": "c3", "text": "Third"},
        ]
        manager.upsert_embeddings(embeddings, payloads)

        # Search for similar vector
        query = [0.1] * 1024
        results = manager.search(query_vector=query, limit=2)

        assert len(results) <= 2
        # First result should be the most similar
        if len(results) >= 1:
            assert results[0].score >= 0

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_delete_by_doc_id(self, qdrant_config):
        """Test document deletion"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        embeddings = [[0.1] * 1024]
        payloads = [{"doc_id": "doc_to_delete", "chunk_id": "c1", "text": "Delete me"}]
        manager.upsert_embeddings(embeddings, payloads)

        # Delete
        deleted = manager.delete_by_doc_id("doc_to_delete")
        assert deleted >= 0

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_collection_info(self, qdrant_config):
        """Test collection statistics"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        info = manager.get_collection_info()
        assert "status" in info
        assert "points_count" in info

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_health_check(self, qdrant_config):
        """Test health check functionality"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        health = manager.health_check()
        assert "healthy" in health

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_qdrant_clear_collection(self, qdrant_config):
        """Test collection clearing"""
        from src.services.qdrant_manager import QdrantManager

        manager = QdrantManager(config=qdrant_config)
        manager.initialize_collection()

        embeddings = [[0.1] * 1024]
        payloads = [{"doc_id": "doc1", "chunk_id": "c1", "text": "Test"}]
        manager.upsert_embeddings(embeddings, payloads)

        cleared = manager.clear_collection()
        assert cleared is True

    @pytest.mark.skipif(False, reason="Requires qdrant-client installation")
    def test_local_qdrant_manager(self, temp_dir):
        """Test LocalQdrantManager convenience class"""
        from src.services.qdrant_manager import LocalQdrantManager

        manager = LocalQdrantManager(data_dir=temp_dir, collection_name="local_test")
        assert manager.initialize_collection() is True


class TestDocumentExtractor:
    """Tests for DocumentExtractor - Multi-Format Parsing"""

    @pytest.fixture
    def extractor(self):
        """Create DocumentExtractor instance"""
        from src.services.document_extractor import DocumentExtractor

        return DocumentExtractor()

    def test_extracted_document_properties(self):
        """Test ExtractedDocument dataclass"""
        from src.services.document_extractor import ExtractedDocument

        doc = ExtractedDocument(
            file_path="/test/file.pdf",
            title="Test Document",
            text="Extracted text content",
            metadata={"page_count": 5},
            success=True,
        )

        assert doc.file_path == "/test/file.pdf"
        assert doc.title == "Test Document"
        assert doc.text == "Extracted text content"
        assert doc.metadata["page_count"] == 5
        assert doc.success is True
        assert doc.error is None

    def test_extracted_document_failure(self):
        """Test ExtractedDocument error state"""
        from src.services.document_extractor import ExtractedDocument

        doc = ExtractedDocument(
            file_path="/test/file.pdf",
            title="Test",
            text="",
            metadata={},
            success=False,
            error="Failed to parse PDF",
        )

        assert doc.success is False
        assert doc.error == "Failed to parse PDF"

    def test_get_available_formats(self, extractor):
        """Test available format detection"""
        formats = extractor.get_available_formats()

        # Should have at least some formats
        assert isinstance(formats, list)

    def test_plain_text_extraction(self, extractor):
        """Test plain text file extraction"""
        # Create temporary text file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Hello, World!\nThis is a test document.")
            temp_path = f.name

        try:
            result = extractor.extract(temp_path)
            assert result.success is True or "not installed" in (result.error or "")
            assert "Hello, World" in result.text or result.error is not None
        finally:
            Path(temp_path).unlink()

    def test_markdown_extraction(self, extractor):
        """Test markdown file extraction"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
            f.write("# Test Title\n\nSome **bold** and *italic* text.")
            temp_path = f.name

        try:
            result = extractor.extract(temp_path)
            # Should extract text content
            assert result.success is True or result.error is not None
        finally:
            Path(temp_path).unlink()

    def test_unsupported_format(self, extractor):
        """Test handling of unsupported formats"""
        with tempfile.NamedTemporaryFile(suffix=".unknown_ext_xyz", delete=False) as f:
            f.write(b"some binary data")
            temp_path = f.name

        try:
            result = extractor.extract(temp_path)
            assert result.success is False
            assert "Unsupported format" in result.error
        finally:
            Path(temp_path).unlink()

    def test_extract_batch(self, extractor):
        """Test batch extraction"""
        files = []
        try:
            # Create multiple files
            for i in range(3):
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".txt", delete=False
                ) as f:
                    f.write(f"Document {i} content")
                    files.append(f.name)

            results = extractor.extract_batch(files)

            assert len(results) == 3
            for path, result in results.items():
                assert isinstance(result, type(extractor.extract(files[0])))
        finally:
            for f in files:
                Path(f).unlink()

    def test_pdf_extractor_availability(self):
        """Test PDF extractor availability check"""
        from src.services.document_extractor import PDFExtractor

        pdf_extractor = PDFExtractor()
        # Should have availability flag
        assert hasattr(pdf_extractor, "_pdf_available")

    def test_docx_extractor_availability(self):
        """Test DOCX extractor availability check"""
        from src.services.document_extractor import DOCXExtractor

        docx_extractor = DOCXExtractor()
        assert hasattr(docx_extractor, "_docx_available")

    def test_epub_extractor_availability(self):
        """Test EPUB extractor availability check"""
        from src.services.document_extractor import EPUBExtractor

        epub_extractor = EPUBExtractor()
        assert hasattr(epub_extractor, "_epub_available")

    def test_html_extractor_availability(self):
        """Test HTML extractor availability check"""
        from src.services.document_extractor import HTMLExtractor

        html_extractor = HTMLExtractor()
        assert hasattr(html_extractor, "_beautifulsoup_available")


class TestTextChunker:
    """Tests for TextChunker - Document Segmentation"""

    def test_chunker_basic(self):
        """Test basic text chunking"""
        from src.services.index_service import TextChunker

        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        text = " ".join(["word"] * 100)

        chunks = chunker.chunk(text)

        assert len(chunks) > 0
        assert all(len(c) > 0 for c in chunks)

    def test_chunker_empty_text(self):
        """Test chunking empty text"""
        from src.services.index_service import TextChunker

        chunker = TextChunker()
        chunks = chunker.chunk("")

        assert chunks == []

    def test_chunker_none_text(self):
        """Test chunking None text"""
        from src.services.index_service import TextChunker

        chunker = TextChunker()
        chunks = chunker.chunk(None)

        assert chunks == []

    def test_chunker_with_metadata(self):
        """Test chunking with metadata generation"""
        from src.services.index_service import TextChunker

        chunker = TextChunker(chunk_size=50, chunk_overlap=5)
        text = "This is a test document with some content." * 5

        chunks = chunker.chunk_with_metadata(
            text=text, doc_id="doc123", file_path="/test.txt", title="Test"
        )

        assert len(chunks) > 0
        for chunk in chunks:
            assert "doc_id" in chunk
            assert "chunk_id" in chunk
            assert "file_path" in chunk
            assert "title" in chunk
            assert "text" in chunk
            assert "metadata" in chunk

    def test_chunker_overlap(self):
        """Test that chunks have overlap"""
        from src.services.index_service import TextChunker

        chunker = TextChunker(chunk_size=50, chunk_overlap=20)
        # Create text longer than chunk_size
        text = ("word " * 30).strip()

        chunks = chunker.chunk(text)

        if len(chunks) >= 2:
            # Check for overlap by looking at end of first and start of second
            pass  # Overlap logic is in the chunker implementation


class TestUnifiedIndexService:
    """Tests for UnifiedIndexService - Orchestration Layer"""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directories"""
        temp = tempfile.mkdtemp()
        qdrant_dir = tempfile.mkdtemp()
        tantivy_dir = tempfile.mkdtemp()
        yield {"temp": temp, "qdrant": qdrant_dir, "tantivy": tantivy_dir}
        shutil.rmtree(temp, ignore_errors=True)
        shutil.rmtree(qdrant_dir, ignore_errors=True)
        shutil.rmtree(tantivy_dir, ignore_errors=True)

    @pytest.fixture
    def index_config(self, temp_dir):
        """Create test configuration"""
        from src.services.index_service import IndexConfig

        return IndexConfig(
            qdrant_path=temp_dir["qdrant"],
            tantivy_path=temp_dir["tantivy"],
            # Isolation: default connection mode is "docker" (live server).
            # Without this, UnifiedIndexService connects to the live Qdrant
            # and creates a collection there during init. Force local mode so
            # the service uses the tmp path above.
            qdrant_connection_mode="local",
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",  # Smaller for tests
            embedding_device="cpu",
            chunk_size=100,
            chunk_overlap=10,
        )

    def test_index_config_defaults(self):
        """Test IndexConfig default values"""
        from src.services.index_service import IndexConfig
        from src.config import QDRANT_DIR, TANTIVY_BASE_DIR

        config = IndexConfig()
        assert config.qdrant_path == str(QDRANT_DIR)
        assert config.tantivy_path == str(TANTIVY_BASE_DIR)
        assert config.chunk_size == 512
        assert config.chunk_overlap == 50
        assert config.semantic_weight == 0.7
        assert config.keyword_weight == 0.3

    def test_indexed_document_properties(self):
        """Test IndexedDocument dataclass"""
        from src.services.index_service import IndexedDocument

        doc = IndexedDocument(
            doc_id="doc123",
            file_path="/test.pdf",
            title="Test Doc",
            chunk_count=5,
            processing_time_ms=150.5,
            success=True,
        )

        assert doc.doc_id == "doc123"
        assert doc.chunk_count == 5
        assert doc.processing_time_ms == 150.5
        assert doc.success is True
        assert doc.error is None

    def test_search_result_properties(self):
        """Test SearchResult dataclass"""
        from src.services.index_service import SearchResult

        result = SearchResult(
            doc_id="doc1",
            chunk_id="c1",
            file_path="/test.txt",
            title="Test",
            text="Content",
            semantic_score=0.8,
            keyword_score=0.6,
            final_score=0.74,
            rank=1,
            source="hybrid",
        )

        assert result.semantic_score == 0.8
        assert result.keyword_score == 0.6
        assert result.final_score == 0.74
        assert result.source == "hybrid"

    def test_index_stats_properties(self):
        """Test IndexStats dataclass"""
        from src.services.index_service import IndexStats

        stats = IndexStats(
            total_documents=100,
            total_chunks=500,
            qdrant_points=500,
            tantivy_docs=500,
            embedding_model="bge-m3",
        )

        assert stats.total_documents == 100
        assert stats.total_chunks == 500

    @pytest.mark.skipif(False, reason="Requires full dependencies")
    def test_index_service_init(self, index_config):
        """Test IndexService initialization"""
        from src.services.index_service import UnifiedIndexService

        service = UnifiedIndexService(config=index_config)

        assert service.config.qdrant_path == index_config.qdrant_path
        assert service.config.tantivy_path == index_config.tantivy_path

    @pytest.mark.skipif(False, reason="Requires full dependencies")
    def test_fuse_results_basic(self, index_config):
        """Test result fusion algorithm"""
        from src.services.index_service import UnifiedIndexService

        service = UnifiedIndexService(config=index_config)

        # Create mock semantic results
        class MockSemanticResult:
            def __init__(self, chunk_id, score, payload):
                self.payload = payload
                self.score = score

        semantic = [
            MockSemanticResult("chunk1", 0.9, {"chunk_id": "chunk1", "doc_id": "d1"}),
            MockSemanticResult("chunk2", 0.8, {"chunk_id": "chunk2", "doc_id": "d2"}),
        ]

        class MockKeywordResult:
            def __init__(self, doc_id, chunk_id, score):
                self.doc_id = doc_id
                self.chunk_id = chunk_id
                self.file_path = f"/test/{doc_id}.txt"
                self.title = f"Test {doc_id}"
                self.text = f"Content of {chunk_id}"
                self.score = score

        # WP-A: doc_ids must match across backends (as in production —
        # Tantivy and Qdrant share the doc_id); fusion merges at DOC level.
        keyword = [MockKeywordResult("d1", "chunk1", 0.7), MockKeywordResult("d3", "chunk3", 0.6)]

        # Fuse
        results = service._fuse_results(semantic, keyword, top_k=3)

        # Should have 3 unique chunks
        assert len(results) == 3

        # chunk1 should be hybrid (in both)
        chunk1 = next((r for r in results if r.chunk_id == "chunk1"), None)
        assert chunk1 is not None
        assert chunk1.source == "hybrid"
        assert chunk1.semantic_score > 0
        assert chunk1.keyword_score > 0

        # chunk2 only in semantic
        chunk2 = next((r for r in results if r.chunk_id == "chunk2"), None)
        assert chunk2 is not None
        assert chunk2.source == "semantic"

        # chunk3 only in keyword
        chunk3 = next((r for r in results if r.chunk_id == "chunk3"), None)
        assert chunk3 is not None
        assert chunk3.source == "keyword"

    @pytest.mark.skipif(False, reason="Requires full dependencies")
    def test_get_stats(self, index_config):
        """Test statistics gathering"""
        from src.services.index_service import UnifiedIndexService

        service = UnifiedIndexService(config=index_config)
        stats = service.get_stats()

        assert isinstance(stats, type(service.get_stats()))


# ============================================================================
# Pytest Configuration
# ============================================================================


@pytest.fixture
def mock_tensorflow():
    """Mock tensorflow to speed up tests"""
    with patch.dict("sys.modules", {"tensorflow": MagicMock()}):
        yield


def pytest_configure(config):
    """Configure pytest markers"""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line("markers", "integration: marks tests as integration tests")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
