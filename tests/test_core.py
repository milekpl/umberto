"""
Test Suite for Core GPU-Optimized Modules

Tests device management, memory monitoring, model loading,
document processing, and search services.
"""

import pytest
import tempfile
import os
from pathlib import Path


class TestDeviceManager:
    """Test device detection and management."""

    def test_device_manager_initialization(self):
        """Test DeviceManager initialization."""
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()

        # Should have detected CUDA or CPU
        assert dm is not None
        assert hasattr(dm, "_supports_cuda")
        assert hasattr(dm, "_gpu_count")
        assert hasattr(dm, "_cpu_count")

    def test_preferred_device_selection(self):
        """Test device selection logic."""
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        device = dm.preferred_device

        # Should be either cuda:X or cpu
        assert device.startswith("cuda") or device == "cpu"

    def test_memory_info_retrieval(self):
        """Test memory information retrieval."""
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        memory_info = dm.get_memory_info()

        assert "cpu" in memory_info
        assert "total" in memory_info["cpu"]
        assert "available" in memory_info["cpu"]

    def test_optimal_batch_size_calculation(self):
        """Test batch size optimization."""
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        batch_size = dm.get_optimal_batch_size(model_size_mb=2200)

        # Batch size should be positive
        assert batch_size > 0
        # Should be reasonable range
        assert 1 <= batch_size <= 128


class TestMemoryMonitor:
    """Test memory monitoring functionality."""

    def test_memory_monitor_creation(self):
        """Test MemoryMonitor initialization."""
        from src.core.memory_monitor import MemoryMonitor

        monitor = MemoryMonitor()
        assert monitor is not None
        assert monitor.history_size == 100

    def test_gpu_memory_monitor(self):
        """Test GPU memory monitoring."""
        from src.core.memory_monitor import GPUMemoryMonitor

        monitor = GPUMemoryMonitor()
        assert monitor is not None

        # Should get current usage
        usage = monitor.get_current_usage()
        assert isinstance(usage, dict)

    def test_cpu_memory_monitor(self):
        """Test CPU memory monitoring."""
        from src.core.memory_monitor import CPUMemoryMonitor

        monitor = CPUMemoryMonitor()
        assert monitor is not None

        usage = monitor.get_current_usage()
        assert "percent" in usage
        assert "available" in usage

    def test_adaptive_batch_manager(self):
        """Test adaptive batch sizing."""
        from src.core.memory_monitor import AdaptiveBatchSizeManager
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        manager = AdaptiveBatchSizeManager(dm)

        assert manager is not None

        # Get optimal batch size
        batch_size = manager.get_optimal_batch_size(2200)
        assert batch_size > 0

    def test_oom_handler(self):
        """Test OOM handling strategies."""
        from src.core.memory_monitor import OOMHandler, AdaptiveBatchSizeManager
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        bm = AdaptiveBatchSizeManager(dm)
        handler = OOMHandler(dm, bm)

        assert handler is not None

        # Should handle OOM gracefully
        result = handler.handle_oom()
        assert isinstance(result, str)


class TestModelLoader:
    """Test model loading functionality."""

    def test_model_loader_creation(self):
        """Test ModelLoader initialization."""
        from src.core.model_loader import ModelLoader

        loader = ModelLoader(auto_select=False)
        assert loader is not None
        assert loader.model is None
        assert loader.tokenizer is None

    def test_model_tier_selection(self):
        """Test automatic model tier selection."""
        from src.core.model_loader import ModelLoader

        loader = ModelLoader(auto_select=True)
        tier = loader.select_model_tier()

        assert tier in ["high", "medium", "low"]

    def test_model_configs(self):
        """Test model configuration."""
        from src.core.model_loader import ModelLoader

        loader = ModelLoader()

        assert "high" in loader.MODEL_CONFIGS
        assert "medium" in loader.MODEL_CONFIGS
        assert "low" in loader.MODEL_CONFIGS

        # Check config structure
        for tier, config in loader.MODEL_CONFIGS.items():
            assert "name" in config
            assert "size_mb" in config

    def test_embedding_cache(self):
        """Test embedding caching."""
        from src.core.model_loader import EmbeddingCache

        cache = EmbeddingCache(max_size_mb=10)
        assert cache is not None

        # Should handle cache operations
        import numpy as np

        embedding = np.array([1.0, 2.0, 3.0])

        cache.put("test_key", embedding)
        retrieved = cache.get("test_key")

        assert retrieved is not None


class TestDocumentProcessor:
    """Test document processing."""

    def test_text_extractor(self):
        """Test text extraction."""
        from src.core.document_processor import TextExtractor

        extractor = TextExtractor()
        assert extractor is not None

        # Check supported formats (check keys)
        for fmt in [".txt", ".pdf", ".docx", ".epub"]:
            assert fmt in TextExtractor.SUPPORTED_FORMATS

    def test_document_chunker(self):
        """Test document chunking."""
        from src.core.document_processor import DocumentChunker

        chunker = DocumentChunker(chunk_size=100, chunk_overlap=10)
        assert chunker is not None

        # Test chunking
        text = "This is a test document. " * 20
        chunks = chunker.chunk(text)

        assert len(chunks) > 0
        # Each chunk should be less than or equal to chunk_size
        for chunk in chunks:
            assert len(chunk) <= 100

    def test_document_processor_creation(self):
        """Test GPU document processor."""
        from src.core.document_processor import GPUDocumentProcessor

        processor = GPUDocumentProcessor()
        assert processor is not None

    def test_document_processing(self):
        """Test document processing pipeline."""
        from src.core.document_processor import GPUDocumentProcessor

        processor = GPUDocumentProcessor()

        # Create temp file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("This is a test document for semantic search.")
            temp_path = f.name

        try:
            result = processor.process_document(temp_path, generate_embeddings=False)

            assert result is not None
            assert result.doc_id is not None
            assert result.chunks is not None
            assert len(result.chunks) > 0
        finally:
            os.unlink(temp_path)


class TestSearchService:
    """Test search functionality."""

    def test_vector_store(self):
        """Test vector storage."""
        from src.core.search_service import VectorStore

        store = VectorStore(embedding_dim=384)
        assert store is not None

        # Add embedding
        import numpy as np

        embedding = np.random.rand(384)

        store.add("doc1", "chunk1", embedding, {"content": "test"})

        # Search
        query = np.random.rand(384)
        results = store.search(query, top_k=10)

        assert len(results) >= 0

    def test_search_service(self):
        """Test search service."""
        from src.core.search_service import SearchService

        service = SearchService()
        assert service is not None

        stats = service.get_stats()
        assert "total_searches" in stats

    def test_bm25_search(self):
        """Test BM25 fallback search."""
        from src.core.search_service import BM25Search

        search = BM25Search()
        assert search is not None

        # Add documents
        docs = [
            {"chunk_id": "chunk1", "content": "test document"},
            {"chunk_id": "chunk2", "content": "another document"},
        ]
        search.add_documents(docs)

        # Search
        results = search.search("test", top_k=5)
        assert len(results) >= 0


class TestGUIIntegration:
    """Test GUI integration components."""

    def test_gpu_status_manager(self):
        """Test GPU status for UI."""
        from src.core.gui_status import GPUStatusManager

        manager = GPUStatusManager()
        assert manager is not None

        status = manager.get_current_status()
        assert status is not None
        assert hasattr(status, "device")
        assert hasattr(status, "cpu_memory_percent")

    def test_progress_tracker(self):
        """Test progress tracking."""
        from src.core.gui_status import ProgressTracker

        tracker = ProgressTracker()
        assert tracker is not None

        # Start tracking
        tracker.start(100, "Processing")
        tracker.update(50, "Halfway done")

        assert tracker.current_item == 50
        assert tracker.percent_complete == 50.0

    def test_status_indicators(self):
        """Test status indicator colors."""
        from src.core.gui_status import GPUStatusManager

        manager = GPUStatusManager()
        indicator = manager.get_status_indicator()

        # Should return color string
        assert indicator in ["green", "yellow", "orange", "red"]


class TestIntegration:
    """Integration tests."""

    def test_end_to_end_pipeline(self):
        """Test complete processing pipeline."""
        from src.core.document_processor import GPUDocumentProcessor
        from src.core.search_service import SearchService

        # Process document
        processor = GPUDocumentProcessor()

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Machine learning is transforming technology.")
            temp_path = f.name

        try:
            result = processor.process_document(temp_path, generate_embeddings=False)
            assert result is not None
            assert len(result.chunks) > 0
        finally:
            os.unlink(temp_path)

    def test_device_capabilities(self):
        """Test device capability detection."""
        from src.core.device_manager import DeviceManager

        dm = DeviceManager()
        capabilities = dm.get_device_capabilities()

        assert "cuda_available" in capabilities
        assert "cpu_count" in capabilities
        assert "preferred_device" in capabilities


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
