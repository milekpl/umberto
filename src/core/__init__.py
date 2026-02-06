"""
Core Module - GPU-Optimized Semantic Search Components

This module provides GPU-accelerated components for semantic search:
- Device management (GPU/CPU detection)
- Memory monitoring
- Model loading with mixed precision
- Document processing
- Search services
"""

from .device_manager import (
    DeviceManager,
    GPUMemoryMonitor,
    MemoryAwareDeviceSelector,
    get_device_manager,
    get_memory_monitor,
)

from .memory_monitor import (
    MemoryMonitor,
    GPUMemoryMonitor as GPUPeriodicMonitor,
    CPUMemoryMonitor,
    AdaptiveBatchSizeManager,
    OOMHandler,
    get_gpu_memory_monitor,
    get_cpu_memory_monitor,
    get_batch_manager,
)

from .model_loader import (
    ModelLoader,
    MixedPrecisionManager,
    EmbeddingCache,
    get_model_loader,
    get_embedding_cache,
)

from .document_processor import (
    TextExtractor,
    DocumentChunker,
    GPUDocumentProcessor,
    ProcessedDocument,
    get_document_processor,
)

from .search_service import (
    VectorStore,
    SearchService,
    BM25Search,
    HybridSearch,
    SearchResult,
    SearchResponse,
    get_search_service,
    get_bm25_search,
)

from .gui_status import (
    GPUStatusManager,
    ProgressTracker,
    GPUStatus,
    SystemStatus,
    get_gpu_status_manager,
    get_progress_tracker,
)

__all__ = [
    # Device Management
    "DeviceManager",
    "GPUMemoryMonitor",
    "MemoryAwareDeviceSelector",
    "get_device_manager",
    "get_memory_monitor",
    # Memory Monitoring
    "MemoryMonitor",
    "GPUMemoryMonitor",
    "CPUMemoryMonitor",
    "AdaptiveBatchSizeManager",
    "OOMHandler",
    "get_gpu_memory_monitor",
    "get_cpu_memory_monitor",
    "get_batch_manager",
    # Model Loading
    "ModelLoader",
    "MixedPrecisionManager",
    "EmbeddingCache",
    "get_model_loader",
    "get_embedding_cache",
    # Document Processing
    "TextExtractor",
    "DocumentChunker",
    "GPUDocumentProcessor",
    "ProcessedDocument",
    "get_document_processor",
    # Search Services
    "VectorStore",
    "SearchService",
    "BM25Search",
    "HybridSearch",
    "SearchResult",
    "SearchResponse",
    "get_search_service",
    "get_bm25_search",
    # GUI Integration
    "GPUStatusManager",
    "ProgressTracker",
    "GPUStatus",
    "SystemStatus",
    "get_gpu_status_manager",
    "get_progress_tracker",
]
