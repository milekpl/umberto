# Umberto - Implementation Plan

## Overview

This document outlines the phased implementation plan for Umberto, a GPU-accelerated semantic search application. The implementation follows a modular approach, starting with core infrastructure and progressively adding features.

---

## Phase 1: Core Infrastructure (Weeks 1-2)

### 1.1 Project Setup
**Goal**: Establish project structure and development environment

**Tasks**:
- [x] Create project directory structure
- [x] Set up Python virtual environment
- [x] Configure git repository
- [x] Create initial configuration files
- [x] Set up logging infrastructure

**Deliverables**:
```
src/
├── core/
│   ├── __init__.py
│   ├── device_manager.py      # GPU/CPU detection
│   ├── memory_monitor.py      # Memory tracking
│   └── config.py             # Configuration loader
├── gui/
├── services/
└── models/
configs/
├── default_config.json
└── logging_config.json
tests/
├── unit/
└── integration/
```

### 1.2 Device Management
**Goal**: Implement GPU detection and management

**Implementation Details**:
```python
# device_manager.py
class DeviceManager:
    def __init__(self):
        self._detect_hardware()
        self._initialize_cuda()
        self._configure_memory()
    
    def _detect_hardware(self):
        # Detect GPU count and capabilities
        # Detect CPU count and memory
        # Determine optimal device
    
    def get_preferred_device(self) -> str:
        # Return 'cuda:0' or 'cpu'
    
    def get_memory_info(self) -> Dict:
        # Return GPU and CPU memory status
```

**Testing**:
- Unit tests for device detection
- Integration tests for memory info retrieval
- Verification on GPU and CPU-only systems

---

## Phase 2: Memory Management (Weeks 2-3)

### 2.1 Memory Monitoring System
**Goal**: Implement real-time memory monitoring with OOM detection

**Components**:
```
memory_monitor.py
├── MemoryMonitor (base class)
├── GPUMemoryMonitor (GPU-specific)
├── CPUMemoryMonitor (CPU-specific)
└── AdaptiveBatchSizeManager (dynamic sizing)
```

**Key Features**:
- Real-time memory usage tracking
- Memory pressure detection
- OOM prediction
- Automatic batch size adjustment

**Implementation**:
```python
class GPUMemoryMonitor:
    def __init__(self, update_interval=1.0):
        self.update_interval = update_interval
        self.memory_history = deque(maxlen=100)
        self.utilization_history = deque(maxlen=100)
    
    def get_current_usage(self) -> Dict[str, GPUInfo]:
        # Return current memory status for all GPUs
    
    def predict_oom(self, additional_memory_gb: float) -> bool:
        # Predict if allocation will cause OOM
```

### 2.2 Adaptive Batching
**Goal**: Dynamically adjust batch sizes based on available memory

**Strategy**:
1. Start with optimal batch size for hardware
2. Monitor memory pressure
3. Reduce batch size on high pressure
4. Clear GPU cache periodically
5. Fallback to CPU on critical pressure

---

## Phase 3: Model Loading (Weeks 3-4)

### 3.1 Embedding Model Integration
**Goal**: Implement GPU-optimized model loading

**Model Selection Strategy**:
| Tier | Model | Parameters | VRAM | Use Case |
|------|-------|------------|------|----------|
| High | BAAI/bge-m3 | 568M | 4GB+ | Best quality |
| Medium | bge-small-en-v1.5 | 33M | 2GB+ | Balanced |
| Low | all-MiniLM-L6-v2 | 22M | 1GB+ | Fast/Low memory |

**Implementation**:
```python
class ModelLoader:
    def __init__(self, device_manager=None):
        self.device_manager = device_manager
        self.current_model = None
        self.current_device = None
    
    def select_model(self) -> ModelConfig:
        # Auto-select based on available memory
        # Fallback through tiers if OOM
    
    def load_model(self, config: ModelConfig):
        # Load with GPU optimizations
        # Configure AMP if available
        # Set up quantization if needed
```

### 3.2 Mixed Precision (AMP)
**Goal**: Implement automatic mixed precision for GPU inference

**Benefits**:
- 2-4x memory reduction
- Faster inference on compatible hardware
- Automatic fallback to FP32

**Implementation**:
```python
class AMPManager:
    def __init__(self, enabled=True, dtype=torch.float16):
        self.enabled = enabled and torch.cuda.is_available()
        self.dtype = dtype
        self.scaler = torch.cuda.amp.GradScaler() if enabled else None
    
    def context(self):
        return torch.cuda.amp.autocast() if self.enabled else torch.no_grad()
```

---

## Phase 4: Document Processing (Weeks 4-5)

### 4.1 Text Extraction
**Goal**: Implement multi-format document text extraction

**Supported Formats**:
| Format | Library | Status |
|--------|---------|--------|
| .txt | Built-in | ✅ Complete |
| .pdf | pypdf | ✅ Complete |
| .docx | python-docx | ✅ Complete |
| .odt | Built-in | ✅ Complete |
| .epub | ebooklib | ✅ Complete |
| .djvu | External tool | ⏳ Future |

**Implementation**:
```python
class TextExtractor:
    SUPPORTED_FORMATS = {
        '.txt': 'text',
        '.pdf': 'pdf',
        '.docx': 'docx',
        # ...
    }
    
    def extract(self, file_path: str) -> str:
        # Detect format
        # Select extractor
        # Extract text
        # Return cleaned text
```

### 4.2 Document Chunking
**Goal**: Implement smart document chunking with overlap

**Parameters**:
```python
DEFAULT_CHUNK_SIZE = 512      # tokens
DEFAULT_CHUNK_OVERLAP = 50    # tokens
SEPARATORS = ['\n\n', '\n', '. ', '! ', '? ', '; ', ',']
```

**Algorithm**:
1. Split text by separators (in priority order)
2. Accumulate chunks up to chunk_size
3. Add overlap from previous chunk
4. Repeat until end of document

---

## Phase 5: Search Service (Weeks 5-6)

### 5.1 Vector Store
**Goal**: Implement in-memory vector storage with GPU support

**Features**:
- In-memory storage with optional GPU tensors
- Cosine similarity search
- LRU cache for embeddings
- Batch operations

**Implementation**:
```python
class VectorStore:
    def __init__(self, embedding_dim=1024):
        self.vectors: Dict[str, np.ndarray] = {}
        self.metadata: Dict[str, Dict] = {}
        self._gpu_vectors: Dict[str, torch.Tensor] = {}
    
    def add(self, doc_id: str, chunk_id: str, embedding: np.ndarray):
        # Store embedding
        # Store metadata
    
    def search(self, query_embedding: np.ndarray, top_k=10):
        # Calculate similarities
        # Return top-k results
```

### 5.2 Search Service
**Goal**: Implement semantic search with caching

**Components**:
- Query embedding generation
- Vector similarity search
- Result ranking
- Query caching (LRU)
- Hybrid search (semantic + keyword)

**Performance Targets**:
- Query time: <100ms for 10K documents
- Cache hit rate: >50% for typical queries
- Memory: 1GB for 10K embeddings

---

## Phase 6: Integration & API (Weeks 6-7)

### 6.1 Core API
**Goal**: Provide clean API for all operations

**API Design**:
```python
class Umberto:
    def __init__(self, config: Config):
        self.device_manager = DeviceManager()
        self.model_loader = ModelLoader(self.device_manager)
        self.processor = DocumentProcessor(self.model_loader)
        self.search_service = SearchService(self.model_loader)
    
    def index_documents(self, paths: List[str], progress=None):
        # Process and index documents
    
    def search(self, query: str, top_k=10) -> SearchResponse:
        # Search and return results
    
    def get_status(self) -> SystemStatus:
        # Return current system status
```

### 6.2 Configuration System
**Goal**: Support multiple configuration sources

**Priority** (highest to lowest):
1. Environment variables
2. CLI arguments
3. User config file
4. Default config

---

## Phase 7: GUI Implementation (Weeks 7-9)

### 7.1 Main Window
**Goal**: Create main application window

**Components**:
- Search bar with autocomplete
- Results panel with scroll
- Status bar (GPU memory, processing status)
- Settings dialog
- Document management panel

### 7.2 Real-time Status
**Goal**: Display GPU memory and processing status

**Status Indicators**:
- GPU memory usage bar
- Processing progress
- Batch size indicator
- Device indicator (GPU/CPU)
- Warning icons for memory pressure

### 7.3 Progress Tracking
**Goal**: Show processing progress for large operations

**Features**:
- Document indexing progress
- Chunk embedding progress
- Overall processing ETA
- Cancelable operations

---

## Phase 8: Testing & Optimization (Weeks 9-10)

### 8.1 Test Suite
**Goal**: Comprehensive test coverage

**Test Categories**:
| Category | Coverage Target | Tools |
|----------|----------------|-------|
| Unit Tests | 80% | pytest |
| Integration Tests | 70% | pytest + fixtures |
| Performance Tests | Baseline | custom benchmarks |
| GUI Tests | 50% | pytest-qt |

### 8.2 Performance Optimization
**Goal**: Optimize for production use

**Optimizations**:
1. Model quantization (4-bit/8-bit)
2. Batch size tuning
3. Cache warming
4. Memory pool management
5. Parallel processing where possible

### 8.3 Error Handling
**Goal**: Robust error recovery

**Strategies**:
- Graceful GPU → CPU fallback
- OOM recovery with batch reduction
- Model tier fallback (High → Medium → Low)
- Comprehensive logging
- User-friendly error messages

---

## Phase 9: Documentation & Polish (Weeks 10-11)

### 9.1 Documentation
**Goal**: Complete user and developer documentation

**Documents**:
- [x] README.md - Quick start guide
- [x] docs/SPECIFICATION.md - Technical specification
- [ ] docs/API.md - API reference
- [ ] docs/DEVELOPMENT.md - Developer guide
- [ ] docs/CONFIGURATION.md - Configuration options

### 9.2 Example Files
**Goal**: Create example documents and usage patterns

**Examples**:
- Basic search example
- Batch indexing example
- Custom chunking configuration
- Performance tuning example

---

## Phase 10: Deployment (Week 11-12)

### 10.1 Package Distribution
**Goal**: Create installable packages

**Targets**:
- Windows (MSI installer)
- macOS (DMG package)
- Linux (Deb/RPM packages)
- PyPI distribution

### 10.2 Environment Setup
**Goal**: Easy installation for users

**Setup Script Features**:
- Dependency installation
- Model download
- Configuration setup
- Verification tests

---

## Dependencies & Prerequisites

### System Requirements
| Component | Minimum | Recommended |
|-----------|---------|-------------|
| Python | 3.8+ | 3.10+ |
| RAM | 8GB | 16GB+ |
| VRAM | 2GB (optional) | 4GB+ |
| Storage | 10GB | 20GB+ |
| GPU (optional) | CUDA 7.0+ | CUDA 8.0+ |

### Python Dependencies
```
torch>=2.0.0
transformers>=4.30.0
numpy>=1.24.0
psutil>=5.9.0
pypdf>=3.0.0
python-docx>=1.0.0
ebooklib>=0.18.0
scikit-learn>=1.0.0
```

---

## Milestone Timeline

```
Week 1: Project Setup + Device Management
Week 2: Memory Monitoring + Adaptive Batching
Week 3: Model Loading + AMP
Week 4: Document Processing + Text Extraction
Week 5: Vector Store + Basic Search
Week 6: Search Service + Caching + Hybrid Search
Week 7: Core API + Configuration System
Week 8: GUI Main Window + Status Display
Week 9: Progress Tracking + Polish
Week 10: Testing + Performance Optimization
Week 11: Documentation + Examples
Week 12: Packaging + Distribution
```

---

## Risk Assessment

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| GPU OOM errors | Medium | High | Tiered models, CPU fallback |
| Library compatibility | Low | Medium | Version pinning, testing |
| Performance issues | Medium | Medium | Profiling, optimization |
| Memory leaks | Low | High | Monitoring, cleanup |
| User experience issues | Medium | Medium | Testing, feedback |

---

## Success Criteria

### Functional Requirements
- [ ] Document indexing works for all supported formats
- [ ] Semantic search returns relevant results
- [ ] GPU acceleration improves performance
- [ ] Graceful degradation on limited hardware

### Performance Requirements
- [ ] Query time < 100ms for 10K documents
- [ ] Index time < 5 min for 10K documents
- [ ] Memory usage within hardware limits
- [ ] GPU memory < 4GB for BAAI/bge-m3

### Quality Requirements
- [ ] 80% unit test coverage
- [ ] Complete documentation
- [ ] No critical bugs
- [ ] Cross-platform compatibility

---

## Appendix A: File Structure

```
umberto/
├── src/
│   └── umberto/
│       ├── __init__.py
│       ├── main.py                 # Entry point
│       ├── config.py               # Configuration
│       ├── api.py                  # Public API
│       ├── core/                   # Core modules
│       │   ├── __init__.py
│       │   ├── device_manager.py   # GPU/CPU detection
│       │   ├── memory_monitor.py   # Memory tracking
│       │   ├── model_loader.py     # Model loading
│       │   ├── document_processor.py
│       │   ├── search_service.py
│       │   └── gui_status.py      # GUI integration
│       ├── gui/                    # GUI components
│       │   ├── __init__.py
│       │   ├── main_window.py
│       │   ├── search_widget.py
│       │   ├── results_widget.py
│       │   ├── status_bar.py
│       │   └── settings_dialog.py
│       └── models/                 # Data models
│           ├── __init__.py
│           ├── document.py
│           ├── search_result.py
│           └── config.py
├── configs/
│   ├── default_config.json
│   └── gpu_config.json
├── tests/
│   ├── unit/
│   ├── integration/
│   └── performance/
├── docs/
│   ├── README.md
│   ├── SPECIFICATION.md
│   ├── IMPLEMENTATION_PLAN.md
│   ├── API.md
│   └── DEVELOPMENT.md
├── scripts/
│   ├── setup_local_environment.sh
│   └── verify_gpu.py
├── requirements.txt
├── setup.py
└── README.md
```

---

## Appendix B: Configuration Reference

### GPU Configuration (`configs/gpu_config.json`)

```json
{
  "gpu_settings": {
    "enabled": true,
    "auto_detect": true,
    "prefer_gpu": true,
    "amp": {
      "enabled": true,
      "dtype": "float16"
    },
    "quantization": {
      "enabled": false,
      "bits": 8
    },
    "batching": {
      "initial_batch_size": 64,
      "min_batch_size": 1,
      "max_batch_size": 128
    }
  },
  "fallback_chain": [
    {"tier": "high", "model": "BAAI/bge-m3", "min_vram_gb": 4},
    {"tier": "medium", "model": "BAAI/bge-small-en-v1.5", "min_vram_gb": 2},
    {"tier": "low", "model": "all-MiniLM-L6-v2", "min_vram_gb": 1},
    {"tier": "cpu", "model": "all-MiniLM-L6-v2", "min_vram_gb": 0}
  ]
}
```

---

*Document Version: 1.0*
*Last Updated: 2024-02-04*
*Project: Umberto Semantic Search*
