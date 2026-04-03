# Umberto - GPU-Accelerated Semantic Document Search

![Icon](ic_launcher.png) 

A local desktop application for semantic search over multilingual documents using GPU-accelerated vector embeddings and cosine similarity.

## Features

- **GPU-Accelerated**: NVIDIA CUDA support with automatic CPU fallback
- **Adaptive Batching**: Dynamic batch sizing based on memory availability
- **Mixed Precision**: AMP support for 2-4x memory savings
- **Local Processing**: 100% local - no cloud dependencies
- **Multilingual**: Polish and English document support
- **Multi-Format**: PDF, DOCX, EPUB, TXT, Markdown, HTML support
- **Semantic Search**: State-of-the-art embeddings with BAAI/bge-m3
- **Smart Chunking**: Configurable document chunking with overlap
- **Memory-Aware**: OOM handling with graceful degradation
- **Real-time Monitoring**: GPU memory and processing status
- **CLI Interface**: Command-line indexing for automation
- **Durable Indexing**: Checkpoint-based indexing with resume support
- **Smart Sync**: Only index new files with `--new-only` flag

## Requirements

### Hardware
- **Python**: 3.10+
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: Optional - CUDA 12.1 capable (4GB+ VRAM for best performance)
- **Storage**: 10GB minimum, 20GB recommended

### Software
- PyTorch 2.0+ with CUDA support (optional)
- Streamlit for web GUI

## Quick Start

### 1. Clone and Setup
```bash
git clone https://github.com/umberto/umberto.git
cd umberto
python -m venv .venv
.venv\Scripts\activate  # Windows
# or: source .venv/bin/activate  # Linux/macOS
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt

# For GPU support (CUDA 12.1), also install:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Start Qdrant (Required)

Qdrant runs in Docker and stores the vector database.

```bash
# Start Qdrant container
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

Or use the provided script:
```bash
# Windows
start_qdrant_docker.bat
```

### 4. Run the Application

**Running the Search Service (Console):**
```bash
# Set PYTHONPATH to src directory
set PYTHONPATH=%CD%/src

# Run a search example
python -c "
import sys
sys.path.insert(0, 'src')
from src.services.index_service import UnifiedIndexService
from src.core.model_loader import ModelLoader

# Initialize
loader = ModelLoader(tier='low')  # Uses all-MiniLM-L6-v2
index = UnifiedIndexService()

# Search
results = index.search('your query here', top_k=5)
for r in results:
    print(f'{r.final_score:.3f}: {r.title}')
"
```

**Run Tests to Verify Installation:**
```bash
# Activate venv
.venv\Scripts\activate

# Run all tests
python -m pytest tests/ -v
```

## Web UI (Streamlit)

```bash
# Install Streamlit
pip install streamlit

# Run the web interface
streamlit run src/gui/streamlit_app.py
```

Features:
- Collection management (create, switch, delete)
- Semantic, keyword, and hybrid search
- Document preview and export
- Stats display in sidebar

## CLI Usage

The command-line interface provides efficient indexing without the GUI.

```bash
# Index all documents from a directory
python -m src.cli.commands index --input-dir "C:\Users\ADMIN\Zotero\storage"

# Index only NEW files (smart sync - skips already indexed files)
python -m src.cli.commands index --input-dir "C:\Users\ADMIN\Zotero\storage" --new-only

# Resume from checkpoint if interrupted
python -m src.cli.commands index --input-dir "C:\Users\ADMIN\Zotero\storage" --new-only --resume

# Rebuild keyword search index from existing Qdrant data (no re-embedding)
python -m src.cli.commands rebuild-keyword

# Remove duplicate chunks by file path
python -m src.cli.commands deduplicate

# Check index health
python -m src.cli.commands health

# Manage checkpoints
python -m src.cli.commands checkpoint        # Show checkpoint info
python -m src.cli.commands checkpoint --clear  # Clear all checkpoints
```

### CLI Options

| Option | Description |
|--------|-------------|
| `--input-dir` | Directory containing documents to index |
| `--new-only` | Only index files not already in the index |
| `--resume` | Resume from existing checkpoint |
| `--clear-checkpoints` | Clear checkpoints before starting |
| `--docker` | Connect to Qdrant in Docker (default) |
| `--local` | Use local file storage instead of Docker |
| `--batch-size` | Documents per batch (default: 50) |
| `--commit-every` | Commit after N documents (default: 50) |
| `--commit-every-seconds` | Commit after N seconds (default: 60) |
| `--sync-tantivy` | Sync Tantivy after indexing (default) |
| `--no-sync-tantivy` | Disable Tantivy sync after indexing |
| `--verbose` | Enable verbose logging |

## GUI Usage

**Recommended:** Use the Streamlit Web UI - see "Web UI (Streamlit)" section above.

```python
from src.core.gui_status import GPUStatusManager, ProgressTracker

# Check GPU status
gpu_status = GPUStatusManager()
print(f"GPU: {gpu_status.get_status()}")
```

## API Usage

### Python API

```python
from src.core.document_processor import GPUDocumentProcessor
from src.services.index_service import UnifiedIndexService
from src.core.model_loader import ModelLoader

# Initialize components
model_loader = ModelLoader()
processor = GPUDocumentProcessor(model_loader=model_loader)
index_service = UnifiedIndexService()

# Index a document
result = processor.process_document("document.pdf", generate_embeddings=True)
index_service.index_document(result)

# Search
results = index_service.search("your query", top_k=10)
for r in results:
    print(f"Score: {r.final_score:.3f} | {r.title}")
```

### Core Components

#### Document Processor
```python
from src.core.document_processor import GPUDocumentProcessor, TextExtractor, DocumentChunker

# Direct text extraction
extractor = TextExtractor()
text = extractor.extract("document.pdf")

# Custom chunking
chunker = DocumentChunker(chunk_size=512, chunk_overlap=50)
chunks = chunker.chunk(text)
```

#### Search Service
```python
from src.services.index_service import UnifiedIndexService

# Create search service
index_service = UnifiedIndexService()

# Add documents
index_service.index_document(doc)

# Search
results = index_service.search("query", top_k=10)

# Get statistics
stats = index_service.get_stats()
```

#### Model Loader
```python
from src.core.model_loader import ModelLoader

loader = ModelLoader(tier="high")  # high, medium, low
embeddings = loader.encode(["text to encode"], normalize_embeddings=True)
```

## Configuration

### Environment Variables
```bash
# Prefer GPU over CPU
UMBERTO_PREFER_GPU=1

# Enable AMP (mixed precision)
UMBERTO_AMP_ENABLED=1

# Initial batch size (GPU: 64, CPU: 8)
UMBERTO_BATCH_SIZE=64

# Model tier: high, medium, low
UMBERTO_MODEL_TIER=high
```

### Configuration File (`configs/default_config.json`)
```json
{
  "model": {
    "default_tier": "high",
    "supported_tiers": {
      "high": { "name": "BAAI/bge-m3", "size_mb": 2200, "min_vram_gb": 4 },
      "medium": { "name": "BAAI/bge-small-en-v1.5", "size_mb": 127, "min_vram_gb": 2 },
      "low": { "name": "all-MiniLM-L6-v2", "size_mb": 90, "min_vram_gb": 1 }
    }
  },
  "device": {
    "prefer_gpu": true,
    "auto_select": true,
    "amp_enabled": true
  },
  "processing": {
    "batch_sizes": { "gpu": 64, "cpu": 8 },
    "chunk_size": 512,
    "chunk_overlap": 50
  }
}
```

## Performance

### Model Tiers

| Tier | Model | Parameters | VRAM | Quality |
|------|-------|------------|------|---------|
| High | BAAI/bge-m3 | 568M | 4GB+ | Best |
| Medium | bge-small-en-v1.5 | 33M | 2GB+ | Good |
| Low | all-MiniLM-L6-v2 | 22M | 1GB+ | Fast |

### Expected Performance

| Operation | GPU (RTX 4060) | CPU (24 cores) |
|-----------|----------------|----------------|
| Model Load | 30-60s | 60-120s |
| Per-Document | 10-50ms | 50-200ms |
| Per-Query | <100ms | <500ms |
| 10K Docs Index | 2-5 min | 10-20 min |

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with GPU
python -m pytest tests/ -v --tb=short

# Generate coverage
coverage run -m pytest
coverage report -m
```

## Troubleshooting

### GPU Not Detected
```bash
# Check CUDA installation
nvidia-smi

# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# If False, reinstall PyTorch with CUDA:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Out of Memory (OOM)
```bash
# Reduce batch size
export UMBERTO_BATCH_SIZE=32

# Use smaller model tier
export UMBERTO_MODEL_TIER=medium

# Disable AMP
export UMBERTO_AMP_ENABLED=0
```

### Slow Performance
```bash
# Monitor GPU usage
nvidia-smi -l 1

# Enable AMP for memory savings
export UMBERTO_AMP_ENABLED=1
```

## Project Structure

```
umberto/
├── src/
│   ├── core/
│   │   ├── device_manager.py   # GPU/CPU detection
│   │   ├── memory_monitor.py   # Memory tracking
│   │   ├── model_loader.py     # Model loading
│   │   ├── document_processor.py
│   │   ├── search_service.py
│   │   └── gui_status.py       # GUI integration
│   ├── services/
│   │   ├── qdrant_manager.py   # Vector database
│   │   ├── keyword_search.py   # Tantivy-based disk keyword search (disk-backed, persistent, local fallback)
│   │   ├── document_extractor.py
│   │   └── index_service.py    # Unified indexing
│   └── gui/
│       └── ...
├── tests/
│   ├── test_core.py
│   └── test_services.py
├── configs/
│   └── default_config.json
├── requirements.txt
└── README.md
```

## License

MIT License - see LICENSE file.

## Acknowledgments

- [BAAI](https://www.baai.ac.cn/) for BGE embedding models
- [HuggingFace](https://huggingface.co/) for transformers library
- [PyTorch](https://pytorch.org/) for GPU acceleration
- [NVIDIA](https://nvidia.com/) for CUDA

---

**Umberto** - Local GPU-accelerated semantic search.
