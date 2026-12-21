# Umberto - GPU-Accelerated Semantic Document Search

![Icon](ic_launcher.png)

A local document search application with dual-index architecture: vector embeddings (GPU-accelerated) + BM25 keyword search for hybrid retrieval.

## Features

- **Hybrid Search**: Semantic (vector) + BM25 keyword fusion with configurable weights
- **GPU-Accelerated**: NVIDIA CUDA support with automatic CPU fallback
- **Cross-Lingual**: English, Polish, and 50+ languages (multilingual-e5-small; swappable)
- **Multi-Format**: PDF, DOCX, DOCM, EPUB, ODT, ODS, ODP, DJVU, TXT, MD, RST, HTML
- **OCR for Scans**: scanned PDFs/DJVUs are OCR'd automatically with a local engine (Pleias) — no cloud
- **Duplicate-Aware**: identical copies across your library are detected and reportable (`dupes`)
- **Persistent Storage**: Qdrant vector DB + Tantivy full-text index on disk
- **Durable Indexing**: Checkpoint-based batch indexing with resume
- **Agent-Friendly CLI**: JSON output for AI agent integration
- **MCP Server**: Model Context Protocol tools for Claude Desktop, Cursor, and other AI agents
- **Web UI**: Streamlit-based GUI for visual search and collection management
- **Local Processing**: 100% local - no cloud dependencies
- **Memory-Aware**: Adaptive batch sizing and OOM recovery

## Requirements

### Hardware
- **Python**: 3.10+
- **RAM**: 8GB min, 16GB recommended
- **GPU**: Optional - CUDA 12.1 capable (4GB+ VRAM for best quality)
- **Storage**: 10GB min, 20GB recommended

### Software
- **Docker**: Qdrant vector database
- PyTorch 2.0+ with CUDA (optional, for GPU)
- Streamlit (optional, for Web UI)

## Quick Start

### 1. Clone and Setup
```bash
git clone <your-umberto-repo-url>
cd umberto
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/macOS
```

Or use the full installer (sets up Python, venv, Docker/Qdrant, worker service, and startup task):
```bash
# Windows (PowerShell)
scripts\install\install_windows.ps1
# Linux / macOS
bash scripts/install/install_linux.sh
bash scripts/install/install_macos.sh
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt        # runtime
# pip install -r requirements-dev.txt  # + testing/linting (for development)

# For GPU support (CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. Start Qdrant (Required)

Choose one:

```bash
# Option A: Qdrant only (docker run — lightweight, 1 container)
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
  -v qdrant_storage:/qdrant/storage qdrant/qdrant:v1.16.3

# Option B: All services via Docker Compose
# (Qdrant + worker + Streamlit UI + MCP HTTP server on 127.0.0.1:8765)
docker compose up -d
```

Windows users can double-click `start_qdrant_docker.bat` (runs option B).

### 4. Index Documents
```bash
python -m src.cli.commands index --input-dir "C:\path\to\papers" --new-only
```

### 5. Search
```bash
python -m src.cli.commands search "machine learning" --json
```

### 6. Check Health
```bash
python -m src.cli.commands doctor   # python/imports/data dir/qdrant/worker diagnostics
python -m src.cli.commands status   # worker + pending jobs
```

### 7. Run Tests
```bash
python -m pytest tests/ -v
```

## CLI Reference

### Indexing Commands

```bash
# Index all documents from a directory
python -m src.cli.commands index --input-dir "C:\path\to\docs"

# Index only new files (skips already-indexed)
python -m src.cli.commands index --input-dir "C:\path\to\docs" --new-only

# Resume from interrupted checkpoint
python -m src.cli.commands index --input-dir "C:\path\to\docs" --new-only --resume

# Rebuild keyword index from Qdrant (no re-embedding)
python -m src.cli.commands rebuild-keyword

# Remove duplicate chunks
python -m src.cli.commands deduplicate

# Remove pointers to files that no longer exist on disk
python -m src.cli.commands prune

# Clear durable indexing checkpoints
python -m src.cli.commands checkpoint --clear

# Index a peer-review corpus (directory-per-article with metadata.json)
python -m src.cli.commands index-corpus --corpus-dir "C:\path\to\corpus"

# Health check
python -m src.cli.commands health
```

| Index Option | Description |
|--------------|-------------|
| `--input-dir` | Directory with documents to index |
| `--collection` | Collection name (default: umberto) |
| `--new-only` | Skip already-indexed files (smart sync) |
| `--resume` | Resume from interrupted checkpoint |
| `--clear-checkpoints` | Clear checkpoints before starting |
| `--batch-size` | Documents per batch (default: 50) |
| `--commit-every` | Checkpoint every N docs (default: 50) |
| `--commit-every-seconds` | Checkpoint every N secs (default: 60) |
| `--prune` | Remove chunks for files no longer on disk (no indexing) |
| `--sync-tantivy` / `--no-sync-tantivy` | Full Tantivy resync after indexing (off by default) |
| `--verbose` | Enable verbose logging |

### Background Worker / Services

Umberto includes a background indexing worker that picks up jobs from a file-based queue, processing one at a time.

**Windows Service** (recommended) or **Linux systemd** / **macOS launchd**:
use the full installer for your platform, which sets up the worker service for you:
```bash
scripts\install\install_windows.ps1
bash scripts/install/install_linux.sh
bash scripts/install/install_macos.sh
```

**All platforms** — the worker is also auto-started as a detached subprocess when the GUI submits an indexing job. No manual setup needed for basic use.

Inspect and manage everything with the management CLI:
```bash
python src/cli/commands.py doctor        # installation & runtime health checks
python src/cli/commands.py status        # worker state + pending jobs
python src/cli/commands.py collections   # collections with doc/chunk counts
python src/cli/commands.py backup        # portable JSON backup of all collections
python src/cli/commands.py restore --backup-dir <dir> --collection <name>
python src/cli/commands.py logs --lines 100
```

Worker state is communicated via JSON files in the data directory:
- `indexing_jobs.json` — job queue
- `worker_status.json` — live progress
- `.worker.lock` — PID lock (single-instance guarantee)

### Search & Retrieval Commands (Agent-Facing)

All commands support `--json` for machine-parseable output.

```bash
# Hybrid search (semantic + BM25)
python -m src.cli.commands search "quantum computing" --top-k 10

# Fast keyword-only search (no embedding model loaded)
python -m src.cli.commands search -k "machine learning" --json

# List indexed documents
python -m src.cli.commands list --json

# Get full text by document ID
python -m src.cli.commands doc-get --doc-id doc_abc123 --json

# Get original file path by document ID
python -m src.cli.commands doc-pull --doc-id doc_abc123 --json

# Report duplicate documents (identical extracted text across copies)
python -m src.cli.commands dupes --json
```

| Search Option | Description |
|---------------|-------------|
| `--keyword-only`, `-k` | BM25 only (fast, skips embedding model) |
| `--mode {hybrid,semantic,keyword}` | Search mode (default: hybrid) |
| `--top-k N` | Max results (default: 10) |
| `--offset N` | Pagination offset |
| `--filter '{"journal_abbrev": "sensors"}'` | JSON metadata filter (doi, journal, authors, year…) |
| `--json` | JSON output for agents |
| `--collection NAME` | Collection to search (default: umberto) |

### Text Extraction (OCR-capable)

Extract plain text from any supported document. Scanned PDFs/DJVUs are OCR'd
automatically (same detection the indexer uses). Output defaults to
`<stem>.txt` next to the input file (UTF-8).

```bash
# Extract text from a PDF (scans are OCR'd automatically)
python -m src.cli.commands extract "path/to/book.pdf"

# Custom output path + higher OCR resolution
python -m src.cli.commands extract "path/to/scan.pdf" -o out.txt --dpi 300

# Machine-readable summary for agents
python -m src.cli.commands extract "path/to/doc.docx" --json

# Always OCR / never fall back to OCR
python -m src.cli.commands extract "path/to/scan.pdf" --force-ocr
python -m src.cli.commands extract "path/to/doc.pdf" --no-ocr
```

| Extraction Option | Description |
|---------------|-------------|
| `-o`, `--output PATH` | Output path (default: `<stem>.txt` next to the input) |
| `--force-ocr` | Skip the text layer and always OCR |
| `--no-ocr` | Never fall back to OCR |
| `--dpi N` | OCR render resolution (default: 200) |
| `--max-pages N` | Maximum pages to OCR (default: 600) |
| `--json` | JSON summary for agents |

Supported inputs: PDF, DOCX, DOCM, EPUB, ODT, ODS, ODP, DJVU, TXT, MD, RST, HTML.
OCR runs the Pleias engine locally — a 280-page scan takes roughly 2–3 minutes.

### WSL2 Wrapper

From WSL2, use the `./umberto` script (converts paths and invokes Windows Python):

```bash
./umberto search "quantum computing" --json
./umberto list --json
./umberto doc-get --doc-id doc_abc123
./umberto extract "path/to/scan.pdf"
```

## Web UI (Streamlit)

```bash
streamlit run src/gui/streamlit_app.py
```

Features:
- Collection management (create, rename, delete, set active)
- Semantic, keyword, and hybrid search with pagination
- Document preview and file opening
- Worker status monitoring sidebar
- First-run setup wizard

## MCP Server (Model Context Protocol)

Umberto exposes its search and retrieval capabilities as MCP tools, allowing AI agents (Claude Desktop, Cursor, etc.) to search your indexed documents.

### Available Tools

| Tool | Description |
|------|-------------|
| `list_collections` | List all document collections |
| `get_stats` | Get index statistics (chunks, documents, Qdrant points) |
| `list_documents` | List indexed documents with optional title filter |
| `search` | Hybrid, semantic, or keyword search with filters and pagination |
| `get_document` | Get full document text by doc_id |
| `get_file_path` | Get original file path for a document |
| `get_context` | Get surrounding chunks for expanded context |

### Running the MCP Server

```bash
# Via the CLI (recommended — handles a missing 'mcp' package gracefully)
umberto mcp
umberto mcp --http --port 8765

# Or directly via Python
# Stdio transport (default — for Claude Desktop, Cursor)
python -m src.mcp.server

# HTTP transport (persistent server — recommended for Claude/agents)
python -m src.mcp.server --http --port 8765
```

> **Note:** the MCP server runs in read-only mode (search/list/retrieve only —
> it never indexes), and keeps a single service per collection for the
> server's lifetime, so switching from metadata tools to semantic/hybrid
> search does not pay a service-recreation cost. If the `mcp` Python package
> is not installed, launching prints a short actionable error (wrapper path /
> `pip install mcp`) instead of an ImportError traceback.
>
> The **HTTP transport runs a persistent server**: it binds the port
> immediately and pre-builds services in a background warm-up thread, so AI
> clients connect in well under a second instead of waiting for the embedding
> model to load (which can exceed a client's connect timeout). For Claude
> Code / Claude Desktop, prefer HTTP (`umberto mcp --http --port 8765`).

### Claude Desktop Configuration

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "umberto": {
      "command": "python",
      "args": ["-m", "src.mcp.server"],
      "cwd": "/path/to/umberto"
    }
  }
}
```

### WSL2 Agent on Windows Host

If the calling agent runs in WSL2 but Umberto runs on the Windows host, the MCP server auto-detects WSL2 and translates Windows file paths transparently — `as_file`/`read_file` work out of the box.

```json
{
  "mcpServers": {
    "umberto": {
      "command": "python",
      "args": ["-m", "src.mcp.server"],
      "cwd": "D:\\path\\to\\umberto"
    }
  }
}
```

### Search Modes

| Mode | Description |
|------|-------------|
| `hybrid` | Combined semantic + keyword (default, recommended) |
| `semantic` | Vector similarity search only |
| `keyword` | Full-text BM25 search only (fast, no embedding model) |

### Search Content Levels

| Level | Description |
|-------|-------------|
| `snippet` | Best matching chunk (default) |
| `full_text` | Reconstructed full document text |
| `metadata_only` | Metadata fields only, no text |

## Python API

### Index and Search
```python
from src.services.index_service import UnifiedIndexService

index = UnifiedIndexService()

# Index a document by file path
result = index.index_document("/path/to/paper.pdf")

# Index multiple documents (batch)
results = index.index_documents(["/path/to/doc1.pdf", "/path/to/doc2.pdf"])

# Hybrid search
results = index.search("my query", top_k=10)
for r in results:
    print(f"[{r.rank}] {r.title} ({r.source}, score={r.final_score:.3f})")
```

### Custom Configuration
```python
from src.services.index_service import IndexConfig

config = IndexConfig(
    collection_name="my_papers",
    embedding_model="BAAI/bge-m3",
    qdrant_connection_mode="docker",
    semantic_weight=0.7,
    keyword_weight=0.3,
)
index = UnifiedIndexService(config)
```

## Configuration

### Data Directory
Resolution order:
1. `UMBERTO_DATA_DIR` env var
2. `settings.json` "data_dir" key (set via GUI)
3. `platformdirs` default (`%APPDATA%/Umberto` on Windows)

### Qdrant Connection
Resolution order:
1. `QDRANT_URL` env var
2. `settings.json` "qdrant_url" key
3. `http://127.0.0.1:6333` (default)

### Extraction / OCR Tuning
- `UMBERTO_EXTRACT_WORKERS` — size of the parallel extraction pool (default: 8).
  Lower it (e.g. `4`) on memory-constrained machines: each worker can hold a
  large scan in memory while OCR runs.
- `UMBERTO_OCR_MODEL_DIR` — override the directory holding the Pleias-OCR model
  bundle (~137 MB of ONNX weights); resolved from the model cache by default.

### Settings File
OS config dir (roaming on Windows): `%APPDATA%/Umberto/settings.json`

```json
{
  "data_dir": "D:\\custom\\umberto",
  "qdrant_url": "http://127.0.0.1:6333"
}
```

### Default Embedding Model
`intfloat/multilingual-e5-small` (384 dims, multilingual) — chosen by an
internal embedding bake-off (MRR 0.825 vs 0.188 for the previous MiniLM
default; see `docs/embedding_bakeoff_report.md`). E5's required
`query:`/`passage:` input prefixes are applied automatically.

Alternatives configurable via `IndexConfig.embedding_model`:
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d, 50+ languages, lightweight)
- `BAAI/bge-m3` (1024d, best quality, 4GB+ VRAM)
- `BAAI/bge-small-en-v1.5` (384d, fast, 2GB+ VRAM)
- `intfloat/multilingual-e5-large` (1024d, multilingual)
- `jinaai/jina-embeddings-v3` (1024d)

### Data Layout
```
$APP_DATA_DIR/
├── collections.json            # Collection registry
├── qdrant/                     # Qdrant vector storage
├── tantivy/{collection}/       # Tantivy full-text indices
├── .checkpoints/               # Indexing checkpoints
├── indexing_jobs.json          # Worker job queue
├── worker_status.json          # Live worker progress
├── .worker.lock                # Worker PID lock (single instance)
├── logs/                       # Error logs
└── settings.json               # User settings
```

## Architecture

```
           ┌──────────────────────────┐
           │ CLI / Agent / GUI / MCP  │
           └────────┬─────────────────┘
                    │
           ┌────────▼────────────┐
           │ UnifiedIndexService │
           └──┬─────────────┬────┘
              │             │
     ┌────────▼───┐  ┌─────▼────────┐
     │   Qdrant   │  │    Tantivy   │
     │   (Vec)    │  │   (BM25)     │
     └────────────┘  └──────────────┘
```

## Testing

```bash
# All tests (unit + integration)
pytest tests/ -v

# E2E tests (requires Docker Qdrant — use the test profile for isolation):
#   docker compose --profile test up -d qdrant-test
#   QDRANT_URL=http://127.0.0.1:16333 UMBERTO_E2E=1 pytest tests/ -m e2e
UMBERTO_E2E=1 pytest tests/ -v

# MCP server E2E tests only
UMBERTO_E2E=1 pytest tests/test_mcp_server.py -v

# Fast tests only (skip slow E2E)
pytest tests/ -m "not slow"

# Coverage
coverage run -m pytest
coverage report -m
```

## Troubleshooting

### GPU Not Detected
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### Qdrant Not Connecting
```bash
# Verify container is running
docker ps | findstr qdrant

# Check if Qdrant is listening on port 6333
curl http://127.0.0.1:6333/health
```

### Out of Memory
Use a smaller embedding model or reduce batch size via `IndexConfig.embedding_batch_size`.

On Windows, large OCR/indexing runs can instead hit commit exhaustion
(`WinError 1455`, "The paging file is too small") even with free RAM: free
up C: space or raise the pagefile so the commit limit can grow.

## FAQ

### Why Umberto?

Because [Eco](https://en.wikipedia.org/wiki/Umberto_Eco).

## Project Structure

```
umberto/
├── src/
│   ├── cli/
│   │   ├── commands.py          # Indexing CLI commands (+ subcommand registry)
│   │   ├── search_commands.py   # Search/retrieval CLI commands (agent-facing)
│   │   ├── manage_commands.py   # doctor/status/collections/backup/restore/logs
│   │   └── extract_commands.py  # extract: document → plain text (OCR fallback)
│   ├── services/
│   │   ├── index_service.py     # Unified indexing + search orchestrator
│   │   ├── qdrant_manager.py    # Qdrant vector DB
│   │   ├── keyword_search.py    # Tantivy BM25 full-text search
│   │   ├── document_extractor.py# PDF/DOCX/EPUB text extraction
│   │   ├── ocr_service.py       # Pleias OCR fallback for scanned PDFs/DJVUs
│   │   ├── collection_manager.py# Collection CRUD
│   │   ├── checkpoint_manager.py# Durable indexing checkpoints
│   │   ├── sync_manager.py      # Qdrant ↔ Tantivy sync
│   │   └── error_logger.py      # Structured error logging
│   ├── mcp/
│   │   ├── server.py            # MCP server (stdio + tools)
│   │   ├── server_http.py       # MCP server (HTTP transport)
│   │   └── __main__.py          # python -m src.mcp entry point
│   ├── models/                  # Data models (dataclasses)
│   ├── worker/                  # Background indexing worker
│   ├── utils/                   # Utilities (file locking, fs helpers)
│   ├── config.py                # Central configuration
│   └── gui/                     # Streamlit web UI
├── tests/
│   ├── test_mcp_server.py       # MCP server E2E tests
│   ├── test_services.py         # Service layer tests
│   ├── test_incremental_indexing.py # E2E durability tests
│   └── ...                      # Other test files
├── start_qdrant_docker.bat      # Docker launcher
├── umberto                      # WSL2 CLI wrapper
├── requirements.txt
└── README.md
```

## License

MIT License - see LICENSE file.

## Acknowledgments

- [Qdrant](https://qdrant.tech/) for vector database
- [Tantivy](https://github.com/quickwit-oss/tantivy) for Rust-based BM25 search
- [Sentence-Transformers](https://sbert.net/) for cross-lingual embeddings
- [pdf_oxide](https://github.com/quickwit-oss/pdf_oxide) for fast PDF extraction
- [Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) for local OCR of scanned documents

---

**Umberto** - Local GPU-accelerated semantic document search.
