<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# Umberto

## Purpose
GPU-accelerated semantic document search application with keyword search fallback. Enables users to index and search through PDF, DOCX, EPUB, and other document formats using vector embeddings.

## Key Files
| File | Description |
|------|-------------|
| `requirements.txt` | Python dependencies |
| `docker-compose.yml` | Docker configuration for Qdrant |
| `run_gui.bat` | GUI launcher script |
| `start_qdrant_docker.bat` | Qdrant database startup |
| `umberto_settings.ini` | Application settings |

## Subdirectories
| Directory | Purpose |
|---------|---------|
| `src/` | Application source code (see `src/AGENTS.md`) |
| `docs/` | Documentation (see `docs/AGENTS.md`) |
| `tests/` | Test suites (see `tests/AGENTS.md`) |
| `configs/` | Configuration files |
| `scripts/` | Utility scripts |

## For AI Agents

### Working In This Directory
- Python project using Streamlit for web GUI
- Requires Qdrant vector database (run via Docker)
- GPU acceleration via PyTorch with CUDA support
- Run web UI with `streamlit run src/gui/streamlit_app.py`

### Testing Requirements
- Run `pytest tests/` for unit tests
- E2E tests in `tests/test_incremental_indexing.py`

### Common Patterns
- Use dataclasses for data models
- Service layer pattern for business logic
- Streamlit for responsive web UI

## Dependencies

### External
- Streamlit 1.28+ - Web GUI framework
- Qdrant client 1.16+ - Vector database
- PyTorch 2.0+ - ML/embeddings
- Tantivy - Keyword search engine

<!-- MANUAL: -->
