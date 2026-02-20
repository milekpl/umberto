<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# core

## Purpose
Core business logic including GPU management, device selection, model loading, memory monitoring, search service, and document processing.

## Key Files
| File | Description |
|------|-------------|
| `__init__.py` | Package initialization |
| `device_manager.py` | GPU/CPU device selection and management |
| `model_loader.py` | Embedding model loading and caching |
| `memory_monitor.py` | GPU memory monitoring |
| `search_service.py` | Semantic search orchestration |
| `gui_status.py` | GUI status updates for indexing |
| `document_processor.py` | Document chunking and processing |

## For AI Agents

### Working In This Directory
- Contains core ML/embedding logic
- Device manager handles GPU vs CPU selection
- Memory monitor tracks GPU utilization

### Testing Requirements
- Tests in ../../tests/

<!-- MANUAL: -->
