<!-- Parent: ../AGENTS.md -->
<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# services

## Purpose
Business services including document extraction, indexing, Qdrant/Tantivy management, checkpointing, error logging, and sync.

## Key Files
| File | Description |
|------|-------------|
| `index_service.py` | Main indexing orchestration with durable commits |
| `document_extractor.py` | PDF/DOCX/EPUB text extraction (uses pdftotext) |
| `qdrant_manager.py` | Qdrant vector database operations |
| `keyword_search.py` | Tantivy keyword search index |
| `collection_manager.py` | Collection CRUD operations |
| `checkpoint_manager.py` | Checkpoint save/load for resume |
| `sync_manager.py` | Sync between Qdrant and Tantivy |
| `error_logger.py` | Error logging during indexing |

## For AI Agents

### Working In This Directory
- Core business logic
- index_service uses durable commits (commit_every_documents=1)
- Uses pdftotext for PDF extraction (not pypdf)

### Testing Requirements
- Tests in ../../tests/

<!-- MANUAL: -->
