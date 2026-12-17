<!-- Generated: 2026-02-18 | Updated: 2026-02-18 -->

# Umberto

## Purpose
GPU-accelerated semantic document search application with keyword search fallback. Enables users to index and search through PDF, DOCX, EPUB, and other document formats using vector embeddings.

## Key Files
| File | Description |
|------|-------------|
| `requirements.txt` | Python dependencies |
| `docker-compose.yml` | Docker Compose for Qdrant + worker + Streamlit |
| `start_qdrant_docker.bat` | Docker Compose launcher |
| `umberto` | WSL2 CLI wrapper script |
| `umberto.cmd` | Windows CLI wrapper (cmd/PowerShell, no WSL; same subcommands, sets PYTHONIOENCODING=utf-8) |

## Subdirectories
| Directory | Purpose |
|---------|---------|
| `src/` | Application source code (see `src/AGENTS.md`) |
| `tests/` | Test suites (see `tests/AGENTS.md`) |
| `scripts/` | Legacy service wrapper + utilities (data migration, bake-off runner) |

## For AI Agents

### Working In This Directory
- Python project using Streamlit for web GUI
- Requires Qdrant vector database (run via Docker)
- GPU acceleration via PyTorch with CUDA support
- Run web UI with `streamlit run src/gui/streamlit_app.py`

### Testing Requirements
- Run `pytest tests/` for unit tests
- Fast loop: `pytest -m "not slow" -q` — excludes the E2E suite
  (`tests/test_incremental_indexing.py`, marked `e2e`+`slow`) and the two
  real-rendering OCR tests in `tests/test_ocr_service.py` (marked `slow`)
- E2E tests in `tests/test_incremental_indexing.py`

### CLI Search Commands (Agent-Facing)
- `./umberto search <query> [--keyword-only/-k] [--json] [--collection Zotero]` — Hybrid or keyword-only search
- `./umberto list [--json] [--collection Zotero]` — List all indexed documents
- `./umberto doc-get --doc-id <id> [--json] [--collection Zotero]` — Get full text by doc_id
- `./umberto doc-pull --doc-id <id> [--json] [--collection Zotero]` — Get file path by doc_id
- `./umberto extract <file> [-o out.txt] [--force-ocr|--no-ocr] [--dpi N] [--max-pages N] [--json]` — Extract plain text from any supported document (PDF/DOCX/EPUB/DJVU/TXT...); scanned PDFs/DJVUs are OCR'd automatically (Pleias engine); default output is `<stem>.txt` next to the input
- `./umberto search <query> --filter '{"field": "value"}'` — Filter by metadata (doi, journal, authors, year)
- Always use `--json` and `--collection Zotero` for agent use
- See skill `/umberto-search` for full documentation and JSON schemas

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

<!-- MANUAL:
- After changing `src/config.py` or any imported module while the Streamlit
  app runs, do a FULL restart (Ctrl+C + rerun). Hot-reload re-executes the
  app script but leaves stale modules in `sys.modules` (ImportError).
- `src/gui/streamlit_app.py` and `src/services/keyword_search.py` are CRLF;
  patch with CRLF anchors and verify lone-LF == 0 afterwards.
- Polish UI strings live in `_I18N_PL` inside `streamlit_app.py`; every new
  `_t()` literal needs a PL entry (audit pattern: compare raw `_t("…")`
  literals vs dict keys, ast.literal_eval both sides).
- `src/services/backup_service.py` — metadata-only backup/restore (zip);
  indexes are excluded by design.
- Keyword-index orphan handling: prune removes keyword entries; full
  rebuild available via Collections tab → Rebuild keywords (long operation).
- Line endings are MIXED per file, but PINNED in `.gitattributes` (2026-12-17):
  default `* text=auto eol=lf` (new files check out LF); the pre-existing
  CRLF files (streamlit_app.py, keyword_search.py, worker_client.py,
  umberto.cmd, some tests/...) are pinned `text eol=crlf` so a fresh
  checkout reproduces the current state exactly — zero churn. Still
  auto-detect EOL per file before scripted patches (never assume); note
  tests/test_gui.py is LF despite neighbouring tests being CRLF.
- Post-rebuild verification checklist (after any re-index / model switch /
  collection clear — standing policy since IMPROVEMENT_REPORT §6):
  1. sidecar `num_docs` > 0 on next app open (Collections tab);
  2. a known-good semantic query returns plausible hits;
  3. a known doc resolves to a real existing path (`doc-pull`);
  4. no phantom paths (e.g. stale Google_Drive locations) in top-50 results.
- Log hygiene (2026-12-17): `data/logs/indexing_errors_*.json` is pruned to
  the newest 20 (ERROR_LOG_KEEP in src/services/error_logger.py);
  `data/worker_stderr.log` rotates to `.1` at 10 MB (_rotate_log_if_large
  in src/worker/worker_client.py). Stale one-off logs (crash.log,
  rebuild_keyword*.log) now live in data/logs/. data/whoosh (4.2 GB legacy
  index) deleted 2026-12-17 — only read-compat shims remain in code.
- Embedding-model change: the worker compares the sidecar's
  `embedding_model` (data/qdrant/collections/<name>/index_metadata.json)
  against the collection config at job start; on mismatch it clears the
  collection (Qdrant + Tantivy + sidecar + checkpoints) and forces a full
  re-index. Qdrant point IDs in live collections are mixed-scheme
  (legacy uint + uuid5(NAMESPACE_URL, chunk_id)) — address points by
  payload fields (chunk_id), never by computed IDs.
- Windows service UmbertoIndexer is LEGACY / not needed. The GUI spawns
  the same indexing_worker.py as a DETACHED subprocess (pythonw +
  DETACHED_PROCESS, stderr → data/worker_stderr.log), the job queue is a
  file-locked JSON file, and the worker auto-resumes checkpoints at
  startup — so an SCM host adds nothing unique. This machine's
  registration was removed 2026-12-17 (verified: 1060). The script stays
  in git as a headless-server escape hatch; `install_windows.ps1` now
  registers a Task Scheduler ONLOGON task by default and the legacy
  service only via the `-PreferService` switch (Task Scheduler runs as
  the user — no SCM staleness, no pywin32).
-->
