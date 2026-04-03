# Umberto — TODO / Roadmap

---

## IMMEDIATE

~~Sieve mixed Tantivy index~~ — **DONE**

~~DATA DIRECTORY migration~~ — **DONE** (`src/config.py`, `scripts/migrate_data_dir.py`, Settings tab in UI)

~~Installer scripts~~ — **DONE** (`scripts/install/install_windows.ps1`, `install_macos.sh`, `install_linux.sh`)

~~Docker Compose~~ — **DONE** (`docker-compose.yml` + `Dockerfile`)

---

## NEXT

### First-run wizard
Detect first run (`APP_DATA_DIR / ".configured"` missing) and guide the user through setup:

- **Step 1** — confirm data directory (pre-filled from `APP_DATA_DIR`, editable; calls `save_data_dir()`)
- **Step 2** — Qdrant connection (Docker URL + optional API key; test connection; show install instructions if Docker not running)
- **Step 3** — create first collection (name, source folder, embedding model)
- **Step 4** — kick off background worker, show live progress
- Write `APP_DATA_DIR / ".configured"` sentinel on completion

Implementation: inject a wizard overlay at the top of `streamlit_app.py` when `.configured` is absent. No separate page needed — use `st.container` + `st.session_state` to track wizard step.

---

## OTHER KNOWN ISSUES / TECH DEBT

- [ ] Worker checkpoint dir was `data/qdrant/.checkpoints/` — **FIXED**, now `CHECKPOINTS_DIR/<collection_name>`
- [ ] `_save_metadata` stored `qdrant_path` — **FIXED**, removed (meaningless for Docker)
- [ ] `Collection.qdrant_collection_name` unused — **DELETED**
- [ ] `whoosh_path` in `IndexConfig.to_dict()` — **MARKED DEPRECATED** (kept for backward-compat)
- [ ] `src/services/index_service.py` `_get_metadata_path` still derives path from `qdrant_path`; should use `INDEX_METADATA_DIR` from config instead so metadata follows `APP_DATA_DIR`.
- [ ] `QDRANT_URL` env var referenced in `docker-compose.yml` but not yet read by `qdrant_manager.py` — wire it up so Docker Compose deployments don't need code changes.
