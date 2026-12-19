# Umberto — TODO / Roadmap

---

## IMMEDIATE

~~Sieve mixed Tantivy index~~ — **DONE**

~~DATA DIRECTORY migration~~ — **DONE** (`src/config.py`, `scripts/migrate_data_dir.py`, Settings tab in UI)

~~Installer scripts~~ — **DONE** (`scripts/install/install_windows.ps1`, `install_macos.sh`, `install_linux.sh`)

~~Docker Compose~~ — **DONE** (`docker-compose.yml` + `Dockerfile`)

---

## NEXT

~~### First-run wizard~~ — **DONE** (full-screen wizard in `streamlit_app.py:660`, gated at `:896` on the `.configured` sentinel; 4 steps: data directory → Qdrant → collection → start indexing, plus skip link + language selector + PL i18n). Spec below kept for reference:

<details>
<summary>Original spec</summary>

Detect first run (`APP_DATA_DIR / ".configured"` missing) and guide the user through setup:

- **Step 1** — confirm data directory (pre-filled from `APP_DATA_DIR`, editable; calls `save_data_dir()`)
- **Step 2** — Qdrant connection (Docker URL + optional API key; test connection; show install instructions if Docker not running)
- **Step 3** — create first collection (name, source folder, embedding model)
- **Step 4** — kick off background worker, show live progress
- Write `APP_DATA_DIR / ".configured"` sentinel on completion

</details>

---

## OTHER KNOWN ISSUES / TECH DEBT

- [ ] Worker checkpoint dir was `data/qdrant/.checkpoints/` — **FIXED**, now `CHECKPOINTS_DIR/<collection_name>`
- [ ] `_save_metadata` stored `qdrant_path` — **FIXED**, removed (meaningless for Docker)
- [ ] `Collection.qdrant_collection_name` unused — **DELETED**
- [ ] `whoosh_path` in `IndexConfig.to_dict()` — **MARKED DEPRECATED** (kept for backward-compat)
- [x] `src/services/index_service.py` `_get_metadata_path` still derives path from `qdrant_path` — **RESOLVED/moot**: `qdrant_path` defaults to `APP_DATA_DIR/qdrant` (config.py `QDRANT_DIR`), so the sidecar already follows `APP_DATA_DIR`. (The proposed `INDEX_METADATA_DIR` constant does not exist; no change needed.)
- [x] `QDRANT_URL` env var — **RESOLVED**: read in `config.py` (`QDRANT_URL = os.environ.get("QDRANT_URL") or ...`) and wired into `IndexConfig.qdrant_url` (index_service.py), so Docker Compose deployments need no code change.
