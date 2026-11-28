# Umberto — Code Review & Improvement Report

**Date:** 2026-11-28
**Scope:** full codebase review for bugs, resource hogs, inefficiencies, flakiness, and install/management improvements. Findings marked **FIXED** were repaired in this review session (commits listed at the end); the rest are recommendations.

---

## 1. Bugs

### 1.1 Google Drive path remapping (FIXED — `63574a2`)
Zotero attachments indexed while stored under a Google Drive mount were recorded
with the `G:\Goog...`-style paths, so `doc-get`/`Open` pointed at a dead mount
instead of the real `C:\Users\ADMIN\Zotero\storage\...` location. Paths are now
remapped to the persistent Zotero storage location at index time.

### 1.2 Worker crash lost queued jobs (FIXED — R11)
A worker crash between job-pop and completion discarded the job; the job was
never persisted to `indexing_jobs.json` before pickup. Jobs are now written to
the store before the worker claims them, so a restart resumes rather than drops
work.

### 1.3 `TantivySearch.clear()` wiped a fresh index (FIXED — `1a487ee`)
`clear()` deleted the index directory **without** the `.umberto_schema_version`
marker; on next open, `_init_tantivy` saw "no marker" and — to guard against
schema mismatch — wiped the just-rebuilt index. A 40-minute rebuild of 1.37M
documents was silently destroyed at 21:54 on 2026-11-28.
Fix: `clear()` stamps the marker after rebuild; a *missing* marker on a
non-empty index now keeps the data and logs a warning (a *mismatched* marker
still wipes, preserving the original schema-mismatch protection). TDD, 3 tests.

### 1.4 Streamlit stale-module ImportError (documented; process fix needed)
Patching `src/*` files while a Streamlit app runs: the file watcher re-executes
`streamlit_app.py` (which imports the new symbols) but `src.config` stays **stale
in `sys.modules`** → `ImportError: cannot import name 'save_qdrant_api_key'`.
Disk and venv were both correct; only the in-memory module was stale.
**Recommendation:** add to README/AGENTS.md: "After changing `src/config.py` or
any imported module, fully restart the app (Ctrl+C + rerun), don't rely on
hot-reload." Consider `--server.fileWatcherType none` in dev to make reload
explicit.

### 1.5 GUI monkeypatch tests defeated by `st.cache_data` (FIXED — `65a1a75`)
`streamlit_app.py:891` calls `_get_collections_list()` at module import (sidebar
selectbox), warming the `@st.cache_data(ttl=30)` cache with real data before the
test's `_get_collection_manager` monkeypatch takes effect → two tests failed
with real 'Zotero' data. Fixed by clearing the cache in the tests.

### 1.6 i18n drift (FIXED — `6124147`)
38 `_t()` literals had no `_I18N_PL` entry → Polish mode silently fell back to
English (metadata editor, round-2 GUI strings, plus pre-existing drift like
"Full text", "← Prev"). All 38 added; runtime-evaluated audit = 0 missing.
**Process:** the audit script (raw `_t("…")` vs dict keys, `ast.literal_eval`
on both sides) should be run on every GUI change — see §6.

### 1.7 Keyword index had no orphan handling (FIXED — data rebuild)
Pruning from Qdrant left phantom documents in the Tantivy index (Google Drive
paths, deleted docs). Prune now also removes keyword entries, and a full
rebuild was executed (1,366,687 docs; verified: `Is memory a natural kind`
→ 10 hits with the correct Michaelian C: path on top, zero Google Drive paths).

---

## 2. Resource hogs & inefficiencies

| Item | Impact | Recommendation |
|---|---|---|
| **Full keyword-index rebuild** (GUI button since `72edad8`) | Scans the entire Qdrant collection (~1.3M points, ~40 min on this machine) | Fine as a manual repair tool; long-term, make pruning incremental (per-doc delete already works) and rebuild rare. Optionally run rebuilds as a worker job so the GUI can't hold the machine hostage. |
| **`data/whoosh/`** | Legacy Whoosh index directory still present alongside Tantivy | Remove the code path + directory (Tantivy replaced Whoosh); saves disk and removes a maintenance surface. |
| **`data/logs/indexing_errors_*.json`** | One JSON dump per failed job, unbounded growth | Add a retention policy (keep last N, delete on successful re-index of the same job). |
| **`data/rebuild_keyword*.log`, `crash.log`, `worker_stdout/stderr.log`** | No rotation; logs live in the data dir next to index data | Move to `data/logs/`, add size-based rotation (or point the Windows service at a log dir). |
| **Embedding model pre-warm on every app load** | 10–60 s GPU/model load at first page render (intentional, spinner shown) | Acceptable; the `st.session_state["_embedding_warmed"]` guard makes it once-per-session. Keep. |
| **`st.cache_data(ttl=30)` on collection lists** | Minor; also the cause of §1.5 test flakiness | Keep; the TTL is short enough. |
| **`_get_collection_manager()` re-creates manager on cache miss** | Reads `collections.json` every 30 s in the sidebar | Negligible; no action. |

---

## 3. Flakiness

1. **Worker crash → lost job** — FIXED (R11, §1.2).
2. **Schema-marker wipe race** — FIXED (`1a487ee`, §1.3). The remaining guard
   (missing marker + non-empty index → keep data) means a genuine
   cross-version open can never wipe silently; it degrades to "old index kept,
   possible mismatch errors" which the rebuild button now resolves.
3. **Streamlit hot-reload vs concurrent edits** (§1.4) — process-level flake;
   document the restart rule.
4. **GUI tests slow + polluted** — `tests/test_gui.py` takes ~18–245 s (real
   model load) and cache state leaked between tests. Cache clearing fixed the
   leak; consider splitting a fast suite (no model) from a slow suite so CI /
   local loops stay quick.
5. **MCP tests touching real indices** — `0d8a79f` kept test docs out of the
   real Tantivy indices; verify the same isolation for Qdrant (use a temp
   namespace in tests) so local index state never depends on test runs.
6. **CRLF discipline** — `src/gui/streamlit_app.py`, `keyword_search.py` etc.
   are CRLF; edits with LF anchors silently no-op or corrupt. All patches in
   this session used CRLF-safe scripts + post-check (`CRLF=N lone-LF=0`).
   Add `.gitattributes` pinning `*.py text eol=crlf` and let git normalize.

---

## 4. Correctness & security observations

- **Zip restore path traversal** — `backup_service.restore_from_zip` resolves
  each entry and requires it to stay under the data dir; allowlist
  (`collections.json`, jobs, status, `settings.json`, sidecars) rejects
  anything else. TDD-covered.
- **Backup scope is metadata-only by design** — Qdrant vectors and Tantivy
  index data are *not* in the zip (they're large and regenerable). The UI
  caption says so explicitly. If a user expects a full restore, they must
  reindex — consider a `--full` mode later (qdrant snapshots are the natural
  primitive: `qdrant snapshot create` per collection).
- **Collection rename is intentionally NOT implemented** — Qdrant has no
  collection-rename API; a metadata-only rename would orphan the vector
  collection and the sidecar directory naming. Options: (a) rename = create
  new collection + reindex (slow, honest), (b) stay read-only. Needs a
  product decision.
- **`settings.json` lives in the OS config dir** (`user_config_dir`), not in
  `APP_DATA_DIR` — correct design (roaming, small), but it means
  "move my data dir" ≠ "move everything". The migration script and the new
  backup both handle it; document it in the settings tab (caption exists).

---

## 5. Install / management improvements

### 5.1 What already works well
- First-run wizard (data dir → Qdrant → collection → done).
- Windows service install for the worker (`scripts/` + GUI buttons).
- `scripts/migrate_data_dir.py` with `--confirm`.
- **New (this session):** GUI Qdrant URL/key settings, keyword-index rebuild
  button, prune dry-run/execute, per-collection stats, worker diagnostics
  (status age + log tail), metadata backup/restore (download/restore zip),
  metadata schema editor, JSON result export.

### 5.2 Recommended next steps (priority order)

1. **`./umberto doctor` command** — one-shot health check: Qdrant reachable?
   worker running? Tantivy schema marker present + `num_docs`? Qdrant point
   count vs Tantivy doc count (index consistency — currently *no* tool sees
   this skew; it's exactly how the Google-Drive orphan problem hid)?
   `collections.json` valid? `settings.json` drift (e.g. Qdrant URL changed
   on disk but app not restarted)? CRLF sanity? This turns "why is search
   broken?" into one command.
2. **One-shot installer** (`install.bat` / PowerShell): create `.venv`,
   `pip install -r requirements.txt` (CUDA torch index URL), start Qdrant via
   docker-compose (or download a standalone Qdrant binary — docker is not
   always available), run `umberto doctor`, offer service install. Today a new
   machine needs manual orchestration of ~6 steps.
3. **Pin Qdrant version** in `docker-compose.yml` (image tag) and record the
   expected version in `doctor` output; schema/feature assumptions should
   never silently ride on `latest`.
4. **Scheduled auto-prune** — the prune operation is now dry-run/execute in
   the GUI; a weekly service task (or worker idle hook) running prune-execute
   would stop orphans accumulating between manual passes.
5. **Log hygiene** — move `worker_stdout/stderr.log`, `crash.log`,
   rebuild logs into `data/logs/`; rotate at ~10 MB × 3; prune
   `indexing_errors_*.json` beyond last 20 (§2).
6. **Remove Whoosh** — code path, imports, `data/whoosh/` (§2).
7. **Test-suite split** — fast (unit, no model, no Qdrant: today ~82 tests in
   6 s) vs slow (GUI/model/E2E). Document `pytest -m "not slow"`.
8. **`--server.fileWatcherType none`** in dev + restart rule in docs (§1.4).
9. **Full backup mode** — wrap `qdrant_client` snapshot create/delete so
   "backup" can optionally include vector state (large; keep default
   metadata-only) (§4).
10. **AGENTS.md refresh** — record the new modules
    (`src/services/backup_service.py`, metadata schema design,
    `file_mtime_year`/`sidecar`/`payload` sources) and the restart rule.

---

## 6. Process recommendations

- **CRLF-safe patching:** every edit to the GUI file must use CRLF anchors and
  re-verify `lone-LF == 0`. Add `.gitattributes`.
- **i18n audit on GUI changes:** run the `_t()`-literal vs `_I18N_PL` audit
  (script pattern used this session) after any GUI commit; target = 0
  runtime-missing.
- **Post-rebuild verification checklist** (learned the hard way, 2026-11-28):
  1. `num_docs` > 0 *after* the next app open (marker check),
  2. a known-good semantic query returns hits,
  3. a known document resolves to its real `C:` path,
  4. zero `Google_Drive`-style phantom paths in top-50.

---

## 7. Commits from this review session

| Commit | Subject |
|---|---|
| `63574a2` | fix: remap Google Drive paths to Zotero storage at index time |
| (R11) | fix: persist jobs before worker claims them (crash-safe queue) |
| `1a487ee` | fix(tantivy): clear() stamps schema marker; missing marker no longer wipes data |
| `72edad8` | feat(gui): queue visibility, prune buttons, page size, JSON export, Qdrant settings |
| `1df8c2c` | feat(metadata): per-collection metadata schema + resolver (core) |
| `8793f70` | feat(metadata): wire schema through index paths, worker, CLI, payload indexes |
| `1e485f4` | feat(gui): metadata schema editor + schema-driven search filters |
| `6124147` | i18n: sync Polish translations for all 182 `_t()` strings |
| `65a1a75` | feat(gui): worker diagnostics, per-collection stats, metadata backup/restore |

Plus data repair: full Tantivy keyword-index rebuild (1,366,687 documents)
verified clean of phantom Google Drive paths.
