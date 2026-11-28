# Umberto — Codebase Review & Improvement Report

**Date:** 2026-11-26 · **Scope:** full codebase (src/, scripts/, installers, Docker, config, tests layout)
**Verdict:** REQUEST CHANGES
**Confidence:** HIGH

This report covers correctness bugs, resource hogs, performance issues, flakiness/
concurrency hazards, security, and — as requested — a plan to make installation and
day-to-day management dramatically easier. Findings are prioritized P0–P3.

---

## 1. Findings table

| Pri | Finding | Location |
|-----|---------|----------|
| P1 | Tantivy schema declares **every** field `add_text_field` → `delete_documents_by_term` on `chunk_id`/`doc_id` (multi-token strings) **silently deletes nothing** → duplicates accumulate on every re-index; `delete_by_doc_id` is a no-op | `src/services/keyword_search.py:79-93` (schema), `:227` (dedup delete), `:424` (delete_by_doc_id), `:453` (_delete_by_chunks) |
| P1 | Two inconsistent Qdrant point-ID schemes: single-doc path uses `uuid.uuid5(chunk_id)` (valid), batched path passes **raw `chunk_id` strings** like `doc_x…_chunk_0` as point IDs (invalid Qdrant IDs / no cross-path dedup) → batch upsert either fails into the slow per-doc fallback or silently breaks dedup | `src/services/index_service.py:1039` (batch) vs `index_document()` (uuid5) |
| P1 | `search()` **always** generates a query embedding before knowing which backends exist → keyword-only search loads the ~470 MB model; crashes with `RuntimeError("Embedding model not initialized")` when `skip_embedding=True` or model load failed, even when Tantivy alone could answer | `src/services/index_service.py:1126` |
| P1 | Qdrant filter building: list values match **only the first element** (`MatchValue(value=value[0])`); string values use `MatchText` which requires a full-text payload index that is **never created** → string filters (`journal: …`, `doi: …`) error or misbehave | `src/services/qdrant_manager.py:326`, `:334` |
| P1 | Tantivy query built by **string interpolation** of user text + filter values: `f"({query}) AND ({' AND '.join(filter_terms)})"` — parentheses/colons/spaces in query or filter values break `parse_query` → search silently returns `[]`. Same pattern in CLI and MCP | `src/services/index_service.py:search()`, `src/cli/search_commands.py`, `src/mcp/server.py` |
| P1 | `umberto index` **silently resumes any stale checkpoint**: condition is `args.resume or not args.clear_checkpoints` (True by default) → a stale `in_progress` checkpoint from any previous run/directory replaces `files` with the old remainder list | `src/cli/commands.py:177` |
| P1 | Checkpoint locations are **fragmented across three paths**: CLI `index` → `qdrant_path/.checkpoints`; worker auto-resume → `APP_DATA_DIR/checkpoints`; default `CHECKPOINTS_DIR` — each component misses the others' checkpoints | `src/cli/commands.py` (cmd_index), `src/worker/indexing_worker.py:454` |
| P1 | Worker auto-resume (startup) reads **one shared checkpoint for every collection** and uses only `source_folders[0]` → resume jobs queued for the wrong collection / wrong folders | `src/worker/indexing_worker.py` `_on_startup` |
| P1 | Worker-client liveness: job file **read-modify-write spans two separate lock acquisitions** (concurrent GUI+CLI submits can lose jobs); stale-status logic **unlinks the PID lock file** of a possibly-alive worker (no status written during long model loads / big extracts) → second worker spawned → concurrent Qdrant writes + checkpoint corruption | `src/worker/worker_client.py:173` (submit_job), `:351` (_pid_is_alive), `:240` |
| P1 | Windows service tier runs worker as **LocalSystem** → `platformdirs` resolves a **different APP_DATA_DIR** than the interactive user's GUI/CLI → service indexes the wrong data dir and the GUI never sees its jobs/status | `scripts/install/install_windows.ps1` Install-Worker + `scripts/service_windows.py` |
| P1 | GUI **Remove button is broken**: computes `doc_id = splitext(basename(file_path))[0]` but real doc_ids are `doc_{md5(path)[:12]}` → `delete_document()` silently no-ops | `src/gui/streamlit_app.py:1011-1012` |
| P1 | Command injection: Open-file button runs `subprocess.Popen(["start", "", file_path], shell=True)` — a Zotero filename containing `&`/`|` executes commands in the GUI process | `src/gui/streamlit_app.py:903-905` |
| P1 | `index_service.close()` **unconditionally deletes `{qdrant_path}/.lock`** — called by `umberto health` and `umberto checkpoint`, so a health check destroys a lock file (possibly another process's); no ownership verification | `src/services/index_service.py` `close()` |
| P1 | `delete_collection` / `update_collection` (rename) touch only `collections.json` — **Qdrant collection, Tantivy index, sidecar left behind** → orphaned data, renamed collection silently broken | `src/services/collection_manager.py:136`, `:177` |
| P1 | No process-wide embedding-model cache: **every `UnifiedIndexService` instantiates a new `SentenceTransformer`** → worker reloads the model on every job; GUI holds one model per collection even for the same model ID (duplicate RAM/GPU memory) | `src/services/index_service.py:396` |
| P1 | `torch.cuda.empty_cache()` after **every** embedding batch → defeats the CUDA caching allocator, major throughput loss on GPU indexing | `src/services/index_service.py:632` (also `:657`) |
| P1 | Non-incremental sidecar: `index_document(track_metadata=True)` reads + **rewrites the entire sorted `indexed_files` JSON for every document** → O(n²) JSON I/O for large libraries; all sidecar/settings/checkpoint/collections writes are non-atomic (corrupt on crash) | `src/services/index_service.py` `_save_metadata`, `src/config.py` `_write_settings`, `src/services/checkpoint_manager.py` |
| P1 | Security: Qdrant (6333) and Streamlit (8501) exposed with **no auth** in both compose and installer paths (Streamlit binds 0.0.0.0 by default) — anyone on the LAN can browse file paths, delete documents, wipe the vector DB | `docker-compose.yml`, `scripts/install/install_*.sh/ps1` |
| P1 | `scripts/migrate_data_dir.py` is **referenced by all three installers and the GUI settings tab but does not exist** → documented migration path is broken | `scripts/install/install_{windows,linux,macos}`, `src/gui/streamlit_app.py` (Settings) |
| P2 | Batch upsert failure falls back to re-indexing **all** documents one-by-one (silent, slow); `DurableIndexingResult.total_chunks` never incremented (always 0) | `src/services/index_service.py` `_index_documents_batched`, `index_documents_durable` |
| P2 | Qdrant payload stores the **full chunk text** (comment says "no text") while Tantivy also indexes text → ~2× storage, every scroll pays for it | `src/services/index_service.py` (payloads in both index paths) |
| P2 | `prune_orphans` = one filtered scroll + 2 deletes **per missing file**; `sync_manager.sync_tantivy` = one scroll + writer commit per doc batch; `list_indexed_documents` full-scrolls when a sidecar (and `get_indexed_files_fast`) already exists | `src/services/index_service.py`, `src/services/sync_manager.py` |
| P2 | No size cap or timeout in extractors — a multi-GB text file or corrupt PDF can OOM/hang a whole worker job | `src/services/document_extractor.py` |
| P2 | `health_check` reads `self.embedding_device` which only exists after `_ensure_embedding_loaded()` → `AttributeError` on a fresh instance; bare `except: pass` in `get_stats` | `src/services/index_service.py` |
| P2 | `QdrantManager._initialize_client` falls back to **`:memory:`** Qdrant when no path/URL configured — silent data-loss mode | `src/services/qdrant_manager.py` |
| P2 | `LocalQdrantManager.close()` imports `fcntl` — doesn't exist on Windows (primary platform); local mode was supposed to be retired ("retire local mode" commit) but all paths remain | `src/services/qdrant_manager.py:573` |
| P2 | No payload indexes ever created in `initialize_collection`; no detection of dimension mismatch after embedding-model change (UI saves the new model name; collection keeps old vector size → search 400s until manual re-index) | `src/services/qdrant_manager.py` |
| P2 | Supported-file lists inconsistent: worker/CLI include `.doc` (no extractor exists) and omit `.odt` (extractor exists); CLI `rglob(*.pdf)` is case-sensitive on Linux, worker uses `suffix.lower()` | `src/worker/indexing_worker.py`, `src/cli/commands.py`, `src/services/document_extractor.py` |
| P2 | CLI keyword search returns `top_k + offset` results instead of `top_k` (offset applied inside `tantivy.search`, limit inflated, no final slice) | `src/cli/search_commands.py` cmd_search keyword branch |
| P2 | GUI semantic search snippet logic: `text_lookup` "keep best" comment is a lie (first hit wins; stray `text_lookup["_score"]`), pre-warm blocks the Streamlit thread 30–60 s, collection doc-count fallback builds a full index service in a loop | `src/gui/streamlit_app.py` search tab, `_get_index_service`, Collections tab |
| P2 | MCP: `get_document` returns **unbounded** full-file contents into the response; keyword-mode list filters AND-joined (should be OR); keyword results not doc-deduped; stdio server = fresh model load per MCP client | `src/mcp/server.py` |
| P2 | Checkpoint backups: a timestamped copy written **every checkpoint, never pruned** (unbounded disk growth); same-second writes collide; sync_manager singleton default path is relative `./data/.index_state/...` (CWD-dependent) while the class default uses `INDEX_STATE_DIR` | `src/services/checkpoint_manager.py`, `src/services/sync_manager.py` |
| P2 | Dead/unused code & deps: `ThreadPoolExecutor(max_workers=4)` created in `UnifiedIndexService.__init__` and never used; `torchvision`, `scikit-learn`, `dataclasses-json` imported nowhere; dev tools (pytest/black/ruff/mypy/pytest-xvfb) in runtime `requirements.txt`; duplicate `missing_doc_ids` block; duplicate `collection_name = getattr(...)` line; `clear_collection` actually deletes the whole collection | `src/services/index_service.py:1184-1186, __init__`, `requirements.txt`, `src/cli/commands.py`, `src/services/qdrant_manager.py` |
| P2 | Installers: Windows script never checks native exit codes (`pip install -r …` failure → install continues broken); Python-version parse crashes on empty output; Qdrant image **unpinned** in installers vs `v1.16.3` pinned in compose; Linux pipes `curl get.docker.com | sudo sh`; Docker path has **no GPU support at all** despite GPU being the product pitch; Dockerfile runs as root and bakes dev deps + multi-GB torch into runtime image | `scripts/install/install_windows.ps1`, `install_linux.sh`, `docker-compose.yml`, `Dockerfile` |
| P2 | Two conflicting "installed" states: compose runs qdrant+worker+ui **in containers** while installers run raw Qdrant container + **native** worker + Streamlit → running both gives two workers and port collisions; `start_qdrant_docker.bat` is named "qdrant" but starts everything; no MCP service in compose; `start_mcp.sh` untracked and hardcodes `/mnt/d/git/umberto` | repo root, `docker-compose.yml` |
| P3 | Tantivy `optimize()` permanently disabled (Rust stack-overflow risk with large indices) — segments grow unbounded between rebuilds; tantivy index lock (`self._lock`) only used in `clear()`, not add/search; `_encode_with_oom_retry` treats any error containing `"cuda"` as OOM; ErrorLogger unbounded in-memory + uncapped log files; `QdrantManager.DEFAULT_CONFIG` shared mutable class attr; `upsert_embeddings` mutates caller payloads; `_compute_optimal_batch_size` heuristic comment cites Windows heap corruption (correct); stray non-English text in `file_lock.py` docstring; `pytest.ini` sets `asyncio_mode` without pytest-asyncio dep; `filterwarnings` ignores all DeprecationWarnings; coverage `parallel=True` without `data_file` → `.coverage.*` junk | various |
| P3 | Repo hygiene: untracked/ungitignored scratch in root — `_list_collection.py`, `_search_*.py`, `_search_output.json`, `sieve_output.txt`, `nul`, `.coverage`, `.history/`, `.omc/`, `.playwright-mcp/`, `ic_launcher.png`; `scripts/check_payload.py` ad-hoc; legacy `scripts/install_service.{bat,sh}` duplicates `scripts/install/`; `requirements.txt` header links a wrong repo URL | repo root, `scripts/` |

---

## 2. Detail on P1 findings

### 2.1 Tantivy: all-text schema breaks deletion (the biggest data-integrity bug)
`src/services/keyword_search.py:79-93` registers every field with
`schema_builder.add_text_field(...)`, including `uuid`, `doc_id`, `chunk_id`,
`file_path`, `doi`, `publication_year`. Text fields are tokenized, so a term like
`doc_a1b2c3d4e5f6_chunk_0` never exists in the term dictionary as a single term —
`writer.delete_documents_by_term("chunk_id", chunk_id)` (line 227), the
delete-before-insert dedup in `add_documents`, `delete_by_doc_id` (line 424) and
`_delete_by_chunks` (line 453) are all **silent no-ops**. Consequences:

- Every re-index of a changed file **appends** new chunks without removing old ones →
  search results duplicate, storage grows forever.
- Removing a document from the GUI leaves its chunks in the keyword index (they get
  filtered from hybrid results only when the doc is also gone from Qdrant — but
  keyword-only mode serves the stale chunks).

**Fix:** split the schema —
```python
schema_builder.add_keyword_field("uuid")
schema_builder.add_keyword_field("doc_id")
schema_builder.add_keyword_field("chunk_id")
schema_builder.add_keyword_field("file_path")
schema_builder.add_keyword_field("doi")
schema_builder.add_keyword_field("journal")
schema_builder.add_numeric_field("publication_year")   # if tantivy-py supports
schema_builder.add_text_field("title", stored=True)
schema_builder.add_text_field("text", stored=False)    # indexed, not stored
```
Existing indices must be rebuilt (`umberto rebuild-keyword` — which exists for exactly
this). Add a regression test: index doc, re-index changed doc, assert no duplicates.

### 2.2 Qdrant point-ID scheme inconsistency
`src/services/index_service.py:1039` (batch path) passes raw chunk_id strings as point
IDs while `index_document()` uses `str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))`.
Qdrant only accepts UUID or u64 point IDs, so either (a) every batch upsert fails and
the code silently falls back to re-indexing each document individually (the slow path,
with its own O(n²) metadata rewrites), or (b) some qdrant version tolerates it and the
two paths then create **different point IDs for the same chunk**, defeating dedup.
Unify on `uuid5(chunk_id)` in both paths; add a test that upserts the same chunk_id
through both paths and asserts one point.

### 2.3 `search()` couples keyword mode to the embedding model
`index_service.py:1126` computes `self._generate_embedding([query])` unconditionally.
Add an explicit mode:
```python
def search(self, query, top_k=None, offset=0, query_filter=None, mode="hybrid"):
    # mode: "hybrid" | "semantic" | "keyword"
    need_semantic = self.qdrant is not None and mode in ("hybrid", "semantic")
    query_embedding = None
    if need_semantic:
        query_embedding = self._generate_embedding([query])[0].tolist()
```
This removes the model load from keyword-only CLI/GUI paths, fixes the
`skip_embedding=True` crash, and makes MCP keyword mode independent of the model.

### 2.4 Qdrant filters
`src/services/qdrant_manager.py:326` — list values must use
`MatchAny(any=value)`, not `MatchValue(value=value[0])` (authors `[A, B]` currently
only matches `A`). `:334` — `MatchText` requires a full-text payload index; create
payload indexes in `initialize_collection` (`payload_schema_date`/keyword/full-text
for `doc_id`, `chunk_id`, `file_path`, `doi`, `journal`, `publication_year`) or use
`MatchValue` for exact-match keyword fields. Add a test for every filter type.

### 2.5 Query-string interpolation
Never build Tantivy queries by f-stringing user input. Quote-and-escape every fragment:
```python
def _tq(term: str) -> str:
    return '"' + term.replace("\\", "\\\\").replace('"', '\\"') + '"'

parts = [_tq(q) for q in query_terms] + [_tq(f"{k}:{v}") for …]
qstr = " AND ".join(parts)
```
(Or tokenize the free text and OR the terms.) The same fix applies to
`src/cli/search_commands.py` and `src/mcp/server.py`. Note keyword fields from 2.1
make `key:value` exact matching work correctly afterwards.

### 2.6–2.8 Checkpoint chaos (resume silently does the wrong thing)
Three separate problems interact:
1. `src/cli/commands.py:177`: `if args.resume or not args.clear_checkpoints:` — since
   `clear_checkpoints` defaults to False, **every** `umberto index` picks up a stale
   in-progress checkpoint (even from a different input dir) and replaces the file list
   with `checkpoint.files_to_index[current_file_index:]`. Intent was probably
   `if args.resume or (not args.clear_checkpoints and checkpoint matches current run)`.
   At minimum: a checkpoint should only auto-resume when its recorded input dirs are a
   superset of the requested dirs; otherwise surface it ("found stale checkpoint —
   pass `--clear-checkpoints` or `--resume`").
2. Three checkpoint locations (CLI `qdrant_path/.checkpoints`, worker
   `APP_DATA_DIR/checkpoints` at `indexing_worker.py:454`, default `CHECKPOINTS_DIR`).
   Pick **one**: `{APP_DATA_DIR}/checkpoints/{collection}/active_checkpoint.json`.
3. Worker `_on_startup` iterates collections but each `CheckpointManager` points at the
   same shared dir/file, and uses `source_folders[0]` only. Per-collection dirs (from
   #2) fix both.

Also fix: `DurableIndexingResult.total_chunks` never incremented (always reported 0);
prune old timestamped checkpoint backups (keep last N); atomic writes (tmp+rename).

### 2.9 Worker liveness & job queue
- `submit_job` in `worker_client.py:173` does `_read_jobs()` … `_write_jobs(data)` in
  two separately-locked operations. Either do the RMW under one file-lock section, or
  (better) have the client only append via a dedicated "inbox" file per client that the
  worker drains, or move job submission into the worker over a socket.
- `_pid_is_alive` (line 351) unlinks the PID lock file when the status file is >120 s
  stale — but the worker only writes status from the progress callback, so a long model
  load or a slow single-file extraction looks like a dead worker → second worker
  spawns → concurrent writes to the same Qdrant collection + checkpoints. Fixes:
  (a) worker runs a **heartbeat thread** (writes `worker_status.json` every 10 s
  regardless of job progress); (b) never delete the lock file from the client — verify
  liveness via the lock file's PID first (psutil is in requirements — use it, drop the
  `os.kill` fallback for Windows where it's unreliable); (c) make `PidLock.acquire`
  atomic (`O_CREAT | O_EXCL` on the lock file, then write PID).

### 2.10 Windows service data dir
The service runs as LocalSystem; `platformdirs` then resolves
`C:\ProgramData\Umberto\…` (or ServiceProfiles) while GUI/CLI use the user profile.
Same Qdrant, but separate job queue, status files, Tantivy index, sidecars — the
service and the GUI are silently two different installations. Fix options, in order of
preference:
1. Register the service to run **as the installing user** (pywin32 supports
   `sc.exe` `obj=` / `win32serviceutil` doesn't expose it — use `sc config
   UmbertoIndexer obj= .\{user} {password}` or switch to the Task Scheduler tier the
   installer already falls back to).
2. Or pass `Environment=UMBERTO_DATA_DIR=<user data dir>` in the service registration
   and require settings.json to be world-readable — fragile, prefer #1.

### 2.11 GUI Remove + Open
- `streamlit_app.py:1011`: resolve the real doc via Qdrant/Tantivy by `file_path`
  (or from the sidecar/doc list you already have on screen) and delete that doc_id.
- `streamlit_app.py:903`: replace the `shell=True` `start` with
  `os.startfile(file_path)` on Windows / `xdg-open` on Linux / `open` on macOS.

### 2.12 Lock-file deletion in `close()`
`UnifiedIndexService.close()` deletes `{qdrant_path}/.lock` unconditionally — and it is
called by `umberto health`, `umberto checkpoint`, and every CLI command exit. If that
lock is held by the worker or another CLI process, you just deleted its lock. Delete
the whole block; if a lock is needed for local mode, delete only a lock file whose
contents match *this* process's PID — and since local Qdrant mode is retired, just
remove it.

### 2.13 Collection delete/rename
`collection_manager.delete_collection` must also: delete the Qdrant collection,
remove the Tantivy index dir, sidecar, and checkpoint dir. `update_collection` rename
must move those three as well (or forbid rename with a clear message). Otherwise the
GUI "Delete" button deletes a JSON entry and leaves all data behind.

### 2.14 Embedding model caching
Add a module-level cache in `index_service.py`:
```python
_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}
def _get_model(name, device) -> SentenceTransformer:
    key = (name, device)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = SentenceTransformer(name, device=device)
    return _MODEL_CACHE[key]
```
Effect: worker doesn't re-instantiate per job; GUI with N collections on the same
model uses one copy; `close()` must *not* evict cache entries shared by other services.

### 2.15 Per-batch `empty_cache`
`torch.cuda.empty_cache()` per batch (line 632) forces the caching allocator to
sync + return memory to the OS every batch; on a corpus of thousands of chunks this is
a large fraction of encode time. Remove it from the hot loop; keep a single
`empty_cache()` before model switch/shutdown and rely on the existing OOM-retry path.
(Retire the "fragmentation" rationale: the caching allocator exists precisely for this.)

### 2.16 Sidecar I/O
Stop rewriting the whole `indexed_files` JSON per document. Options: JSON-lines
append + periodic compact, or SQLite (`indexed_files(path TEXT PRIMARY KEY,
indexed_at)`). Make every persistent JSON write atomic
(`write tmp → os.replace`): `settings.json`, `collections.json`, `index_metadata.json`,
checkpoints, `indexing_jobs.json`.

### 2.17 Auth
- Qdrant: set `QDRANT__SERVICE__API_KEY` in compose + installer `docker run`, pass
  `api_key=` to `QdrantClient` (from `settings.json`/env `QDRANT_API_KEY`).
- Streamlit: `--server.address 127.0.0.1` in all install paths + compose `expose`
  instead of `ports` where a local UI is intended; document an auth reverse proxy for
  remote access. Streamlit has no built-in auth — don't expose 8501 to a LAN.

### 2.18 Missing migration script
Implement `scripts/migrate_data_dir.py` (move old `./data/` layout into
`APP_DATA_DIR`) or remove every reference (installers + GUI settings tab).

---

## 3. P2 items worth fixing (short notes)

- **Text stored in both Qdrant payload and Tantivy.** Pick one source of truth.
  Recommendation: keep `text` in Qdrant payload (MCP `get_document`, snippet
  fallback, full-text enrichment all read it) and make Tantivy's `text` field
  *indexed, not stored* — halves keyword-index size and removes one copy of every
  chunk from disk.
- **`prune_orphans` / `sync_tantivy` round-trips.** Prune: one filtered scroll
  (`file_path` not in missing set) + one `delete_by_filter` per doc (or batch the
  point-ID deletes). Sync: collect all unsynced docs in the already-fetched scroll,
  add in one `add_documents` batch, single commit.
- **`list_indexed_documents` full-scrolls Qdrant** although the sidecar (and
  `get_indexed_files_fast`) already holds the file list — use the sidecar; only fall
  back to scroll when the sidecar is missing.
- **Extractors:** cap input size (configurable, e.g. 100 MB default) with a clear
  "file too large" IndexedDocument error; add per-file timeout (thread or subprocess)
  so one corrupt PDF can't hold a worker job; fix the supported-extension lists
  (drop `.doc` or add an extractor, add `.odt` to worker/CLI).
- **`health_check`** — initialize `self.embedding_device = self.config.embedding_device`
  in `__init__`; replace bare `except: pass` in `get_stats` with logged, typed catches.
- **QdrantManager:** remove the silent `:memory:` fallback (fail loud); remove local
  mode entirely (retire-local-mode commit left dead code, including the Windows-broken
  `fcntl` close); create payload indexes in `initialize_collection`; detect
  dimension mismatch on init and raise "re-index required (model changed from X to Y)"
  instead of letting search 400.
- **GUI:** fix the `text_lookup` snippet logic (actually keep the highest-scoring hit),
  move embedding pre-warm to a background `st.cache_resource` worker thread (never block
  the Streamlit script thread on model load), cache per-collection doc counts.
- **MCP:** cap `get_document` payload (e.g. 256 KB + truncation flag); OR-join list
  filters; doc-dedup keyword results; consider a long-lived HTTP MCP service in compose
  (then the model cache in 2.14 pays off).
- **Docker:** pin `qdrant/qdrant:v1.16.3` everywhere (installers currently pull
  `latest`); add a GPU compose profile (`deploy.resources.reservations.devices` with
  NVIDIA driver) since GPU indexing is the headline feature; Dockerfile: runtime deps
  only, `--extra-index-url` torch note or CPU wheel for the default image,
  `USER umberto`.
- **Requirements:** split `requirements.txt` (runtime) vs `requirements-dev.txt`
  (pytest/black/ruff/mypy/pytest-xvfb); **remove `torchvision`, `scikit-learn`,
  `dataclasses-json`** (verified unused); fix the header URL; consider upper bounds on
  `transformers`/`sentence-transformers` for reproducibility.

---

## 4. P3 / hygiene

- Delete the duplicate `missing_doc_ids` block (`index_service.py:1184-1186`),
  duplicate `collection_name = getattr(...)` in `commands.py`, the never-used
  `ThreadPoolExecutor`, `scripts/check_payload.py`, legacy `scripts/install_service.*`.
- Add a `.gitignore` section for `.coverage*`, `.history/`, `.omc/`, `.playwright-mcp/`,
  `nul`, `sieve_output.txt`, `_search_output.json`; either commit `start_mcp.sh`
  (fixed: use the repo's venv python, no hardcoded `/mnt/d` path) or document MCP
  startup in the README and delete it.
- `pytest.ini`: remove `asyncio_mode` (pytest-asyncio not a dep) or add the dep; drop
  the blanket DeprecationWarning filter; set coverage `data_file`.
- `_encode_with_oom_retry`: match `torch.OutOfMemoryError` (or "out of memory") only,
  not any message containing `"cuda"`.
- `QdrantManager.DEFAULT_CONFIG` shared mutable → build per-instance.
- `upsert_embeddings` stops mutating caller payloads (`payload["point_id"]`).
- `file_lock.py` docstring: remove the stray Chinese text.
- Tantivy `optimize()`: currently disabled because of Rust stack-overflow crashes —
  either run merges in a separate short-lived process, or schedule
  `umberto rebuild-keyword` periodically; at minimum surface segment count in
  `get_stats` so the drift is visible.

---

## 5. Installation & management improvement plan

This is the second half of the ask, and it's where the user-visible value is highest.
Current state: **five** overlapping ways to install (compose, three per-OS scripts,
legacy `install_service.*`, WSL wrapper), three checkpoint locations, two worker
lifetimes (service vs on-demand), no auth, no `doctor`, no backup story, a migration
script that doesn't exist, and dev deps in every install.

### 5.1 One canonical install story
1. **Keep exactly one installer per OS** (`scripts/install/install_{windows,linux,macos}`),
   each doing: deps → venv (runtime requirements only) → Qdrant (pinned `v1.16.3`,
   with API key) → worker (correct user + data dir) → UI (bound to 127.0.0.1) →
   final `umberto doctor` run that must pass before the script prints success.
   Delete `scripts/install_service.*` (superseded) and the misleadingly named
   `start_qdrant_docker.bat` (it starts everything).
2. **Windows script hardening:** check `$LASTEXITCODE` after every native call
   (`pip install`, `py -m venv`, `git`), fail fast; guard the Python-version parse
   against empty output; register the worker to run as the *current user* (or set
   `UMBERTO_DATA_DIR` explicitly in the service) — see 2.10; pin the Qdrant image.
3. **Linux:** keep the systemd-user + linger approach (it's the good one); replace
   `curl | sh` for Docker with a package-manager install where possible; pin the image.
4. **Docker as an *alternative*, not a parallel universe:** `docker compose` should be
   the "I don't want native installs" path and should include the MCP service. It must
   not assume the native worker also exists. Document the rule: *either* compose
   *or* the native installer, never both (they collide on 6333/8501 and double-index).
5. **GPU story:** one documented flag per path — `--gpu` / `UMBERTO_GPU=1` — that
   installs the cu121 torch wheel natively or adds the NVIDIA compose profile.
   Today the "GPU-accelerated" headline is a manual `pip install` footnote.

### 5.2 A real management CLI
The app is operated by scripts and a GUI; agents operate it by CLI. Add:

```
umberto doctor          # docker/qdrant reachability + auth, data dir perms, service
                        # status, disk space, GPU + torch build, model cache present,
                        # checkpoint state, tantivy segment count. Non-zero exit on any failure.
umberto status          # one screen: worker (alive/pid/job), qdrant (points/collections),
                        # tantivy (docs), per-collection sidecar counts, GPU mem.
umberto backup --dir D  # Qdrant snapshot API + sidecars + collections.json + checkpoints.
umberto restore D
umberto logs            # tail worker journal / stderr + last error log.
umberto collections ls|rm|rename   # rm/rename must do the data cleanup from 2.13.
```
`doctor` alone would have caught: missing migrate script, service-vs-user data dir
split, unpinned Qdrant, no-auth exposure, stale checkpoints.

### 5.3 State layout (make it boring)
```
APP_DATA_DIR/
  settings.json            # atomic writes
  collections.json         # atomic writes
  qdrant/                  # ONLY for local mode (to be deleted) — in docker mode this dir holds nothing but the lock
  tantivy/<collection>/
  collections/<collection>/index_metadata.json   # or SQLite
  checkpoints/<collection>/active_checkpoint.json (+ last N backups)
  indexing_jobs.json
  worker_status.json       # heartbeat, written by a timer, not the progress callback
  logs/
```
Rules: one checkpoint per collection, one location; every file written atomically;
`umberto doctor` verifies layout and reports anything else as legacy → migrate.

### 5.4 Correctness fixes that are purely "management"
- Unify supported-file lists in one place (`src/corpus/scanner.py` is the natural
  home) and consume it from worker + CLI + GUI.
- `IndexConfig.tantivy_path` per-collection scoping currently only triggers for the
  exact default base dir — scope for *any* base under `APP_DATA_DIR`.
- `save_data_dir`/`save_qdrant_url` should update in-memory state or loudly print the
  exact restart command; the GUI already prints it — do the same in CLI.
- `umberto index --new-only` currently builds a throwaway service just to read the
  sidecar — a plain sidecar read (SQLite/JSON) is milliseconds.

### 5.5 Test gaps to close (tests/ exists and is decent — add regression tests for:)
1. re-indexing a changed document does not duplicate Tantivy chunks (2.1);
2. batch and single-doc indexing produce the same point IDs (2.2);
3. `search(mode="keyword")` works with `skip_embedding=True` and with the model
   unloadable (2.3);
4. query_filter with list/str/int/bool values returns expected points (2.4);
5. queries and filter values containing `" ( ) : & |` don't break or inject (2.5);
6. stale checkpoint from a different dir is not silently resumed (2.6);
7. two concurrent `submit_job` calls both survive (2.9);
8. worker heartbeat keeps status fresh during a simulated slow encode (2.9);
9. `delete_collection` removes Qdrant collection + Tantivy dir + sidecar (2.13);
10. GUI Remove button deletes the correct doc (2.11).

---

## 6. Recommended order of attack

1. **Data integrity first** (a corrupted/duplicating index undermines everything):
   Tantivy keyword schema + rebuild (2.1), unified point IDs (2.2), collection
   delete/rename cleanup (2.13), atomic writes everywhere (2.16).
2. **Search correctness**: `search()` modes (2.3), Qdrant filters (2.4), safe query
   building (2.5), CLI pagination (P2).
3. **Checkpoint/worker lifecycle** (2.6–2.9, 2.10) — this is the "flakiness" cluster.
4. **Performance**: model cache (2.14), drop per-batch `empty_cache` (2.15),
   sidecar incremental (2.16), text-in-one-place (P2), prune/sync round-trips (P2).
5. **Security & install**: auth (2.17), installer hardening (5.1), `doctor`/`status`
   (5.2), requirements split + dead deps (3), repo hygiene (4).

Estimated effort: items 1–3 are ~1–2 weeks of focused work with high reliability
payoff; 4 is incremental; 5 is mostly scripting/docs.

---

*Generated by full-codebase review (no diff). Line numbers verified against the
checked-out tree on 2026-11-26; function-level references are exact even where
surrounding lines may shift.*
