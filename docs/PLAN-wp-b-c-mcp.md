# PLAN — WP-B (MCP reliability/lean service) + WP-C (final measurement)

Approved scope (user, m04979/m05263): WP-A fusion fix (DONE, `7d22bc2`) → WP-B → WP-C.
Standing pattern (user, m02214): plan → TDD → measure impact.

## WP-B1 — `list_indexed_documents` fast path (38 s → target < 2 s)

**Measured problem**: 1.5 M-point Qdrant scroll = 38 s; scroll is RPC-bound
(151 pages × ~0.2 s), payload narrowing does NOT help (doc_id-only scroll = 29.6 s).

**Design** (evidence gathered live, 2026-12-17):
- Qdrant facet API: `client.facet(key="doc_id", exact=True, limit=1_000_000)` returns
  ALL 12 924 doc_id→chunk-count pairs in **0.5 s** (verified on live collection).
- Sidecar `index_metadata.json → indexed_file_stats` (loads in 0.05 s) has
  `{file_path: {mtime, size, hash}}`.
- `doc_id = "doc_" + md5(file_path)[:12]` — verified in source
  (`index_service.py:1365`) and 50/50 live points.
- `title == Path(file_path).stem` for ~98 % of docs (57/3000 sampled mismatches —
  some carry parsed-metadata or junk titles like `'test'`). Accepted trade-off:
  listing is an inventory view; search/get_document keep exact payload titles.
- Docs in facet but missing from sidecar (mid-index) → included as
  `("", doc_id, count, 0.0)` (matches existing fallback convention).
- Docs in sidecar but missing from facet (deleted/unindexed) → excluded.
- **Fallback**: any facet failure/truncation → legacy full scroll (kept verbatim
  as `_list_indexed_documents_scroll`).

## WP-B2 — Lean MCP service, no thrashing

- `IndexConfig.read_only: bool = False` (new). When True, `__init__` skips
  disk probe, `_init_extractor`, `_init_ocr` (MCP/CLI-search never index).
- `src/mcp/server.py`: remove `_ensure_search_service` (close+recreate thrash when
  a light service preceded search); single `_get_service(collection, ctx)` creating
  `skip_embedding=False` (embedding is lazy + background-prewarmed;
  `search()` calls `_ensure_embedding_loaded()` at `index_service.py:1719`) and
  `read_only=True`. Update call sites :307, :359.
- CLI `search_commands._create_service`: add `read_only=True` (all 5 call sites
  are read-only ops: search ×3, list, doc-get/doc-pull).

## WP-B3 — Launch reliability

- `server.py`: guard `from mcp.server.fastmcp import FastMCP, Context` with
  try/except; `main()`/`main_http()` exit 1 with a friendly multi-line message
  (umberto.cmd launcher / venv python / pip install) when the `mcp` package is
  missing. Public helper `print_missing_mcp_error()` for reuse.
- CLI: new `mcp` subcommand (`--http`, `--host`, `--port`) → `cmd_mcp` in
  `commands.py` delegates to `src.mcp.server`; friendly error when deps missing.
  (`umberto.cmd` already resolves `.venv\Scripts\python.exe`.)
- README "Running the MCP Server": Windows-first (`umberto.cmd mcp`), venv note
  for `python -m`, troubleshooting line for `ModuleNotFoundError: No module named 'mcp'`.

## WP-C — Final measurement pass

- Re-run `tmp_mcp_probe.py` (cold search, warm search, list_documents, keyword)
  → before/after table (baseline: cold >240 s, warm 15.7 s, list_documents 38 s).
- Time CLI `list` before/after.
- Full pytest suite (venv python; baseline 645 passed / 27 skipped).
- Ranking unaffected (facet change is listing-only; WP-A fusion untouched) —
  no bake-off re-run needed.

## TDD order

1. RED: `tests/test_list_fast_path.py` (5 cases) + `tests/test_mcp_lean.py` (6 cases).
2. GREEN: index_service (config field, __init__ guards, fast path + fallback rename),
   server.py (single _get_service, import guard, main guards), commands.py (mcp
   subcommand + cmd_mcp), search_commands.py (read_only), README.
3. Suite green → commit.
4. WP-C measurements → report.