# WP-B / WP-C — MCP Server Fixes & Measurement Report

Date: 2026-12-17 · Branch: master · WP-B commit: `d74d28d`

## Changes (WP-B)

1. **Fast listing** (`src/services/index_service.py`): `list_indexed_documents` now
   enumerates documents via a Qdrant facet count (one request for all
   `doc_id`s) joined against the local sidecar for metadata — instead of
   scrolling all ~1.5M chunks. Legacy scroll path kept as fallback on facet
   failure or result truncation. Count parity verified: 12,924 = 12,924.
2. **Lean read-only MCP service** (`src/mcp/server.py`): one service instance
   per process (`read_only=True` → no DocExtractor/OCR init;
   `skip_embedding=False` so keyword-only and hybrid/semantic search share the
   same instance). This removes the service close/recreate thrash when a
   client alternated between `keyword` and `hybrid` search calls.
3. **Friendly MCP launch errors** + new CLI subcommand `umberto mcp`
   (`--http`, `--host`, `--port`): when the `mcp` package is missing, the CLI
   exits 1 with an actionable message instead of a traceback.
4. **CLI search services are read-only** (`src/cli/search_commands.py`).

## Measurements (WP-C)

### MCP probe (`tmp_mcp_probe.py`, stdio client) — before → after

| Operation | Before | After |
|---|---|---|
| initialize (server spawn + handshake) | — | 1.4 s |
| list_documents (all, 12,924 docs / 3.1 MB) | 38 s | **2.8 s (13.6×)** |
| list_documents (filtered) | 38 s | 1.1 s |
| search hybrid (warm service) | 15.7 s | **0.1 s** |
| search hybrid right after keyword search | slow (thrash) | **0.1 s (thrash eliminated)** |
| search keyword-only | — | 0.0 s |
| get_stats / get_document / get_file_path / list_collections | — | 0.2 / 0.1 / 0.0 / 0.0 s |
| search hybrid (cold service, fresh process) | > 240 s (client timeout) | see breakdown below |

Probe artifact note: the probe's "WARM" call measured 81.5 s because it queued
server-side behind the still-processing COLD call (client timed out at 240 s;
the server finished the cold call at ~322 s). True warm cost is 0.1 s.

### Cold-start phase breakdown (read-only Zotero service)

| Phase | Warm OS cache | Probe run (cold OS cache) |
|---|---|---|
| module import | 0.2 s | — |
| service init (qdrant connect + tantivy open) | 3.0 s | fast |
| `import torch` + embedding model load | 36.8 s | **~4 m 45 s** (torch import ~4 m 10 s + HF hub check ~35 s + model load ~19 s + first CUDA inference ~6 s) |
| first search (embed + qdrant + keyword + fusion) | 3.7 s | — |
| **total** | **43.7 s** | **~322 s** |

WP-B removed extractor/OCR init from the cold path. The remaining cold cost is
dominated by `import torch` from the HDD-resident `.venv` with a cold OS file
cache, plus ~35 s of HF Hub metadata round-trips even when the model is cached.

### CLI

`umberto list --json --collection Zotero`: **11.2 s** wall (≈8 s interpreter +
service init, ≈2.8 s facet listing), 12,924 documents — was ~46 s+ before
(38 s scroll + init).

### Tests

Full suite: **658 passed, 27 skipped** (was 584 passed before this work).
New: `tests/test_list_fast_path.py` (6), `tests/test_mcp_lean.py` (7).
`tests/test_payload_narrowing.py` updated to force the scroll-fallback path
(facet mocked to fail) so the R17 payload narrowing stays covered.

## Recommendations (measured, not yet implemented)

1. **Offline model load** — when the model is already in the HF cache, pass
   `local_files_only=True` (or set `HF_HUB_OFFLINE=1`) with an online fallback.
   Saves ~35 s on every cold start. Low risk.
2. **Move `.venv` (at least torch) to SSD** — the ~4 min cold `import torch`
   is HDD-bound; on SSD it is seconds. Environment-level fix, no code change.
3. **Eager prewarm at MCP server startup** (lifespan) — pays torch/model cost
   during server spawn instead of the first semantic tool call; trade-off:
   slower `initialize` handshake.
4. Real MCP clients (e.g. Claude Desktop) often time out tool calls at 60–120 s,
   shorter than the ~322 s true cold cost — mitigations 1–3 are what make cold
   semantic search reliable in practice, not the probe numbers alone.