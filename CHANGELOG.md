# Changelog

All notable changes to Umberto are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); every version is tagged
`vX.Y.Z` in git and published as a GitHub release. The single source of truth for
the current version is [`src/_version.py`](src/_version.py).

## [1.0.0] - 2026-12-21

First tagged release.

### Added
- **Hybrid document search** — GPU-accelerated semantic embeddings (PyTorch/CUDA)
  stored in Qdrant, fused with a Tantivy keyword index for hybrid / semantic /
  keyword-only modes.
- **Document extraction & OCR** — PDF, DOCX, EPUB, DJVU, ODT, TXT and more, with
  automatic OCR fallback for scanned PDFs/DJVUs (Pleias-OCR ONNX), per-page
  crash-resilient persistence, and an isolated per-file OCR worker.
- **Streamlit web UI** — Search, Documents, Collections, Duplicates and Settings
  tabs, with English/Polish localisation.
- **MCP server** — stdio and streamable-HTTP transports for agent integration.
- **Background indexing worker** — file-locked job queue with checkpointing,
  automatic resume, and incremental (`--new-only`) re-indexing.
- **Collection maintenance** — duplicate detection, orphan pruning, and a full
  corrupt/unextractable-file log surfaced in the UI.
- **CLI** — `umberto index | search | list | doc-get | doc-pull | extract |
  deduplicate | prune | health | checkpoint | rebuild-keyword | mcp | version`.
- **Cross-platform install** — Windows (PowerShell), Linux and macOS (bash)
  installers, plus Docker / docker-compose for Qdrant and the full stack.
- **Version reporting** — `umberto version` and the version in the Streamlit
  sidebar, backed by `src/_version.py` as the single source of truth.
- **Release tooling** — `scripts/release.py` cuts a versioned GitHub release
  (version bump + changelog + annotated tag + `gh` publish) for every OS.