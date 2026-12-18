"""
Umberto MCP Server

Exposes document search and retrieval as MCP tools.
Run with: python -m src.mcp.server (stdio) or python -m src.mcp.server --http (HTTP)
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure src is importable
_src_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

try:
    from mcp.server.fastmcp import FastMCP, Context
except ImportError:  # pragma: no cover — production path; tests monkeypatch
    # The 'mcp' package is absent from this interpreter. Keep the module
    # importable so entry points can print an actionable message instead of
    # a bare ImportError traceback (WP-B).
    FastMCP = None  # type: ignore[assignment]
    Context = None  # type: ignore[assignment]
from src.services.query_builder import build_tantivy_query, QueryBuildError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# WSL2 path translation
# ---------------------------------------------------------------------------

def _is_wsl() -> bool:
    """Detect if running under Windows Subsystem for Linux."""
    if os.name != "posix":
        return False
    try:
        with open("/proc/version", "r") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def _win_to_wsl(path: str) -> str:
    """Translate a Windows path to WSL2 format.

    'D:\\papers\\doc.pdf' -> '/mnt/d/papers/doc.pdf'
    'C:/Users/foo/bar'   -> '/mnt/c/Users/foo/bar'
    """
    p = path.replace("\\", "/")
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:]
        return f"/mnt/{drive}{rest}"
    return path


def _resolve_file_path(file_path: str) -> str:
    """Resolve a file path, translating Windows paths to WSL2 if needed."""
    if os.path.isfile(file_path):
        return file_path
    if _is_wsl():
        translated = _win_to_wsl(file_path)
        if os.path.isfile(translated):
            return translated
    return file_path


# ---------------------------------------------------------------------------
# Lifespan context
# ---------------------------------------------------------------------------

@dataclass
class AppContext:
    """Shared state across tool calls."""
    services: Dict[str, Any] = field(default_factory=dict)
    # Guards ctx.services against concurrent construction: the warmup
    # thread and event-loop tool calls can race on the same collection,
    # and construction loads the embedding model — it must happen once.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    warmup_state: str = "pending"   # pending | done | failed
    warmup_error: Optional[str] = None


def _get_service(collection: str, ctx: AppContext):
    """Get or create the single UnifiedIndexService for a collection.

    WP-B: ONE lean service per collection for the server's lifetime — the
    old split (embedding-less service for metadata tools, close+recreate
    when a search arrived) thrashed the expensive init path on every
    metadata-then-search sequence. The service is read-only (never
    indexes: no extractor, no OCR, no disk probe) but embedding-capable
    (semantic search loads the model lazily; the construction-time
    pre-warm thread keeps the first search fast).
    """
    from src.services.index_service import UnifiedIndexService, IndexConfig

    with ctx.lock:
        if collection in ctx.services:
            return ctx.services[collection]

        config = IndexConfig()
        config.collection_name = collection
        config.qdrant_connection_mode = "docker"
        config.read_only = True         # search-only consumer — never indexes
        config.skip_embedding = False   # semantic search needs the embedding model

        svc = UnifiedIndexService(config)
        ctx.services[collection] = svc
        return svc


def _default_collections() -> List[str]:
    """Collections to pre-build during warmup: Zotero if present, else none.

    Warming every collection would load one embedding model per collection
    at startup; the others stay lazy (first search pays the build cost).
    """
    try:
        from src.services.collection_manager import CollectionManager
        names = CollectionManager().get_collections_list()
    except Exception:
        return []
    return ["Zotero"] if "Zotero" in names else []


def _warmup_worker(ctx: AppContext,
                   collections: Optional[List[str]] = None) -> None:
    """Background warmup for the persistent HTTP server.

    Preloads the heavy import graph, then pre-builds the default
    collection's service (embedding model included) so the first tool
    call is fast. Runs on its own thread: the event loop stays free to
    serve, and the HTTP transport has no stdio-pipe DLL deadlock (the
    LoadLibraryExW hang only reproduces under stdio). Failures are
    recorded, never raised — lazy _get_service retries on demand.
    """
    try:
        _preload_heavy_imports()
        for name in (collections if collections is not None
                     else _default_collections()):
            _get_service(name, ctx)
        ctx.warmup_state = "done"
        logger.info("MCP warmup complete")
    except Exception as e:  # pragma: no cover — environment-dependent
        ctx.warmup_state = "failed"
        ctx.warmup_error = repr(e)
        logger.warning("MCP warmup failed: %r — services build lazily", e)


@asynccontextmanager
async def app_lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    """Manage UnifiedIndexService lifecycle."""
    ctx = AppContext()
    threading.Thread(target=_warmup_worker, args=(ctx,),
                     name="mcp-warmup", daemon=True).start()
    try:
        yield ctx
    finally:
        for svc in ctx.services.values():
            try:
                svc.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app() -> FastMCP:
    """Create and configure the FastMCP server."""
    app = FastMCP(
        "Umberto",
        lifespan=app_lifespan,
        instructions=(
            "Umberto document search server. "
            "Search indexed PDF, DOCX, EPUB and text documents using "
            "hybrid (semantic + keyword), semantic-only, or keyword-only modes. "
            "Retrieve full document text or original file contents."
        ),
    )

    # -----------------------------------------------------------------------
    # list_collections
    # -----------------------------------------------------------------------
    @app.tool()
    def list_collections(ctx: Context) -> str:
        """List all available document collections.

        Returns a JSON array of collections with their names, source folders,
        descriptions, and embedding models.
        """
        from src.services.collection_manager import CollectionManager

        try:
            mgr = CollectionManager()
            collections = mgr.get_collections()
            return json.dumps([
                {
                    "name": c.name,
                    "source_folders": c.source_folders,
                    "description": c.description,
                    "embedding_model": c.embedding_model,
                }
                for c in collections
            ])
        except Exception as e:
            logger.exception("list_collections failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # get_stats
    # -----------------------------------------------------------------------
    @app.tool()
    def get_stats(collection: str = "umberto", ctx: Context = None) -> str:
        """Get index statistics for a collection.

        Returns total documents, chunks, Qdrant points, Tantivy docs,
        unique documents, and embedding model info.
        """
        try:
            app_ctx = ctx.request_context.lifespan_context
            service = _get_service(collection, app_ctx)
            stats = service.get_stats()
            return json.dumps({
                "total_documents": stats.total_documents,
                "total_chunks": stats.total_chunks,
                "qdrant_points": stats.qdrant_points,
                "tantivy_docs": stats.tantivy_docs,
                "unique_documents": stats.unique_documents,
                "embedding_model": stats.embedding_model,
            })
        except Exception as e:
            logger.exception("get_stats failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # list_documents
    # -----------------------------------------------------------------------
    @app.tool()
    def list_documents(
        collection: str = "umberto",
        query: Optional[str] = None,
        ctx: Context = None,
    ) -> str:
        """List all indexed documents in a collection.

        Optionally filter by title substring using the query parameter.
        Returns a JSON array with file paths, titles, chunk counts, and modification times.
        """
        try:
            app_ctx = ctx.request_context.lifespan_context
            service = _get_service(collection, app_ctx)
            documents = service.list_indexed_documents()

            results = []
            for file_path, title, chunks, mtime in documents:
                if query and query.lower() not in title.lower():
                    continue
                results.append({
                    "file_path": file_path,
                    "title": title,
                    "chunks": chunks,
                    "mtime": mtime,
                })
            return json.dumps(results)
        except Exception as e:
            logger.exception("list_documents failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # search
    # -----------------------------------------------------------------------
    @app.tool()
    def search(
        query: str,
        collection: str = "umberto",
        mode: str = "hybrid",
        top_k: int = 10,
        offset: int = 0,
        filter: Optional[Dict[str, Any]] = None,
        content: str = "snippet",
        ctx: Context = None,
    ) -> str:
        """Search indexed documents.

        Modes:
          - hybrid: Combined semantic + keyword search (recommended)
          - semantic: Vector similarity search only
          - keyword: Full-text BM25 search only

        Content levels:
          - snippet: Best matching chunk (default)
          - full_text: Reconstructed full document text
          - metadata_only: No text, metadata fields only

        Filter is a dict of metadata fields, e.g.:
          {"journal_abbrev": "sensors", "publication_year": 2023}
        """
        try:
            app_ctx = ctx.request_context.lifespan_context

            if mode == "keyword":
                service = _get_service(collection, app_ctx)
                if not service.tantivy:
                    return json.dumps({"error": "Tantivy keyword search not available"})

                try:
                    keyword_query = build_tantivy_query(query, filter)
                except QueryBuildError as e:
                    return json.dumps({"error": f"invalid query/filter: {e}"})

                tantivy_results = service.tantivy.search(
                    query_str=keyword_query,
                    limit=offset + top_k,
                    offset=0,
                )
                results = []
                for i, r in enumerate(tantivy_results):
                    if i < offset:
                        continue
                    if len(results) >= top_k:
                        break
                    results.append({
                        "doc_id": r.doc_id,
                        "title": r.title,
                        "file_path": r.file_path,
                        "text": r.text if content != "metadata_only" else "",
                        "score": round(r.score, 4),
                        "source": "keyword",
                    })

                if content == "full_text" and results:
                    results = _enrich_full_text(service, results)

                return json.dumps(_dedupe_by_doc(results))

            elif mode == "semantic":
                service = _get_service(collection, app_ctx)
                if not service.qdrant:
                    return json.dumps({"error": "Qdrant not available"})

                query_embedding = service._generate_embedding([query])[0].tolist()
                qdrant_results = service.qdrant.search(
                    query_vector=query_embedding,
                    limit=offset + top_k,
                    offset=0,
                    query_filter=filter,
                )

                text_lookup: Dict[str, str] = {}
                if service.tantivy:
                    doc_ids = list({
                        r.payload.get("doc_id", "")
                        for r in qdrant_results
                        if r.payload.get("doc_id")
                    })
                    if doc_ids:
                        tantivy_hits = service.tantivy.search(
                            query_str=query,
                            limit=len(doc_ids) * 100,
                            doc_filter=doc_ids,
                        )
                        for hit in tantivy_hits:
                            if hit.doc_id not in text_lookup:
                                text_lookup[hit.doc_id] = hit.text

                results = []
                for i, r in enumerate(qdrant_results):
                    if i < offset:
                        continue
                    if len(results) >= top_k:
                        break
                    doc_id = r.payload.get("doc_id", str(r.point_id))
                    text = r.payload.get("text", "") or text_lookup.get(doc_id, "")
                    results.append({
                        "doc_id": doc_id,
                        "title": r.payload.get("title", "Unknown"),
                        "file_path": r.payload.get("file_path", ""),
                        "text": text if content != "metadata_only" else "",
                        "score": round(r.score, 4),
                        "source": "semantic",
                    })

                if content == "full_text" and results:
                    results = _enrich_full_text(service, results)

                return json.dumps(_dedupe_by_doc(results))

            else:  # hybrid
                service = _get_service(collection, app_ctx)
                results = service.search(
                    query=query, top_k=top_k, offset=offset,
                    query_filter=filter,
                )

                output = []
                for r in results:
                    entry = {
                        "doc_id": r.doc_id,
                        "title": r.title,
                        "file_path": r.file_path,
                        "text": r.text if content != "metadata_only" else "",
                        "score": round(r.final_score, 4),
                        "source": r.source,
                    }
                    # Duplicate copies (identical extracted text) — only when known
                    if getattr(r, "duplicate_count", 0):
                        entry["duplicate_count"] = r.duplicate_count
                    output.append(entry)

                if content == "full_text" and output:
                    output = _enrich_full_text(service, output)

                return json.dumps(_dedupe_by_doc(output))

        except Exception as e:
            logger.exception("search failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # get_document
    # -----------------------------------------------------------------------
    @app.tool()
    def get_document(
        doc_id: str,
        collection: str = "umberto",
        as_file: bool = False,
        ctx: Context = None,
    ) -> str:
        """Get full text of a document by doc_id.

        Reconstructs the full document from indexed chunks.
        If as_file is true and the original file exists on disk,
        reads and returns its complete contents.
        """
        try:
            app_ctx = ctx.request_context.lifespan_context
            service = _get_service(collection, app_ctx)

            if not service.qdrant:
                return json.dumps({"error": "Qdrant not available"})

            chunks = service.qdrant.get_points_by_doc_id(doc_id)
            if not chunks:
                return json.dumps({"error": f"Document '{doc_id}' not found"})

            def _sort_key(c):
                meta = c.payload.get("metadata", {})
                if isinstance(meta, dict):
                    return meta.get("chunk_index", 0)
                return 0

            chunks.sort(key=_sort_key)
            full_text = "\n\n".join(c.payload.get("text", "") for c in chunks)
            file_path = chunks[0].payload.get("file_path", "")
            title = chunks[0].payload.get("title", doc_id)

            result = {
                "doc_id": doc_id,
                "file_path": file_path,
                "title": title,
                "chunks": len(chunks),
                "text": full_text,
            }

            if as_file:
                resolved = _resolve_file_path(file_path) if file_path else ""
                if resolved and os.path.isfile(resolved):
                    try:
                        result["file_contents"] = Path(resolved).read_text(encoding="utf-8")
                        result["exists"] = True
                    except UnicodeDecodeError:
                        result["file_contents"] = Path(resolved).read_text(encoding="latin-1")
                        result["exists"] = True
                else:
                    result["exists"] = False
                    result["file_contents"] = ""

            return json.dumps(result)

        except Exception as e:
            logger.exception("get_document failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # get_file_path
    # -----------------------------------------------------------------------
    @app.tool()
    def get_file_path(
        doc_id: str,
        collection: str = "umberto",
        read_file: bool = False,
        ctx: Context = None,
    ) -> str:
        """Get the original file path for a document.

        If read_file is true and the file exists, reads and returns
        its complete contents.
        """
        try:
            app_ctx = ctx.request_context.lifespan_context
            service = _get_service(collection, app_ctx)

            if not service.qdrant:
                return json.dumps({"error": "Qdrant not available"})

            chunks = service.qdrant.get_points_by_doc_id(doc_id)
            if not chunks:
                return json.dumps({"error": f"Document '{doc_id}' not found"})

            file_path = chunks[0].payload.get("file_path", "")
            title = chunks[0].payload.get("title", doc_id)
            resolved = _resolve_file_path(file_path) if file_path else ""
            exists = resolved and os.path.isfile(resolved)

            result = {
                "doc_id": doc_id,
                "file_path": file_path,
                "title": title,
                "exists": exists,
            }

            if read_file and exists:
                try:
                    result["file_contents"] = Path(resolved).read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    result["file_contents"] = Path(resolved).read_text(encoding="latin-1")

            return json.dumps(result)

        except Exception as e:
            logger.exception("get_file_path failed")
            return json.dumps({"error": str(e)})

    # -----------------------------------------------------------------------
    # get_context
    # -----------------------------------------------------------------------
    @app.tool()
    def get_context(
        doc_id: str,
        chunk_id: str,
        collection: str = "umberto",
        context_chunks: int = 2,
        ctx: Context = None,
    ) -> str:
        """Get expanded context around a specific chunk.

        Returns surrounding chunks from the same document for deeper
        reading of a specific passage.
        """
        try:
            app_ctx = ctx.request_context.lifespan_context
            service = _get_service(collection, app_ctx)

            if not service.qdrant:
                return json.dumps({"error": "Qdrant not available"})

            all_chunks = service.qdrant.get_points_by_doc_id(doc_id)
            if not all_chunks:
                return json.dumps({"error": f"Document '{doc_id}' not found"})

            def _sort_key(c):
                meta = c.payload.get("metadata", {})
                if isinstance(meta, dict):
                    return meta.get("chunk_index", 0)
                return 0

            all_chunks.sort(key=_sort_key)

            target_idx = 0
            for i, c in enumerate(all_chunks):
                if c.payload.get("chunk_id", "") == chunk_id:
                    target_idx = i
                    break

            start = max(0, target_idx - context_chunks)
            end = min(len(all_chunks), target_idx + context_chunks + 1)
            window = all_chunks[start:end]

            chunks_out = []
            for c in window:
                chunks_out.append({
                    "chunk_id": c.payload.get("chunk_id", ""),
                    "text": c.payload.get("text", ""),
                    "chunk_index": c.payload.get("metadata", {}).get("chunk_index", 0)
                    if isinstance(c.payload.get("metadata"), dict) else 0,
                })

            title = all_chunks[0].payload.get("title", doc_id) if all_chunks else doc_id

            return json.dumps({
                "doc_id": doc_id,
                "title": title,
                "target_chunk_id": chunk_id,
                "chunks": chunks_out,
            })

        except Exception as e:
            logger.exception("get_context failed")
            return json.dumps({"error": str(e)})

    return app


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# R23: hard cap on full_text handed to an LLM — one huge document must not
# blow up the MCP response / model context.
_MAX_FULL_TEXT_CHARS = 256_000


def _dedupe_by_doc(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep only the best-scoring hit per doc_id.

    Input must already be in score order (highest first) — all search paths
    are. Without this, a chunky document can occupy most of top_k.
    """
    seen: set = set()
    out = []
    for r in results:
        doc_id = r.get("doc_id")
        if doc_id in seen:
            continue
        seen.add(doc_id)
        out.append(r)
    return out


def _enrich_full_text(service, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Replace snippet text with full reconstructed document text (capped)."""
    seen = {}
    for r in results:
        doc_id = r["doc_id"]
        if doc_id not in seen:
            seen[doc_id] = r

    full_texts: Dict[str, str] = {}
    for doc_id in seen:
        try:
            chunks = service.qdrant.get_points_by_doc_id(doc_id)
            if chunks:
                def _sort_key(c):
                    meta = c.payload.get("metadata", {})
                    return meta.get("chunk_index", 0) if isinstance(meta, dict) else 0
                chunks.sort(key=_sort_key)
                full_texts[doc_id] = "\n\n".join(c.payload.get("text", "") for c in chunks)
        except Exception:
            pass

    for r in results:
        doc_id = r["doc_id"]
        if doc_id in full_texts:
            full = full_texts[doc_id]
            if len(full) > _MAX_FULL_TEXT_CHARS:
                full = full[:_MAX_FULL_TEXT_CHARS]
                r["truncated"] = True
            r["text"] = full

    return results


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

_MCP_MISSING_MSG = (
    "The MCP server requires the 'mcp' Python package, which is not\n"
    "installed in this environment.\n"
    "\n"
    "Fix options:\n"
    "  1. Launch via the wrapper:            umberto.cmd mcp\n"
    "  2. Install into the active venv:      .venv\\Scripts\\pip install mcp\n"
    "  3. Install globally:                  pip install mcp\n"
)


def _require_fastmcp() -> bool:
    """Return True if FastMCP is available; else print an actionable error."""
    if FastMCP is None:
        print(_MCP_MISSING_MSG, file=sys.stderr)
        return False
    return True


def _preload_heavy_imports() -> None:
    """Eagerly import the service's heavy dependency graph BEFORE the
    event loop starts.

    On Windows, loading the large native DLL chains pulled in by
    numpy/torch (numpy.libs' bundled OpenBLAS + renamed MSVC runtime,
    torch's lib/*.dll) from inside a *running* stdio MCP server
    deadlocks in LoadLibraryExW: the first tool call that triggers
    ``import numpy`` hangs forever (reproduced 100%; stdlib .pyds are
    unaffected, and the same imports performed before ``app.run()`` —
    or under the HTTP transport — are unaffected). Pre-importing the
    graph at startup moves every LoadLibraryExW ahead of the loop, so
    tool-time service construction only hits sys.modules cache hits.

    Guarded: a missing/broken dependency must not keep the server from
    starting — the affected tool call surfaces the real error later.
    """
    import time as _time

    t0 = _time.time()
    loaded: List[str] = []
    failed: List[tuple] = []
    for mod in ("qdrant_client", "tantivy", "torch", "sentence_transformers"):
        try:
            __import__(mod)
            loaded.append(mod)
        except Exception as e:  # pragma: no cover — environment-dependent
            failed.append((mod, e))
    if loaded:
        logger.info(
            "Preloaded heavy imports (%s) in %.1fs",
            ", ".join(loaded),
            _time.time() - t0,
        )
    for mod, e in failed:
        logger.warning(
            "Heavy-import preload of %s failed: %r (will surface on first use)",
            mod,
            e,
        )


def main():
    """Stdio transport entry point."""
    if not _require_fastmcp():
        raise SystemExit(1)
    _preload_heavy_imports()
    app = create_app()
    app.run(transport="stdio")


def main_http():
    """HTTP transport entry point."""
    if not _require_fastmcp():
        raise SystemExit(1)
    import argparse
    parser = argparse.ArgumentParser(description="Umberto MCP Server (HTTP)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    # parse_known_args: the --http dispatch flag in __main__ is not a
    # parameter of this parser.
    args, _ = parser.parse_known_args()

    # No inline preload: the port must bind immediately (Claude Code
    # enforces a hard 30s connect timeout). The lifespan warmup thread
    # preloads imports and pre-builds services once serving has started.
    app = create_app()
    app.settings.host = args.host
    app.settings.port = args.port
    logger.info("Umberto MCP HTTP server on http://%s:%s/mcp "
                "(warmup runs in background)", args.host, args.port)
    app.run(transport="streamable-http")


if __name__ == "__main__":
    import sys as _sys

    if "--http" in _sys.argv:
        main_http()
    else:
        main()
