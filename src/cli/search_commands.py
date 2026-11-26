"""
CLI search, retrieval and document-access commands for agent usage.

Commands:
  search      Hybrid or keyword-only search across indexed documents
  list        List all indexed documents
  doc-get     Get full text of a document by doc_id
  doc-pull    Get original file path of a document by doc_id

All commands support --json for machine-parseable output (agent use).
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from typing import Any, Dict, List

from src.services.index_service import UnifiedIndexService, IndexConfig, SearchResult
from src.services.query_builder import build_tantivy_query, QueryBuildError
from src.services.document_extractor import DocumentExtractor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_service(collection: str, keyword_only: bool = False) -> UnifiedIndexService:
    """Create service with appropriate config.

    Qdrant runs in Docker — local mode is retired.
    For keyword-only mode, skip_embedding=True prevents the embedding model
    from loading (torch / sentence-transformers remain unimported).
    """
    config = IndexConfig()
    config.collection_name = collection
    config.skip_embedding = keyword_only
    config.qdrant_connection_mode = "docker"
    return UnifiedIndexService(config)


def _output_json(data: Any) -> None:
    """Write JSON-serializable data to stdout.

    Uses UTF-8 encoding to avoid cp1250 charmap errors on Windows.
    """
    import io

    try:
        # If stdout is a real file (terminal), wrap buffer in UTF-8 writer
        if hasattr(sys.stdout, "buffer") and not isinstance(sys.stdout, io.StringIO):
            stdout = io.TextIOWrapper(
                sys.stdout.buffer, encoding="utf-8", errors="replace"
            )
        else:
            stdout = sys.stdout  # pytest capture / StringIO
    except Exception:
        stdout = sys.stdout

    json.dump(data, stdout, indent=2, ensure_ascii=False, default=str)
    stdout.write("\n")
    stdout.flush()


def _search_result_to_dict(r: SearchResult) -> Dict[str, Any]:
    """Convert unified SearchResult to a JSON-safe dict."""
    d: Dict[str, Any] = {
        "doc_id": r.doc_id,
        "chunk_id": r.chunk_id,
        "file_path": r.file_path,
        "title": r.title,
        "text": r.text,
        "semantic_score": round(r.semantic_score, 4),
        "keyword_score": round(r.keyword_score, 4),
        "final_score": round(r.final_score, 4),
        "rank": r.rank,
        "source": r.source,
    }
    # Include metadata fields when present
    if r.doi:
        d["doi"] = r.doi
    if r.article_title:
        d["article_title"] = r.article_title
    if r.journal:
        d["journal"] = r.journal
    if r.journal_abbrev:
        d["journal_abbrev"] = r.journal_abbrev
    if r.authors:
        d["authors"] = r.authors
    if r.keywords:
        d["keywords"] = r.keywords
    if r.publication_year is not None:
        d["publication_year"] = r.publication_year
    if r.retracted is not None:
        d["retracted"] = r.retracted
    return d


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_search(args: argparse.Namespace) -> int:
    """Search in hybrid, semantic or keyword mode."""
    service = None
    try:
        # Parse --filter JSON string
        query_filter = None
        if hasattr(args, 'filter') and args.filter:
            try:
                query_filter = json.loads(args.filter)
            except json.JSONDecodeError as e:
                print(f"ERROR: Invalid --filter JSON: {e}", file=sys.stderr)
                return 1

        mode = getattr(args, "mode", "hybrid") or "hybrid"
        if getattr(args, "keyword_only", False):
            mode = "keyword"

        service = _create_service(args.collection, keyword_only=(mode == "keyword"))

        if mode == "keyword":
            # Fast path: no embedding model loaded
            if not service.tantivy:
                print("ERROR: Tantivy keyword search not available", file=sys.stderr)
                return 1

            try:
                keyword_query_str = build_tantivy_query(args.query, query_filter)
            except QueryBuildError as e:
                print(f"ERROR: invalid query/filter: {e}", file=sys.stderr)
                return 1

            tantivy_results = service.tantivy.search(
                query_str=keyword_query_str,
                limit=args.top_k,
                offset=args.offset,
            )
            results = [
                SearchResult(
                    doc_id=r.doc_id,
                    chunk_id=r.chunk_id,
                    file_path=r.file_path,
                    title=r.title,
                    text=r.text,
                    keyword_score=r.score,
                    final_score=r.score,
                    rank=i + 1,
                    source="keyword",
                )
                for i, r in enumerate(tantivy_results[: args.top_k])
            ]
        else:
            results = service.search(
                query=args.query, top_k=args.top_k, offset=args.offset,
                query_filter=query_filter, mode=mode,
            )

        if args.json:
            _output_json([_search_result_to_dict(r) for r in results])
        else:
            print(f"\nResults for \"{args.query}\" ({len(results)} found):")
            print("=" * 60)
            for r in results:
                print(f"  [{r.rank}] {r.title}")
                print(f"       File:  {r.file_path}")
                print(f"       Score: {r.final_score:.4f} ({r.source})")
                snippet = r.text[:200].replace("\n", " ") + ("..." if len(r.text) > 200 else "")
                print(f"       Text:  {snippet}")
                print()

        return 0

    except Exception as e:
        logger.exception("Search failed")
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        if service:
            service.close()


def cmd_list(args: argparse.Namespace) -> int:
    """List all indexed documents."""
    service = None
    try:
        service = _create_service(args.collection, keyword_only=True)

        documents = service.list_indexed_documents()

        if args.json:
            _output_json([
                {"file_path": fp, "title": t, "chunks": c, "mtime": m}
                for fp, t, c, m in documents
            ])
        else:
            count = len(documents)
            print(f"\nIndexed Documents ({count:,} total):")
            print("=" * 60)
            for fp, title, chunks, mtime in sorted(documents, key=lambda x: x[0]):
                print(f"  {title}")
                print(f"       Path:   {fp}")
                print(f"       Chunks: {chunks:,}")
                if mtime:
                    print(f"       Modified: {datetime.fromtimestamp(mtime).isoformat()}")
                print()

        return 0

    except Exception as e:
        logger.exception("List failed")
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        if service:
            service.close()


def cmd_doc_get(args: argparse.Namespace) -> int:
    """Get full text of a document by doc_id."""
    service = None
    try:
        service = _create_service(args.collection, keyword_only=True)

        if not service.qdrant:
            print("ERROR: Qdrant not available", file=sys.stderr)
            return 1

        chunks = service.qdrant.get_points_by_doc_id(args.doc_id)

        if not chunks:
            print(f"ERROR: Document '{args.doc_id}' not found", file=sys.stderr)
            return 1

        # Reconstruct full text from chunks sorted by chunk_index
        def _chunk_sort_key(c):
            meta = c.payload.get("metadata", {})
            if isinstance(meta, dict):
                return meta.get("chunk_index", 0)
            return 0

        chunks.sort(key=_chunk_sort_key)
        full_text = "\n\n".join(c.payload.get("text", "") for c in chunks)
        file_path = chunks[0].payload.get("file_path", "")
        title = chunks[0].payload.get("title", args.doc_id)

        if args.json:
            _output_json({
                "doc_id": args.doc_id,
                "file_path": file_path,
                "title": title,
                "chunks": len(chunks),
                "text": full_text,
            })
        else:
            print(f"\nDocument: {title}")
            print(f"  Doc ID:   {args.doc_id}")
            print(f"  File:     {file_path}")
            print(f"  Chunks:   {len(chunks)}")
            print(f"  Length:   {len(full_text):,} chars")
            print("=" * 60)
            print(full_text)

        return 0

    except Exception as e:
        logger.exception("Document get failed")
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    finally:
        if service:
            service.close()


def cmd_doc_pull(args: argparse.Namespace) -> int:
    """Get original file path of a document by doc_id."""
    service = None
    try:
        service = _create_service(args.collection, keyword_only=True)

        if not service.qdrant:
            print("ERROR: Qdrant not available", file=sys.stderr)
            return 1

        chunks = service.qdrant.get_points_by_doc_id(args.doc_id)

        if not chunks:
            print(f"ERROR: Document '{args.doc_id}' not found", file=sys.stderr)
            return 1

        file_path = chunks[0].payload.get("file_path", "")
        title = chunks[0].payload.get("title", args.doc_id)

        if args.json:
            _output_json({
                "doc_id": args.doc_id,
                "file_path": file_path,
                "title": title,
            })
        else:
            print(f"Document: {title}")
            print(f"  Path: {file_path}")

        return 0

    except Exception as e:
        logger.exception("Document pull failed")
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# Parser wiring
# ---------------------------------------------------------------------------

def create_search_parsers(subparsers) -> None:
    """Add search/list/doc-* subparsers to the main CLI parser."""

    # search
    p = subparsers.add_parser("search", help="Search indexed documents (hybrid, semantic or keyword)")
    p.add_argument("query", type=str, help="Search query")
    p.add_argument("--top-k", type=int, default=10, help="Max results (default: 10)")
    p.add_argument("--offset", type=int, default=0, help="Result offset for pagination (default: 0)")
    p.add_argument("--mode", type=str, default="hybrid",
                   choices=["hybrid", "semantic", "keyword"],
                   help="Search mode: hybrid (default), semantic (Qdrant only) or keyword (Tantivy only, no embedding model)")
    p.add_argument("--keyword-only", "-k", action="store_true",
                   help="Keyword-only search (alias for --mode keyword; fast, no embedding model loaded)")
    p.add_argument("--json", action="store_true", help="Output as JSON (for agent use)")
    p.add_argument("--collection", type=str, default="umberto",
                   help="Collection name (default: umberto)")
    p.add_argument("--filter", type=str, default=None,
                   help='JSON metadata filter: --filter \'{"journal_abbrev": "sensors", "publication_year": 2023}\'')
    p.set_defaults(func=cmd_search)

    # list
    p = subparsers.add_parser("list", help="List all indexed documents")
    p.add_argument("--json", action="store_true", help="Output as JSON (for agent use)")
    p.add_argument("--collection", type=str, default="umberto",
                   help="Collection name (default: umberto)")
    p.set_defaults(func=cmd_list)

    # doc-get
    p = subparsers.add_parser("doc-get", help="Get full text of a document by doc_id")
    p.add_argument("--doc-id", type=str, required=True, help="Document ID to retrieve")
    p.add_argument("--json", action="store_true", help="Output as JSON (for agent use)")
    p.add_argument("--collection", type=str, default="umberto",
                   help="Collection name (default: umberto)")
    p.set_defaults(func=cmd_doc_get)

    # doc-pull
    p = subparsers.add_parser("doc-pull", help="Get original file path of a document by doc_id")
    p.add_argument("--doc-id", type=str, required=True, help="Document ID to retrieve")
    p.add_argument("--json", action="store_true", help="Output as JSON (for agent use)")
    p.add_argument("--collection", type=str, default="umberto",
                   help="Collection name (default: umberto)")
    p.set_defaults(func=cmd_doc_pull)
