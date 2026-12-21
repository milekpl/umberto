"""
CLI commands for Umberto durable indexing.

Provides command-line interface for batch indexing, health checks,
and checkpoint management.
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Ensure src is importable when run directly (python commands.py)
_src_path = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from src.services.index_service import UnifiedIndexService, IndexConfig
from src.services.document_extractor import SUPPORTED_EXTENSIONS
from src.models.checkpoint import CheckpointConfig, resolve_resume
from src.config import LOGS_DIR as _LOGS_DIR


def _utf8_log_stream():
    """Return a stdout-backed stream that can encode ANY Unicode character.

    Windows consoles default to the locale codepage (cp1250 here). Logging
    document text containing characters outside it (☆ U+2606, è, Ê …) raised
    ``UnicodeEncodeError`` inside the logging handler — observed crashing the
    log stream of the 2026-12 Zotero rescue indexer. Forcing UTF-8 with
    ``errors="replace"`` guarantees no log line can ever raise again; the
    redirected log files come out valid UTF-8.
    """
    stream = sys.stdout
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
        return stream
    except (AttributeError, ValueError, OSError):
        pass
    import io
    try:
        return io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8",
            errors="replace", line_buffering=True,
        )
    except (AttributeError, ValueError, OSError):
        return stream


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for CLI output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.StreamHandler(_utf8_log_stream())
        ]
    )


def get_supported_files(input_dir: str) -> list:
    """Get list of supported files from input directory."""
    # R21: use the extractor's own supported set (single source of truth).
    input_path = Path(input_dir)

    if not input_path.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    files = []
    for ext in SUPPORTED_EXTENSIONS:
        files.extend(input_path.rglob(f"*{ext}"))

    return [str(f) for f in files]


def _wire_collection_schema(config, collection_name: str) -> None:
    """Apply a collection's metadata schema + sidecar pattern to *config*.

    Best-effort: a missing collection or broken lookup must not fail indexing.
    """
    try:
        from src.services.collection_manager import CollectionManager as _CM
        _col = _CM().get_collection(collection_name)
        if _col:
            if getattr(_col, "metadata_schema", None):
                config.metadata_schema = list(_col.metadata_schema)
            if getattr(_col, "sidecar_pattern", ""):
                config.sidecar_pattern = _col.sidecar_pattern
    except Exception:
        pass  # schema is best-effort; indexing must not fail without it


def cmd_index(args) -> int:
    """Execute the index command."""
    print("Umberto Durable Indexer v1.0")
    print("=" * 40)

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    try:
        # Prune mode: just clean orphans, don't index
        if getattr(args, 'prune', False):
            return _cmd_prune(args)

        # Load configuration
        print("[{}] Loading configuration...".format(datetime.now().strftime("%H:%M:%S")))

        # Create index service with Docker mode if requested
        collection_name = getattr(args, 'collection', 'umberto')
        print("[{}] Using collection: {}".format(datetime.now().strftime("%H:%M:%S"), collection_name))
        config = IndexConfig()
        config.collection_name = collection_name
        config.qdrant_connection_mode = "docker"
        config.skip_embedding = False  # Need embeddings for indexing
        # Per-collection metadata schema + sidecar pattern (configured in the GUI).
        _wire_collection_schema(config, collection_name)
        index_service = UnifiedIndexService(config)

        # Get files to index
        files = get_supported_files(args.input_dir)
        total_files = len(files)

        # Handle --new-only: index only files that are NEW or CHANGED
        # (mtime/size sidecar baselines — fast, no Qdrant scroll)
        if hasattr(args, 'new_only') and args.new_only:
            print("[{}] Checking for new or changed files...".format(
                datetime.now().strftime("%H:%M:%S")
            ))
            # Metadata-based lookup: skips files unchanged since last index
            original_count = len(files)
            files = index_service.get_new_or_changed_files(files)
            skipped = original_count - len(files)

            print("[{}] Found {:,} files, {:,} unchanged (skipped), {:,} new or changed".format(
                datetime.now().strftime("%H:%M:%S"),
                original_count,
                skipped,
                len(files)
            ))

            if len(files) == 0:
                print("[{}] No new or changed files to index".format(
                    datetime.now().strftime("%H:%M:%S")
                ))
                index_service.close()
                return 0

        total_files = len(files)

        if total_files == 0:
            print("[{}] No supported files found in {}".format(
                datetime.now().strftime("%H:%M:%S"),
                args.input_dir
            ))
            return 1

        print("[{}] Found {:,} files to index".format(
            datetime.now().strftime("%H:%M:%S"),
            total_files
        ))

        # Setup checkpoint config
        # NOTE: no explicit checkpoint_dir — durable indexing uses the
        # service-level canonical dir (CHECKPOINTS_DIR/<collection>), the same
        # one load_checkpoint()/clear_checkpoints() read and write.
        checkpoint_config = CheckpointConfig(
            commit_every_documents=args.commit_every,
            commit_every_seconds=args.commit_every_seconds,
            sync_tantivy=args.sync_tantivy,
            verbose=args.verbose,
            error_log_path=str(_LOGS_DIR)
        )

        # Handle checkpoint options
        if args.clear_checkpoints:
            print("[{}] Clearing checkpoints...".format(datetime.now().strftime("%H:%M:%S")))
            index_service.clear_checkpoints()

        # Progress tracking
        start_time = time.time()
        last_print_time = [start_time]
        last_count = [0]

        def progress_callback(processed: int, total: int, current_file: str = None):
            current_time = time.time()

            # Print checkpoint messages
            if processed % args.commit_every == 0 or processed == total:
                print("[{}] [{}/{}] CHECKPOINT SAVED".format(
                    datetime.now().strftime("%H:%M:%S"),
                    processed,
                    total
                ))

            # Print progress every second
            if current_time - last_print_time[0] >= 1.0:
                elapsed = current_time - start_time
                rate = processed / elapsed if elapsed > 0 else 0
                eta = (total - processed) / rate if rate > 0 else 0
                print("[{}] [{}/{:,}] {:.1f}% | {:.1f} files/sec | ETA: {:.0f}s".format(
                    datetime.now().strftime("%H:%M:%S"),
                    processed,
                    total,
                    (processed / total) * 100,
                    rate,
                    eta
                ), end='\r')
                last_print_time[0] = current_time

        # Start indexing
        print("[{}] Starting indexing...".format(datetime.now().strftime("%H:%M:%S")))

        # Check for existing checkpoint to resume. With --new_only the
        # sidecar-derived new-or-changed list already covers what's missing,
        # so a stale in-progress checkpoint must not replace it.
        new_only_flag = getattr(args, 'new_only', False)
        checkpoint = None if new_only_flag else index_service.load_checkpoint()
        if checkpoint and checkpoint.status == "in_progress" and not args.clear_checkpoints:
            should_resume, remaining_files = resolve_resume(checkpoint, args.resume, args.input_dir)
            if should_resume:
                print("[{}] Resuming from checkpoint: {} ({} files remaining)".format(
                    datetime.now().strftime("%H:%M:%S"),
                    checkpoint.run_id,
                    len(remaining_files)
                ))
                files = remaining_files
            else:
                print("[{}] A checkpoint exists but resume conditions are not met "
                      "(requires --resume with a matching input dir); starting fresh.".format(
                          datetime.now().strftime("%H:%M:%S")))

        # Run durable indexing
        result = index_service.index_documents_durable(
            file_paths=files,
            checkpoint_config=checkpoint_config,
            progress_callback=progress_callback,
            input_dir=args.input_dir,
            resume=bool(args.resume) and not new_only_flag,
        )

        # Print final results
        elapsed = time.time() - start_time

        print("\n")
        print("[{}] INDEXING COMPLETE".format(datetime.now().strftime("%H:%M:%S")))
        print("  Total: {:,} files, Successful: {:,}, Failed: {:,}".format(
            result.total_files,
            result.successful_files,
            result.failed_files
        ))
        print("  Duration: {:.1f} seconds".format(elapsed))

        # Print error summary if there were failures
        if result.failed_files > 0:
            print("\n  Error Summary:")
            error_types = {}
            for error in result.errors:
                error_type = error.get("error_type", "unknown")
                error_types[error_type] = error_types.get(error_type, 0) + 1

            for error_type, count in error_types.items():
                print("    - {}: {}".format(error_type, count))

        # Close the index service
        index_service.close()

        return 0 if result.success else 1

    except Exception as e:
        logger.exception("Indexing failed")
        print("\n[ERROR] Indexing failed: {}".format(str(e)))
        return 1


def cmd_health(args) -> int:
    """Execute the health command."""
    print("Umberto Index Health Check")
    print("=" * 40)

    setup_logging(args.verbose if hasattr(args, 'verbose') else False)
    logger = logging.getLogger(__name__)

    try:
        # Create index service
        collection_name = getattr(args, 'collection', 'umberto')
        config = IndexConfig()
        config.collection_name = collection_name
        index_service = UnifiedIndexService(config)

        # Get health status
        health = index_service.get_index_health()

        # Get stats
        stats = index_service.get_stats()

        print("\nIndex Status:")
        print("-" * 40)
        print("  Qdrant Points: {:,}".format(stats.qdrant_points))
        print("  Unique Docs:   {:,}".format(stats.unique_documents))

        # Sync status
        qdrant_count = health.get("qdrant_points", 0)
        tantivy_count = health.get("tantivy_documents", 0)

        print("\nSync Status:")
        print("-" * 40)
        print("  Qdrant:  {:,}".format(qdrant_count))
        print("  Tantivy:  {:,}".format(tantivy_count))

        if qdrant_count == tantivy_count:
            print("  Status:  IN SYNC")
        else:
            diff = abs(qdrant_count - tantivy_count)
            print("  Status:  OUT OF SYNC (diff: {:,})".format(diff))

        # Checkpoint info
        checkpoint_info = None
        try:
            checkpoint_manager = index_service._checkpoint_manager
            checkpoint_info = checkpoint_manager.get_checkpoint_info()
        except:
            pass

        print("\nCheckpoint Info:")
        print("-" * 40)
        if checkpoint_info:
            print("  Run ID:          {}".format(checkpoint_info.get("run_id", "N/A")))
            print("  Status:          {}".format(checkpoint_info.get("status", "N/A")))
            progress = checkpoint_info.get("progress", {})
            print("  Progress:        {}/{} files".format(
                progress.get("current_file_index", 0),
                progress.get("total_files", 0)
            ))
            print("  Last Updated:    {}".format(checkpoint_info.get("last_updated", "N/A")))
        else:
            print("  No active checkpoint")

        # Close the index service
        index_service.close()

        return 0

    except Exception as e:
        logger.exception("Health check failed")
        print("\n[ERROR] Health check failed: {}".format(str(e)))
        return 1


def cmd_checkpoint(args) -> int:
    """Execute the checkpoint command."""
    print("Umberto Checkpoint Manager")
    print("=" * 40)

    setup_logging(args.verbose if hasattr(args, 'verbose') else False)
    logger = logging.getLogger(__name__)

    try:
        # Create index service
        index_service = UnifiedIndexService()

        # Get checkpoint manager
        checkpoint_manager = index_service._checkpoint_manager

        if args.clear:
            # Clear checkpoints
            print("Clearing checkpoints...")
            success = index_service.clear_checkpoints()
            if success:
                print("Checkpoints cleared successfully.")
                return 0
            else:
                print("Failed to clear checkpoints.")
                return 1

        # Show checkpoint info
        checkpoint_info = checkpoint_manager.get_checkpoint_info()

        if checkpoint_info is None:
            print("\nNo active checkpoint found.")
            return 0

        print("\nActive Checkpoint:")
        print("-" * 40)
        print("  Run ID:          {}".format(checkpoint_info.get("run_id", "N/A")))
        print("  Status:          {}".format(checkpoint_info.get("status", "N/A")))

        progress = checkpoint_info.get("progress", {})
        print("  Progress:")
        print("    Current Index:  {}".format(progress.get("current_file_index", 0)))
        print("    Total Files:    {}".format(progress.get("total_files", 0)))
        print("    Indexed:        {:,}".format(progress.get("indexed_count", 0)))
        print("    Failed:         {:,}".format(progress.get("failed_count", 0)))

        print("\n  Started:         {}".format(checkpoint_info.get("started_at", "N/A")))
        print("  Last Updated:    {}".format(checkpoint_info.get("last_updated", "N/A")))

        # Close the index service
        index_service.close()

        return 0

    except Exception as e:
        logger.exception("Checkpoint command failed")
        print("\n[ERROR] Checkpoint command failed: {}".format(str(e)))
        return 1


def cmd_rebuild_keyword(args) -> int:
    """Rebuild keyword search index from Qdrant (no re-embedding)."""
    from src.services.index_service import UnifiedIndexService, IndexConfig
    from datetime import datetime

    collection_name = getattr(args, 'collection', 'umberto')
    collection_name = getattr(args, 'collection', 'umberto')

    print("Umberto - Rebuild Keyword Index")
    print("=" * 40)
    print("Collection: {}".format(collection_name))
    print("Connection: Docker")
    print("This will rebuild the keyword search index from existing Qdrant data.")
    print("No re-embedding will be performed.\n")

    setup_logging(args.verbose if hasattr(args, 'verbose') else False)
    logger = logging.getLogger(__name__)

    try:
        # Create default config for CLI
        config = IndexConfig()
        config.collection_name = collection_name
        config.qdrant_connection_mode = "docker"
        config.skip_embedding = True  # Don't load embedding model for rebuild

        # Create index service with specified collection
        index_service = UnifiedIndexService(config)

        print("[{}] Starting keyword index rebuild...".format(
            datetime.now().strftime("%H:%M:%S")
        ))

        # Rebuild keyword index
        count = index_service.rebuild_keyword_index()

        print("\n[{}] REBUILD COMPLETE".format(datetime.now().strftime("%H:%M:%S")))
        print("  Documents indexed: {:,}".format(count))

        # Close the index service
        index_service.close()

        return 0

    except Exception as e:
        logger.exception("Rebuild keyword index failed")
        print("\n[ERROR] Rebuild failed: {}".format(str(e)))
        return 1


def _cmd_prune(args) -> int:
    """Prune orphaned documents (files no longer on disk)."""
    from src.services.index_service import UnifiedIndexService, IndexConfig
    from datetime import datetime
    import json as _json

    collection_name = getattr(args, 'collection', 'umberto')
    dry_run = bool(getattr(args, 'dry_run', False))

    if getattr(args, 'json', False):
        # Machine-readable: still run, but emit only the result JSON.
        config = IndexConfig()
        config.collection_name = collection_name
        config.skip_embedding = True
        svc = UnifiedIndexService(config)
        result = svc.prune_orphans(dry_run=dry_run)
        svc.close()
        print(_json.dumps(result, indent=2))
        return 0

    print(f"Umberto — Prune Orphans{' (dry run)' if dry_run else ''}")
    print(f"  Collection: {collection_name}")
    print("=" * 40)

    config = IndexConfig()
    config.collection_name = collection_name
    config.skip_embedding = True
    svc = UnifiedIndexService(config)

    def progress(p, t):
        print(f"  Checking {p}/{t}...", end="\r")

    print("Scanning for orphaned files...")
    result = svc.prune_orphans(progress_callback=progress, dry_run=dry_run)
    print()
    print(f"  Checked:  {result['checked']}")
    print(f"  Missing:  {result['missing']}"
          f"  (duplicates of live files: {result['duplicate_of_live']},"
          f" gone: {result['gone']})")
    if dry_run:
        print("  Dry run — nothing deleted. Re-run without --dry-run to prune.")
    else:
        print(f"  Deleted:  {result['deleted']}")
        print(f"  Failed:   {result['failed']}")
    if result["errors"]:
        print(f"  Errors:")
        for e in result["errors"][:5]:
            print(f"    {e}")
    svc.close()
    return 0


def cmd_deduplicate(args) -> int:
    """Remove duplicate chunks by file_path."""
    import logging
    setup_logging(getattr(args, 'verbose', False))
    logger = logging.getLogger(__name__)

    from src.services.index_service import UnifiedIndexService, IndexConfig
    from datetime import datetime

    try:
        collection_name = getattr(args, 'collection', 'umberto')

        config = IndexConfig()
        config.collection_name = collection_name
        config.qdrant_connection_mode = "docker"

        print("[{}] Connecting to collection: {}".format(
            datetime.now().strftime("%H:%M:%S"),
            collection_name
        ))

        index_service = UnifiedIndexService(config)

        print("[{}] Scanning for duplicates...".format(
            datetime.now().strftime("%H:%M:%S")
        ))

        result = index_service.deduplicate_by_filepath()

        print("\n[{}] DEDUPLICATION COMPLETE".format(datetime.now().strftime("%H:%M:%S")))
        print("  Files processed:    {:,}".format(result.get("files_processed", 0)))
        print("  Qdrant points deleted:  {:,}".format(result.get("qdrant_deleted", 0)))
        print("  Tantivy docs deleted:   {:,}".format(result.get("tantivy_deleted", 0)))

        if result.get("errors"):
            print("\n  Errors:")
            for err in result["errors"]:
                print("    - {}".format(err))

        index_service.close()
        return 0

    except Exception as e:
        logger.exception("Deduplication failed")
        print("\n[ERROR] Deduplication failed: {}".format(str(e)))
        return 1


def cmd_index_corpus(args) -> int:
    """Index peer-review corpus with metadata."""
    try:
        setup_logging(getattr(args, 'verbose', False))
        from src.corpus.scanner import iter_article_dirs, count_articles
        from src.services.index_service import UnifiedIndexService, IndexConfig, CheckpointConfig

        corpus_dir = args.corpus_dir
        collection = getattr(args, 'collection', 'umberto')

        print(f"Umberto — Index Corpus")
        print(f"  Corpus:     {corpus_dir}")
        print(f"  Collection: {collection}")
        print("=" * 40)

        # Count articles
        total = count_articles(corpus_dir)
        print(f"  Found {total:,} article directories")
        print()

        # Build file list
        if getattr(args, 'new_only', False):
            config = IndexConfig()
            config.collection_name = collection
            config.skip_embedding = True
            service = UnifiedIndexService(config)
            existing = service._get_indexed_files()
            service.close()
            print(f"  Already indexed: {len(existing):,} article dirs")
        else:
            existing = set()

        # Collect articles (skip already-indexed if --new-only)
        articles = []
        skipped = 0
        for article in iter_article_dirs(corpus_dir):
            if str(article.dir_path) in existing:
                skipped += 1
                continue
            if not article.sub_article_paths:
                continue
            articles.append(article)
        print(f"  To index: {len(articles):,} articles ({skipped:,} skipped)")
        print()

        if not articles:
            print("No new articles to index.")
            return 0

        # Create index service
        config = IndexConfig()
        config.collection_name = collection
        config.skip_embedding = False
        service = UnifiedIndexService(config)

        # Progress callback
        batch_size = getattr(args, 'batch_size', 100)
        checkpoint_config = CheckpointConfig(
            commit_every_documents=batch_size,
            commit_every_seconds=60,
        )

        def progress(processed, total, current_file=None):
            pct = (processed / total) * 100 if total else 0
            label = f" [{current_file}]" if current_file else ""
            print(f"  [{processed}/{total}] {pct:.1f}%{label}", end="\r")

        # Index
        print("Indexing articles...")
        result = service.index_corpus_articles(
            articles, checkpoint_config=checkpoint_config, progress_callback=progress
        )
        print()

        print(f"\nResult: {result['successful']:,} successful, {result['failed']:,} failed")
        service.close()
        return 0

    except Exception as e:
        import logging
        logging.getLogger(__name__).exception("Index corpus failed")
        print(f"\n[ERROR] Index corpus failed: {e}")
        return 1


def cmd_mcp(args) -> int:
    """Run the Umberto MCP server (stdio by default, --http for HTTP).

    WP-B: friendly, actionable error when the 'mcp' package is missing —
    the server module degrades to FastMCP=None instead of an ImportError
    traceback at launch.
    """
    try:
        from src.mcp import server as mcp_server
    except ImportError:
        mcp_server = None

    if mcp_server is None or getattr(mcp_server, "FastMCP", None) is None:
        sys.stderr.write(
            "The 'mcp' Python package is required for the MCP server and is\n"
            "not installed in this environment. Fix options:\n"
            "  * launch via the wrapper:  umberto.cmd mcp\n"
            "  * venv install:            .venv\\Scripts\\pip install mcp\n"
            "  * global install:          pip install mcp\n"
        )
        return 1

    if getattr(args, "http", False):
        app = mcp_server.create_app()
        app.settings.host = getattr(args, "host", "127.0.0.1")
        app.settings.port = getattr(args, "port", 8765)
        app.run(transport="streamable-http")
    else:
        mcp_server.main()
    return 0


def cmd_version(args=None) -> int:
    """Print the Umberto version (single source: src/_version.py)."""
    from src._version import __version__
    print(f"Umberto {__version__}")
    return 0


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with subcommands."""
    parser = argparse.ArgumentParser(
        description="Umberto CLI - Durable document indexing system",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Index command
    index_parser = subparsers.add_parser('index', help='Index documents from a directory')
    index_parser.add_argument(
        '--input-dir',
        type=str,
        required=True,
        help='Directory containing documents to index'
    )
    index_parser.add_argument(
        '--collection',
        type=str,
        default='umberto',
        help='Collection name to index into (default: umberto)'
    )
    index_parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from existing checkpoint'
    )
    index_parser.add_argument(
        '--new-only',
        action='store_true',
        help='Only index new files not already in the index (smart sync)'
    )
    index_parser.add_argument(
        '--clear-checkpoints',
        action='store_true',
        help='Clear checkpoints before starting'
    )
    index_parser.add_argument(
        '--prune',
        action='store_true',
        help='Remove chunks for files that no longer exist on disk (no indexing)'
    )
    index_parser.add_argument(
        '--batch-size',
        type=int,
        default=50,
        help='Documents per batch (default: 50)'
    )
    index_parser.add_argument(
        '--commit-every',
        type=int,
        default=50,
        help='Commit after N documents (default: 50)'
    )
    index_parser.add_argument(
        '--commit-every-seconds',
        type=int,
        default=60,
        help='Commit after N seconds (default: 60)'
    )
    index_parser.add_argument(
        '--sync-tantivy',
        action='store_true',
        default=False,
        dest='sync_tantivy',
        help='After indexing, run a FULL Qdrant->Tantivy resync (repair). '
             'Off by default: indexing already writes Tantivy incrementally, '
             'so the resync is only needed to repair a drifted index.'
    )
    index_parser.add_argument(
        '--no-sync-tantivy',
        action='store_false',
        dest='sync_tantivy',
        help='(default) Do not run the full Tantivy resync after indexing'
    )
    index_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    # Health command
    health_parser = subparsers.add_parser('health', help='Show index health status')
    health_parser.add_argument(
        '--collection',
        type=str,
        default='umberto',
        help='Collection name (default: umberto)'
    )
    health_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    # Checkpoint command
    checkpoint_parser = subparsers.add_parser('checkpoint', help='Manage checkpoints')
    checkpoint_parser.add_argument(
        '--clear',
        action='store_true',
        help='Clear all checkpoints'
    )
    checkpoint_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    # Rebuild keyword index command
    rebuild_parser = subparsers.add_parser('rebuild-keyword', help='Rebuild keyword search index from Qdrant (no re-embedding)')
    rebuild_parser.add_argument(
        '--collection',
        type=str,
        default='umberto',
        help='Collection name to rebuild keyword index for (default: umberto)'
    )
    rebuild_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    # Deduplicate command
    dedup_parser = subparsers.add_parser('deduplicate', help='Remove duplicate chunks by file_path (keeps latest)')
    dedup_parser.add_argument(
        '--collection',
        type=str,
        default='umberto',
        help='Collection name (default: umberto)'
    )
    dedup_parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    # Prune command — housekeeping: remove indexed pointers to files that
    # no longer exist on disk (classifies dead paths as duplicates of live
    # files vs truly gone; --dry-run reports without deleting).
    prune_parser = subparsers.add_parser(
        'prune',
        help='Remove indexed pointers for files that no longer exist on disk'
    )
    prune_parser.add_argument(
        '--collection', type=str, default='umberto',
        help='Collection name (default: umberto)'
    )
    prune_parser.add_argument(
        '--dry-run', action='store_true',
        help='Report orphans without deleting anything'
    )
    prune_parser.add_argument(
        '--json', action='store_true',
        help='Output the result as JSON (for agent use)'
    )
    prune_parser.add_argument(
        '--verbose', action='store_true', help='Enable verbose logging'
    )

    # Search & retrieval commands (agent-facing)
    from src.cli.search_commands import create_search_parsers
    create_search_parsers(subparsers)

    # Management commands (doctor/status/backup/restore/logs/collections)
    from src.cli.manage_commands import create_manage_parsers
    create_manage_parsers(subparsers)

    # Extraction command (document -> plain text, OCR fallback for scans)
    from src.cli.extract_commands import create_extract_parsers
    create_extract_parsers(subparsers)

    # Corpus indexing command
    index_corpus_parser = subparsers.add_parser(
        'index-corpus',
        help='Index peer-review corpus (directory-per-article layout with metadata.json)'
    )
    index_corpus_parser.add_argument(
        '--corpus-dir', type=str, required=True,
        help='Root directory of the peer-review corpus'
    )
    index_corpus_parser.add_argument(
        '--collection', type=str, default='umberto',
        help='Collection name (default: umberto)'
    )
    index_corpus_parser.add_argument(
        '--new-only', action='store_true',
        help='Skip articles already indexed (by article directory path)'
    )
    index_corpus_parser.add_argument(
        '--verbose', action='store_true',
        help='Enable verbose logging'
    )
    index_corpus_parser.add_argument(
        '--batch-size', type=int, default=100,
        help='Articles per checkpoint batch (default: 100)'
    )

    mcp_parser = subparsers.add_parser(
        'mcp', help='Run the MCP server (stdio by default, --http for HTTP)'
    )
    mcp_parser.add_argument(
        '--http', action='store_true',
        help='Use streamable-HTTP transport instead of stdio'
    )
    mcp_parser.add_argument(
        '--host', type=str, default='127.0.0.1',
        help='Bind host for --http (default: 127.0.0.1)'
    )
    mcp_parser.add_argument(
        '--port', type=int, default=8765,
        help='Bind port for --http (default: 8765)'
    )

    version_parser = subparsers.add_parser(
        'version', help='Print the Umberto version and exit'
    )
    version_parser.set_defaults(func=cmd_version)

    return parser


def cli():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 1

    # Execute the appropriate command
    if args.command == 'index':
        return cmd_index(args)
    elif args.command == 'health':
        return cmd_health(args)
    elif args.command == 'checkpoint':
        return cmd_checkpoint(args)
    elif args.command == 'rebuild-keyword':
        return cmd_rebuild_keyword(args)
    elif args.command == 'deduplicate':
        return cmd_deduplicate(args)
    elif args.command == 'prune':
        return _cmd_prune(args)
    elif args.command == 'index-corpus':
        return cmd_index_corpus(args)
    elif args.command == 'mcp':
        return cmd_mcp(args)
    elif hasattr(args, 'func'):
        return args.func(args)
    else:
        parser.print_help()
        return 1


if __name__ == '__main__':
    sys.exit(cli())
