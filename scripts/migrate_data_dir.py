"""
migrate_data_dir.py - Migrate Umberto data from old ./data/ layout to APP_DATA_DIR.

Usage:
    python scripts/migrate_data_dir.py           # dry-run (shows what would happen)
    python scripts/migrate_data_dir.py --confirm  # actually perform the migration
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

# Ensure project root is on sys.path so we can import src.config
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import APP_DATA_DIR

# Old layout root (relative to project root)
_OLD_DATA_DIR = _PROJECT_ROOT / "data"


def _check_already_done() -> bool:
    """Return True if migration appears to have already been performed."""
    old_collections = _OLD_DATA_DIR / "collections.json"
    new_collections = APP_DATA_DIR / "collections.json"
    # Migration is considered done when the new file exists and the old does not.
    return new_collections.exists() and not old_collections.exists()


def _gather_items() -> list[tuple[Path, Path]]:
    """
    Build a list of (src_path, dst_path) pairs for all top-level entries
    inside the old data directory.
    """
    if not _OLD_DATA_DIR.exists():
        return []
    pairs = []
    for item in sorted(_OLD_DATA_DIR.iterdir()):
        rel = item.relative_to(_OLD_DATA_DIR)
        dst = APP_DATA_DIR / rel
        pairs.append((item, dst))
    return pairs


def _copy_item(src: Path, dst: Path) -> None:
    """Copy a file or directory tree from src to dst."""
    if src.is_dir():
        shutil.copytree(str(src), str(dst), dirs_exist_ok=True)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(src), str(dst))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate Umberto data from ./data/ to the platform data directory."
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Actually perform the migration (default is dry-run).",
    )
    args = parser.parse_args()

    print("Umberto data directory migration")
    print("=================================")
    print(f"  Old data dir : {_OLD_DATA_DIR}")
    print(f"  New data dir : {APP_DATA_DIR}")
    print()

    if _check_already_done():
        print("Migration already complete: new data directory exists and old data directory is absent.")
        sys.exit(0)

    if not _OLD_DATA_DIR.exists():
        print(f"Old data directory not found at {_OLD_DATA_DIR}.")
        print("Nothing to migrate.")
        sys.exit(0)

    items = _gather_items()
    if not items:
        print("Old data directory is empty. Nothing to migrate.")
        sys.exit(0)

    print("Items to migrate:")
    for src, dst in items:
        kind = "DIR " if src.is_dir() else "FILE"
        print(f"  [{kind}]  {src}  ->  {dst}")
    print()

    if not args.confirm:
        print("DRY-RUN: no files were copied. Pass --confirm to execute.")
        sys.exit(0)

    # Perform the migration
    print("Starting migration ...")
    APP_DATA_DIR.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0
    errors = 0

    for src, dst in items:
        if dst.exists():
            print(f"  SKIP (already exists): {dst}")
            skipped += 1
            continue
        try:
            _copy_item(src, dst)
            print(f"  OK : {src.name}")
            copied += 1
        except Exception as exc:
            print(f"  ERROR copying {src}: {exc}")
            errors += 1

    print()
    print("Migration summary")
    print("-----------------")
    print(f"  Copied  : {copied}")
    print(f"  Skipped : {skipped}")
    print(f"  Errors  : {errors}")
    print()

    if errors == 0:
        print("Migration completed successfully.")
        print()
        print("Next steps:")
        print("  1. Verify the application works correctly with the new data directory.")
        print("  2. Once satisfied, you may remove the old ./data/ directory manually.")
    else:
        print("Migration completed with errors. Review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
