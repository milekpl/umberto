"""Migrate the legacy ./data layout into the current APP_DATA_DIR.

Older Umberto versions stored everything under <project_root>/data:

    data/qdrant/...         Qdrant storage
    data/tantivy/...        Tantivy full-text index
    data/collections.json   collection settings
    data/indexing_jobs.json worker job queue
    data/logs/...           worker logs
    data/checkpoints/...    indexing checkpoints

Newer versions use a per-user data directory (see src.config.APP_DATA_DIR).
This script moves the legacy contents into that directory so an existing
index does not have to be rebuilt.

Safety rules:
  - Dry run by default: prints the plan, changes nothing.
  - Entries whose name already exists in the destination are SKIPPED
    (never merged, never clobbered) — mixing old and new index files would
    corrupt them.
  - The source directory is left in place; delete it by hand once you are
    sure everything moved.

Usage:
    python scripts/migrate_data_dir.py             # dry run
    python scripts/migrate_data_dir.py --confirm   # perform the migration
    python scripts/migrate_data_dir.py --source X --dest Y
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple


def build_plan(src: Path, dest: Path) -> List[Tuple[str, str]]:
    """Return [(entry_name, action)] for every child of *src*.

    action is "move" when the name is absent from *dest*, "skip" when it
    already exists there (we never merge or overwrite).
    """
    plan: List[Tuple[str, str]] = []
    for item in sorted(src.iterdir(), key=lambda p: p.name):
        action = "skip" if (dest / item.name).exists() else "move"
        plan.append((item.name, action))
    return plan


def run_migration(src: Path, dest: Path, plan: List[Tuple[str, str]]) -> Tuple[int, int]:
    """Execute *plan*. Returns (moved, skipped)."""
    dest.mkdir(parents=True, exist_ok=True)
    moved = skipped = 0
    for name, action in plan:
        if action != "move":
            skipped += 1
            continue
        item = src / name
        shutil.move(str(item), str(dest / name))
        moved += 1
    return moved, skipped


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Migrate legacy <project_root>/data into APP_DATA_DIR."
    )
    parser.add_argument("--confirm", action="store_true",
                        help="actually move files (default: dry run)")
    parser.add_argument("--source", default=None,
                        help="legacy data dir (default: <project_root>/data)")
    parser.add_argument("--dest", default=None,
                        help="target dir (default: src.config.APP_DATA_DIR)")
    args = parser.parse_args(argv)

    project_root = Path(__file__).resolve().parent.parent
    src = Path(args.source) if args.source else project_root / "data"

    if args.dest:
        dest = Path(args.dest)
    else:
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        from src.config import APP_DATA_DIR
        dest = Path(APP_DATA_DIR)

    if not src.exists():
        print(f"Nothing to migrate: {src} does not exist.")
        return 0
    if not src.is_dir():
        print(f"Refusing to migrate: {src} is not a directory.")
        return 1
    if src.resolve() == dest.resolve():
        print("Source and destination are the same directory — nothing to do.")
        return 0

    plan = build_plan(src, dest)
    if not plan:
        print(f"Nothing to migrate: {src} is empty.")
        return 0

    print(f"Migrating {src} -> {dest}")
    for name, action in plan:
        print(f"  {action:<5s} {name}")

    if not args.confirm:
        print("\nDry run — re-run with --confirm to perform the migration.")
        return 0

    moved, skipped = run_migration(src, dest, plan)
    print(f"\nDone: {moved} moved, {skipped} skipped (already present in destination).")
    leftover = [e for e in src.iterdir()] if src.exists() else []
    if leftover:
        print(f"Left behind in {src}: {', '.join(p.name for p in leftover)}")
        print("Skipped entries were NOT merged — inspect them manually.")
    else:
        print(f"Source {src} is now empty — you can delete it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
