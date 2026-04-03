# -*- coding: utf-8 -*-
"""
Reorganise full-text indices into per-collection subdirectories.

Discovered layout
-----------------
data/whoosh/zotero/   257k chunks - Zotero, already isolated (old code path)
data/whoosh/          1.9M chunks - old shared index, safe to ignore
data/tantivy/          22k chunks - Interactivism only (current code path)

Target layout (what IndexConfig.__post_init__ now expects)
----------------------------------------------------------
data/tantivy/Zotero/          copied from data/whoosh/zotero/
data/tantivy/Interactivism/   moved from data/tantivy/ root files

No re-indexing required - pure filesystem moves.

Usage (from project root):
    python scripts/sieve_tantivy.py [--dry-run]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

DATA = Path("data")
SRC_ZOTERO        = DATA / "whoosh" / "zotero"
SRC_INTERACTIVISM = DATA / "tantivy"
DST_BASE          = DATA / "tantivy"
DST_ZOTERO        = DST_BASE / "Zotero"
DST_INTERACTIVISM = DST_BASE / "Interactivism"

# Subdirectory names that are already per-collection targets - skip them when
# collecting "root-level" Interactivism files.
_SKIP_DIRS = {"Zotero", "Interactivism", "__unmatched__"}


def _tantivy_root_items(directory: Path) -> list[Path]:
    """Return items directly inside directory, excluding known per-collection dirs."""
    return [
        p for p in directory.iterdir()
        if not (p.is_dir() and p.name in _SKIP_DIRS)
    ]


def _count_chunks(path: Path) -> int:
    try:
        import tantivy
        idx = tantivy.Index.open(str(path))
        return idx.searcher().num_docs
    except Exception:
        return -1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sieve Tantivy indices into per-collection subdirectories."
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Show what would happen without touching the filesystem")
    args = parser.parse_args()

    print("=== Tantivy sieve ===")
    print()
    print("Dry-run : %s" % args.dry_run)

    # ------------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------------
    if not SRC_ZOTERO.exists():
        print("ERROR: %s not found" % SRC_ZOTERO)
        sys.exit(1)

    root_items = _tantivy_root_items(SRC_INTERACTIVISM)

    print()
    print("Zotero source      : %s" % SRC_ZOTERO)
    n_z = _count_chunks(SRC_ZOTERO)
    print("  chunks           : %s" % (("%d" % n_z) if n_z >= 0 else "unknown"))

    print("Interactivism src  : %s  (%d items)" % (SRC_INTERACTIVISM, len(root_items)))
    n_im = _count_chunks(SRC_INTERACTIVISM)
    print("  chunks           : %s" % (("%d" % n_im) if n_im >= 0 else "unknown"))

    print("Zotero dest        : %s" % DST_ZOTERO)
    print("Interactivism dest : %s" % DST_INTERACTIVISM)
    print()

    if DST_ZOTERO.exists():
        print("WARNING: %s already exists - will skip Zotero copy." % DST_ZOTERO)
    if DST_INTERACTIVISM.exists():
        print("WARNING: %s already exists - will skip Interactivism move." % DST_INTERACTIVISM)

    if args.dry_run:
        print()
        print("Dry-run complete - no changes made.")
        return

    # ------------------------------------------------------------------
    # Copy Zotero: data/whoosh/zotero  ->  data/tantivy/Zotero
    # ------------------------------------------------------------------
    if not DST_ZOTERO.exists():
        print("Copying %s -> %s ..." % (SRC_ZOTERO, DST_ZOTERO))
        shutil.copytree(str(SRC_ZOTERO), str(DST_ZOTERO))
        verified = _count_chunks(DST_ZOTERO)
        print("  done (%d chunks verified)" % verified)
        if verified > 0:
            print("  Source kept at %s - delete manually once verified." % SRC_ZOTERO)
        else:
            print("  WARNING: chunk count is 0 after copy - investigate before deleting source.")
    else:
        print("Skipping Zotero - destination already exists.")

    # ------------------------------------------------------------------
    # Move Interactivism: root items in data/tantivy  ->  data/tantivy/Interactivism
    # ------------------------------------------------------------------
    if not DST_INTERACTIVISM.exists() and root_items:
        print()
        print("Moving %d items from %s root -> %s ..." % (
            len(root_items), SRC_INTERACTIVISM, DST_INTERACTIVISM))
        DST_INTERACTIVISM.mkdir(parents=True, exist_ok=True)
        for item in root_items:
            dest = DST_INTERACTIVISM / item.name
            if item.is_dir():
                shutil.copytree(str(item), str(dest))
            else:
                shutil.copy2(str(item), str(dest))
        verified = _count_chunks(DST_INTERACTIVISM)
        print("  done (%d chunks verified)" % verified)
        if verified > 0:
            print("  Removing source files ...")
            for item in root_items:
                if item.is_dir():
                    shutil.rmtree(str(item))
                else:
                    item.unlink()
            print("  done.")
        else:
            print("  WARNING: chunk count is 0 after copy - source files kept.")
    elif DST_INTERACTIVISM.exists():
        print("Skipping Interactivism - destination already exists.")
    else:
        print("No root-level Interactivism files to move.")

    print()
    print("=== Done ===")
    print("Restart the Streamlit app and worker to pick up the new paths.")


if __name__ == "__main__":
    main()
