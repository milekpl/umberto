#!/usr/bin/env python3
"""Cut an Umberto release: bump the version, update the changelog, create an
annotated git tag, and publish a GitHub release.

Cross-platform (Windows / Linux / macOS); run it with the project's Python:

    python scripts/release.py 1.1.0                # explicit version
    python scripts/release.py --bump minor         # 1.0.0 -> 1.1.0
    python scripts/release.py 1.0.0 --dry-run      # preview, change nothing
    python scripts/release.py 1.0.0 --no-publish   # local commit+tag only

One source release serves every OS: the runtime dependencies (tantivy, djvu-rs,
onnxruntime, torch, ...) all ship per-OS wheels and Qdrant runs under Docker, so
the same tagged source installs on Windows / Linux / macOS via scripts/install/*
or Docker. The version lives in src/_version.py (single source of truth) and the
git tag / GitHub release carry the same vX.Y.Z number.

Publishing needs the GitHub CLI (`gh`) installed and authenticated
(`gh auth login`); use --no-publish to only commit+tag locally, or --dry-run to
preview without touching anything.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = REPO_ROOT / "src" / "_version.py"
CHANGELOG_FILE = REPO_ROOT / "CHANGELOG.md"
TAG_PREFIX = "v"

_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def _run(cmd, *, check=True, capture=False, echo=True):
    """Run a command in the repo root. Returns the CompletedProcess."""
    if echo:
        print("  $ " + " ".join(str(c) for c in cmd))
    res = subprocess.run([str(c) for c in cmd], cwd=REPO_ROOT,
                         capture_output=capture, text=True)
    if check and res.returncode != 0:
        if capture and (res.stdout or res.stderr):
            sys.stderr.write(res.stdout or "")
            sys.stderr.write(res.stderr or "")
        sys.exit(f"error: command failed ({res.returncode}): "
                 f"{' '.join(str(c) for c in cmd)}")
    return res


def _read_current_version() -> str:
    try:
        text = VERSION_FILE.read_text(encoding="utf-8")
    except OSError as e:
        sys.exit(f"error: cannot read {VERSION_FILE}: {e}")
    m = re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text)
    if not m:
        sys.exit(f"error: no __version__ assignment found in {VERSION_FILE}")
    return m.group(1)


def _parse(v):
    m = _SEMVER.match(v)
    return tuple(int(x) for x in m.groups()) if m else None


def _bump(v: str, part: str) -> str:
    p = _parse(v)
    if p is None:
        sys.exit(f"error: current version {v!r} is not X.Y.Z; pass an explicit version")
    maj, minor, patch = p
    return {"major": f"{maj + 1}.0.0",
            "minor": f"{maj}.{minor + 1}.0",
            "patch": f"{maj}.{minor}.{patch + 1}"}[part]


def _write_version(v: str) -> None:
    text = VERSION_FILE.read_text(encoding="utf-8")
    new = re.sub(r"""(__version__\s*=\s*["'])[^"']+(["'])""",
                 lambda m: m.group(1) + v + m.group(2), text, count=1)
    if new == text:
        sys.exit(f"error: failed to rewrite __version__ in {VERSION_FILE}")
    VERSION_FILE.write_text(new, encoding="utf-8")


_CHANGELOG_HEADER = """# Changelog

All notable changes to Umberto are documented in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); every version is tagged
`vX.Y.Z` in git and published as a GitHub release. The single source of truth for
the current version is `src/_version.py`.
"""


def _update_changelog(v: str) -> bool:
    """Ensure a `## [v] - date` section exists. Returns True if one was added."""
    if CHANGELOG_FILE.exists():
        text = CHANGELOG_FILE.read_text(encoding="utf-8")
    else:
        text = _CHANGELOG_HEADER
    if re.search(rf"^## \[{re.escape(v)}\]", text, re.MULTILINE):
        return False  # already present (curated by the user)
    section = (f"## [{v}] - {date.today().isoformat()}\n\n"
               "- TODO: summarise this release (or rely on GitHub's auto-generated notes).\n")
    m = re.search(r"^## \[", text, re.MULTILINE)
    if m:
        text = text[:m.start()] + section + "\n" + text[m.start():]
    else:
        text = text.rstrip("\n") + "\n\n" + section
    CHANGELOG_FILE.write_text(text, encoding="utf-8")
    return True


def _sanity_check() -> None:
    res = _run([sys.executable, "src/cli/commands.py", "version"],
               capture=True, echo=False)
    out = (res.stdout or "").strip()
    if res.returncode != 0 or "Umberto" not in out:
        sys.exit(f"error: sanity check failed (`umberto version`):\n{out}\n{res.stderr}")
    print(f"  sanity check: {out}")


def _tag_exists(tag: str) -> bool:
    out = _run(["git", "tag", "--list", tag], capture=True, echo=False).stdout.strip()
    return bool(out)


def _confirm(prompt: str) -> None:
    if not sys.stdin.isatty():
        sys.exit(f"error: {prompt} [y/N] — running non-interactively; re-run with "
                 "--yes to proceed, or --dry-run to preview")
    if input(f"{prompt} [y/N] ").strip().lower() not in ("y", "yes"):
        sys.exit("aborted")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Cut an Umberto release "
                    "(version bump + changelog + git tag + GitHub release).")
    ap.add_argument("version", nargs="?", help="explicit version, e.g. 1.1.0")
    ap.add_argument("--bump", choices=["major", "minor", "patch"],
                    help="derive the version by bumping the current one")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would happen; change nothing")
    ap.add_argument("--no-publish", action="store_true",
                    help="commit + tag locally only; skip push and the GitHub release")
    ap.add_argument("--run-tests", action="store_true",
                    help="run the fast test suite before releasing")
    ap.add_argument("--notes-file", metavar="PATH",
                    help="use this file as the GitHub release notes instead of "
                         "auto-generated notes")
    ap.add_argument("--yes", "-y", action="store_true",
                    help="skip the confirmation prompt")
    args = ap.parse_args(argv)

    cur = _read_current_version()
    if args.version and args.bump:
        sys.exit("error: give either an explicit version or --bump, not both")
    if args.version:
        new = args.version
    elif args.bump:
        new = _bump(cur, args.bump)
    else:
        sys.exit("error: give a version (e.g. 1.1.0) or --bump {major,minor,patch}")

    new_tup, cur_tup = _parse(new), _parse(cur)
    if new_tup is None:
        sys.exit(f"error: {new!r} is not a valid X.Y.Z version")
    if new_tup < cur_tup:
        sys.exit(f"error: {new} is older than the current version {cur}")

    tag = f"{TAG_PREFIX}{new}"
    print(f"Umberto release: {cur} -> {new}  (tag {tag})")

    # ---- preflight --------------------------------------------------------
    dirty = _run(["git", "status", "--porcelain"], capture=True, echo=False).stdout.strip()
    if dirty and not args.dry_run:
        sys.exit(f"error: working tree is not clean:\n{dirty}\n"
                 "commit or stash your changes first, then re-run.")
    if _tag_exists(tag) and not args.dry_run:
        sys.exit(f"error: tag {tag} already exists")

    publishes = not args.no_publish  # would this run push + create a GitHub release?
    if publishes and not args.dry_run:
        if _run(["gh", "--version"], capture=True, echo=False,
                check=False).returncode != 0:
            sys.exit("error: GitHub CLI (`gh`) not found — install it, or use "
                     "--no-publish to tag locally only")
        if _run(["gh", "auth", "status"], capture=True, echo=False,
                check=False).returncode != 0:
            sys.exit("error: `gh` is not authenticated — run `gh auth login` "
                     "first, or use --no-publish to tag locally only")

    if args.dry_run:
        steps = []
        if new != cur:
            steps.append(f"rewrite __version__ in src/_version.py: {cur} -> {new}")
        else:
            steps.append(f"version already {new}; no bump needed")
        steps.append("ensure a CHANGELOG.md section for this version")
        if args.run_tests:
            steps.append("run the fast test suite "
                         "(pytest -m 'not e2e and not integration')")
        steps.append("sanity check (`umberto version`)")
        steps.append(f"git commit (if changed) + annotated tag {tag}")
        if publishes:
            branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                          capture=True, echo=False).stdout.strip() or "HEAD"
            steps.append(f"git push origin {branch} + {tag}")
            steps.append(f"gh release create {tag} ("
                         + ("--notes-file)" if args.notes_file else "--generate-notes)"))
        print("\n[dry-run] would perform:\n  - " + "\n  - ".join(steps))
        print("\n[dry-run] nothing was changed.")
        return 0

    if not args.yes and publishes:
        _confirm(f"Publish Umberto {new} as a GitHub release?")

    # ---- 1. version + changelog ------------------------------------------
    if new != cur:
        _write_version(new)
        print(f"  bumped src/_version.py: {cur} -> {new}")
    else:
        print(f"  version already {new}; no bump needed")
    if _update_changelog(new):
        print(f"  added CHANGELOG.md section for {new}")
    else:
        print(f"  CHANGELOG.md already has a {new} section")

    # ---- 2. optional tests + sanity --------------------------------------
    if args.run_tests:
        print("  running fast test suite ...")
        _run([sys.executable, "-m", "pytest",
              "-m", "not e2e and not integration", "-q"])
    _sanity_check()

    # ---- 3. commit + tag ---------------------------------------------------
    changed = _run(["git", "status", "--porcelain"], capture=True,
                   echo=False).stdout.strip()
    if changed:
        _run(["git", "add", "--",
              str(VERSION_FILE.relative_to(REPO_ROOT)),
              str(CHANGELOG_FILE.relative_to(REPO_ROOT))])
        _run(["git", "commit", "-m", f"chore(release): {tag}"])
        print("  committed version/changelog bump")
    else:
        print("  no file changes to commit (releasing the current state)")
    _run(["git", "tag", "-a", tag, "-m", f"Umberto {new}"])
    print(f"  created tag {tag}")

    # ---- 4. push + publish -------------------------------------------------
    if publishes:
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                      capture=True, echo=False).stdout.strip() or "main"
        _run(["git", "push", "origin", branch])
        _run(["git", "push", "origin", tag])
        rc = ["gh", "release", "create", tag, "--title", f"Umberto {new}",
              "--latest"]
        if args.notes_file:
            rc += ["--notes-file", args.notes_file]
        else:
            rc += ["--generate-notes"]
        _run(rc)
        print(f"  published GitHub release {tag}")
        print(f"\nDone. Umberto {new} is released on GitHub (tag {tag}).")
    else:
        print(f"\nDone. Created local tag {tag} (not pushed). "
              "Run `git push origin main --tags` and `gh release create "
              f"{tag} --generate-notes` when ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())