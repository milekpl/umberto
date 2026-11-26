"""Management CLI: doctor, status, backup, restore, logs, collections.

Agent- and operator-facing maintenance commands. All commands print plain
text by default and support --json where noted.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import src.config as app_config


# ---------------------------------------------------------------------------
# Qdrant access (lightweight — no embedding model)
# ---------------------------------------------------------------------------

def _qdrant_client():
    from qdrant_client import QdrantClient

    return QdrantClient(
        url=app_config.QDRANT_URL,
        api_key=app_config.QDRANT_API_KEY or None,
        timeout=15,
    )


def _collection_names(client) -> List[str]:
    resp = client.get_collections()
    # qdrant-client returns a response object; .collections is the list of CollectionInfo
    collections = getattr(resp, "collections", None)
    if collections is None:  # older clients return the list directly
        collections = resp
    return [c.name for c in collections]


# ---------------------------------------------------------------------------
# backup / restore — portable JSON export (works for local and Docker Qdrant)
# ---------------------------------------------------------------------------

def export_collection(client, collection_name: str, backup_dir: Path) -> Dict[str, Any]:
    """Export a collection to *backup_dir* as meta.json + points.jsonl."""
    backup_dir = Path(backup_dir)
    backup_dir.mkdir(parents=True, exist_ok=True)

    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    meta = {
        "collection": collection_name,
        "vector_size": vectors.size,
        "distance": str(vectors.distance).split(".")[-1],
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (backup_dir / "meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    point_count = 0
    with open(backup_dir / "points.jsonl", "w", encoding="utf-8") as f:
        offset = 0
        while True:
            points, _next = client.scroll(
                collection_name=collection_name,
                limit=1000,
                offset=offset or None,
                with_payload=True,
                with_vectors=True,
            )
            if not points:
                break
            for p in points:
                f.write(json.dumps(
                    {"id": str(p.id), "vector": p.vector, "payload": p.payload},
                    ensure_ascii=False,
                ) + "\n")
            point_count += len(points)
            offset += len(points)
            if len(points) < 1000:
                break

    meta["point_count"] = point_count
    (backup_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def restore_collection(client, collection_name: str, backup_dir: Path) -> int:
    """Restore *collection_name* from a backup_dir produced by export_collection."""
    backup_dir = Path(backup_dir)
    meta_path = backup_dir / "meta.json"
    points_path = backup_dir / "points.jsonl"
    if not meta_path.exists() or not points_path.exists():
        raise FileNotFoundError(
            f"Not a valid backup dir (missing meta.json/points.jsonl): {backup_dir}"
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    from qdrant_client.models import Distance, VectorParams

    distance_name = meta.get("distance", "COSINE").upper()
    distance = {
        "COSINE": Distance.COSINE,
        "DOT": Distance.DOT,
        "EUCLID": Distance.EUCLID,
    }.get(distance_name, Distance.COSINE)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=meta["vector_size"], distance=distance),
    )

    records = [
        json.loads(line)
        for line in points_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    from qdrant_client.models import PointStruct

    restored = 0
    BATCH = 500
    for i in range(0, len(records), BATCH):
        batch = records[i : i + BATCH]
        client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(id=r["id"], vector=r["vector"], payload=r.get("payload") or {})
                for r in batch
            ],
        )
        restored += len(batch)
    return restored


def cmd_backup(args) -> int:
    client = _qdrant_client()
    names = (
        [args.collection]
        if args.collection
        else _collection_names(client)
    )
    if not names:
        print("No collections found.")
        return 1

    ts = time.strftime("%Y%m%d_%H%M%S")
    dest = Path(args.dest) if args.dest else app_config.APP_DATA_DIR / "backups" / ts
    dest.mkdir(parents=True, exist_ok=True)

    ok = True
    for name in names:
        try:
            meta = export_collection(client, name, dest / name)
            print(f"  {name}: {meta['point_count']:,} points -> {dest / name}")
        except Exception as e:
            ok = False
            print(f"  {name}: FAILED — {e}")

    # Sidecars + collection settings live outside Qdrant — copy them too.
    for extra in (
        app_config.COLLECTIONS_FILE,
        app_config.INDEX_METADATA_DIR,
    ):
        if Path(extra).exists():
            target = dest / Path(extra).name
            if Path(extra).is_dir():
                import shutil
                shutil.copytree(Path(extra), target, dirs_exist_ok=True)
            else:
                Path(target).write_bytes(Path(extra).read_bytes())

    print(f"Backup complete: {dest}")
    return 0 if ok else 1


def cmd_restore(args) -> int:
    client = _qdrant_client()
    restored = restore_collection(client, args.collection, Path(args.backup_dir))
    print(f"Restored {restored:,} points into collection '{args.collection}'.")
    return 0


# ---------------------------------------------------------------------------
# doctor — installation & runtime diagnostics
# ---------------------------------------------------------------------------

def _check_qdrant():
    try:
        client = _qdrant_client()
        cols = _collection_names(client)
        return True, f"{len(cols)} collection(s)"
    except Exception as e:
        return False, str(e)


def _check_worker():
    try:
        from src.worker import worker_client
    except Exception as e:
        return False, f"worker module unavailable: {e}"
    try:
        running = worker_client.is_worker_running()
        status = worker_client.get_status() or {}
        state = status.get("state", "unknown")
        if running:
            return True, f"running ({state})"
        return True, f"not running (last state: {state})"
    except Exception as e:
        return False, str(e)


def run_doctor_checks() -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    v = sys.version_info
    checks.append({
        "name": "python",
        "ok": v >= (3, 10),
        "detail": f"{v.major}.{v.minor}.{v.micro}",
    })

    for mod in ("qdrant_client", "tantivy", "sentence_transformers", "streamlit", "mcp"):
        try:
            __import__(mod)
            ok, detail = True, "importable"
        except Exception as e:
            ok, detail = False, str(e)
        checks.append({"name": f"import:{mod}", "ok": ok, "detail": detail})

    data_dir = Path(app_config.APP_DATA_DIR)
    data_ok = data_dir.exists() and os_writable(data_dir)
    checks.append({
        "name": "data_dir",
        "ok": data_ok,
        "detail": str(data_dir),
    })

    q_ok, q_detail = _check_qdrant()
    checks.append({"name": "qdrant", "ok": q_ok, "detail": q_detail})

    w_ok, w_detail = _check_worker()
    checks.append({"name": "worker", "ok": w_ok, "detail": w_detail})

    try:
        import torch
        checks.append({
            "name": "cuda (info)",
            "ok": True,  # informational — never fails doctor
            "detail": "available" if torch.cuda.is_available() else "not available (CPU mode)",
        })
    except Exception:
        pass

    return checks


def os_writable(path: Path) -> bool:
    import os
    try:
        probe = path / ".umberto_write_test"
        probe.touch()
        probe.unlink()
        return True
    except OSError:
        return os.access(path, os.W_OK)


def cmd_doctor(args) -> int:
    checks = run_doctor_checks()
    if args.json:
        print(json.dumps(checks, indent=2))
    else:
        for c in checks:
            mark = "PASS" if c["ok"] else "FAIL"
            print(f"  [{mark}] {c['name']}: {c['detail']}")
    failed = [c for c in checks if not c["ok"]]
    if not args.json:
        if failed:
            print(f"\n{len(failed)} check(s) failed.")
        else:
            print("\nAll checks passed.")
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------

def cmd_status(args) -> int:
    from src.worker import worker_client

    running = worker_client.is_worker_running()
    status = worker_client.get_status() or {}
    try:
        jobs = worker_client._read_jobs()
        pending = [j for j in jobs.get("jobs", []) if j.get("status") == "pending"]
    except Exception:
        pending = []

    out = {
        "worker_running": running,
        "worker_state": status.get("state"),
        "current_job": status.get("current_job_id"),
        "progress": status.get("progress"),
        "pending_jobs": len(pending),
        "data_dir": str(app_config.APP_DATA_DIR),
        "qdrant_url": app_config.QDRANT_URL,
    }
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"Worker:      {'running' if running else 'stopped'} ({out['worker_state']})")
        if out["current_job"]:
            print(f"Current job: {out['current_job']}")
        if out["progress"]:
            print(f"Progress:    {json.dumps(out['progress'])}")
        print(f"Pending:     {out['pending_jobs']} job(s)")
        print(f"Data dir:    {out['data_dir']}")
        print(f"Qdrant:      {out['qdrant_url']}")
    return 0


# ---------------------------------------------------------------------------
# logs
# ---------------------------------------------------------------------------

def cmd_logs(args) -> int:
    candidates = [
        Path(app_config.APP_DATA_DIR) / "worker_stderr.log",
        Path(app_config.APP_DATA_DIR) / "logs",
        Path(app_config.LOGS_DIR),
    ]
    files: List[Path] = []
    for c in candidates:
        if c.is_file():
            files.append(c)
        elif c.is_dir():
            files.extend(sorted(c.glob("*.log")))
    if not files:
        print("No log files found.")
        return 1

    latest = max(files, key=lambda p: p.stat().st_mtime)
    lines = latest.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines[-args.lines:]:
        print(line)
    print(f"\n({latest})")
    return 0


# ---------------------------------------------------------------------------
# collections
# ---------------------------------------------------------------------------

def cmd_collections(args) -> int:
    from src.services.collection_manager import CollectionManager

    mgr = CollectionManager()
    cols = mgr.get_collections() or []
    active = mgr.get_active_collection_name()

    try:
        client = _qdrant_client()
    except Exception:
        client = None

    rows = []
    for col in cols:
        doc_count = None
        try:
            sidecar = app_config.INDEX_METADATA_DIR / col.name / "index_metadata.json"
            if sidecar.exists():
                doc_count = len(json.loads(sidecar.read_text(encoding="utf-8")).get("indexed_files", []))
        except Exception:
            pass
        point_count = None
        if client is not None:
            try:
                info = client.get_collection(col.name)
                point_count = int(info.points_count or 0)
            except Exception:
                pass
        rows.append({
            "name": col.name,
            "active": col.name == active,
            "embedding_model": col.embedding_model,
            "documents": doc_count,
            "chunks": point_count,
            "source_folders": col.source_folders,
        })

    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        if not rows:
            print("No collections configured.")
            return 0
        for r in rows:
            flag = "*" if r["active"] else " "
            docs = f"{r['documents']:,} docs" if r["documents"] is not None else "? docs"
            chunks = f"{r['chunks']:,} chunks" if r["chunks"] is not None else "? chunks"
            print(f" {flag} {r['name']:<24s} {docs:>14s}  {chunks:>14s}  {r['embedding_model']}")
        print("\n(* = active)")
    return 0


# ---------------------------------------------------------------------------
# Parser registration (attached by src/cli/commands.py create_parser)
# ---------------------------------------------------------------------------

def create_manage_parsers(subparsers) -> None:
    p = subparsers.add_parser("doctor", help="Diagnose installation and runtime health")
    p.add_argument("--json", action="store_true", help="Output as JSON")
    p.set_defaults(func=cmd_doctor)

    p = subparsers.add_parser("status", help="Worker + index status")
    p.add_argument("--json", action="store_true", help="Output as JSON")
    p.set_defaults(func=cmd_status)

    p = subparsers.add_parser("backup", help="Back up collections (portable JSON export)")
    p.add_argument("--collection", type=str, default=None, help="Only this collection (default: all)")
    p.add_argument("--dest", type=str, default=None, help="Backup destination dir")
    p.set_defaults(func=cmd_backup)

    p = subparsers.add_parser("restore", help="Restore a collection from a backup")
    p.add_argument("--backup-dir", type=str, required=True, help="Directory made by 'backup'")
    p.add_argument("--collection", type=str, required=True, help="Target collection name")
    p.set_defaults(func=cmd_restore)

    p = subparsers.add_parser("logs", help="Show the most recent worker log")
    p.add_argument("--lines", type=int, default=50, help="Lines to show (default 50)")
    p.set_defaults(func=cmd_logs)

    p = subparsers.add_parser("collections", help="List collections with document/chunk counts")
    p.add_argument("--json", action="store_true", help="Output as JSON")
    p.set_defaults(func=cmd_collections)
