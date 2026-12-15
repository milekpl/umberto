"""Efficiency benchmark harness for Umberto (see PLAN-efficiency.md, WP-B).

Builds a synthetic corpus, indexes it with the real durable pipeline (GPU
embeddings when available), then measures:

  B0  embedding model load time
  B1  durable indexing throughput (docs/s, chunks/s)
  B2  keyword-only Tantivy search latency (median of N queries)
  B3  hybrid search latency (median of N queries)
  B4  prune_orphans duration on the full corpus
  B5  incremental detection + re-index after touching every file
      (same content, new mtime — the content_hash-skip scenario)
  B6  embedding-matrix -> payload-list conversion micro-bench

Usage:
  python benchmarks/bench_efficiency.py --label baseline
  python benchmarks/bench_efficiency.py --label after --corpus-size 800

Results: benchmarks/results/<label>.json (+ console summary).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

VOCAB = [
    "algorithm", "database", "network", "security", "compiler", "kernel",
    "scheduler", "memory", "cache", "thread", "process", "socket",
    "protocol", "encryption", "hashing", "index", "query", "vector",
    "embedding", "transformer", "gradient", "tensor", "optimizer", "batch",
    "latency", "throughput", "quantization", "compression", "replication",
    "sharding", "consensus", "leader", "snapshot", "checkpoint", "recovery",
    "transaction", "isolation", "deadlock", "semaphore", "mutex", "pipeline",
    "parser", "tokenizer", "syntax", "semantic", "lexical", "grammar",
    "model", "inference", "training", "dataset", "benchmark", "metric",
    "regression", "classification", "clustering", "dimension", "reduction",
    "attention", "convolution", "recurrent", "diffusion", "sampling",
    "storage", "filesystem", "journal", "segment", "btree", "log",
]

_SENTENCE_FRAGMENTS = [
    "The {a} subsystem relies on the {b} layer to coordinate work across nodes.",
    "During {a} initialization the {b} component allocates its working set eagerly.",
    "Operators observed a drop in {b} latency after tuning the {a} parameters.",
    "The {a} implementation trades {b} overhead for simpler recovery semantics.",
    "Benchmark results show the {b} path outperforms the legacy {a} approach.",
    "A misconfigured {a} can stall the {b} stage under sustained load.",
    "Researchers proposed a hybrid {a}/{b} design to cut tail latency in half.",
    "The {b} module serializes state before the {a} phase begins committing.",
]


def generate_corpus(corpus_dir: Path, n_docs: int, seed: int = 42) -> list[Path]:
    """Write n_docs synthetic .txt files (2-4 KB each) with shared vocabulary."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    paths: list[Path] = []
    target_chars = rng.choice([2500, 3000, 3500, 4000])
    for i in range(n_docs):
        doc_id = f"doc{i:05d}"
        lines = [f"Document {doc_id}", "=" * 40, ""]
        size = 0
        while size < target_chars:
            a, b = rng.sample(VOCAB, 2)
            frag = rng.choice(_SENTENCE_FRAGMENTS).format(a=a, b=b)
            lines.append(frag)
            size += len(frag) + 1
        p = corpus_dir / f"{doc_id}.txt"
        p.write_text("\n".join(lines), encoding="utf-8")
        paths.append(p)
    return paths


def make_queries(rng: random.Random, n: int) -> list[str]:
    queries = []
    for _ in range(n):
        k = rng.choice([1, 2, 2, 3])
        queries.append(" ".join(rng.sample(VOCAB, k)))
    return queries


def median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else float("nan")


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def run(label: str, corpus_size: int, warmup: int = 5, local_qdrant: bool = False) -> dict:
    from src.services.index_service import IndexConfig, UnifiedIndexService
    from src.models.checkpoint import CheckpointConfig

    run_dir = _REPO_ROOT / "benchmarks" / "tmp" / label
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir, ignore_errors=True)
    corpus_dir = run_dir / "corpus"
    results: dict = {
        "label": label,
        "git_commit": git_commit(),
        "corpus_size": corpus_size,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    files = generate_corpus(corpus_dir, corpus_size)
    print(f"[corpus] {len(files)} docs -> {corpus_dir}")

    # Production setup is docker Qdrant (docker-compose.yml). Local embedded
    # mode persists via SQLite (qdrant_client/local/persistence.py) and adds
    # heavy per-op commit latency on Windows — benchmark docker by default,
    # --local only for side-by-side comparison. Bench collection is deleted
    # at the end so real collections are never touched.
    collection = f"bench_{label}"
    config = IndexConfig(
        qdrant_path=str(run_dir / "qdrant"),
        tantivy_path=str(run_dir / "tantivy"),
        collection_name=collection,
        qdrant_connection_mode="local" if local_qdrant else "docker",
        embedding_device="auto",
    )
    results["qdrant_mode"] = config.qdrant_connection_mode
    svc = UnifiedIndexService(config)

    # B0: model load (excluded from B1)
    t0 = time.perf_counter()
    svc._ensure_embedding_loaded()
    results["b0_model_load_s"] = round(time.perf_counter() - t0, 2)
    import torch
    results["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[B0] model load: {results['b0_model_load_s']}s (device={results['device']})")

    # B1: durable indexing (the production path)
    cp_cfg = CheckpointConfig(
        commit_every_documents=50,
        checkpoint_dir=str(run_dir / "checkpoints"),
        error_log_path=str(run_dir / "errors"),
        sync_tantivy=False,
    )
    t0 = time.perf_counter()
    durable = svc.index_documents_durable(
        [str(f) for f in files], checkpoint_config=cp_cfg,
        input_dir=str(corpus_dir), resume=False,
    )
    b1_s = time.perf_counter() - t0
    n_chunks = durable.total_chunks
    results["b1_index"] = {
        "wall_s": round(b1_s, 2),
        "docs_per_s": round(len(files) / b1_s, 1) if b1_s else None,
        "reported_chunks": n_chunks,
        "chunks_per_s": round(n_chunks / b1_s, 1) if (n_chunks and b1_s) else None,
        "successful_files": durable.successful_files,
        "failed_files": durable.failed_files,
    }
    print(f"[B1] indexed {durable.successful_files}/{len(files)} docs in {b1_s:.1f}s "
          f"({n_chunks} chunks reported)")

    # Query set (deterministic)
    rng = random.Random(7)
    kw_queries = make_queries(rng, 50)
    hy_queries = make_queries(random.Random(8), 30)

    # B2: keyword (Tantivy) latency — warmup discarded
    for q in kw_queries[:warmup]:
        svc.tantivy.search(query_str=q, limit=40, offset=0)
    times = []
    for q in kw_queries:
        t0 = time.perf_counter()
        svc.tantivy.search(query_str=q, limit=40, offset=0)
        times.append(time.perf_counter() - t0)
    results["b2_keyword_search"] = {
        "median_ms": round(median(times) * 1000, 2),
        "p90_ms": round(sorted(times)[int(len(times) * 0.9)] * 1000, 2),
        "n_queries": len(times),
    }
    print(f"[B2] keyword search median: {results['b2_keyword_search']['median_ms']} ms")

    # B3: hybrid search latency (includes query embedding on GPU)
    for q in hy_queries[:warmup]:
        svc.search(q, top_k=10, mode="hybrid")
    times = []
    for q in hy_queries:
        t0 = time.perf_counter()
        svc.search(q, top_k=10, mode="hybrid")
        times.append(time.perf_counter() - t0)
    results["b3_hybrid_search"] = {
        "median_ms": round(median(times) * 1000, 2),
        "p90_ms": round(sorted(times)[int(len(times) * 0.9)] * 1000, 2),
        "n_queries": len(times),
    }
    print(f"[B3] hybrid search median: {results['b3_hybrid_search']['median_ms']} ms")

    # B4: prune duration on full corpus (nothing orphaned)
    t0 = time.perf_counter()
    prune_info = svc.prune_orphans()
    b4_s = time.perf_counter() - t0
    results["b4_prune"] = {"wall_s": round(b4_s, 2), "removed": prune_info.get("removed_files",
                        prune_info.get("deleted", "?")) if isinstance(prune_info, dict) else "?"}
    print(f"[B4] prune: {b4_s:.2f}s")

    # B5: touch every file (same content, new mtime) -> detect + re-index
    now = time.time()
    for f in files:
        os.utime(f, (now, now))
    t_detect = time.perf_counter()
    changed = svc.get_new_or_changed_files([str(f) for f in files])
    detect_s = time.perf_counter() - t_detect
    reindex_s = 0.0
    if changed:
        t0 = time.perf_counter()
        svc.index_documents_durable(
            changed, checkpoint_config=cp_cfg,
            input_dir=str(corpus_dir), resume=False,
        )
        reindex_s = time.perf_counter() - t0
    results["b5_touch_reindex"] = {
        "detect_s": round(detect_s, 2),
        "files_flagged_changed": len(changed),
        "reindex_s": round(reindex_s, 2),
        "total_s": round(detect_s + reindex_s, 2),
    }
    print(f"[B5] touch+reindex: {len(changed)} files flagged, detect {detect_s:.2f}s, "
          f"reindex {reindex_s:.2f}s")

    # B6: embedding-matrix -> payload-list conversion micro-bench
    import numpy as np
    n_rows = min(max(n_chunks, 1000), 20000)
    mat = np.random.rand(n_rows, 384).astype(np.float32)
    t0 = time.perf_counter()
    old_style = [mat[i].tolist() for i in range(len(mat))]
    old_ms = (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    new_style = mat.tolist()
    new_ms = (time.perf_counter() - t0) * 1000
    assert len(old_style) == len(new_style)
    results["b6_tolist_micro"] = {
        "rows": n_rows,
        "old_loop_ms": round(old_ms, 1),
        "single_tolist_ms": round(new_ms, 1),
        "speedup_x": round(old_ms / new_ms, 2) if new_ms else None,
    }
    print(f"[B6] tolist {n_rows}x384: loop {old_ms:.0f} ms vs single {new_ms:.0f} ms "
          f"({results['b6_tolist_micro']['speedup_x']}x)")

    svc.close()

    # Cleanup: drop the bench collection from the docker server
    if not local_qdrant:
        try:
            from qdrant_client import QdrantClient
            c = QdrantClient(url=config.qdrant_url or "http://localhost:6333")
            c.delete_collection(collection)
            c.close()
        except Exception as e:
            print(f"[warn] bench collection cleanup failed: {e}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--corpus-size", type=int, default=800)
    ap.add_argument("--keep", action="store_true", help="keep tmp dir after run")
    ap.add_argument("--local", action="store_true", help="use embedded local Qdrant (sqlite-backed; slower on Windows)")
    args = ap.parse_args()

    results = run(args.label, args.corpus_size, local_qdrant=args.local)

    out_dir = _REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.label}.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nresults -> {out_path}")

    if not args.keep:
        import shutil
        shutil.rmtree(_REPO_ROOT / "benchmarks" / "tmp" / args.label, ignore_errors=True)


if __name__ == "__main__":
    main()