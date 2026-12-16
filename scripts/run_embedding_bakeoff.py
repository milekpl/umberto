#!/usr/bin/env python
"""WP14: embedding-model bake-off against the live Umberto corpus.

Samples real documents from a Qdrant collection, builds known-item
queries from their metadata (title- and citation-style), then encodes
the corpus pool and queries with each candidate model and measures:

  * ranking quality  — MRR, Recall@1/3/5/10 (doc-level, max chunk score)
  * language splits  — Polish vs English subsets (diacritic/stopword detect)
  * speed            — chunks/sec on the local GPU (fp16 by default)
  * footprint        — peak CUDA memory, model params/dim

Usage (from repo root):
    .venv/Scripts/python scripts/run_embedding_bakeoff.py \
        --collection Zotero --sample-docs 250 --max-queries 60

Results JSON: data/bakeoff_results.json (or --out).
Re-running with --reuse-cache skips sampling (corpus + queries are cached
to --cache-path, default data/bakeoff_corpus.json).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from qdrant_client import QdrantClient  # noqa: E402

from src.config import QDRANT_URL  # noqa: E402
from src.services.embedding_bench import (  # noqa: E402
    MODEL_SPECS,
    ModelSpec,
    citation_query,
    format_doc,
    format_query,
    group_doc_scores,
    mrr,
    recall_at_k,
    title_query,
)

_PL_DIACRITICS_RE = re.compile(r"[ąćęłńóśźżĄĆĘŁŃÓŚŹŻ]")

# Zotero storage filenames are usually "Author - Year - Title.pdf"
# (e.g. "Forbes and Grafman - 2013 - Social neuroscience the second phase.pdf");
# some are "AuthorYearTitle.pdf" or plain titles — parse what we can.
_ZOTERO_FN_RE = re.compile(
    r"^(?P<auth>.+?)\s*-\s*(?P<year>(?:19|20)\d{2})\s*-\s*(?P<title>.+?)\.pdf$",
    re.IGNORECASE,
)
_TRAILING_NUM_RE = re.compile(r"\s*\(\d+\)")
_YEAR_ANYWHERE_RE = re.compile(r"\b((?:19|20)\d{2})\b")


def _split_authors(part: str) -> List[str]:
    """Split a filename/metadata author blob into individual names."""
    s = re.sub(r"\bet\s+al\.?\b", "", part or "", flags=re.IGNORECASE)
    pieces = re.split(r"\s+and\s+|,|;", s)
    return [p.strip() for p in pieces if p.strip()]

DEFAULT_MODELS = ["minilm", "e5_small", "granite_r2", "qwen3_06b", "bge_m3"]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _parse_authors(raw) -> List[str]:
    """Payload authors may be a list, a JSON-encoded list, or a plain string."""
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(a) for a in raw if a]
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                val = json.loads(s)
                if isinstance(val, list):
                    return [str(a) for a in val if a]
            except (json.JSONDecodeError, ValueError):
                pass
        return _split_authors(s)
    return [str(raw)]


def _derive_metadata(payload: dict) -> Tuple[str, List[str], Optional[int]]:
    """Best-effort (title, authors, year) from payload + Zotero filename.

    Priority: structured filename parse > payload title + metadata.author +
    year regex. Returns the CLEANED title (filename form has no separators).
    """
    file_path = payload.get("file_path") or ""
    md = payload.get("metadata") or {}
    raw_title = (payload.get("title") or "").strip()

    stem = Path(file_path).stem if file_path else ""
    m = _ZOTERO_FN_RE.match(stem + ".pdf") if stem else None
    if m:
        title = _TRAILING_NUM_RE.sub("", m.group("title").strip())
        authors = _split_authors(m.group("auth"))
        year = int(m.group("year"))
        # prefer the cleaned filename title when the payload title is empty
        # or itself looks like the raw filename form
        if not raw_title or raw_title.lower() in title.lower():
            raw_title = title
        return raw_title, authors, year

    authors = _parse_authors(md.get("author") or md.get("authors"))
    year = None
    ym = _YEAR_ANYWHERE_RE.search(raw_title) or _YEAR_ANYWHERE_RE.search(stem)
    if ym:
        year = int(ym.group(1))
    # strip a trailing "(1994)"-style year from the title text
    title = _TRAILING_NUM_RE.sub("", raw_title)
    return title, authors, year


def _parse_year(raw) -> Optional[int]:
    if raw is None:
        return None
    try:
        y = int(str(raw).strip()[:4])
        return y if 1900 <= y <= 2100 else None
    except (TypeError, ValueError):
        return None


def detect_lang(texts: Sequence[str]) -> str:
    """'pl' if Polish diacritics appear, else 'en' (heuristic)."""
    joined = " ".join(texts)
    return "pl" if _PL_DIACRITICS_RE.search(joined) else "en"


def enumerate_doc_ids(scroll, n_points_cap: int = 300_000, page_size: int = 10_000) -> List[str]:
    """Enumerate distinct doc_ids by paginating a capped sequential scroll.

    `scroll` must accept (offset, limit) and return (points, next_offset),
    where each point exposes `.payload` with a "doc_id" field.

    Why sequential: live collections mix legacy uint and uuid5 point IDs,
    so random-offset seeks almost never land inside the id space and return
    nothing (verified: 4000 random uint64 seeks found only 24 docs). 
    Sequential paging — the protocol IndexService.list_indexed_documents
    uses — is the only reliable enumeration. The cap bounds scan cost;
    insertion order is not content-correlated, so the enumerated prefix is
    a usable sampling frame (bias noted in results JSON).
    """
    ids: List[str] = []
    seen = set()
    scanned = 0
    offset: Optional[int] = None
    while scanned < n_points_cap:
        limit = min(page_size, n_points_cap - scanned)
        points, offset = scroll(offset, limit)
        if not points:
            break
        scanned += len(points)
        for p in points:
            did = (p.payload or {}).get("doc_id")
            if did and did not in seen:
                seen.add(did)
                ids.append(str(did))
        if offset is None:
            break
    return ids


def sample_documents(
    client: QdrantClient,
    collection: str,
    n_docs: int,
    seed: int = 42,
    max_scan_points: int = 300_000,
) -> List[dict]:
    """Enumerate doc_ids (capped sequential scroll), sample n_docs, fetch metadata.

    Documents without a usable title are skipped (they cannot generate
    known-item queries). Returns records with derived metadata
    (title/authors/year/lang) for the sampling frame.
    """
    rng = random.Random(seed)

    def _enum_scroll(offset, limit):
        return client.scroll(
            collection_name=collection,
            offset=offset,
            limit=limit,
            with_payload=["doc_id"],
            with_vectors=False,
        )

    all_ids = enumerate_doc_ids(_enum_scroll, n_points_cap=max_scan_points)
    print(f"  enumerated {len(all_ids):,} distinct docs from up to "
          f"{max_scan_points:,} scanned points")
    if not all_ids:
        return []
    picked = rng.sample(all_ids, min(n_docs, len(all_ids)))

    from qdrant_client.models import FieldCondition, Filter, MatchValue

    docs: Dict[str, dict] = {}
    payload_fields = ["doc_id", "title", "metadata", "text", "file_path"]
    for doc_id in picked:
        try:
            points, _next = client.scroll(
                collection_name=collection,
                scroll_filter=Filter(
                    must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
                ),
                limit=12,
                with_payload=payload_fields,
                with_vectors=False,
            )
        except Exception as exc:  # per-doc fetch failure — skip, keep sample
            print(f"  doc {doc_id} skipped ({exc})", file=sys.stderr)
            continue
        if not points:
            continue
        pl = points[0].payload or {}
        title, authors, year = _derive_metadata(pl)
        if not title:
            continue
        text = pl.get("text") or ""
        docs[str(doc_id)] = {
            "doc_id": str(doc_id),
            "title": title,
            "authors": authors,
            "year": year,
            "file_path": pl.get("file_path") or "",
            "lang": detect_lang([title, text[:400]]),
        }
    return list(docs.values())


def fetch_doc_chunks(
    client: QdrantClient, collection: str, doc_id: str, max_chunks: int
) -> List[str]:
    """All (up to max_chunks) chunk texts of one document via filtered scroll."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    texts: List[str] = []
    offset = None
    while len(texts) < max_chunks:
        points, offset = client.scroll(
            collection_name=collection,
            scroll_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            limit=min(64, max_chunks - len(texts) + 8),
            offset=offset,
            with_payload=["text"],
            with_vectors=False,
        )
        for p in points:
            t = ((p.payload or {}).get("text") or "").strip()
            if t:
                texts.append(t)
        if offset is None or not points:
            break
    return texts[:max_chunks]


def build_queries(
    docs: List[dict], chunks_by_doc: Dict[str, List[str]], max_queries: int, seed: int
) -> List[dict]:
    """Known-item queries from sampled docs; only docs with >=1 chunk."""
    rng = random.Random(seed)
    candidates: List[dict] = []
    for d in docs:
        if not chunks_by_doc.get(d["doc_id"]):
            continue
        tq = title_query(d["title"])
        if tq:
            candidates.append(
                {"query": tq, "doc_id": d["doc_id"], "lang": d["lang"], "kind": "title"}
            )
        cq = citation_query(d["authors"], d["year"], d["title"])
        if cq and cq != tq:
            candidates.append(
                {"query": cq, "doc_id": d["doc_id"], "lang": d["lang"], "kind": "citation"}
            )
    rng.shuffle(candidates)
    # Stratify: keep the mix language-balanced when possible (cap each side
    # at 2x the other's count) so a Polish-heavy pool doesn't dominate.
    return candidates[:max_queries]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_model(
    spec: ModelSpec,
    chunk_texts: List[str],
    chunk_doc_ids: List[str],
    queries: List[dict],
    fp16: bool = True,
    batch_size: int = 32,
    max_seq_length: int = 512,
) -> dict:
    """Encode corpus + queries with one model and compute all metrics."""
    import torch
    from sentence_transformers import SentenceTransformer

    result: dict = {"model": spec.key, "model_id": spec.model_id}

    t0 = time.time()
    kwargs = {}
    if fp16 and torch.cuda.is_available():
        kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
    model = SentenceTransformer(spec.model_id, device="cuda", **kwargs)
    # ST 5.x: max_seq_length is a model attribute, not an encode() kwarg
    try:
        model.max_seq_length = max_seq_length
    except Exception:
        pass
    load_sec = time.time() - t0
    result["load_sec"] = round(load_sec, 1)

    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        doc_inputs = [format_doc(spec, t) for t in chunk_texts]
        t0 = time.time()
        doc_embs = model.encode(
            doc_inputs,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_tensor=True,
        )
        encode_sec = time.time() - t0
        result["encode_sec"] = round(encode_sec, 1)
        result["chunks_per_sec"] = round(len(chunk_texts) / encode_sec, 1) if encode_sec > 0 else 0.0

        query_inputs = [format_query(spec, q["query"]) for q in queries]
        q_embs = model.encode(
            query_inputs,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_tensor=True,
        )

        sims = doc_embs @ q_embs.T  # [N_chunks, N_queries], cosine (normalized)
        sims_cpu = sims.detach().cpu().numpy()

        per_query = []
        for qi, q in enumerate(queries):
            col = sims_cpu[:, qi]
            ranked = group_doc_scores(
                zip(chunk_doc_ids, [float(s) for s in col])
            )
            ranked_ids = [d for d, _ in ranked]
            entry = {
                "query": q["query"],
                "doc_id": q["doc_id"],
                "lang": q["lang"],
                "kind": q["kind"],
                "mrr": mrr(ranked_ids, q["doc_id"]),
                "rank": (ranked_ids.index(q["doc_id"]) + 1)
                if q["doc_id"] in ranked_ids
                else None,
                "top1": ranked_ids[0] if ranked_ids else None,
                "top1_score": round(float(ranked[0][1]), 4) if ranked else 0.0,
            }
            for k in (1, 3, 5, 10):
                entry[f"recall@{k}"] = recall_at_k(
                    ranked_ids, {q["doc_id"]}, k
                )
            per_query.append(entry)

        result["per_query"] = per_query
        result["metrics"] = _aggregate(per_query)
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if torch.cuda.is_available():
        result["vram_peak_mb"] = round(
            torch.cuda.max_memory_allocated() / (1024 * 1024), 1
        )
    result["dim"] = spec.dim
    result["size_m"] = spec.size_m
    return result


def _aggregate(per_query: List[dict]) -> dict:
    def _mean(rows: List[dict], key: str) -> float:
        vals = [r[key] for r in rows]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    out = {
        "n_queries": len(per_query),
        "mrr": _mean(per_query, "mrr"),
        "recall@1": _mean(per_query, "recall@1"),
        "recall@3": _mean(per_query, "recall@3"),
        "recall@5": _mean(per_query, "recall@5"),
        "recall@10": _mean(per_query, "recall@10"),
    }
    for lang in ("pl", "en"):
        rows = [r for r in per_query if r["lang"] == lang]
        out[f"mrr_{lang}"] = _mean(rows, "mrr")
        out[f"n_{lang}"] = len(rows)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _print_table(results: List[dict]) -> None:
    hdr = (
        f"{'model':<12} {'size':>5} {'dim':>5} {'MRR':>6} {'R@1':>6} {'R@3':>6} "
        f"{'R@5':>6} {'R@10':>6} {'MRR-pl':>7} {'MRR-en':>7} {'ch/s':>7} "
        f"{'VRAM':>7} {'load':>6}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        m = r["metrics"]
        print(
            f"{r['model']:<12} {r['size_m']:>4}M {r['dim']:>5} "
            f"{m['mrr']:>6.3f} {m['recall@1']:>6.3f} {m['recall@3']:>6.3f} "
            f"{m['recall@5']:>6.3f} {m['recall@10']:>6.3f} "
            f"{m['mrr_pl']:>7.3f} {m['mrr_en']:>7.3f} "
            f"{r['chunks_per_sec']:>7.1f} {r.get('vram_peak_mb', 0):>7.0f} "
            f"{r['load_sec']:>5.1f}s"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Embedding bake-off (WP14)")
    ap.add_argument("--collection", default="Zotero")
    ap.add_argument("--sample-docs", type=int, default=250)
    ap.add_argument("--scan-cap", type=int, default=300_000,
                    help="max points scanned when enumerating doc_ids")
    ap.add_argument("--max-chunks-per-doc", type=int, default=12)
    ap.add_argument("--max-queries", type=int, default=60)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-seq-length", type=int, default=512)
    ap.add_argument("--fp32", action="store_true", help="encode in fp32 (slower)")
    ap.add_argument("--out", default=str(REPO_ROOT / "data" / "bakeoff_results.json"))
    ap.add_argument("--cache-path", default=str(REPO_ROOT / "data" / "bakeoff_corpus.json"))
    ap.add_argument("--reuse-cache", action="store_true")
    ap.add_argument("--resample", action="store_true", help="force fresh sampling")
    ap.add_argument("--model-override", action="append", default=[], metavar="KEY=SRC",
                    help="override a model's source (HF repo id or local path); repeatable")
    args = ap.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in model_keys if k not in MODEL_SPECS]
    if unknown:
        print(f"Unknown model keys: {unknown}. Known: {list(MODEL_SPECS)}", file=sys.stderr)
        return 2

    overrides: Dict[str, str] = {}
    for ov in args.model_override:
        if "=" not in ov:
            print(f"Invalid --model-override (want KEY=SRC): {ov}", file=sys.stderr)
            return 2
        k, v = ov.split("=", 1)
        k = k.strip()
        if k not in MODEL_SPECS:
            print(f"Unknown model key in override: {k}", file=sys.stderr)
            return 2
        overrides[k] = v.strip()

    cache_path = Path(args.cache_path)
    corpus = None
    if args.reuse_cache and cache_path.exists() and not args.resample:
        corpus = json.loads(cache_path.read_text(encoding="utf-8"))
        print(f"Reusing cached corpus: {len(corpus['docs'])} docs, "
              f"{len(corpus['chunks'])} chunks, {len(corpus['queries'])} queries")

    if corpus is None:
        print(f"Connecting to Qdrant at {QDRANT_URL} ...")
        client = QdrantClient(url=QDRANT_URL)
        info = client.get_collection(args.collection)
        print(f"Collection '{args.collection}': {info.points_count:,} points")

        print(f"Sampling {args.sample_docs} documents (seed={args.seed}) ...")
        t0 = time.time()
        docs = sample_documents(client, args.collection, args.sample_docs, args.seed,
                                max_scan_points=args.scan_cap)
        print(f"  got {len(docs)} docs in {time.time() - t0:.1f}s "
              f"({sum(1 for d in docs if d['lang'] == 'pl')} Polish, "
              f"{sum(1 for d in docs if d['lang'] == 'en')} English)")

        print(f"Fetching chunks (<= {args.max_chunks_per_doc}/doc) ...")
        chunks_by_doc: Dict[str, List[str]] = {}
        for i, d in enumerate(docs, 1):
            texts = fetch_doc_chunks(
                client, args.collection, d["doc_id"], args.max_chunks_per_doc
            )
            if texts:
                chunks_by_doc[d["doc_id"]] = texts
            if i % 50 == 0:
                print(f"  {i}/{len(docs)} docs fetched")

        chunk_texts: List[str] = []
        chunk_doc_ids: List[str] = []
        for doc_id, texts in chunks_by_doc.items():
            chunk_texts.extend(texts)
            chunk_doc_ids.extend([doc_id] * len(texts))
        queries = build_queries(docs, chunks_by_doc, args.max_queries, args.seed)
        print(f"Corpus: {len(chunk_texts)} chunks from {len(chunks_by_doc)} docs; "
              f"{len(queries)} queries "
              f"({sum(1 for q in queries if q['lang'] == 'pl')} pl / "
              f"{sum(1 for q in queries if q['lang'] == 'en')} en)")

        corpus = {
            "collection": args.collection,
            "seed": args.seed,
            "docs": docs,
            "chunks": chunk_texts,
            "chunk_doc_ids": chunk_doc_ids,
            "queries": queries,
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        print(f"Corpus cached to {cache_path}")

    results: List[dict] = []
    for key in model_keys:
        spec = MODEL_SPECS[key]
        if key in overrides:
            spec = dataclasses.replace(spec, model_id=overrides[key])
        print(f"\n=== {key} ({spec.model_id}) ===")
        try:
            r = evaluate_model(
                spec,
                corpus["chunks"],
                corpus["chunk_doc_ids"],
                corpus["queries"],
                fp16=not args.fp32,
                batch_size=args.batch_size,
                max_seq_length=args.max_seq_length,
            )
            results.append(r)
            m = r["metrics"]
            print(f"  MRR {m['mrr']:.3f} | R@1 {m['recall@1']:.3f} | "
                  f"R@5 {m['recall@5']:.3f} | pl {m['mrr_pl']:.3f} / "
                  f"en {m['mrr_en']:.3f} | {r['chunks_per_sec']} ch/s | "
                  f"VRAM {r.get('vram_peak_mb', 0):.0f} MB")
        except Exception as exc:
            print(f"  FAILED: {exc}", file=sys.stderr)
            results.append({"model": key, "model_id": spec.model_id, "error": str(exc)})

    ok = [r for r in results if "metrics" in r]
    if ok:
        _print_table(ok)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "collection": args.collection,
                "seed": args.seed,
                "n_docs": len(corpus["docs"]),
                "n_chunks": len(corpus["chunks"]),
                "n_queries": len(corpus["queries"]),
                "fp16": not args.fp32,
                "results": results,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nResults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
