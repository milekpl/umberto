# Embedding model bake-off — results & recommendation

**Date:** 2026-12-16 · **Collection:** Zotero (2,087,609 points) · **Data:** `data/bakeoff_results.json`

## Setup

- **Corpus sample:** 250 documents (seed 42) enumerated from 12,711 distinct doc_ids via
  capped sequential scroll (`scripts/run_embedding_bakeoff.py`), 2,890 chunks (≤12/doc),
  metadata derived from Qdrant payloads + Zotero filenames (author/year/clean title).
- **Queries:** 80 synthetic known-item queries (10 Polish / 70 English) — title-style
  queries whose target chunk is in the corpus. Measures "find the document I mean"
  retrieval, the dominant real-world mode for a literature corpus.
- **Protocol:** fp16 on CUDA, batch 32, max_seq_length 512; per-model input shaping per
  official contracts (e5 `query:`/`passage:` prefixes, Qwen3 instruction wrapper on
  queries, others raw). Metrics: MRR, R@1/3/5/10, split by language; encoding throughput
  (chunks/s) and peak VRAM measured on the same run.

## Results

| model | params | dim | MRR | R@1 | R@5 | MRR-pl | MRR-en | ch/s | VRAM | load |
|---|---|---|---|---|---|---|---|---|---|---|
| paraphrase-multilingual-MiniLM-L12-v2 *(current)* | 118M | 384 | 0.188 | 0.113 | 0.225 | 0.106 | 0.200 | 372.1 | 389 MB | 5.6 s |
| **multilingual-e5-small** | 118M | 384 | **0.825** | **0.750** | **0.912** | **0.812** | **0.827** | **616.2** | **388 MB** | 6.8 s |
| granite-embedding-311m-multilingual-r2 | 311M | 768 | 0.776 | 0.700 | 0.863 | 0.548 | 0.809 | 115.7 | 913 MB | 17.6 s |
| Qwen3-Embedding-0.6B | 600M | 1024 | **0.851** | 0.800 | 0.912 | 0.765 | **0.864** | 27.1 | 3398 MB | 9.0 s |
| bge-m3 | 568M | 1024 | 0.725 | 0.650 | 0.812 | 0.577 | 0.746 | 73.1 | 1489 MB | 53.6 s |

bge-m3 ran via the safetensors mirror `seansitter/bge-m3-safetensors` (upstream ships
only `pytorch_model.bin`, blocked by the torch 2.5.1 CVE-2025-32434 guard).

## Analysis

1. **The current MiniLM model is the weak link by a wide margin** — MRR 0.188 vs 0.825
   for e5-small (4.4×), R@1 0.113 vs 0.750 (6.6×). Polish queries are near-hopeless
   with it (MRR-pl 0.106).
2. **e5-small dominates on every axis that matters for this app:** best-in-class
   quality-per-byte, fastest encoding of all five (616 ch/s — 1.7× the current model),
   identical VRAM (388 MB) and dimension (384, so no schema/collection-shape change),
   and the best Polish-language MRR of any model tested (0.812).
3. **Qwen3-0.6B is +0.026 MRR over e5-small but costs 23× the encoding time and 8.8×
   the VRAM** — a bad trade for interactive search and a ~2M-point collection.
4. **bge-m3 underperforms expectations here** (0.725): its strengths are sparse/colbert
   multi-vector retrieval, which Umberto doesn't use; as a pure dense model it trails
   e5-small while being 5× heavier.
5. **granite-r2** is mid-pack with notably weak Polish (0.548).

## Recommendation

**Switch the production embedding model to `intfloat/multilingual-e5-small`.**

Switch requirements (not yet done — needs go-ahead):

- Wire the e5 input contract into production paths: `passage: ` prefix on indexing,
  `query: ` prefix on search (the bake-off validated these exact formatters in
  `src/services/embedding_bench.py` — reuse them).
- Model-change protocol per AGENTS.md: sidecar `embedding_model` mismatch → worker
  clears the collection and force-full-re-indexes. At 616 ch/s the 2.09M-point
  collection encodes in ≈1 h (plus Qdrant write overhead); e5 is faster to index
  than the current model.
- Optional follow-up: re-run this bake-off with topic-style (non-known-item) queries
  to confirm the ranking holds for exploratory search.

## Reproduction

```
.venv/Scripts/python scripts/run_embedding_bakeoff.py --collection Zotero \
    --sample-docs 250 --max-queries 80 --resample
# bge-m3 only (safetensors mirror):
.venv/Scripts/python scripts/run_embedding_bakeoff.py --collection Zotero \
    --models bge_m3 --model-override bge_m3=seansitter/bge-m3-safetensors --reuse-cache
```