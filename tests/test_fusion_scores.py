"""WP-A: fusion score-calibration fixes (measured against the 80-query
known-item bake-off in data/bakeoff_corpus.json — see tmp_fusion_bakeoff.py
and data/fusion_bakeoff.json).

Measured context (2026-12-17, e5-small, Zotero collection):
  * The e5 cosine band on this corpus is extremely compressed: window spans
    median 0.0087 (top-5) / 0.0132 (full), GT-doc hits 0.859-0.912 vs
    other-in-window 0.847-0.900 — nearly fully overlapping.
  * Semantic-dominant normalisations (absolute calibration, min-max without
    floor, RRF) were measured WORSE on known-item recall (R@10 0.65 vs 0.988)
    because they bury keyword-only ground truth under window noise.
  * The keyword-dominant WP13 floor behaviour ranks best overall and is KEPT
    for hybrid ranking.
  * Two real defects remained and are fixed here:
      1. _fuse_results merged by chunk_id, so a doc whose semantic best chunk
         differs from its keyword best chunk never combined its evidence
         (the "procedural memory" / Retkoceri case showed sem=0.000 on the
         semantic #1 hit).  Fix: doc-level evidence combining.
      2. mode="semantic" displayed the floor-crushed score (best hit 0.09
         instead of ~1.0).  Fix: honest 0..1 remap within the mode's own
         window (ranking unchanged).
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.services.keyword_search import TantivyResult
from tests.conftest import make_fake_index_service


def _qdrant_hit(chunk_id="c1", doc_id="d1", score=0.9, text=None, **extra):
    payload = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "file_path": f"/corpus/{doc_id}.txt",
        "title": "T",
        # Unique per chunk: identical placeholder text across docs would
        # trigger the WP16 near-duplicate merge (step 7b) in search().
        "text": text if text is not None else f"semantic text {chunk_id}",
    }
    payload.update(extra)
    return SimpleNamespace(score=score, payload=payload)


def _tantivy_hit(chunk_id="c2", doc_id="d2", score=2.5, text=None):
    return TantivyResult(
        uuid=f"u-{chunk_id}",
        doc_id=doc_id,
        chunk_id=chunk_id,
        file_path=f"/corpus/{doc_id}.txt",
        title="T",
        text=text if text is not None else f"match text {chunk_id}",
        score=score,
        rank=1,
    )


def _service(qdrant_hits=None, tantivy_hits=None):
    svc = make_fake_index_service()
    svc.config.top_k = 5
    svc._generate_embedding = MagicMock(
        side_effect=lambda texts, role="passage": [SimpleNamespace(tolist=lambda: [0.0] * 8) for _ in texts]
    )
    if qdrant_hits is not None:
        svc.qdrant.search.return_value = qdrant_hits
    if tantivy_hits is not None:
        svc.tantivy.search.return_value = tantivy_hits
    return svc


# ---------------------------------------------------------------------------
# 1. Doc-level evidence combining in _fuse_results
# ---------------------------------------------------------------------------

def test_doc_level_combining_same_doc_different_chunks():
    """Semantic best chunk != keyword best chunk for the SAME doc: the
    evidence must combine into one result (source=hybrid, both scores > 0).
    Retkoceri case: chunk-keyed merge showed sem=0.000 on the semantic #1."""
    svc = make_fake_index_service()
    semantic = [_qdrant_hit(chunk_id="d1_chunk_3", doc_id="d1", score=0.8976)]
    keyword = [_tantivy_hit(chunk_id="d1_chunk_0", doc_id="d1", score=2.0)]

    fused = svc._fuse_results(semantic, keyword, top_k=10)

    assert len(fused) == 1
    r = fused[0]
    assert r.doc_id == "d1"
    assert r.source == "hybrid"
    assert r.semantic_score > 0, "semantic evidence was dropped by chunk-keyed merge"
    assert r.keyword_score > 0


def test_doc_combining_keeps_best_keyword_chunk():
    """Multiple keyword chunks of one doc: the best chunk score wins."""
    svc = make_fake_index_service()
    semantic = [_qdrant_hit(chunk_id="d1_chunk_3", doc_id="d1", score=0.9)]
    keyword = [
        _tantivy_hit(chunk_id="d1_chunk_0", doc_id="d1", score=1.0),
        _tantivy_hit(chunk_id="d1_chunk_7", doc_id="d1", score=4.0),
    ]

    fused = svc._fuse_results(semantic, keyword, top_k=10)

    assert len(fused) == 1
    # keyword max normalisation: best chunk (4.0) / max (4.0) == 1.0
    assert fused[0].keyword_score == pytest.approx(1.0)


def test_doc_combining_preserves_semantic_metadata():
    """The semantic payload carries doi/journal/authors; combining must not
    lose them when the keyword side created the carrier entry too."""
    svc = make_fake_index_service()
    semantic = [_qdrant_hit(chunk_id="d1_chunk_3", doc_id="d1", score=0.9,
                            doi="10.1000/xyz", journal="J Mem Stud")]
    keyword = [_tantivy_hit(chunk_id="d1_chunk_0", doc_id="d1", score=2.0)]

    fused = svc._fuse_results(semantic, keyword, top_k=10)

    assert fused[0].doi == "10.1000/xyz"
    assert fused[0].journal == "J Mem Stud"


def test_distinct_docs_stay_separate():
    """Sanity: combining is per-doc; two docs on different backends stay two."""
    svc = make_fake_index_service()
    semantic = [_qdrant_hit(chunk_id="c1", doc_id="d1", score=0.9)]
    keyword = [_tantivy_hit(chunk_id="c2", doc_id="d2", score=2.5)]

    fused = svc._fuse_results(semantic, keyword, top_k=10)

    assert {r.doc_id for r in fused} == {"d1", "d2"}
    assert {r.source for r in fused} == {"semantic", "keyword"}


# ---------------------------------------------------------------------------
# 2. Honest scores in single-backend modes (search())
# ---------------------------------------------------------------------------

def test_semantic_mode_scores_not_crushed():
    """Compressed e5 window (span 0.0076 < 0.05 floor): semantic mode must
    display the full 0..1 range (top hit ~1.0), not the crushed 0.09."""
    svc = _service(
        qdrant_hits=[
            _qdrant_hit(chunk_id="c1", doc_id="d1", score=0.8976),
            _qdrant_hit(chunk_id="c2", doc_id="d2", score=0.8931),
            _qdrant_hit(chunk_id="c3", doc_id="d3", score=0.8900),
        ],
        tantivy_hits=[],
    )

    results = svc.search("procedural memory", top_k=5, mode="semantic")

    assert [r.doc_id for r in results] == ["d1", "d2", "d3"]  # ranking intact
    assert results[0].final_score == pytest.approx(1.0, abs=1e-6)
    assert results[0].final_score > results[1].final_score > results[2].final_score
    assert results[0].final_score > 0.5, "crushed display score (WP-A bug)"


def test_hybrid_combined_doc_beats_keyword_only_doc():
    """The Retkoceri case end-to-end: doc with semantic #1 evidence AND the
    top keyword hit must outrank a keyword-only doc (combined final > 0.3
    = keyword_weight alone)."""
    svc = _service(
        qdrant_hits=[
            _qdrant_hit(chunk_id="d1_chunk_3", doc_id="d1", score=0.8976),
            _qdrant_hit(chunk_id="d2_chunk_1", doc_id="d2", score=0.8931),
            _qdrant_hit(chunk_id="d3_chunk_1", doc_id="d3", score=0.8900),
        ],
        tantivy_hits=[
            _tantivy_hit(chunk_id="d1_chunk_0", doc_id="d1", score=30.5),
            _tantivy_hit(chunk_id="d9_chunk_0", doc_id="d9", score=15.0),
        ],
    )

    results = svc.search("procedural memory", top_k=10, mode="hybrid")
    by_doc = {r.doc_id: r for r in results}

    assert "d1" in by_doc
    d1 = by_doc["d1"]
    assert d1.source == "hybrid"
    assert d1.semantic_score > 0
    assert d1.final_score > 0.35, (
        f"d1 final={d1.final_score:.3f} — semantic+keyword evidence not "
        "combined (chunk-keyed merge bug)"
    )
    assert results[0].doc_id == "d1"


def test_keyword_mode_scores_are_normalised():
    """search(mode='keyword') must display 0..1 scores (top hit = 1.0)."""
    svc = _service(
        qdrant_hits=[],
        tantivy_hits=[
            _tantivy_hit(chunk_id="c1", doc_id="d1", score=30.558),
            _tantivy_hit(chunk_id="c2", doc_id="d2", score=15.279),
        ],
    )

    results = svc.search("procedural memory", top_k=5, mode="keyword")

    assert results[0].final_score == pytest.approx(1.0, abs=1e-6)
    assert results[1].final_score == pytest.approx(0.5, abs=1e-6)
