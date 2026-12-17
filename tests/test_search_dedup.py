"""Tests for search-result duplicate merging (content_hash) + dupes report.

Zotero libraries frequently hold several copies of the same paper (different
storage folders, byte-different but text-identical PDFs). doc_id is derived
from file_path, so the existing doc_id dedup cannot merge them. These tests
cover:

1. SearchResult carries content_hash / duplicate_count / duplicate_paths.
2. _collapse_by_content_hash: pure window-level merge, keeps best score.
3. _annotate_duplicates: index-wide copy enumeration via QdrantManager,
   best-effort (a failing lookup must not break search).
4. group_duplicate_clusters: pure clustering for the `dupes` CLI report.
5. CLI JSON serialization includes the new keys.
"""
import sys
from dataclasses import fields
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.index_service import SearchResult  # noqa: E402


# ---------------------------------------------------------------------------
# 1. SearchResult schema
# ---------------------------------------------------------------------------

def test_search_result_has_duplicate_fields():
    names = {f.name for f in fields(SearchResult)}
    assert "content_hash" in names
    assert "duplicate_count" in names
    assert "duplicate_paths" in names
    r = SearchResult()
    assert r.content_hash == ""
    assert r.duplicate_count == 0
    assert r.duplicate_paths == []
    # default list must not be shared between instances
    r2 = SearchResult()
    r.duplicate_paths.append("x")
    assert r2.duplicate_paths == []


# ---------------------------------------------------------------------------
# 2. Window-level collapse (pure)
# ---------------------------------------------------------------------------

def _mk(doc_id, score, chash, path=None, title=None):
    return SearchResult(
        doc_id=doc_id,
        chunk_id=f"{doc_id}_chunk_0",
        file_path=path or f"/lib/{doc_id}.pdf",
        title=title or doc_id,
        text="some text",
        final_score=score,
        content_hash=chash,
    )


def test_collapse_merges_same_hash_keeping_best():
    from services.index_service import _collapse_by_content_hash

    results = [
        _mk("doc_a", 0.9, "h1"),
        _mk("doc_b", 0.5, "h1"),   # copy of doc_a, worse score
        _mk("doc_c", 0.8, "h1"),   # copy of doc_a, mid score
        _mk("doc_d", 0.7, "h2"),   # unique
    ]
    out = _collapse_by_content_hash(results)
    assert [r.doc_id for r in out] == ["doc_a", "doc_d"]  # score order kept
    assert out[0].duplicate_count == 2
    # empty-hash results pass through untouched
    results2 = [
        _mk("doc_e", 0.9, ""),
        _mk("doc_f", 0.5, ""),
    ]
    out2 = _collapse_by_content_hash(results2)
    assert [r.doc_id for r in out2] == ["doc_e", "doc_f"]
    assert all(r.duplicate_count == 0 for r in out2)


def test_collapse_preserves_uniqueness_and_order():
    from services.index_service import _collapse_by_content_hash

    results = [_mk(f"doc_{i}", 1.0 - i * 0.1, f"h{i}") for i in range(5)]
    out = _collapse_by_content_hash(results)
    assert len(out) == 5
    assert [r.doc_id for r in out] == [f"doc_{i}" for i in range(5)]


# ---------------------------------------------------------------------------
# 3. Index-wide annotation (best-effort)
# ---------------------------------------------------------------------------

class FakeQdrant:
    def __init__(self, mapping, raise_on=None):
        # mapping: hash -> list of {"doc_id","file_path","title"}
        self.mapping = mapping
        self.raise_on = raise_on
        self.calls = []
        self.hash_by_doc = {}
        self.doc_calls = []

    def find_docs_by_content_hashes(self, hashes):
        self.calls.append(list(hashes))
        if self.raise_on:
            raise RuntimeError("qdrant down")
        return {h: self.mapping.get(h, []) for h in hashes if h in self.mapping}

    def find_content_hashes_by_doc_ids(self, doc_ids):
        self.doc_calls.append(list(doc_ids))
        if self.raise_on:
            raise RuntimeError("qdrant down")
        return {d: self.hash_by_doc[d] for d in doc_ids if d in self.hash_by_doc}


def _mk_svc(fake):
    from services.index_service import UnifiedIndexService

    svc = UnifiedIndexService.__new__(UnifiedIndexService)  # no __init__
    svc.qdrant = fake
    return svc


def test_annotate_sets_counts_and_paths():
    from services.index_service import _annotate_duplicates

    fake = FakeQdrant({
        "h1": [
            {"doc_id": "doc_a", "file_path": "/lib/a1.pdf", "title": "A"},
            {"doc_id": "doc_b", "file_path": "/lib/a2.pdf", "title": "A"},
            {"doc_id": "doc_c", "file_path": "/lib/a3.pdf", "title": "A"},
        ],
    })
    svc = _mk_svc(fake)
    kept = _mk("doc_a", 0.9, "h1", path="/lib/a1.pdf")
    other = _mk("doc_d", 0.5, "", path="/lib/d.pdf")
    out = _annotate_duplicates(svc, [kept, other])
    assert kept.duplicate_count == 2
    assert sorted(kept.duplicate_paths) == ["/lib/a2.pdf", "/lib/a3.pdf"]
    assert other.duplicate_count == 0
    assert fake.calls == [["h1"]]  # one bulk RPC, no-hash results excluded


def test_annotate_survives_backend_failure():
    from services.index_service import _annotate_duplicates

    fake = FakeQdrant({}, raise_on=True)
    svc = _mk_svc(fake)
    kept = _mk("doc_a", 0.9, "h1")
    kept.duplicate_count = 2  # window-level count already set
    out = _annotate_duplicates(svc, [kept])
    assert out[0].duplicate_count == 2  # untouched, no exception


def test_annotate_skips_when_no_hashes():
    from services.index_service import _annotate_duplicates

    fake = FakeQdrant({})
    svc = _mk_svc(fake)
    results = [_mk("doc_a", 0.9, ""), _mk("doc_b", 0.5, "")]
    out = _annotate_duplicates(svc, results)
    assert fake.calls == []  # no RPC at all


# ---------------------------------------------------------------------------
# 3b. Hash backfill for keyword-side results (no content_hash in Tantivy)
# ---------------------------------------------------------------------------

def test_fill_missing_hashes_sets_hashes():
    from services.index_service import _fill_missing_hashes

    fake = FakeQdrant({})
    fake.hash_by_doc = {"doc_b": "h9"}
    svc = _mk_svc(fake)
    a = _mk("doc_a", 0.9, "")
    b = _mk("doc_b", 0.5, "")
    out = _fill_missing_hashes(svc, [a, b])
    assert a.content_hash == ""  # not in mapping -> stays empty
    assert b.content_hash == "h9"
    assert fake.doc_calls == [["doc_a", "doc_b"]]  # one bulk RPC


def test_fill_skips_when_all_hashed():
    from services.index_service import _fill_missing_hashes

    fake = FakeQdrant({})
    svc = _mk_svc(fake)
    out = _fill_missing_hashes(svc, [_mk("doc_a", 0.9, "h1")])
    assert fake.doc_calls == []  # no RPC at all


def test_fill_survives_backend_failure():
    from services.index_service import _fill_missing_hashes

    fake = FakeQdrant({}, raise_on=True)
    svc = _mk_svc(fake)
    a = _mk("doc_a", 0.9, "")
    out = _fill_missing_hashes(svc, [a])  # must not raise
    assert a.content_hash == ""


def test_fill_then_collapse_merges_keyword_duplicates():
    from services.index_service import _fill_missing_hashes, _collapse_by_content_hash

    fake = FakeQdrant({})
    fake.hash_by_doc = {"doc_b": "h1", "doc_c": "h1"}
    svc = _mk_svc(fake)
    results = [
        _mk("doc_a", 0.9, "h1"),
        _mk("doc_b", 0.5, ""),  # keyword-side copy of doc_a
        _mk("doc_c", 0.8, ""),  # keyword-side copy of doc_a
    ]
    out = _collapse_by_content_hash(_fill_missing_hashes(svc, results))
    assert [r.doc_id for r in out] == ["doc_a"]
    assert out[0].duplicate_count == 2


# ---------------------------------------------------------------------------
# 4. dupes report clustering (pure)
# ---------------------------------------------------------------------------

def test_group_duplicate_clusters():
    from services.index_service import group_duplicate_clusters

    points = [
        {"payload": {"doc_id": "d1", "file_path": "/a1.pdf", "title": "T", "content_hash": "h1"}},
        {"payload": {"doc_id": "d2", "file_path": "/a2.pdf", "title": "T", "content_hash": "h1"}},
        {"payload": {"doc_id": "d3", "file_path": "/a3.pdf", "title": "T", "content_hash": "h1"}},
        {"payload": {"doc_id": "d4", "file_path": "/b.pdf", "title": "U", "content_hash": "h2"}},
        {"payload": {"doc_id": "d5", "file_path": "/c.pdf", "title": "V", "content_hash": ""}},
    ]
    clusters, stats = group_duplicate_clusters(points)
    assert stats["points"] == 5
    assert stats["unique_docs"] == 5
    assert stats["clusters"] == 1
    assert stats["redundant_docs"] == 2
    assert len(clusters) == 1
    c = clusters[0]
    assert c["content_hash"] == "h1"
    assert c["doc_count"] == 3
    assert sorted(d["doc_id"] for d in c["docs"]) == ["d1", "d2", "d3"]


# ---------------------------------------------------------------------------
# 5. CLI JSON serialization
# ---------------------------------------------------------------------------

def test_cli_json_includes_duplicate_keys():
    from cli.search_commands import _search_result_to_dict

    r = _mk("doc_a", 0.9, "h1")
    r.duplicate_count = 2
    r.duplicate_paths = ["/lib/a2.pdf", "/lib/a3.pdf"]
    d = _search_result_to_dict(r)
    assert d["duplicate_count"] == 2
    assert d["duplicate_paths"] == ["/lib/a2.pdf", "/lib/a3.pdf"]

    plain = _mk("doc_b", 0.5, "h2")
    d2 = _search_result_to_dict(plain)
    assert "duplicate_count" not in d2 or d2.get("duplicate_count", 0) == 0


# ---------------------------------------------------------------------------
# 6. Window-level near-duplicate merge (pure)
# ---------------------------------------------------------------------------
# Copies of one paper extracted from different PDF renderings get DIFFERENT
# content_hash values (byte-level text differences), so exact-hash collapsing
# cannot merge them. _merge_near_duplicates merges window results whose
# normalized titles AND best-chunk snippets are both highly similar
# (dual-gate Jaccard) — validated against the real Hempinstall 4-copy family
# (title_jac 0.71–1.0, text_jac 0.72–1.0) with zero false pairs on the page.

_NEAR_BASE = ("computational model of human memory procedural knowledge "
              "representation and retrieval in cognitive architectures "
              "skills acquisition studies of expert performance")
_NEAR_TITLE = "Hempinstall Susan Computational Model of Human Memory"


def _mk_near(doc_id, score, title, text, path=None):
    return SearchResult(
        doc_id=doc_id,
        chunk_id=f"{doc_id}_chunk_0",
        file_path=path or f"/lib/{doc_id}.pdf",
        title=title,
        text=text,
        final_score=score,
        content_hash=f"h_{doc_id}",  # distinct — exact merge must not touch these
    )


def test_merge_near_merges_similar_family():
    from services.index_service import _merge_near_duplicates

    results = [
        _mk_near("doc_1", 0.95, _NEAR_TITLE, _NEAR_BASE),
        _mk_near("doc_2", 0.90,
                 "Hempinstall, SusanComputational Model of Human Memory",
                 _NEAR_BASE + " empirical evidence section"),
        _mk_near("doc_3", 0.85,
                 "Hempinstall - Computational Model of Human Memory",
                 _NEAR_BASE),
        _mk_near("doc_4", 0.80, " unrelated different paper title",
                 "completely different text about something else entirely"),
    ]
    out = _merge_near_duplicates(results)
    kept = {r.doc_id for r in out}
    assert kept == {"doc_1", "doc_4"}
    merged = next(r for r in out if r.doc_id == "doc_1")
    assert merged.duplicate_count == 2
    assert sorted(merged.duplicate_paths) == ["/lib/doc_2.pdf", "/lib/doc_3.pdf"]
    # output stays sorted by score, no rank gaps introduced by the merge
    assert [r.final_score for r in out] == sorted(
        (r.final_score for r in out), reverse=True)


def test_merge_near_requires_both_gates():
    from services.index_service import _merge_near_duplicates

    # identical titles, disjoint snippet text → text gate blocks the merge
    a = _mk_near("doc_a", 0.9, "Memory and consciousness studies",
                 "text about procedural memory skills and practice effects")
    b = _mk_near("doc_b", 0.8, "Memory and consciousness studies",
                 "totally different content regarding visual attention "
                 "neural correlates and brain imaging")
    out = _merge_near_duplicates([a, b])
    assert len(out) == 2


def test_merge_near_requires_title_similarity():
    from services.index_service import _merge_near_duplicates

    text = "same shared text passage about memory systems and architecture"
    a = _mk_near("doc_a", 0.9, "Paper about memory systems", text)
    b = _mk_near("doc_b", 0.8, "Unrelated quantum physics review", text)
    out = _merge_near_duplicates([a, b])
    assert len(out) == 2


def test_merge_near_handles_missing_text():
    from services.index_service import _merge_near_duplicates

    # no snippet text → cannot verify similarity → keep both (no crash)
    a = _mk_near("doc_a", 0.9, "Same title here", "")
    b = _mk_near("doc_b", 0.8, "Same title here", "")
    out = _merge_near_duplicates([a, b])
    assert len(out) == 2


def test_merge_near_adds_to_existing_annotate_counts():
    from services.index_service import _merge_near_duplicates

    # annotate (exact-hash, index-wide) may already have set counts;
    # near-merge adds on top and dedupes paths.
    a = _mk_near("doc_a", 0.9, _NEAR_TITLE, _NEAR_BASE, path="/lib/a.pdf")
    a.duplicate_count = 5
    a.duplicate_paths = [f"/lib/exact_{i}.pdf" for i in range(5)]
    b = _mk_near("doc_b", 0.8, _NEAR_TITLE, _NEAR_BASE + " minor variant",
                 path="/lib/near_copy.pdf")
    out = _merge_near_duplicates([a, b])
    assert len(out) == 1
    assert out[0].duplicate_count == 6
    assert out[0].duplicate_paths == [f"/lib/exact_{i}.pdf" for i in range(5)] + ["/lib/near_copy.pdf"]


def test_merge_near_single_or_empty_passthrough():
    from services.index_service import _merge_near_duplicates

    assert _merge_near_duplicates([]) == []
    one = _mk_near("doc_a", 0.9, _NEAR_TITLE, _NEAR_BASE)
    assert _merge_near_duplicates([one]) == [one]