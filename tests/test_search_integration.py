"""
Integration tests for search, hybrid fusion, metadata propagation, and CLI --filter.

These tests exercise the tricky/finicky parts of the search pipeline:
  - _fuse_results: hybrid scoring normalization, metadata carry-through, dedup
  - _search_result_to_dict: JSON output with metadata fields
  - CLI --filter: JSON parsing, Qdrant-filter construction, Tantivy filter query
  - Keyword-only + --filter: combined query string construction
"""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch, PropertyMock

import pytest

# ── Mock data ─────────────────────────────────────────────────────────

QDRANT_PAYLOAD = {
    "uuid": "u1", "doc_id": "doc_a", "chunk_id": "doc_a_chunk_0",
    "file_path": "/papers/paper.pdf", "title": "Paper A",
    "text": "some content about machine learning",
    "mtime": 1000.0,
    "doi": "10.1234/a",
    "article_title": "Paper A Full",
    "journal": "Journal of AI",
    "journal_abbrev": "jai",
    "authors": ["Smith, J"],
    "keywords": ["machine learning", "AI"],
    "publication_year": 2023,
    "retracted": False,
}


def make_qdrant_result(chunk_id: str, score: float, **overrides) -> "SearchResult":
    """Build a qdrant_manager.SearchResult (the Qdrant one, not the unified one).

    WP-A: doc_id defaults to a per-chunk value (each chunk is its own doc)
    because _fuse_results now merges at DOC level; fixtures that test
    same-doc merging must pass doc_id explicitly. Overrides win.
    """
    from src.services.qdrant_manager import SearchResult as QdrantSearchResult
    doc_id = overrides.pop("doc_id", f"doc_{chunk_id}")
    payload = dict(QDRANT_PAYLOAD, doc_id=doc_id, chunk_id=chunk_id, **overrides)
    return QdrantSearchResult(point_id=chunk_id, score=score, payload=payload)


def make_tantivy_result(chunk_id: str, score: float, **overrides) -> "TantivyResult":
    """Build a keyword_search.TantivyResult (see make_qdrant_result for doc_id)."""
    from src.services.keyword_search import TantivyResult
    doc_id = overrides.pop("doc_id", f"doc_{chunk_id}")
    return TantivyResult(
        uuid="u1", doc_id=doc_id, chunk_id=chunk_id,
        file_path="/papers/paper.pdf", title="Paper A",
        text="some content about machine learning",
        score=score, rank=1, **overrides,
    )


# ── _fuse_results ────────────────────────────────────────────────────

class TestFuseResults:
    """Hybrid fusion: scoring normalization, metadata carry-through, dedup."""

    def _service(self):
        """A real UnifiedIndexService with no backends (just for _fuse_results)."""
        from src.services.index_service import UnifiedIndexService, IndexConfig
        config = IndexConfig()
        config.skip_embedding = True
        config.semantic_weight = 0.7
        config.keyword_weight = 0.3
        svc = UnifiedIndexService.__new__(UnifiedIndexService)
        svc.config = config
        svc.qdrant = None
        svc.tantivy = None
        svc.embedding_model = None
        svc._embedding_initialized = False
        svc.extractor = None
        svc._executor = None
        svc._stats = None
        return svc

    def test_semantic_only(self):
        """Only semantic results — scores min-max normalised across the
        fetched window (WP13.5: stretched band, window tail -> 0)."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9), make_qdrant_result("chunk_1", 0.5)]
        fused = svc._fuse_results(sem, [], 10)
        assert len(fused) == 2
        assert fused[0].chunk_id == "chunk_0"
        assert fused[0].semantic_score == pytest.approx(1.0)  # (0.9-0.5)/(0.9-0.5)
        assert fused[1].semantic_score == pytest.approx(0.0)  # window floor
        assert fused[0].final_score == pytest.approx(1.0 * 0.7)
        assert fused[1].final_score == pytest.approx(0.0)

    def test_semantic_minmax_stretches_compressed_band(self):
        """WP13.5: a realistic compressed MiniLM window (cos 0.60 -> 0.51
        across 40 results) must be stretched: top -> 1.0, tail -> 0.0,
        middle spread out — NOT the old score/max which kept the tail at
        ~0.84 and buried every keyword match."""
        svc = self._service()
        top10 = [0.6046, 0.5986, 0.5865, 0.5666, 0.5594,
                 0.5580, 0.5509, 0.5364, 0.5334, 0.5334]
        rest = [0.5334 - (i + 1) * (0.5334 - 0.5054) / 30 for i in range(30)]
        sem = [make_qdrant_result(f"c{i}", s) for i, s in enumerate(top10 + rest)]
        fused = svc._fuse_results(sem, [], 40)
        by_chunk = {r.chunk_id: r for r in fused}
        assert by_chunk["c0"].semantic_score == pytest.approx(1.0)
        assert by_chunk["c39"].semantic_score == pytest.approx(0.0)
        # rank 10 (cos 0.5334): (0.5334-0.5054)/(0.6046-0.5054) ~ 0.28
        assert by_chunk["c9"].semantic_score == pytest.approx(0.282, abs=0.01)

    def test_keyword_hit_beats_compressed_semantic_tail(self):
        """WP13.5 regression for the user-reported 'semantic match seems
        entirely mismatched': with max-normalisation the semantic tail
        (junk at ~0.84 normalised -> final ~0.59) buried EVERY keyword-only
        match (max final = keyword_weight = 0.3), so hybrid silently
        returned semantic-only results. The exact-term hit must surface
        into the top 10."""
        svc = self._service()
        top10 = [0.6046, 0.5986, 0.5865, 0.5666, 0.5594,
                 0.5580, 0.5509, 0.5364, 0.5334, 0.5334]
        rest = [0.5334 - (i + 1) * (0.5334 - 0.5054) / 30 for i in range(30)]
        sem = [make_qdrant_result(f"c{i}", s) for i, s in enumerate(top10 + rest)]
        # The user's query: an exact-term document (Clark & Toribio 1994,
        # BM25 32.64 = window max) with no semantic overlap.
        kw = [make_tantivy_result("ct94", 32.64)]
        fused = svc._fuse_results(sem, kw, 40)
        ranks = {r.chunk_id: r.rank for r in fused}
        assert "ct94" in ranks, "keyword-only hit must survive fusion"
        assert ranks["ct94"] <= 10, (
            f"exact-term hit buried at rank {ranks['ct94']} by semantic tail"
        )

    def test_single_semantic_result_falls_back_to_max_norm(self):
        """Degenerate window (one result): no spread -> legacy max-norm
        keeps the best match at 1.0 instead of zeroing it."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.8)]
        fused = svc._fuse_results(sem, [], 10)
        assert fused[0].semantic_score == pytest.approx(1.0)

    def test_equal_semantic_scores_fall_back_to_max_norm(self):
        """All-equal scores: no discrimination possible -> legacy
        max-norm gives 1.0, not 0.0."""
        svc = self._service()
        sem = [make_qdrant_result("c1", 0.7), make_qdrant_result("c2", 0.7)]
        fused = svc._fuse_results(sem, [], 10)
        assert all(r.semantic_score == pytest.approx(1.0) for r in fused)

    def test_tiny_span_capped_by_floor(self):
        """Span below the noise floor is not amplified to full range —
        a compressed-but-nonzero window maps to a proportionally small
        top score (0.005/0.05 = 0.1)."""
        svc = self._service()
        sem = [make_qdrant_result("c1", 0.600), make_qdrant_result("c2", 0.595)]
        fused = svc._fuse_results(sem, [], 10)
        by_chunk = {r.chunk_id: r for r in fused}
        assert by_chunk["c1"].semantic_score == pytest.approx(0.1)
        assert by_chunk["c2"].semantic_score == pytest.approx(0.0)

    def test_keyword_only(self):
        """Only keyword results — all scores normalised to keyword."""
        svc = self._service()
        kw = [make_tantivy_result("chunk_0", 8.0), make_tantivy_result("chunk_1", 2.0)]
        fused = svc._fuse_results([], kw, 10)
        assert len(fused) == 2
        assert fused[0].keyword_score == pytest.approx(1.0)  # 8.0 / 8.0
        assert fused[1].keyword_score == pytest.approx(0.25)  # 2.0 / 8.0
        assert fused[0].source == "keyword"

    def test_hybrid_merge_same_chunk(self):
        """Same chunk in both backends merges into hybrid score."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.8)]
        kw  = [make_tantivy_result("chunk_0", 5.0)]
        fused = svc._fuse_results(sem, kw, 10)
        assert len(fused) == 1
        r = fused[0]
        assert r.source == "hybrid"
        # semantic: 0.8/0.8 = 1.0, keyword: 5.0/5.0 = 1.0
        expected = 1.0 * 0.7 + 1.0 * 0.3
        assert r.final_score == pytest.approx(expected)

    def test_hybrid_dedup_by_doc_id(self):
        """WP-A: one result per DOC — the same doc hit in both backends on
        different chunks produces a single hybrid entry (best kw chunk kept)."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9)]
        kw  = [make_tantivy_result("chunk_0", 7.0, doc_id="doc_chunk_0"),
               make_tantivy_result("chunk_1", 3.0, doc_id="doc_chunk_0")]
        fused = svc._fuse_results(sem, kw, 10)
        assert len(fused) == 1  # one doc-level entry, not per-chunk
        r = fused[0]
        assert r.source == "hybrid"
        assert r.semantic_score == pytest.approx(1.0)
        assert r.keyword_score == pytest.approx(1.0)  # best kw chunk 7.0/7.0

    def test_top_k_respected(self):
        """Results are limited to top_k."""
        svc = self._service()
        sem = [make_qdrant_result(f"chunk_{i}", float(100 - i)) for i in range(20)]
        kw  = [make_tantivy_result(f"chunk_{i}", float(100 - i)) for i in range(20)]
        fused = svc._fuse_results(sem, kw, 5)
        assert len(fused) == 5

    def test_top_k_zero(self):
        """top_k=0 returns empty."""
        svc = self._service()
        fused = svc._fuse_results(
            [make_qdrant_result("c1", 0.9)], [make_tantivy_result("c1", 5.0)], 0
        )
        assert len(fused) == 0

    def test_empty_both(self):
        """Both empty returns empty."""
        svc = self._service()
        assert svc._fuse_results([], [], 10) == []

    # ── Metadata propagation ──────────────────────────────────────────

    def test_metadata_from_qdrant(self):
        """Metadata fields are carried from Qdrant payload into SearchResult."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9, doi="10.1234/test", journal="Test Journal")]
        fused = svc._fuse_results(sem, [], 10)
        r = fused[0]
        assert r.doi == "10.1234/test"
        assert r.journal == "Test Journal"
        assert r.journal_abbrev == "jai"  # from QDRANT_PAYLOAD

    def test_metadata_with_authors(self):
        """Authors list is carried through."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9, authors=["Smith, J", "Brown, A"])]
        fused = svc._fuse_results(sem, [], 10)
        assert fused[0].authors == ["Smith, J", "Brown, A"]

    def test_metadata_keywords(self):
        """Keywords list is carried through."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9, keywords=["ml", "ai"])]
        fused = svc._fuse_results(sem, [], 10)
        assert "ml" in fused[0].keywords

    def test_metadata_publication_year(self):
        """Publication year is carried through."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9, publication_year=2023)]
        fused = svc._fuse_results(sem, [], 10)
        assert fused[0].publication_year == 2023

    def test_metadata_retracted(self):
        """Retracted flag is carried through."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9, retracted=True)]
        fused = svc._fuse_results(sem, [], 10)
        assert fused[0].retracted is True

    def test_metadata_missing_optional(self):
        """Missing optional metadata defaults to None/empty."""
        svc = self._service()
        sem = [make_qdrant_result("chunk_0", 0.9)]
        # Remove all optional metadata
        sem[0].payload.clear()
        sem[0].payload.update({
            "chunk_id": "chunk_0", "doc_id": "doc_a", "file_path": "/f.pdf",
            "title": "T", "text": "hello",
        })
        fused = svc._fuse_results(sem, [], 10)
        r = fused[0]
        assert r.doi == ""
        assert r.authors is None  # key absent → default None
        assert r.publication_year is None
        assert r.retracted is None

    # ── Edge cases ───────────────────────────────────────────────────

    def test_zero_max_semantic(self):
        """All-zero semantic scores doesn't divide by zero."""
        svc = self._service()
        sem = [make_qdrant_result("c1", 0.0), make_qdrant_result("c2", 0.0)]
        fused = svc._fuse_results(sem, [], 10)
        assert all(r.semantic_score == 0 for r in fused)

    def test_zero_max_keyword(self):
        """All-zero keyword scores doesn't divide by zero."""
        svc = self._service()
        kw = [make_tantivy_result("c1", 0.0)]
        fused = svc._fuse_results([], kw, 10)
        assert fused[0].keyword_score == 0

    def test_many_chunks_ordering(self):
        """Results sorted by final_score descending."""
        svc = self._service()
        sem = [
            make_qdrant_result(f"c{i}", float(100 - i * 10))
            for i in range(10)
        ]
        fused = svc._fuse_results(sem, [], 10)
        scores = [r.final_score for r in fused]
        assert scores == sorted(scores, reverse=True)
        assert fused[0].rank == 1
        assert fused[-1].rank == 10


# ── _search_result_to_dict ───────────────────────────────────────────

class TestSearchResultToDict:
    """JSON serialization of SearchResult with metadata fields."""

    def test_basic_fields(self):
        """Basic fields are always present."""
        from src.services.index_service import SearchResult
        from src.cli.search_commands import _search_result_to_dict
        r = SearchResult(
            doc_id="doc_a", chunk_id="chunk_0", file_path="/p.pdf",
            title="T", text="hello", semantic_score=0.5, keyword_score=0.3,
            final_score=0.44, rank=1, source="hybrid",
        )
        d = _search_result_to_dict(r)
        assert d["doc_id"] == "doc_a"
        assert d["rank"] == 1
        assert d["source"] == "hybrid"
        assert d["final_score"] == 0.44

    def test_metadata_fields_present(self):
        """Metadata fields appear in JSON when populated."""
        from src.services.index_service import SearchResult
        from src.cli.search_commands import _search_result_to_dict
        r = SearchResult(
            doc_id="doc_a", chunk_id="c0", file_path="/p.pdf",
            title="T", text="h",
            doi="10.1234/test",
            article_title="Full Title",
            journal="Test Journal",
            journal_abbrev="tj",
            authors=["Smith, J"],
            keywords=["ml", "ai"],
            publication_year=2023,
            retracted=False,
        )
        d = _search_result_to_dict(r)
        assert d["doi"] == "10.1234/test"
        assert d["journal"] == "Test Journal"
        assert d["authors"] == ["Smith, J"]
        assert d["keywords"] == ["ml", "ai"]
        assert d["publication_year"] == 2023
        assert d["retracted"] is False

    def test_metadata_fields_absent_when_empty(self):
        """Metadata fields omitted from JSON when empty/None."""
        from src.services.index_service import SearchResult
        from src.cli.search_commands import _search_result_to_dict
        r = SearchResult(
            doc_id="doc_a", chunk_id="c0", file_path="/p.pdf",
            title="T", text="h",
        )
        d = _search_result_to_dict(r)
        assert "doi" not in d
        assert "journal" not in d
        assert "authors" not in d
        assert "publication_year" not in d

    def test_round_values(self):
        """Semantic/keyword scores are rounded to 4 decimal places."""
        from src.services.index_service import SearchResult
        from src.cli.search_commands import _search_result_to_dict
        r = SearchResult(
            doc_id="a", chunk_id="c", file_path="/p.pdf",
            title="T", text="h",
            semantic_score=0.123456789, keyword_score=0.987654321,
        )
        d = _search_result_to_dict(r)
        assert d["semantic_score"] == 0.1235
        assert d["keyword_score"] == 0.9877


# ── CLI --filter ─────────────────────────────────────────────────────

class TestCliFilterParsing:
    """CLI --filter JSON parsing and propagation into search()."""

    def test_filter_json_valid(self):
        """Valid JSON string is parsed into a dict and passed to search()."""
        from src.cli.search_commands import cmd_search
        import argparse
        # Build Namespace like argparse would after --filter parsing
        args = argparse.Namespace(
            filter='{"journal_abbrev": "sensors", "publication_year": 2023}',
            keyword_only=False, collection="Zotero", query="test",
            top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock_svc:
            instance = mock_svc.return_value
            instance.search.return_value = []
            instance.tantivy = MagicMock()
            instance.close = MagicMock()
            with patch("src.cli.search_commands._output_json"):
                rc = cmd_search(args)
                assert rc == 0
                # Verify filter was parsed and passed through
                call_kwargs = instance.search.call_args[1]
                assert isinstance(call_kwargs["query_filter"], dict)
                assert call_kwargs["query_filter"]["journal_abbrev"] == "sensors"
                assert call_kwargs["query_filter"]["publication_year"] == 2023

    def test_filter_json_valid_keyword_only(self):
        """Valid JSON with keyword-only builds proper query string."""
        from src.cli.search_commands import cmd_search
        import argparse
        args = argparse.Namespace(
            filter='{"journal_abbrev": "sensors"}',
            keyword_only=True, collection="Zotero", query="test",
            top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock:
            instance = mock.return_value
            instance.close = MagicMock()
            instance.tantivy = MagicMock()
            instance.tantivy.search.return_value = []
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                qs = instance.tantivy.search.call_args[1]["query_str"]
                assert "test" in qs
                assert "sensors" in qs

    def test_filter_json_invalid(self):
        """Invalid JSON returns exit code 1."""
        from src.cli.search_commands import cmd_search
        import argparse
        args = argparse.Namespace(
            filter="not valid json{{{",
            keyword_only=False, collection="Zotero", query="test",
            top_k=10, offset=0, json=True,
        )
        rc = cmd_search(args)
        assert rc == 1

    def test_filter_none(self):
        """No filter passes None."""
        from src.cli.search_commands import cmd_search
        import argparse
        args = argparse.Namespace(
            filter=None, keyword_only=False, collection="Zotero",
            query="test", top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock:
            instance = mock.return_value
            instance.search.return_value = []
            instance.tantivy = MagicMock()
            instance.close = MagicMock()
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                call_kwargs = instance.search.call_args[1]
                assert call_kwargs["query_filter"] is None

    def test_keyword_only_with_filter(self):
        """Keyword-only path builds combined query string from filter
        (safe builder: query tokenized to OR-joined quoted terms, values
        escaped — see R7 / WP13)."""
        from src.cli.search_commands import cmd_search
        import argparse
        args = argparse.Namespace(
            filter='{"journal_abbrev": "sensors"}',
            keyword_only=True, collection="Zotero", query="deep learning",
            top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock:
            instance = mock.return_value
            instance.tantivy = MagicMock()
            instance.tantivy.search.return_value = []
            instance.close = MagicMock()
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                qs = instance.tantivy.search.call_args[1]["query_str"]
                assert '"deep" OR "learning"' in qs
                assert 'journal_abbrev:"sensors"' in qs

    def test_keyword_only_no_filter(self):
        """Keyword-only without filter passes the query as OR-joined
        quoted terms (WP13: not one phrase — multi-word phrases almost
        never occur verbatim in documents)."""
        from src.cli.search_commands import cmd_search
        import argparse
        args = argparse.Namespace(
            filter=None, keyword_only=True, collection="Zotero",
            query="deep learning", top_k=10, offset=0, json=True,
        )
        with patch("src.cli.search_commands._create_service") as mock:
            instance = mock.return_value
            instance.tantivy = MagicMock()
            instance.tantivy.search.return_value = []
            instance.close = MagicMock()
            with patch("src.cli.search_commands._output_json"):
                cmd_search(args)
                qs = instance.tantivy.search.call_args[1]["query_str"]
                assert qs == '"deep" OR "learning"'


# ── _output_json UTF-8 encoding ─────────────────────────────────────

class TestOutputJsonUnicode:
    """JSON output handles Unicode characters without cp1250 errors."""

    def test_unicode_text(self):
        """Text with special chars doesn't crash."""
        from src.cli.search_commands import _output_json
        import io, sys
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            data = [{"text": "Bickhard\u2019s sense \u2014 information"}]
            _output_json(data)
            out = buf.getvalue()
            assert "Bickhard" in out

    def test_polish_chars(self):
        """Polish characters survive round-trip."""
        from src.cli.search_commands import _output_json
        import io, sys
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            data = [{"title": "Jako\u015bciowa teoria informacji"}]
            _output_json(data)
            out = buf.getvalue()
            assert "Jako\u015bciowa" in out or "Jakościowa" in out
