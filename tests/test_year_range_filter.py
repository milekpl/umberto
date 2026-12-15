"""WP10 — year-range filter support (plan: PLAN-efficiency.md).

Three layers:
1. build_qdrant_filter: {"publication_year": {"min": y1, "max": y2}} ->
   Range(gte, lte); open-ended bounds allowed; equality unchanged.
2. build_tantivy_query: same dict -> TQL `publication_year:[y1 TO y2]`
   (open bounds as `*`).
3. Schema: publication_year must be INDEXED in the Tantivy schema,
   otherwise every year-filtered keyword query fails to parse and
   silently returns [] (found 2026-12: add_integer_field defaults to
   indexed=False in tantivy 0.25). Bumping INDEX_SCHEMA_VERSION wipes
   stale indexes; rebuild_keyword_index() restores them from Qdrant.
"""

import pytest

pytest.importorskip("tantivy")

from src.services.qdrant_manager import build_qdrant_filter  # noqa: E402
from src.services.query_builder import (  # noqa: E402
    QueryBuildError,
    build_tantivy_query,
)


class TestQdrantYearRange:
    def test_min_max_range(self):
        f = build_qdrant_filter({"publication_year": {"min": 2000, "max": 2010}})
        assert len(f.must) == 1
        c = f.must[0]
        assert c.key == "publication_year"
        assert c.range is not None
        assert c.range.gte == 2000
        assert c.range.lte == 2010

    def test_min_only_open_ended(self):
        f = build_qdrant_filter({"publication_year": {"min": 2000}})
        c = f.must[0]
        assert c.range.gte == 2000
        assert c.range.lte is None

    def test_max_only_open_ended(self):
        f = build_qdrant_filter({"publication_year": {"max": 2010}})
        c = f.must[0]
        assert c.range.gte is None
        assert c.range.lte == 2010

    def test_equality_unchanged(self):
        f = build_qdrant_filter({"publication_year": 2023})
        c = f.must[0]
        assert c.range.gte == 2023
        assert c.range.lte == 2023

    def test_string_years_coerced(self):
        f = build_qdrant_filter({"publication_month": {"min": "3", "max": "9"}})
        c = f.must[0]
        assert c.range.gte == 3
        assert c.range.lte == 9

    def test_dict_without_bounds_skipped(self):
        # Malformed dict (no min/max) must not produce a bogus condition.
        assert build_qdrant_filter({"publication_year": {"foo": 1}}) is None

    def test_dict_on_other_field_rejected_not_silently_dropped(self):
        # A dict value on a non-year field is a user error; today it would
        # fall through to MatchValue(value=dict) which Qdrant rejects with
        # an opaque server error. Raise instead.
        with pytest.raises((TypeError, ValueError)):
            build_qdrant_filter({"journal": {"min": 1}})


class TestTantivyYearRange:
    def test_min_max_range_clause(self):
        q = build_tantivy_query(
            "sensors", {"publication_year": {"min": 2000, "max": 2010}}
        )
        assert "publication_year:[2000 TO 2010]" in q

    def test_min_only(self):
        q = build_tantivy_query("s", {"publication_year": {"min": 2000}})
        assert "publication_year:[2000 TO *]" in q

    def test_max_only(self):
        q = build_tantivy_query("s", {"publication_year": {"max": 2010}})
        assert "publication_year:[* TO 2010]" in q

    def test_equality_unchanged(self):
        q = build_tantivy_query("s", {"publication_year": 2024})
        assert q == '("s") AND (publication_year:2024)'

    def test_string_bounds_coerced(self):
        q = build_tantivy_query("s", {"publication_year": {"min": "2000", "max": "2010"}})
        assert "publication_year:[2000 TO 2010]" in q

    def test_dict_on_non_int_field_rejected(self):
        with pytest.raises(QueryBuildError):
            build_tantivy_query("s", {"journal": {"min": 1}})

    def test_empty_range_rejected(self):
        with pytest.raises(QueryBuildError):
            build_tantivy_query("s", {"publication_year": {"foo": 1}})


class TestServiceLevelYearRange:
    """Plan WP10: service-level search with year range (mocked backends)."""

    def test_keyword_path_emits_range_tql(self):
        from conftest import make_fake_index_service

        svc = make_fake_index_service()
        svc.tantivy.search.return_value = []
        svc.search(
            "sensors", top_k=5, mode="keyword",
            query_filter={"publication_year": {"min": 2005, "max": 2020}},
        )
        query_str = svc.tantivy.search.call_args[1]["query_str"]
        assert "publication_year:[2005 TO 2020]" in query_str

    def test_semantic_path_passes_filter_through(self):
        from conftest import make_fake_index_service

        svc = make_fake_index_service()
        svc.qdrant.search.return_value = []
        svc.search(
            "sensors", top_k=5, mode="semantic",
            query_filter={"publication_year": {"min": 2005, "max": 2020}},
        )
        kwargs = svc.qdrant.search.call_args[1]
        assert kwargs["query_filter"] == {"publication_year": {"min": 2005, "max": 2020}}


class TestYearFieldIndexed:
    """The schema-level fix: year filters must actually PARSE and filter."""

    def test_schema_version_bumped(self):
        from src.services.keyword_search import INDEX_SCHEMA_VERSION
        assert INDEX_SCHEMA_VERSION >= 3, (
            "publication_year became indexed — old indexes must be wiped "
            "and rebuilt (marker mechanism); bump INDEX_SCHEMA_VERSION."
        )

    def test_year_range_query_filters_real_index(self, temp_tantivy_dir):
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        years = [1999, 2005, 2012, 2020, 2024]
        ts.add_documents([
            {
                "uuid": f"u{i}", "doc_id": f"doc{i}",
                "chunk_id": f"doc{i}_chunk_0",
                "file_path": f"/c/doc{i}.txt", "title": "T",
                "text": "alpha beta text", "metadata": {},
                "publication_year": y,
            }
            for i, y in enumerate(years)
        ])

        q = build_tantivy_query("alpha", {"publication_year": {"min": 2005, "max": 2020}})
        results = ts.search(q, limit=20)
        got = sorted(r.doc_id for r in results)
        assert got == ["doc1", "doc2", "doc3"], (
            f"year range [2005 TO 2020] must return exactly 2005/2012/2020 docs, got {got}"
        )

    def test_year_equality_query_filters_real_index(self, temp_tantivy_dir):
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([
            {
                "uuid": "u0", "doc_id": "doc0", "chunk_id": "doc0_chunk_0",
                "file_path": "/c/doc0.txt", "title": "T",
                "text": "alpha beta text", "metadata": {},
                "publication_year": 2012,
            },
            {
                "uuid": "u1", "doc_id": "doc1", "chunk_id": "doc1_chunk_0",
                "file_path": "/c/doc1.txt", "title": "T",
                "text": "alpha beta text", "metadata": {},
                "publication_year": 2020,
            },
        ])
        q = build_tantivy_query("alpha", {"publication_year": 2012})
        results = ts.search(q, limit=20)
        assert [r.doc_id for r in results] == ["doc0"]