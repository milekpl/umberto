"""Tests for safe Tantivy query building (CODE_REVIEW.md 2.7, plan R7).

The old code built Tantivy query strings with f-string interpolation of
raw user input and filter values:

    filter_terms.append(f"{key}:{v}")
    keyword_query = f"({query}) AND ({' AND '.join(filter_terms)})")

so a filter value like ``x" OR title:"evil`` or a query containing quotes
could inject arbitrary query syntax. The builder must:
- treat the query text as one escaped phrase (no syntax interpretation)
- restrict filter field names to the known Tantivy schema
- escape all values
- OR-join multiple values of one field, AND across fields
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.query_builder import build_tantivy_query, QueryBuildError  # noqa: E402


class TestQueryBuilding:
    def test_plain_query_becomes_phrase(self):
        assert build_tantivy_query("machine learning") == '"machine learning"'

    def test_query_with_quotes_is_escaped(self):
        # Must become ONE escaped phrase, never split into syntax.
        assert build_tantivy_query('say "hi" loudly') == '"say \\"hi\\" loudly"'

    def test_query_with_backslash_is_escaped(self):
        assert build_tantivy_query("a\\b") == '"a\\\\b"'

    def test_empty_query_rejected(self):
        with pytest.raises(QueryBuildError):
            build_tantivy_query("")

    def test_filter_value_escaped(self):
        q = build_tantivy_query("search", {"doi": 'x" OR title:"evil'})
        # Single field:value clause, value escaped.
        assert q == '("search") AND (doi:"x\\" OR title:\\"evil")'

    def test_list_value_ors_within_field(self):
        q = build_tantivy_query("s", {"authors": ["Doe", "Smith"]})
        assert q == '("s") AND (authors:"Doe" OR authors:"Smith")'

    def test_multiple_fields_anded(self):
        q = build_tantivy_query("s", {"doi": "10.1/x", "journal": "Nat"})
        assert q == '("s") AND (doi:"10.1/x") AND (journal:"Nat")'

    def test_year_filter_unquoted(self):
        q = build_tantivy_query("s", {"publication_year": 2024})
        assert q == '("s") AND (publication_year:2024)'

    def test_unknown_field_rejected(self):
        with pytest.raises(QueryBuildError):
            build_tantivy_query("s", {"not_a_field": "x"})

    def test_field_name_with_injection_rejected(self):
        with pytest.raises(QueryBuildError):
            build_tantivy_query("s", {"doi AND text": "x"})

    def test_filter_only_no_query(self):
        q = build_tantivy_query("", {"doi": "10.1/x"})
        assert q == 'doi:"10.1/x"'


class TestBuilderWithRealTantivy:
    """The built string must parse against the real index schema."""

    def test_injection_cannot_match_other_docs(self, tmp_path):
        tantivy = pytest.importorskip("tantivy")
        if tantivy is None:
            pytest.skip("tantivy not installed")
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(str(tmp_path / "idx"))
        ts.add_documents([
            {"doc_id": "d1", "chunk_id": "d1_c0", "file_path": "/c/d1.txt",
             "title": "alpha", "text": "beta", "uuid": "u1", "metadata": {}},
            {"doc_id": "d2", "chunk_id": "d2_c0", "file_path": "/c/d2.txt",
             "title": "gamma", "text": "delta", "uuid": "u2", "metadata": {}},
        ])
        ts.close()

        # Injection attempt: as an unquoted string this would match d2's
        # title; escaped as a phrase it must match nothing.
        evil = 'nope" OR title:"gamma'
        q = build_tantivy_query(evil)
        results = ts.search(q, limit=10)
        assert results == []

        # And the legitimate search still works.
        assert len(ts.search(build_tantivy_query("gamma"), limit=10)) == 1

    def test_list_filter_parses_and_matches(self, tmp_path):
        tantivy = pytest.importorskip("tantivy")
        if tantivy is None:
            pytest.skip("tantivy not installed")
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(str(tmp_path / "idx"))
        ts.add_documents([
            {"doc_id": "d1", "chunk_id": "d1_c0", "file_path": "/c/d1.txt",
             "title": "t", "text": "x", "uuid": "u1", "doi": "10.1/a"},
            {"doc_id": "d2", "chunk_id": "d2_c0", "file_path": "/c/d2.txt",
             "title": "t", "text": "y", "uuid": "u2", "doi": "10.2/b"},
        ])
        ts.close()

        q = build_tantivy_query("t", {"doi": ["10.1/a", "10.9/none"]})
        results = ts.search(q, limit=10)
        assert len(results) == 1
        assert results[0].doc_id == "d1"
