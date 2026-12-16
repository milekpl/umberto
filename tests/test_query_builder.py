"""Tests for safe Tantivy query building (CODE_REVIEW.md 2.7, plan R7).

The old code built Tantivy query strings with f-string interpolation of
raw user input and filter values:

    filter_terms.append(f"{key}:{v}")
    keyword_query = f"({query}) AND ({' AND '.join(filter_terms)})")

so a filter value like ``x" OR title:"evil`` or a query containing quotes
could inject arbitrary query syntax. The builder must:
- tokenize the free-text query into \w+ terms, each escaped and
double-quoted, OR-joined (WP13: the old one-phrase contract made keyword
search dead for every multi-word query — the exact phrase almost never
occurs in text; BM25 ranks docs by term coverage/importance instead)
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
    def test_multiword_query_becomes_or_of_terms(self):
        # WP13: OR-joined terms, not one phrase.
        assert build_tantivy_query("machine learning") == '"machine" OR "learning"'

    def test_single_word_query_stays_quoted_term(self):
        assert build_tantivy_query("gamma") == '"gamma"'

    def test_query_with_quotes_loses_syntax(self):
        # Non-\w characters (quotes, punctuation) are dropped by the
        # tokenizer, so they can never become query syntax.
        assert build_tantivy_query('say "hi" loudly') == '"say" OR "hi" OR "loudly"'

    def test_query_with_backslash_is_dropped(self):
        assert build_tantivy_query("a\\b") == '"a" OR "b"'

    def test_unicode_tokens_preserved(self):
        # Polish queries must keep their tokens (\w+ is Unicode-aware and
        # the Tantivy default tokenizer lowercases Unicode words).
        assert build_tantivy_query("Dlaczego reprezentacje") ==\
            '"Dlaczego" OR "reprezentacje"'

    def test_long_query_capped(self):
        words = " ".join(f"w{i}" for i in range(300))
        q = build_tantivy_query(words)
        assert q.count(" OR ") == 127  # 128-term cap (WP13)

    def test_punctuation_only_query_rejected_without_filters(self):
        # No \w+ tokens and no filters -> nothing to build.
        with pytest.raises(QueryBuildError):
            build_tantivy_query("!!! ???")

    def test_punctuation_only_query_keeps_filters(self):
        q = build_tantivy_query("!!!", {"doi": "10.1/x"})
        assert q == 'doi:"10.1/x"'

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
             "title": "alpha", "text": "beta", "uuid": "u1", "metadata": {},
             "doi": "10.1/a"},
            {"doc_id": "d2", "chunk_id": "d2_c0", "file_path": "/c/d2.txt",
             "title": "gamma", "text": "delta", "uuid": "u2", "metadata": {}},
        ])
        ts.close()

        # Injection attempt: as raw syntax this would target d1's doi
        # field. WP13 tokenizes into quoted terms only — "doi" and "a" are
        # inert literal terms (the doi field is 'raw'-tokenized, so its
        # whole value "10.1/a" is ONE term that neither matches), and no
        # field:value syntax can be constructed from user input.
        evil = 'nope" OR doi:"10.1/a'
        q = build_tantivy_query(evil)
        assert q == '"nope" OR "OR" OR "doi" OR "10" OR "1" OR "a"'
        assert ":" not in q.replace('"', ''), "no unquoted colon = no field syntax"
        results = ts.search(q, limit=10)
        assert results == [], "field-targeted injection must not match"

        # And the legitimate search still works.
        assert len(ts.search(build_tantivy_query("gamma"), limit=10)) == 1

    def test_scattered_terms_match_where_phrase_missed(self, tmp_path):
        """WP13 regression for the user-reported miss: query
        'representation hunger Clark Toribio' — the target paper has the
        terms SCATTERED (title + text), never as one phrase, so the old
        phrase builder returned 0 keyword hits and hybrid search silently
        degraded to semantic-only.
        """
        tantivy = pytest.importorskip("tantivy")
        if tantivy is None:
            pytest.skip("tantivy not installed")
        from src.services.keyword_search import TantivySearch

        ts = TantivySearch(str(tmp_path / "idx"))
        ts.add_documents([
            # exact phrase present (title)
            {"doc_id": "d1", "chunk_id": "d1_c0", "file_path": "/c/d1.txt",
             "title": "Representation hunger reformulated", "uuid": "u1",
             "text": "reformulating the problem domain"},
            # all terms scattered, no phrase anywhere
            {"doc_id": "d2", "chunk_id": "d2_c0", "file_path": "/c/d2.txt",
             "title": "Doing without representing", "uuid": "u2",
             "text": "Clark and Toribio: hunger for representation is misplaced"},
            # unrelated control
            {"doc_id": "d3", "chunk_id": "d3_c0", "file_path": "/c/d3.txt",
             "title": "Unrelated", "uuid": "u3", "text": "nothing relevant here"},
        ])
        ts.close()

        q = build_tantivy_query("representation hunger Clark Toribio")
        results = ts.search(q, limit=10)
        ids = {r.doc_id for r in results}
        assert ids == {"d1", "d2"}, "scattered-term doc must match; control must not"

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
