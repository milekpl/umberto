"""Tests for the embedding bake-off harness (WP14).

Covers the pure functions in src/services/embedding_bench.py:
ranking metrics, doc-level score grouping, query generation from
document metadata, per-model format specs, and query/doc formatting.

The Qdrant sampling + model encoding live in scripts/run_embedding_bakeoff.py
(integration territory, exercised by the real bake-off run) — everything
decisive for metric correctness is unit-tested here.
"""

import math

import pytest

from src.services.embedding_bench import (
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


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


class TestMRR:
    def test_relevant_first(self):
        assert mrr(["d1", "d2", "d3"], "d1") == pytest.approx(1.0)

    def test_relevant_third(self):
        assert mrr(["d1", "d2", "d3"], "d3") == pytest.approx(1.0 / 3.0)

    def test_absent_is_zero(self):
        assert mrr(["d1", "d2"], "nope") == 0.0

    def test_empty_ranking(self):
        assert mrr([], "d1") == 0.0

    def test_duplicates_do_not_inflate(self):
        # rank is by FIRST occurrence position (1-based)
        assert mrr(["d2", "d1", "d1"], "d1") == pytest.approx(0.5)


class TestRecallAtK:
    def test_single_relevant_in_top_k(self):
        assert recall_at_k(["d1", "d2", "d3", "d4"], {"d3"}, 3) == pytest.approx(1.0)

    def test_single_relevant_outside_top_k(self):
        assert recall_at_k(["d1", "d2", "d3", "d4"], {"d4"}, 3) == 0.0

    def test_partial_recall(self):
        # 2 relevant docs; only d1 inside top-2
        assert recall_at_k(["d1", "x", "d2", "y"], {"d1", "d2"}, 2) == pytest.approx(0.5)

    def test_empty_relevant_set(self):
        assert recall_at_k(["d1"], set(), 3) == 0.0

    def test_k_larger_than_ranking(self):
        assert recall_at_k(["d1"], {"d1"}, 10) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Doc-level grouping (max chunk score per doc, sorted desc)
# ---------------------------------------------------------------------------


class TestGroupDocScores:
    def test_max_per_doc_and_sort(self):
        scored = [("a", 0.1), ("b", 0.9), ("a", 0.5), ("c", 0.7)]
        assert group_doc_scores(scored) == [("b", 0.9), ("c", 0.7), ("a", 0.5)]

    def test_empty(self):
        assert group_doc_scores([]) == []

    def test_single_chunk(self):
        assert group_doc_scores([("z", 0.3)]) == [("z", 0.3)]


# ---------------------------------------------------------------------------
# Query generation
# ---------------------------------------------------------------------------


class TestTitleQuery:
    def test_stripped_and_limited(self):
        q = title_query("The Representation of Hunger in Clark and Toribio (1994)")
        # stopwords (the/of/in/and) and parentheses dropped; content kept
        tokens = q.split()
        assert "the" not in tokens and "of" not in tokens
        assert "in" not in tokens and "and" not in tokens
        assert "Representation" in tokens or "representation" in q.lower()
        assert "Hunger" in tokens or "hunger" in q.lower()
        assert "Clark" in tokens
        assert "Toribio" in tokens
        assert "1994" in tokens

    def test_max_words_cap(self):
        long_title = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        q = title_query(long_title, max_words=5)
        assert len(q.split()) == 5
        assert q.split()[0] == "alpha"

    def test_polish_diacritics_and_stopwords(self):
        q = title_query("Wpływ głodu na zachowanie zwierząt")
        tokens = q.split()
        assert "głodu" in tokens  # diacritic preserved
        assert "na" not in tokens  # Polish stopword stripped
        assert "Wpływ" in tokens or "wpływ" in tokens.lower()

    def test_stopwords_only_is_empty(self):
        assert title_query("The and of In") == ""

    def test_empty_title(self):
        assert title_query("") == ""
        assert title_query("   ") == ""


class TestCitationQuery:
    def test_comma_author_surname_first(self):
        q = citation_query(["Clark, A."], 1994, "Doing without representing")
        assert q.startswith("Clark 1994")
        assert "representing" in q

    def test_plain_author_uses_last_token(self):
        q = citation_query(["John Smith"], 2001, "Embodied simulation")
        assert q.startswith("Smith 2001")

    def test_missing_year_skipped(self):
        q = citation_query(["Clark, A."], None, "Doing without representing")
        assert "1994" not in q
        assert q.startswith("Clark")

    def test_no_authors_falls_back_to_title(self):
        q = citation_query([], None, "Embodied cognition primer")
        assert "embodied" in q.lower() or "Embodied" in q


# ---------------------------------------------------------------------------
# Model specs and formatting
# ---------------------------------------------------------------------------


class TestModelSpecs:
    EXPECTED_KEYS = {
        "minilm",        # current baseline
        "e5_small",      # intfloat/multilingual-e5-small
        "granite_r2",    # ibm-granite/granite-embedding-311m-multilingual-r2
        "qwen3_06b",     # Qwen/Qwen3-Embedding-0.6B
        "bge_m3",        # BAAI/bge-m3
    }

    def test_all_candidates_present(self):
        assert set(MODEL_SPECS.keys()) == self.EXPECTED_KEYS

    def test_specs_are_wellformed(self):
        for key, spec in MODEL_SPECS.items():
            assert isinstance(spec, ModelSpec), key
            assert spec.key == key
            assert spec.model_id and "/" in spec.model_id, key
            assert spec.dim > 0, key
            assert spec.size_m > 0, key
            assert spec.query_format in ("raw", "e5_query", "qwen3_instruct"), key
            assert spec.doc_format in ("raw", "e5_passage"), key


class TestFormatting:
    def test_e5_prefixes(self):
        spec = MODEL_SPECS["e5_small"]
        assert format_query(spec, "hunger") == "query: hunger"
        assert format_doc(spec, "some chunk") == "passage: some chunk"

    def test_qwen3_instruct_prefix(self):
        spec = MODEL_SPECS["qwen3_06b"]
        q = format_query(spec, "hunger")
        assert q.startswith("Instruct:")
        assert "Query:hunger" in q
        # docs get no instruction
        assert format_doc(spec, "some chunk") == "some chunk"

    def test_raw_models_identity(self):
        for key in ("minilm", "granite_r2", "bge_m3"):
            spec = MODEL_SPECS[key]
            assert format_query(spec, "hunger") == "hunger"
            assert format_doc(spec, "some chunk") == "some chunk"

    def test_formatting_never_mutates_empty(self):
        for spec in MODEL_SPECS.values():
            assert format_query(spec, "") == ""
            assert format_doc(spec, "") == ""
