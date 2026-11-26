"""Tests for the Qdrant filter builder (CODE_REVIEW.md 2.6, plan R6).

The old inline builder in QdrantManager.search matched a LIST filter
value against only its FIRST element:

    FieldCondition(key=key, match=MatchValue(value=value[0]))

so `{"authors": ["A", "B"]}` silently filtered to author "A" only.
List values must be OR-joined (MatchAny).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client.models import MatchAny, MatchText, MatchValue, Range  # noqa: E402
from src.services.qdrant_manager import build_qdrant_filter  # noqa: E402


def _match_of(condition):
    m = condition.match
    if m is None:
        raise AssertionError("condition has no match")
    return m


class TestBuildQdrantFilter:
    def test_empty_returns_none(self):
        assert build_qdrant_filter({}) is None
        assert build_qdrant_filter(None) is None

    def test_scalar_string_is_match_text(self):
        f = build_qdrant_filter({"doi": "10.1/x"})
        assert len(f.must) == 1
        assert f.must[0].key == "doi"
        assert isinstance(_match_of(f.must[0]), MatchText)

    def test_scalar_int_is_match_value(self):
        f = build_qdrant_filter({"pages": 42})
        m = _match_of(f.must[0])
        assert isinstance(m, MatchValue)
        assert m.value == 42

    def test_bool_is_match_value(self):
        f = build_qdrant_filter({"open_access": True})
        m = _match_of(f.must[0])
        assert isinstance(m, MatchValue)
        assert m.value is True

    def test_list_value_is_match_any(self):
        f = build_qdrant_filter({"authors": ["A", "B"]})
        m = _match_of(f.must[0])
        assert isinstance(m, MatchAny), f"list filter must OR-join, got {type(m)}"
        assert set(m.any) == {"A", "B"}

    def test_list_of_lists_flattens(self):
        # Nested lists (e.g. [[a], b]) are normalized to a flat value list.
        f = build_qdrant_filter({"keywords": [["x", "y"], "z"]})
        m = _match_of(f.must[0])
        assert isinstance(m, MatchAny)
        assert set(m.any) == {"x", "y", "z"}

    def test_empty_list_produces_no_condition(self):
        assert build_qdrant_filter({"authors": []}) is None

    def test_multiple_fields_anded(self):
        f = build_qdrant_filter({"doi": "1", "authors": ["A"]})
        assert len(f.must) == 2

    def test_publication_year_is_range_equality(self):
        f = build_qdrant_filter({"publication_year": 2024})
        cond = f.must[0]
        assert cond.range is not None
        assert isinstance(cond.range, Range)
        assert cond.range.gte == 2024
        assert cond.range.lte == 2024

    def test_int_coerced_string_year(self):
        # "2024" should behave like 2024 for the year field.
        f = build_qdrant_filter({"publication_year": "2024"})
        cond = f.must[0]
        assert cond.range.gte == 2024
        assert cond.range.lte == 2024
