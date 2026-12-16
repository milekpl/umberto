"""Safe Tantivy query construction (CODE_REVIEW.md 2.7, plan R7).

Replaces f-string interpolation of raw user input / filter values into
Tantivy query strings. Rules:

- The free-text query is tokenized into ``\\w+`` terms; each term is
  escaped and double-quoted, and the terms are OR-joined (WP13). User
  input can never be interpreted as query syntax: quotes, backslashes and
  punctuation are dropped by tokenization, ``AND``/``field:value`` become
  inert literal terms, and a quoted ``"term"`` is always an exact
  single-token match. OR (not phrase) because multi-word natural-language
  queries almost never occur verbatim in documents; BM25 ranks results by
  term coverage and importance instead.
- Very long queries (e.g. pasted paragraphs) are capped at
  ``_MAX_QUERY_TOKENS`` terms.
- Filter field names must be exact schema field names (whitelist); this
  stops field-name injection.
- Filter values are escaped and double-quoted; ``publication_year`` is the
  only unquoted (integer) field.
- Multiple values for one field are OR-joined; different fields are
  AND-joined.

The result is passed to ``TantivySearch.search`` / tantivy's
``parse_query``.
"""

import re
from typing import Any, Dict, List, Optional, Union

# Every schema field TantivySearch writes (src/services/keyword_search.py).
# Anything else in a filter dict is rejected, not interpolated.
ALLOWED_FIELDS = frozenset({
    "uuid", "doc_id", "chunk_id", "file_path", "title", "text", "metadata",
    "doi", "journal", "journal_abbrev", "authors", "keywords",
    "publication_year", "article_title",
})

_INT_FIELDS = frozenset({"publication_year"})

_FIELD_RE = re.compile(r"^[a-z_][a-z0-9_]*$")

# WP13: free-text queries are tokenized on \w+ runs (Unicode-aware) and
# OR-joined. The cap bounds pathological input (pasted paragraphs) for
# both query parse time and result-set noise.
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_MAX_QUERY_TOKENS = 128


class QueryBuildError(ValueError):
    """Raised when a query or filter cannot be built safely."""


def _escape(value: str) -> str:
    """Escape backslashes and double quotes for a Tantivy quoted term."""
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _int_bound(field: str, value: Any) -> int:
    """Coerce a range bound to int; QueryBuildError on garbage."""
    try:
        return int(value)
    except (TypeError, ValueError):
        raise QueryBuildError(
            f"Range bound for integer field {field!r} is not a number: {value!r}"
        )


def _range_clause(field: str, spec: Dict[str, Any]) -> str:
    """WP10: {"min": y1, "max": y2} -> TQL range ``field:[min TO max]``.

    Open-ended bounds become ``*`` (verified working against tantivy 0.25
    with an indexed integer field). Only integer fields support ranges; a
    dict on any other field is rejected — stringifying it would produce a
    nonsense quoted match that silently filters everything away.
    """
    if field not in _INT_FIELDS:
        raise QueryBuildError(
            f"Range filter (dict with min/max) is only supported for "
            f"integer fields, got {field!r}"
        )
    has_min = spec.get("min") is not None
    has_max = spec.get("max") is not None
    if not has_min and not has_max:
        raise QueryBuildError(
            f"Range filter for {field!r} needs at least one of 'min'/'max': {spec!r}"
        )
    lo = "*" if not has_min else str(_int_bound(field, spec["min"]))
    hi = "*" if not has_max else str(_int_bound(field, spec["max"]))
    return f"{field}:[{lo} TO {hi}]"


def _value_clause(field: str, value: Any) -> str:
    if field in _INT_FIELDS:
        try:
            return f"{field}:{int(value)}"
        except (TypeError, ValueError):
            raise QueryBuildError(
                f"Filter value for integer field {field!r} is not a number: {value!r}"
            )
    return f'{field}:"{_escape(str(value))}"'


def _field_filter(field: str, values: Union[Any, List[Any]]) -> str:
    if not _FIELD_RE.match(field) or field not in ALLOWED_FIELDS:
        raise QueryBuildError(f"Unknown or invalid filter field: {field!r}")
    if isinstance(values, dict):
        # WP10: {"min": .., "max": ..} range spec on an integer field.
        return _range_clause(field, values)
    if isinstance(values, (list, tuple, set)):
        if not values:
            raise QueryBuildError(f"Empty value list for filter field {field!r}")
        return " OR ".join(_value_clause(field, v) for v in values)
    return _value_clause(field, values)


def _query_clause(query: str) -> Optional[str]:
    """WP13: free text -> OR-joined escaped terms, or None if no tokens.

    Each ``\\w+`` token is individually escaped and double-quoted, so
    query syntax can never be injected (see module docstring).
    """
    tokens = _TOKEN_RE.findall(query or "")
    if not tokens:
        return None
    tokens = tokens[:_MAX_QUERY_TOKENS]
    return " OR ".join(f'"{_escape(t)}"' for t in tokens)


def build_tantivy_query(
    query: str,
    filters: Optional[Dict[str, Union[Any, List[Any]]]] = None,
) -> str:
    """Build a safe Tantivy query string from user text + filters.

    ``query`` is tokenized into ``\\w+`` terms, each escaped and
    double-quoted, OR-joined (WP13; capped at ``_MAX_QUERY_TOKENS``).
    ``filters`` maps schema field names to a value or a list of values
    (OR within a field, AND across fields).

    Raises:
        QueryBuildError: no tokens and no filters, unknown fields, bad
        values.
    """
    parts: List[str] = []

    clause = _query_clause(query)
    if clause:
        parts.append(clause)

    for field in sorted(filters or {}):
        parts.append(_field_filter(field, (filters or {})[field]))

    if not parts:
        raise QueryBuildError("Query and filters are both empty")
    if len(parts) == 1:
        return parts[0]
    return " AND ".join(f"({p})" for p in parts)
