"""Embedding bake-off harness (WP14) — pure, testable building blocks.

Provides the model candidate specs (with each model's required query/doc
input formatting, taken from the official model cards), known-item query
generation from document metadata, and ranking metrics.

The Qdrant sampling and GPU encoding loop live in
scripts/run_embedding_bakeoff.py; everything that decides *metric
correctness* (formats, stopword stripping, ranking math) is here so it
can be unit-tested without a GPU or a live collection.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

__all__ = [
    "ModelSpec",
    "MODEL_SPECS",
    "format_query",
    "format_doc",
    "mrr",
    "recall_at_k",
    "group_doc_scores",
    "title_query",
    "citation_query",
]


# ---------------------------------------------------------------------------
# Model candidate specs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """One embedding-model candidate for the bake-off.

    query_format / doc_format encode the input shaping each model family
    requires (verified against the official model cards):

    - "raw":          encode text unchanged.
    - "e5_query":     prefix ``query: `` (E5 family contract).
    - "e5_passage":   prefix ``passage: ``.
    - "qwen3_instruct": Qwen3-Embedding instruction wrapper on the query
      side (``Instruct: <task>\\nQuery:<text>``); documents stay raw.
    """

    key: str
    model_id: str
    dim: int
    size_m: int  # approximate parameter count in millions
    query_format: str
    doc_format: str
    notes: str = ""


_QWEN3_QUERY_TASK = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

MODEL_SPECS: Dict[str, ModelSpec] = {
    "minilm": ModelSpec(
        key="minilm",
        model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        dim=384,
        size_m=118,
        query_format="raw",
        doc_format="raw",
        notes="current Umberto baseline (2019, XLM-R small)",
    ),
    "e5_small": ModelSpec(
        key="e5_small",
        model_id="intfloat/multilingual-e5-small",
        dim=384,
        size_m=118,
        query_format="e5_query",
        doc_format="e5_passage",
        notes="same size as baseline; isolates the model-generation effect",
    ),
    "granite_r2": ModelSpec(
        key="granite_r2",
        model_id="ibm-granite/granite-embedding-311m-multilingual-r2",
        dim=768,
        size_m=311,
        query_format="raw",
        doc_format="raw",
        notes="ModernBERT, 200+ langs incl. Polish, MRL; no instruction needed",
    ),
    "qwen3_06b": ModelSpec(
        key="qwen3_06b",
        model_id="Qwen/Qwen3-Embedding-0.6B",
        dim=1024,
        size_m=600,
        query_format="qwen3_instruct",
        doc_format="raw",
        notes="100+ langs, MRL to 1024d, instruction-aware queries (+1-5%)",
    ),
    "bge_m3": ModelSpec(
        key="bge_m3",
        model_id="BAAI/bge-m3",
        dim=1024,
        size_m=568,
        query_format="raw",
        doc_format="raw",
        notes="XLM-R large base, strong multilingual retrieval, no prefixes",
    ),
}


def format_query(spec: ModelSpec, text: str) -> str:
    """Apply the query-side input format required by ``spec``."""
    if not text:
        return ""
    if spec.query_format == "e5_query":
        return f"query: {text}"
    if spec.query_format == "qwen3_instruct":
        return f"Instruct: {_QWEN3_QUERY_TASK}\nQuery:{text}"
    return text


def format_doc(spec: ModelSpec, text: str) -> str:
    """Apply the passage-side input format required by ``spec``."""
    if not text:
        return ""
    if spec.doc_format == "e5_passage":
        return f"passage: {text}"
    return text


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------


def mrr(ranked_doc_ids: Sequence[str], relevant: str) -> float:
    """Reciprocal rank of the first occurrence of ``relevant`` (0.0 if absent)."""
    for i, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id == relevant:
            return 1.0 / i
    return 0.0


def recall_at_k(
    ranked_doc_ids: Sequence[str], relevant: Set[str], k: int
) -> float:
    """Fraction of ``relevant`` docs found within the top-k of the ranking."""
    if not relevant:
        return 0.0
    hits = len(relevant & set(ranked_doc_ids[:k]))
    return hits / len(relevant)


def group_doc_scores(
    chunk_scores: Iterable[Tuple[str, float]],
) -> List[Tuple[str, float]]:
    """Collapse chunk-level scores to doc-level (max per doc), sorted desc.

    Ties break on doc_id for determinism.
    """
    best: Dict[str, float] = {}
    for doc_id, score in chunk_scores:
        if doc_id not in best or score > best[doc_id]:
            best[doc_id] = score
    return sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))


# ---------------------------------------------------------------------------
# Known-item query generation
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Modest English + Polish function-word lists. Content words (including
# numerals and diacritic-bearing tokens) are preserved with original case.
_STOPWORDS = {
    # English
    "a", "an", "the", "of", "in", "on", "for", "with", "and", "or", "to",
    "from", "by", "at", "as", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "its", "we", "our",
    "us", "you", "your", "their", "them", "they", "he", "she", "his",
    "her", "how", "what", "why", "when", "where", "which", "who", "whom",
    "does", "do", "did", "not", "no", "nor", "so", "than", "then",
    "there", "here", "into", "over", "under", "between", "within",
    "without", "upon", "about", "after", "before", "while", "during",
    "above", "below", "against", "out", "up", "down", "off",
    # Polish
    "i", "w", "z", "na", "ze", "si", "się", "oraz", "tak", "że", "ale",
    "bo", "gdy", "je", "lub", "albo", "dla", "od", "do", "we", "jest",
    "są", "było", "ku", "wraz", "bez", "nad", "pod", "przed", "za",
    "ta", "te", "ten", "to", "a", "o", "u", "czy", "który", "ile",
}


def _content_tokens(text: str) -> List[str]:
    """Word tokens minus function words; original case, diacritics intact."""
    return [t for t in _WORD_RE.findall(text) if t.lower() not in _STOPWORDS]


def title_query(title: str, max_words: int = 8) -> str:
    """Known-item query built from a paper title (stopwords stripped)."""
    tokens = _content_tokens(title or "")[:max_words]
    return " ".join(tokens)


def citation_query(
    authors: Optional[Sequence[str]],
    year: Optional[int],
    title: str,
    max_words: int = 8,
) -> str:
    """Citation-style known-item query: first-author surname + year + title words."""
    parts: List[str] = []
    if authors:
        first = str(authors[0]).strip()
        if "," in first:
            surname = first.split(",", 1)[0].strip()
        else:
            tokens = first.split()
            surname = tokens[-1] if tokens else ""
        if surname:
            parts.append(surname)
    if year:
        parts.append(str(year))
    parts.extend(_content_tokens(title or "")[:max_words])
    return " ".join(parts)
