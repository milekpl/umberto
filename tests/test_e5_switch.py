"""WP15: production switch to intfloat/multilingual-e5-small.

The E5 family requires role-specific input prefixes ("query: " on the search
side, "passage: " on the indexing side); all other supported models take raw
text. These tests pin:

1. the input shaper (family detection + prefixes, no false positives),
2. the new IndexConfig default and the known-dims table entry,
3. role wiring: _generate_embedding defaults to passage, search() uses query.

Contract validated by the bake-off (docs/embedding_bakeoff_report.md):
e5-small MRR 0.825 vs MiniLM 0.188 on 250 docs / 80 known-item queries.
"""

import numpy as np
import pytest

from src.services.index_service import (
    IndexConfig,
    UnifiedIndexService,
    _KNOWN_EMBEDDING_DIMS,
    shape_texts_for_model,
)

E5_SMALL = "intfloat/multilingual-e5-small"
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class _CaptureModel:
    """Fake SentenceTransformer that records the texts it was handed."""

    def __init__(self):
        self.seen_texts = []

    def encode(self, texts, batch_size=None, **kw):
        self.seen_texts.extend(texts)
        return np.zeros((len(texts), 8), dtype=np.float32)


def _bare_service(model_id: str, model=None):
    """Bare UnifiedIndexService (real _generate_embedding, stubbed load)."""
    svc = UnifiedIndexService.__new__(UnifiedIndexService)
    svc.config = IndexConfig()
    svc.config.embedding_model = model_id
    svc.config.embedding_batch_size = 4
    svc.embedding_model = model if model is not None else _CaptureModel()
    svc.embedding_device = "cpu"
    svc._ensure_embedding_loaded = lambda: None
    svc._embedding_initialized = True
    return svc


class TestShaper:
    def test_e5_query_prefix(self):
        out = shape_texts_for_model(E5_SMALL, ["hello", "world"], "query")
        assert out == ["query: hello", "query: world"]

    def test_e5_passage_prefix(self):
        out = shape_texts_for_model(E5_SMALL, ["hello"], "passage")
        assert out == ["passage: hello"]

    def test_e5_large_also_prefixed(self):
        out = shape_texts_for_model("intfloat/multilingual-e5-large", ["x"], "query")
        assert out == ["query: x"]

    def test_minilm_raw(self):
        assert shape_texts_for_model(MINILM, ["hello"], "query") == ["hello"]

    def test_bge_en_not_false_positive(self):
        # "en" is not "e5" — BAAI English models must stay raw
        assert shape_texts_for_model("BAAI/bge-small-en-v1.5", ["hi"], "query") == ["hi"]

    def test_empty_list(self):
        assert shape_texts_for_model(E5_SMALL, [], "query") == []

    def test_returns_new_list(self):
        texts = ["a"]
        out = shape_texts_for_model(MINILM, texts, "query")
        assert out is not texts


class TestDefaults:
    def test_index_config_default_is_e5_small(self):
        assert IndexConfig().embedding_model == E5_SMALL

    def test_known_dims_has_e5_small(self):
        assert _KNOWN_EMBEDDING_DIMS[E5_SMALL] == 384


class TestRoleWiring:
    def test_generate_embedding_defaults_to_passage(self):
        svc = _bare_service(E5_SMALL)
        svc._generate_embedding(["hello"])
        assert svc.embedding_model.seen_texts == ["passage: hello"]

    def test_generate_embedding_query_role(self):
        svc = _bare_service(E5_SMALL)
        svc._generate_embedding(["hello"], role="query")
        assert svc.embedding_model.seen_texts == ["query: hello"]

    def test_generate_embedding_minilm_stays_raw(self):
        svc = _bare_service(MINILM)
        svc._generate_embedding(["hello"], role="query")
        assert svc.embedding_model.seen_texts == ["hello"]

    def test_search_uses_query_role(self):
        class _FakeQdrant:
            def search(self, **kw):
                return []

            def retrieve_texts(self, ids):
                return {}

        svc = _bare_service(E5_SMALL)
        svc.qdrant = _FakeQdrant()
        svc.tantivy = None
        results = svc.search("test query", mode="semantic", top_k=5)
        assert results == []
        assert svc.embedding_model.seen_texts == ["query: test query"]