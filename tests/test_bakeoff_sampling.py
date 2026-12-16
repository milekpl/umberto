"""WP14 sampling tests: doc_id enumeration + seeded document sampling.

Random-offset seeks do not work on live Umberto collections (mixed legacy
uint + uuid5 point-id space — a random uint64 offset almost never lands
inside it), so sampling enumerates doc_ids via a capped SEQUENTIAL scroll
(the same protocol as IndexService.list_indexed_documents) and then picks
documents randomly from the enumerated list.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from qdrant_client.models import Filter  # noqa: E402

from run_embedding_bakeoff import enumerate_doc_ids, sample_documents  # noqa: E402


class FakePoint:
    def __init__(self, payload: dict):
        self.payload = payload


class FakeScrollClient:
    """scroll() dispatch: sequential pages for enumeration, filtered fetch
    for per-document payload retrieval (models qdrant_client.scroll)."""

    def __init__(
        self,
        enum_pages: List[Tuple[List[FakePoint], Optional[int]]],
        doc_payloads: dict,
    ):
        self.enum_pages = enum_pages
        self.doc_payloads = doc_payloads  # doc_id -> [payload, ...]
        self.page_index = 0
        self.filtered_calls: List[str] = []

    def scroll(
        self,
        collection_name: str,
        offset=None,
        limit: int = 10,
        with_payload=None,
        with_vectors: bool = False,
        scroll_filter: Optional[Filter] = None,
    ):
        if scroll_filter is None:
            # sequential enumeration page; honor limit like the real API
            if self.page_index >= len(self.enum_pages):
                return [], None
            points, nxt = self.enum_pages[self.page_index]
            self.page_index += 1
            return points[:limit], (nxt if len(points) <= limit else 0)
        # filtered fetch: extract doc_id from the filter
        doc_id = scroll_filter.must[0].match.value
        self.filtered_calls.append(doc_id)
        payloads = self.doc_payloads.get(doc_id, [])
        return [FakePoint(p) for p in payloads], None


def _pts(doc_ids: List[Optional[str]]) -> List[FakePoint]:
    return [FakePoint({"doc_id": d} if d else {"title": "no id"}) for d in doc_ids]


# ---------------------------------------------------------------------------
# enumerate_doc_ids
# ---------------------------------------------------------------------------


def test_enumerate_dedupes_and_keeps_order():
    client = FakeScrollClient(
        enum_pages=[(_pts(["d1", "d2", "d1", "d3"]), None)],
        doc_payloads={},
    )
    ids = enumerate_doc_ids(
        lambda off, lim: client.scroll("T", offset=off, limit=lim), n_points_cap=100
    )
    assert ids == ["d1", "d2", "d3"]


def test_enumerate_stops_at_none_offset():
    client = FakeScrollClient(
        enum_pages=[(_pts(["a"]), 1), (_pts(["b", "c"]), None)],
        doc_payloads={},
    )
    ids = enumerate_doc_ids(
        lambda off, lim: client.scroll("T", offset=off, limit=lim), n_points_cap=100
    )
    assert ids == ["a", "b", "c"]


def test_enumerate_respects_cap():
    # cap=3: only 3 points scanned even though the page holds more
    client = FakeScrollClient(
        enum_pages=[(_pts(["a", "b", "c", "d", "e"]), None)],
        doc_payloads={},
    )
    ids = enumerate_doc_ids(
        lambda off, lim: client.scroll("T", offset=off, limit=lim),
        n_points_cap=3,
        page_size=10,
    )
    assert ids == ["a", "b", "c"]


def test_enumerate_empty_collection():
    client = FakeScrollClient(enum_pages=[], doc_payloads={})
    assert enumerate_doc_ids(
        lambda off, lim: client.scroll("T", offset=off, limit=lim), n_points_cap=100
    ) == []


def test_enumerate_skips_points_without_doc_id():
    client = FakeScrollClient(
        enum_pages=[(_pts(["d1", None, "d2"]), None)],
        doc_payloads={},
    )
    assert enumerate_doc_ids(
        lambda off, lim: client.scroll("T", offset=off, limit=lim), n_points_cap=100
    ) == ["d1", "d2"]


# ---------------------------------------------------------------------------
# sample_documents
# ---------------------------------------------------------------------------

_ZOTERO_PAYLOADS = {
    "docA": [
        {
            "doc_id": "docA",
            "title": "Forbes and Grafman - 2013 - Social neuroscience the second phase.pdf",
            "text": "some english text",
            "file_path": "C:/Zotero/ABC123/Forbes and Grafman - 2013 - Social neuroscience the second phase.pdf",
            "metadata": {"format": "pdf"},
        }
    ],
    "docB": [
        {
            "doc_id": "docB",
            "title": "Krystowski - 2019 - Neurowizja obliczeniowa.pdf",
            "text": "Zrozumiałem, że neurowizja obliczeniowa łączy pamięć i język.",
            "file_path": "C:/Zotero/DEF456/Krystowski - 2019 - Neurowizja obliczeniowa.pdf",
            "metadata": {"format": "pdf"},
        }
    ],
    "docC": [
        {
            "doc_id": "docC",
            "title": "",
            "text": "no title anywhere",
            "file_path": "C:/Zotero/GHI789/scan.pdf",
            "metadata": {},
        }
    ],
}


def _three_doc_client() -> FakeScrollClient:
    return FakeScrollClient(
        enum_pages=[(_pts(["docA", "docB", "docC"]), None)],
        doc_payloads=_ZOTERO_PAYLOADS,
    )


def test_sample_documents_skips_docs_without_usable_metadata():
    # n_docs=3 covers the whole frame: docC (no title anywhere) must be
    # dropped, leaving docA + docB with derived metadata
    client = _three_doc_client()
    docs = sample_documents(client, "TestCol", n_docs=3, seed=42)
    assert len(docs) == 2
    by_id = {d["doc_id"]: d for d in docs}
    assert set(by_id) == {"docA", "docB"}
    d = by_id["docA"]
    assert d["year"] == 2013
    assert d["authors"] == ["Forbes", "Grafman"]
    assert "Social neuroscience" in d["title"]
    assert d["lang"] == "en"


def test_sample_documents_is_seeded_deterministic():
    c1 = _three_doc_client()
    c2 = _three_doc_client()
    d1 = sample_documents(c1, "TestCol", n_docs=2, seed=7)
    d2 = sample_documents(c2, "TestCol", n_docs=2, seed=7)
    assert [d["doc_id"] for d in d1] == [d["doc_id"] for d in d2]


def test_sample_documents_polish_lang_detected():
    client = _three_doc_client()
    docs = sample_documents(client, "TestCol", n_docs=3, seed=1)
    by_id = {d["doc_id"]: d for d in docs}
    assert by_id["docB"]["lang"] == "pl"
    assert by_id["docB"]["year"] == 2019