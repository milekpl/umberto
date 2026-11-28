"""
Tests for TantivySearch (src/services/keyword_search.py).

This module previously had ZERO direct tests.  Two groups:
- TestTantivySmoke  : basic index/add/search round-trip against a real temp
  index (fixture verification).
- TestDeletion      : R1 from CODE_REVIEW.md — deletion by doc_id/chunk_id must
  ACTUALLY delete.  With the legacy all-text schema, delete_documents_by_term on
  multi-token IDs silently deletes nothing, so re-indexing duplicates chunks.

Tantivy API quirks these tests account for (verified against tantivy 0.25.1):
- `searcher.num_docs` can be stale right after a commit; always `index.reload()`
  first when asserting counts.
- `delete_documents_by_term` returns an unreliable count on the Python binding;
  assert `> 0` and verify state via search instead of the exact number.
"""

import pytest

pytest.importorskip("tantivy")

from src.services.keyword_search import TantivySearch, TantivyResult  # noqa: E402


def _doc(doc_id="doc_abc123def456", chunk_id=None, text="quantum coherence in superconductors", **kw):
    chunk_id = chunk_id or f"{doc_id}_chunk_0"
    base = {
        "uuid": f"u-{doc_id}",
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "file_path": f"/corpus/{doc_id}.txt",
        "title": "A Study of Quantum Effects",
        "text": text,
        "metadata": {},
    }
    base.update(kw)
    return base


def _searcher(tantivy_search: TantivySearch):
    tantivy_search._index.reload()
    return tantivy_search._index.searcher()


# ---------------------------------------------------------------------------
# M0.3 — smoke / fixture verification (green against current code)
# ---------------------------------------------------------------------------
class TestTantivySmoke:
    def test_add_and_search_roundtrip(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        added = ts.add_documents([_doc(text="quantum coherence in superconductors")])
        assert added == 1

        results = ts.search("quantum", limit=5)
        assert len(results) == 1
        assert results[0].doc_id == "doc_abc123def456"
        assert results[0].chunk_id  # stored field returned

    def test_get_stats_reports_count(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([_doc(), _doc(doc_id="doc_second", text="different content entirely")])
        stats = ts.get_stats()
        assert stats["document_count"] == 2
        assert stats["backend"] == "tantivy"


# ---------------------------------------------------------------------------
# R1 (CODE_REVIEW.md 2.1) — deletion must actually delete (RED against legacy
# all-text schema: delete_documents_by_term on tokenized multi-token IDs is a
# silent no-op)
# ---------------------------------------------------------------------------
class TestDeletion:
    def test_readd_same_chunk_id_does_not_duplicate(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([_doc(text="original version of the text")])
        # Re-index the same chunk with changed content.
        ts.add_documents([_doc(text="completely rewritten version")])

        searcher = _searcher(ts)
        assert searcher.num_docs == 1, "re-indexing a chunk must not leave the stale copy behind"
        results = ts.search("rewritten", limit=5)
        assert len(results) == 1

    def test_readd_more_chunk_ids_than_one_or_query_chunk(self, temp_tantivy_dir):
        """Re-adding more chunk_ids than a single OR-query delete chunk (512)
        still leaves exactly one copy per chunk_id — covers the chunk boundary."""
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        n = 700
        ts.add_documents([
            _doc(doc_id=f"doc_{i:03d}", chunk_id=f"k_{i:04d}", text=f"original version {i}")
            for i in range(n)
        ])
        ts.add_documents([
            _doc(doc_id=f"doc_{i:03d}", chunk_id=f"k_{i:04d}", text=f"rewritten version {i}")
            for i in range(n)
        ])

        searcher = _searcher(ts)
        assert searcher.num_docs == n, (
            f"{searcher.num_docs} docs after re-adding {n} chunk_ids — "
            "stale copies survived the batched OR-query delete"
        )
        # spot-check across the 512-term chunk boundary
        for probe in (0, 1, 511, 512, n - 1):
            r = searcher.search(
                ts._index.parse_query(f'chunk_id:"k_{probe:04d}"'), 10
            )
            assert len(r.hits) == 1, f"chunk_id k_{probe:04d} appears {len(r.hits)} times"

    def test_delete_by_doc_id_removes_all_chunks(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        doc = "doc_a1b2c3d4e5f6"
        ts.add_documents([
            _doc(doc_id=doc, chunk_id=f"{doc}_chunk_0", text="alpha chunk content"),
            _doc(doc_id=doc, chunk_id=f"{doc}_chunk_1", text="beta chunk content"),
            _doc(doc_id=doc, chunk_id=f"{doc}_chunk_2", text="gamma chunk content"),
        ])
        assert _searcher(ts).num_docs == 3

        deleted = ts.delete_by_doc_id(doc)
        assert deleted > 0

        searcher = _searcher(ts)
        assert searcher.num_docs == 0, f"delete_by_doc_id left {searcher.num_docs} chunks behind"
        assert ts.search("alpha", limit=5) == []
        assert ts.search("beta", limit=5) == []
        assert ts.search("gamma", limit=5) == []

    def test_delete_by_doc_id_is_exact_not_prefix(self, temp_tantivy_dir):
        """doc_a and doc_a_11 are different documents — deleting one keeps the other."""
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([
            _doc(doc_id="doc_a", chunk_id="doc_a_chunk_0", text="first document words"),
            _doc(doc_id="doc_a_11", chunk_id="doc_a_11_chunk_0", text="second document words"),
        ])

        ts.delete_by_doc_id("doc_a")

        assert ts.search("first", limit=5) == []
        results = ts.search("second", limit=5)
        assert len(results) == 1
        assert results[0].doc_id == "doc_a_11"

    def test_delete_by_chunks_removes_exactly_listed(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([
            _doc(doc_id="doc_x", chunk_id="doc_x_chunk_0", text="one two three"),
            _doc(doc_id="doc_x", chunk_id="doc_x_chunk_1", text="four five six"),
        ])

        deleted = ts._delete_by_chunks(["doc_x_chunk_0"])
        assert deleted > 0

        assert ts.search("one", limit=5) == []
        results = ts.search("four", limit=5)
        assert len(results) == 1


# ---------------------------------------------------------------------------
# R1 — structured metadata field types
# ---------------------------------------------------------------------------
class TestMetadataFields:
    def test_publication_year_is_integer_field(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([
            _doc(doc_id="doc_y2024", text="modern paper text", publication_year=2024),
            _doc(doc_id="doc_y1999", text="older paper text", publication_year="1999"),  # str input must be coerced
        ])
        results = ts.search("modern", limit=5)
        assert len(results) == 1

        searcher = _searcher(ts)
        hit_docs = [searcher.doc(a) for _, a in searcher.search(ts._index.parse_query("modern"), limit=5).hits]
        assert hit_docs, "expected a hit for 'modern'"
        year = hit_docs[0].get_first("publication_year")
        assert year == 2024, f"publication_year should be stored as int, got {type(year).__name__}: {year!r}"


# ---------------------------------------------------------------------------
# Schema marker: clear() must preserve the marker; missing marker must not
# wipe an existing (non-empty) index (data-loss guard, TDD).
# ---------------------------------------------------------------------------

import shutil as _shutil


class TestSchemaMarkerIntegrity:
    def _make_index_with_docs(self, tmp_path, n=3):
        from src.services.keyword_search import TantivySearch
        ts = TantivySearch(index_dir=str(tmp_path / "idx"))
        for i in range(n):
            ts.add_document({
                "uuid": f"u{i}", "doc_id": f"d{i}", "chunk_id": f"c{i}",
                "file_path": f"/x/f{i}.txt", "title": f"t{i}",
                "text": f"marker probe text {i}",
            })
        return ts

    def test_clear_writes_schema_marker(self, tmp_path):
        from src.services.keyword_search import INDEX_SCHEMA_VERSION
        ts = self._make_index_with_docs(tmp_path)
        assert ts.clear() is True
        marker = tmp_path / "idx" / ".umberto_schema_version"
        assert marker.exists(), "clear() must leave the schema marker in place"
        assert int(marker.read_text(encoding="utf-8").strip()) == INDEX_SCHEMA_VERSION

    def test_missing_marker_does_not_wipe_existing_data(self, tmp_path):
        from src.services.keyword_search import TantivySearch
        ts = self._make_index_with_docs(tmp_path, n=3)
        del ts  # release writer
        marker = tmp_path / "idx" / ".umberto_schema_version"
        assert marker.exists()
        marker.unlink()  # simulate the post-clear() / legacy no-marker state
        ts2 = TantivySearch(index_dir=str(tmp_path / "idx"))
        hits = ts2.search("marker probe text", limit=10)
        assert len(hits) == 3, "missing marker must NOT wipe an existing non-empty index"

    def test_mismatched_marker_still_wipes(self, tmp_path):
        from src.services.keyword_search import TantivySearch, INDEX_SCHEMA_VERSION
        ts = self._make_index_with_docs(tmp_path, n=3)
        del ts
        marker = tmp_path / "idx" / ".umberto_schema_version"
        marker.write_text("1", encoding="utf-8")  # old schema version
        ts2 = TantivySearch(index_dir=str(tmp_path / "idx"))
        hits = ts2.search("marker probe text", limit=10)
        assert len(hits) == 0, "a mismatched (older) marker must still trigger the wipe"
        assert int(marker.read_text(encoding="utf-8").strip()) == INDEX_SCHEMA_VERSION
