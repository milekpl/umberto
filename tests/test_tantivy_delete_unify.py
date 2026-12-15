"""WP9 — unify Tantivy delete paths (batched OR-query).

`add_documents` already deletes stale docs with batched OR-queries
(`_DELETE_QUERY_CHUNK`); `_delete_by_chunks` still looped
`delete_documents_by_term` per id. These tests pin the deletion
semantics so both paths can share ONE implementation without drift:

- large lists delete across multiple OR-query batches;
- chunk_ids with TQL-special characters survive the quoted OR query;
- empty / missing-id inputs are no-ops, not crashes.
"""

import pytest

pytest.importorskip("tantivy")

from src.services.keyword_search import TantivySearch  # noqa: E402


def _doc(doc_id, chunk_id, text):
    return {
        "uuid": f"u-{chunk_id}",
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "file_path": f"/corpus/{doc_id}.txt",
        "title": "T",
        "text": text,
        "metadata": {},
    }


class TestDeleteByChunksBatched:
    def test_multi_batch_delete_removes_exactly_listed(self, temp_tantivy_dir, monkeypatch):
        """5 docs, batch size forced to 2 → deletes span 3 OR-query groups."""
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        monkeypatch.setattr(ts, "_DELETE_QUERY_CHUNK", 2)
        docs = [
            _doc(f"doc{i}", f"doc{i}_chunk_0", f"uniqueword{i} alpha beta")
            for i in range(5)
        ]
        ts.add_documents(docs)

        deleted = ts._delete_by_chunks(["doc0_chunk_0", "doc1_chunk_0", "doc2_chunk_0", "doc3_chunk_0"])
        assert deleted >= 4

        assert ts.search("uniqueword0", limit=5) == []
        assert ts.search("uniqueword3", limit=5) == []
        kept = ts.search("uniqueword4", limit=5)
        assert len(kept) == 1

    def test_special_chars_in_chunk_id(self, temp_tantivy_dir):
        """chunk_ids containing TQL-special chars must not break the OR query."""
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        weird = 'weird:chunk/01.v2'
        ts.add_documents([_doc("doc_w", weird, "specialchars word one")])

        # Re-index through the batched delete path (same chunk_id) — no crash.
        ts.add_documents([_doc("doc_w", weird, "specialchars word two")])
        results = ts.search("specialchars", limit=5)
        assert len(results) == 1
        assert results[0].text == "specialchars word two"

        # Explicit batched delete of the weird id works too.
        deleted = ts._delete_by_chunks([weird])
        assert deleted > 0
        assert ts.search("specialchars", limit=5) == []

    def test_empty_list_and_missing_ids_are_noops(self, temp_tantivy_dir):
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts.add_documents([_doc("doc_e", "doc_e_chunk_0", "survivor text here")])

        assert ts._delete_by_chunks([]) == 0
        assert ts._delete_by_chunks(["does_not_exist_chunk"]) == 0
        assert len(ts.search("survivor", limit=5)) == 1

    def test_in_memory_fallback_matches(self, temp_tantivy_dir):
        """The non-tantivy fallback must delete the same chunks."""
        ts = TantivySearch(index_dir=str(temp_tantivy_dir))
        ts._use_tantivy = False
        ts.add_documents([
            _doc("doc_m0", "doc_m0_chunk_0", "memory zero text"),
            _doc("doc_m1", "doc_m1_chunk_0", "memory one text"),
        ])
        deleted = ts._delete_by_chunks(["doc_m0_chunk_0"])
        assert deleted == 1
        assert all(d["chunk_id"] != "doc_m0_chunk_0" for d in ts._in_memory_docs)