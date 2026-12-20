"""Tests for the append-only corrupt/unextractable-file log (extraction_errors).

Covers: record/load round-trip, dedupe-keeps-latest, per-collection isolation,
missing collection, malformed-line tolerance, clear, and the never-raise
guarantee (logging must not break indexing).
"""

import pytest

from src.services import extraction_errors as ee


@pytest.fixture
def errdir(tmp_path, monkeypatch):
    """Point the module's log dir at a temp location for isolation."""
    d = tmp_path / "extraction_errors"
    monkeypatch.setattr(ee, "EXTRACTION_ERRORS_DIR", d)
    return d


def test_record_and_load_roundtrip(errdir):
    ee.record_extraction_error("Zotero", "/a/b.pdf", "indexing", "File is empty")
    ee.record_extraction_error("Zotero", "/c/d.pdf", "exception", "boom")
    recs = ee.load_extraction_errors("Zotero")
    assert len(recs) == 2
    assert {r["file_path"] for r in recs} == {"/a/b.pdf", "/c/d.pdf"}
    assert all(r["collection"] == "Zotero" for r in recs)
    assert all("ts" in r and r["error_type"] for r in recs)


def test_dedupe_keeps_latest_per_file(errdir):
    ee.record_extraction_error("Z", "/f.pdf", "indexing", "first")
    ee.record_extraction_error("Z", "/f.pdf", "indexing", "second")
    deduped = ee.load_extraction_errors("Z", dedupe=True)
    assert len(deduped) == 1
    assert deduped[0]["error_message"] == "second"
    raw = ee.load_extraction_errors("Z", dedupe=False)
    assert len(raw) == 2  # append-only history is preserved on disk


def test_per_collection_isolation(errdir):
    ee.record_extraction_error("A", "/x.pdf", "indexing", "e")
    ee.record_extraction_error("B", "/y.pdf", "indexing", "e")
    a = ee.load_extraction_errors("A")
    b = ee.load_extraction_errors("B")
    assert len(a) == 1 and a[0]["file_path"] == "/x.pdf"
    assert len(b) == 1 and b[0]["file_path"] == "/y.pdf"


def test_load_missing_collection_returns_empty(errdir):
    assert ee.load_extraction_errors("nonexistent") == []


def test_malformed_lines_skipped(errdir):
    ee.record_extraction_error("Z", "/ok.pdf", "indexing", "fine")
    p = ee.errors_path("Z")
    with open(p, "a", encoding="utf-8") as f:
        f.write("{not json}\n")
        f.write("\n")  # blank line
    recs = ee.load_extraction_errors("Z")
    assert len(recs) == 1
    assert recs[0]["file_path"] == "/ok.pdf"


def test_clear_removes_log(errdir):
    ee.record_extraction_error("Z", "/f.pdf", "indexing", "e")
    assert ee.load_extraction_errors("Z")
    ee.clear_extraction_errors("Z")
    assert ee.load_extraction_errors("Z") == []


def test_record_never_raises_on_unwritable_dir(tmp_path, monkeypatch):
    """A file standing in for the log dir must not propagate an exception."""
    blocker = tmp_path / "blocker"
    blocker.write_text("x")  # a FILE, so mkdir under it fails with OSError
    monkeypatch.setattr(ee, "EXTRACTION_ERRORS_DIR", blocker / "sub")
    ee.record_extraction_error("Z", "/f.pdf", "indexing", "e")  # must not raise


def test_errors_path_sanitizes_collection(errdir):
    p = ee.errors_path("My Collection/2")
    assert p.name == "My_Collection_2.jsonl"
    assert p.parent == errdir