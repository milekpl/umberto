"""Tests for DjvuExtractor (djvu-rs backend, cross-platform)."""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.services.document_extractor import DjvuExtractor

# Machine-local real-DJVU fixture (not committed). Set UMBERTO_TEST_DJVU to a
# real .djvu path to enable the end-to-end test; skipped when unset/absent.
REAL_DJVU = Path(os.environ.get("UMBERTO_TEST_DJVU") or "<not-set>")


class _FakePage:
    def __init__(self, text):
        self._text = text

    def text(self):
        return self._text


class _FakeDoc:
    def __init__(self, pages):
        self._pages = pages

    def page_count(self):
        return len(self._pages)

    def page(self, i):
        return self._pages[i]


def _fake_djvu_rs(doc=None, open_error=None):
    mod = MagicMock()
    if open_error is not None:
        mod.Document.open.side_effect = open_error
    else:
        mod.Document.open.return_value = doc
    return mod


class TestDjvuExtraction:
    def test_extracts_text_from_all_pages(self):
        doc = _FakeDoc(
            [_FakePage("Chapter one."), _FakePage("Chapter two."), _FakePage("   ")]
        )
        ex = DjvuExtractor()
        with patch.dict(sys.modules, {"djvu_rs": _fake_djvu_rs(doc)}):
            result = ex.extract("book.djvu")
        assert result.success is True
        assert "Chapter one." in result.text
        assert "Chapter two." in result.text
        assert result.metadata["format"] == "djvu"
        assert result.metadata["pages"] == 3

    def test_missing_library_fails_gracefully(self):
        ex = DjvuExtractor()
        with patch.dict(sys.modules, {"djvu_rs": None}):
            result = ex.extract("book.djvu")
        assert result.success is False
        assert "djvu-rs" in result.error

    def test_corrupt_file_fails_with_error(self):
        mod = _fake_djvu_rs(open_error=RuntimeError("cannot find document handler"))
        ex = DjvuExtractor()
        with patch.dict(sys.modules, {"djvu_rs": mod}):
            result = ex.extract("bad.djvu")
        assert result.success is False
        assert "cannot find document handler" in result.error

    def test_no_text_layer_reports_ocr_required(self):
        doc = _FakeDoc([_FakePage(""), _FakePage("   ")])
        ex = DjvuExtractor()
        with patch.dict(sys.modules, {"djvu_rs": _fake_djvu_rs(doc)}):
            result = ex.extract("scan.djvu")
        assert result.success is False
        assert "text layer" in result.error


@pytest.mark.skipif(
    not REAL_DJVU.exists(), reason="real DJVU fixture not present on this machine"
)
class TestRealDjvu:
    def test_real_file_extracts(self):
        ex = DjvuExtractor()
        result = ex.extract(str(REAL_DJVU))
        assert result.success is True, result.error
        assert result.metadata["pages"] >= 900
        assert result.metadata["char_count"] > 1_000_000
        assert "Artificial Intelligence" in result.text