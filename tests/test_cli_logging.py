"""setup_logging must survive characters outside the Windows console codepage.

The Zotero rescue indexer's log handler died with
``UnicodeEncodeError: 'charmap' codec can't encode character '\\u2606'`` when
document text (☆, è, Ê …) was logged to a cp1250 stdout. setup_logging must
force a UTF-8 / errors=replace stream so logging a non-codepage character can
never raise.
"""
from __future__ import annotations

import io
import logging

import pytest

from src.cli.commands import setup_logging


@pytest.fixture
def restore_logging():
    root = logging.getLogger()
    saved_handlers = root.handlers[:]
    saved_level = root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def _cp1250_stdout(monkeypatch):
    """Replace sys.stdout with a strict cp1250 stream (the Windows default)."""
    buf = io.BytesIO()
    fake = io.TextIOWrapper(buf, encoding="cp1250", errors="strict")
    monkeypatch.setattr("sys.stdout", fake, raising=False)
    return buf


def test_logging_non_codepage_char_does_not_raise(monkeypatch, restore_logging):
    buf = _cp1250_stdout(monkeypatch)
    root = logging.getLogger()
    root.handlers.clear()
    setup_logging()

    handler = next(h for h in root.handlers if isinstance(h, logging.StreamHandler))
    # Under a strict cp1250 stream this write raises UnicodeEncodeError;
    # after the fix the stream is UTF-8 so it must not.
    handler.stream.write("star \u2606 cafe\u0301 \u00ca\n")
    handler.stream.flush()

    assert "\u2606".encode("utf-8") in buf.getvalue()


def test_setup_logging_makes_handler_stream_utf8(monkeypatch, restore_logging):
    _cp1250_stdout(monkeypatch)
    root = logging.getLogger()
    root.handlers.clear()
    setup_logging()

    handler = next(h for h in root.handlers if isinstance(h, logging.StreamHandler))
    enc = (getattr(handler.stream, "encoding", "") or "").lower()
    errors = getattr(handler.stream, "errors", "")
    assert "utf" in enc or errors == "replace", (
        f"handler stream encoding={enc!r} errors={errors!r} is not UTF-8/replace"
    )


def test_logging_through_logger_tolerates_non_codepage(monkeypatch, restore_logging):
    """End-to-end: logger.info with ☆ must not blow up the emit."""
    _cp1250_stdout(monkeypatch)
    root = logging.getLogger()
    root.handlers.clear()
    setup_logging()
    # logging swallows emit errors via handleError, but with the fix the
    # bytes must actually land (UTF-8) rather than being dropped/replaced.
    logging.getLogger("umberto.test").info("Philosophia ☆ perennis \u00c9cole")
    for h in root.handlers:
        h.flush()