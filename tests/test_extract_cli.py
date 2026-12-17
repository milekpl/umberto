"""Tests for `umberto extract` — document → plain text with OCR fallback.

Covers the wiring (parser + func default), the text-layer path, the OCR
fallback decision (error candidate / empty-scan auto-OCR / --force-ocr /
--no-ocr), output defaulting and --json shape.
"""

import argparse
import json

import pytest

from src.cli.extract_commands import cmd_extract, create_extract_parsers
from src.services.ocr_service import OcrResult


def _args(**kw):
    base = dict(
        file=None, output=None, force_ocr=False, no_ocr=False,
        dpi=200, max_pages=600, json=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


class _FakeExtracted:
    def __init__(self, text="", success=True, error=None, metadata=None):
        self.text = text
        self.success = success
        self.error = error
        self.metadata = metadata or {}


def _patch_extractor(monkeypatch, result):
    calls = []

    class FakeExtractor:
        def extract(self, path):
            calls.append(path)
            return result

    monkeypatch.setattr(
        "src.services.document_extractor.DocumentExtractor", FakeExtractor
    )
    return calls


def _patch_ocr(monkeypatch, ocr_result):
    from src.services.ocr_service import OcrService as RealOcr

    calls = []

    class FakeOcr:
        is_ocr_candidate = staticmethod(RealOcr.is_ocr_candidate)
        enabled = True

        def __init__(self, dpi=200, max_pages=600, **kw):
            calls.append({"dpi": dpi, "max_pages": max_pages})

        def ocr_file(self, path):
            calls.append(path)
            return ocr_result

    monkeypatch.setattr("src.services.ocr_service.OcrService", FakeOcr)
    return calls


_OCR_OK = OcrResult(
    text="OCR TEXT",
    pages_ocr=3,
    success=True,
    metadata={"ocr": True, "ocr_pages": 3, "ocr_dpi": 200, "format": "pdf"},
)


class TestExtractCli:
    def test_text_layer_writes_default_output(self, tmp_path, monkeypatch):
        src = tmp_path / "book.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(monkeypatch, _FakeExtracted(text="Hello world. " * 20))
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src)))

        assert rc == 0
        out = tmp_path / "book.txt"
        assert out.exists(), "default output must be <stem>.txt next to input"
        assert out.read_text(encoding="utf-8").startswith("Hello world.")
        assert ocr_calls == [], "text-layer success must not invoke OCR"

    def test_no_text_layer_error_triggers_ocr(self, tmp_path, monkeypatch):
        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(
            monkeypatch,
            _FakeExtracted(success=False, error="Extraction failed: no text layer detected"),
        )
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src)))

        assert rc == 0
        assert (tmp_path / "scan.txt").read_text(encoding="utf-8") == "OCR TEXT"
        assert len(ocr_calls) == 2 and ocr_calls[0]["dpi"] == 200

    def test_empty_success_scan_auto_ocrs(self, tmp_path, monkeypatch):
        # Scanned PDF whose extractor "succeeds" with blank text — the same
        # case the indexing worker's force-OCR fallback covers.
        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(monkeypatch, _FakeExtracted(text="", success=True))
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src)))

        assert rc == 0
        assert (tmp_path / "scan.txt").read_text(encoding="utf-8") == "OCR TEXT"
        assert len(ocr_calls) == 2

    def test_force_ocr_skips_text_layer(self, tmp_path, monkeypatch):
        src = tmp_path / "book.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(monkeypatch, _FakeExtracted(text="Good text layer. " * 20))
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src), force_ocr=True))

        assert rc == 0
        assert len(ocr_calls) == 2
        assert (tmp_path / "book.txt").read_text(encoding="utf-8") == "OCR TEXT"

    def test_no_ocr_blocks_fallback_and_fails(self, tmp_path, monkeypatch):
        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(
            monkeypatch,
            _FakeExtracted(success=False, error="no text layer"),
        )
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src), no_ocr=True))

        assert rc == 1
        assert ocr_calls == []
        assert not (tmp_path / "scan.txt").exists()

    def test_hard_failure_without_ocr_candidate_rc1(self, tmp_path, monkeypatch):
        src = tmp_path / "broken.pdf"
        src.write_bytes(b"not a pdf")
        _patch_extractor(
            monkeypatch,
            _FakeExtracted(success=False, error="Invalid PDF header (corrupt file)"),
        )
        ocr_calls = _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src)))

        assert rc == 1
        assert ocr_calls == [], "corrupt files must not be OCR'd"

    def test_missing_file_rc1(self, tmp_path, monkeypatch):
        _patch_extractor(monkeypatch, _FakeExtracted())
        rc = cmd_extract(_args(file=str(tmp_path / "nope.pdf")))
        assert rc == 1

    def test_output_override_and_json(self, tmp_path, monkeypatch, capsys):
        src = tmp_path / "book.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(monkeypatch, _FakeExtracted(text="Body text. " * 20))
        _patch_ocr(monkeypatch, _OCR_OK)
        out = tmp_path / "sub" / "custom.txt"

        rc = cmd_extract(_args(file=str(src), output=str(out), json=True))

        assert rc == 0
        assert out.exists()
        payload = json.loads(capsys.readouterr().out)
        assert payload["success"] is True
        assert payload["method"] == "text"
        assert payload["chars"] > 0
        assert payload["output"] == str(out)

    def test_json_shape_for_ocr(self, tmp_path, monkeypatch, capsys):
        src = tmp_path / "scan.pdf"
        src.write_bytes(b"%PDF- fake")
        _patch_extractor(monkeypatch, _FakeExtracted(text="x"))
        _patch_ocr(monkeypatch, _OCR_OK)

        rc = cmd_extract(_args(file=str(src), json=True))

        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["method"] == "ocr"
        assert payload["ocr_pages"] == 3

    def test_parser_wiring(self):
        parser = argparse.ArgumentParser()
        create_extract_parsers(parser.add_subparsers(dest="command"))
        args = parser.parse_args(["extract", "x.pdf", "--dpi", "150"])
        assert args.func is cmd_extract
        assert args.dpi == 150
        assert args.file == "x.pdf"

    def test_parser_rejects_conflicting_ocr_flags(self):
        parser = argparse.ArgumentParser()
        create_extract_parsers(parser.add_subparsers(dest="command"))
        with pytest.raises(SystemExit):
            parser.parse_args(["extract", "x.pdf", "--force-ocr", "--no-ocr"])