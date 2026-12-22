"""MetadataResolver: resolves declared per-collection metadata fields into
a flat payload dict at index time.

Sources:
  payload         — passthrough (value already in article_metadata)
  file_mtime_year — year of the file's mtime
  sidecar         — JSON sidecar located via sidecar_pattern
                    ({path} = full path, {stem} = bare filename w/o ext,
                    {parent} = directory). A sidecar placed NEXT TO the
                    file is "{parent}/{stem}.json".

Precedence: explicit article_metadata wins; the resolver only fills keys
that are absent/None. Malformed/missing sidecars are ignored.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

from src.models.collection import MetadataField
from src.services.metadata_resolver import (
    render_sidecar_path,
    resolve_document_metadata,
)


class TestRenderSidecarPath:
    @pytest.mark.skipif(
        sys.platform != "win32",
        reason="Windows path normalization (os.path.normpath + backslash paths)",
    )
    def test_placeholders(self):
        fp = r"C:\lib\papers\smith 2020.pdf"
        assert render_sidecar_path("{path}.json", fp) == fp + ".json"
        # {stem} is the bare filename without extension.
        assert render_sidecar_path("{stem}.json", fp) == "smith 2020.json"
        # Sidecar next to the file.
        assert render_sidecar_path("{parent}/{stem}.json", fp) == r"C:\lib\papers\smith 2020.json"
        # Subdirectory layout.
        assert render_sidecar_path("{parent}/sidecars/{stem}.json", fp) == r"C:\lib\papers\sidecars\smith 2020.json"
        assert render_sidecar_path("{parent}/meta.json", fp) == r"C:\lib\papers\meta.json"

    def test_no_placeholders(self):
        assert render_sidecar_path("fixed.json", r"a\b.txt") == "fixed.json"


def _doc_with_sidecar(tmp_path, body):
    doc = tmp_path / "doc.doc"
    doc.write_text("hi")
    side = tmp_path / "doc.json"
    side.write_text(body, encoding="utf-8")
    return doc


class TestResolve:
    def test_no_schema_returns_article_metadata_copy(self):
        am = {"doi": "10.1/x"}
        out = resolve_document_metadata("a.pdf", [], article_metadata=am)
        assert out == {"doi": "10.1/x"}

    def test_payload_source_is_pure_passthrough(self):
        f = MetadataField(key="journal", source="payload")
        out = resolve_document_metadata("a.pdf", [f])
        assert "journal" not in out
        out2 = resolve_document_metadata("a.pdf", [f], article_metadata={"journal": "Nature"})
        assert out2["journal"] == "Nature"

    def test_file_mtime_year(self, tmp_path):
        p = tmp_path / "doc.doc"
        p.write_text("hi")
        ts = datetime(2011, 7, 3).timestamp()
        os.utime(p, (ts, ts))
        f = MetadataField(key="year", type="integer", source="file_mtime_year")
        out = resolve_document_metadata(str(p), [f])
        assert out["year"] == 2011

    def test_file_mtime_year_missing_file_skipped(self, tmp_path):
        f = MetadataField(key="year", source="file_mtime_year")
        out = resolve_document_metadata(str(tmp_path / "nope.doc"), [f])
        assert "year" not in out

    def test_explicit_metadata_wins_over_resolved(self, tmp_path):
        p = tmp_path / "doc.doc"
        p.write_text("hi")
        ts = datetime(2011, 7, 3).timestamp()
        os.utime(p, (ts, ts))
        f = MetadataField(key="year", source="file_mtime_year")
        out = resolve_document_metadata(str(p), [f], article_metadata={"year": 1999})
        assert out["year"] == 1999

    def test_sidecar_json_next_to_file(self, tmp_path):
        doc = _doc_with_sidecar(tmp_path, '{"author": "Ada", "year": 1985}')
        f1 = MetadataField(key="author", source="sidecar")
        f2 = MetadataField(key="year", type="integer", source="sidecar")
        out = resolve_document_metadata(
            str(doc), [f1, f2], sidecar_pattern="{parent}/{stem}.json"
        )
        assert out["author"] == "Ada"
        assert out["year"] == 1985

    def test_sidecar_source_key_override(self, tmp_path):
        doc = _doc_with_sidecar(tmp_path, '{"published": 2004}')
        f = MetadataField(key="year", type="integer", source="sidecar", source_key="published")
        out = resolve_document_metadata(str(doc), [f], sidecar_pattern="{parent}/{stem}.json")
        assert out["year"] == 2004

    def test_sidecar_missing_ignored(self, tmp_path):
        doc = tmp_path / "doc.doc"
        doc.write_text("hi")
        f = MetadataField(key="author", source="sidecar")
        out = resolve_document_metadata(str(doc), [f], sidecar_pattern="{parent}/{stem}.json")
        assert "author" not in out

    def test_sidecar_malformed_ignored(self, tmp_path):
        doc = _doc_with_sidecar(tmp_path, "{not json")
        f = MetadataField(key="author", source="sidecar")
        out = resolve_document_metadata(str(doc), [f], sidecar_pattern="{parent}/{stem}.json")
        assert "author" not in out

    def test_sidecar_not_a_dict_ignored(self, tmp_path):
        doc = _doc_with_sidecar(tmp_path, "[1, 2, 3]")
        f = MetadataField(key="author", source="sidecar")
        out = resolve_document_metadata(str(doc), [f], sidecar_pattern="{parent}/{stem}.json")
        assert "author" not in out

    def test_empty_sidecar_pattern_disables_sidecar_source(self, tmp_path):
        doc = _doc_with_sidecar(tmp_path, '{"author": "Ada"}')
        f = MetadataField(key="author", source="sidecar")
        out = resolve_document_metadata(str(doc), [f], sidecar_pattern="")
        assert "author" not in out
