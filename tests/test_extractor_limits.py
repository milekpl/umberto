"""R21: single source of truth for supported extensions + file-size cap."""

import src.services.document_extractor as de_module


class TestSupportedExtensionsSingleSource:
    def test_constant_matches_format_classes(self):
        assert de_module.SUPPORTED_EXTENSIONS == frozenset(
            de_module.DocumentExtractor.SUPPORTED_FORMAT_CLASSES.keys()
        )

    def test_cli_scanner_uses_shared_constant(self, tmp_path):
        # .xhtml is supported by the extractor but was missed by the CLI's
        # private extension list (CODE_REVIEW: duplicated drift-prone sets).
        f = tmp_path / "page.xhtml"
        f.write_text("<html><body>hi</body></html>")
        from src.cli import commands

        found = commands.get_supported_files(str(tmp_path))
        assert any(p.endswith("page.xhtml") for p in found)


class TestFileSizeCap:
    def _extract_with_cap(self, cap: int, tmp_path, name: str, content: str):
        orig = de_module.MAX_FILE_SIZE_BYTES
        de_module.MAX_FILE_SIZE_BYTES = cap
        try:
            f = tmp_path / name
            f.write_text(content)
            return de_module.DocumentExtractor().extract(str(f))
        finally:
            de_module.MAX_FILE_SIZE_BYTES = orig

    def test_oversized_file_rejected(self, tmp_path):
        result = self._extract_with_cap(1024, tmp_path, "big.txt", "x" * 2048)
        assert result.success is False
        assert "too large" in (result.error or "").lower()

    def test_small_file_still_extracts(self, tmp_path):
        result = self._extract_with_cap(1024, tmp_path, "small.txt", "hello")
        assert result.success is True
        assert result.text == "hello"
