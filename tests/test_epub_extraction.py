"""EPUB extraction: the extractor must return text, not a NameError.

Regression test: EPUBExtractor.extract() referenced `ebooklib.ITEM_DOCUMENT`
while only importing `from ebooklib import epub` — the unbound name raised
NameError inside the item loop, which the broad except turned into
success=False ("name 'ebooklib' is not defined"). 33 real EPUBs in the
Zotero library failed this way.
"""

import zipfile

from src.services.document_extractor import EPUBExtractor

_MARKER = "EPUB CONTENT MARKER 12345"

_CONTAINER_XML = """<?xml version="1.0"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles>
    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>
  </rootfiles>
</container>
"""

_OPF_XML = """<?xml version="1.0"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:test-epub-1</dc:identifier>
    <dc:title>Test EPUB Title</dc:title>
    <dc:language>en</dc:language>
  </metadata>
  <manifest>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="ch2" href="ch2.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
    <itemref idref="ch2"/>
  </spine>
</package>
"""

_CH1_XHTML = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch1</title></head>'
    f"<body><p>{_MARKER} first chapter</p></body></html>"
)
_CH2_XHTML = (
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Ch2</title></head>'
    "<body><p>second chapter text</p></body></html>"
)


def _make_epub(path) -> str:
    """Build a minimal but spec-shaped EPUB (mimetype stored first)."""
    with zipfile.ZipFile(path, "w") as z:
        zi = zipfile.ZipInfo("mimetype")
        zi.compress_type = zipfile.ZIP_STORED
        z.writestr(zi, "application/epub+zip")
        z.writestr("META-INF/container.xml", _CONTAINER_XML)
        z.writestr("OEBPS/content.opf", _OPF_XML)
        z.writestr("OEBPS/ch1.xhtml", _CH1_XHTML)
        z.writestr("OEBPS/ch2.xhtml", _CH2_XHTML)
    return str(path)


class TestEPUBExtraction:
    def test_extract_returns_text(self, tmp_path):
        epub_path = _make_epub(tmp_path / "book.epub")
        doc = EPUBExtractor().extract(epub_path)
        assert doc.success, f"extraction failed: {doc.error}"
        assert _MARKER in doc.text
        assert "second chapter text" in doc.text

    def test_extract_reads_dc_title(self, tmp_path):
        epub_path = _make_epub(tmp_path / "book.epub")
        doc = EPUBExtractor().extract(epub_path)
        assert doc.title == "Test EPUB Title"

    def test_missing_file_does_not_crash(self, tmp_path):
        doc = EPUBExtractor().extract(str(tmp_path / "nope.epub"))
        assert doc.success is False