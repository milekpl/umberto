"""Tests for metadata parsing and corpus scanning."""
import json
import os
import tempfile
from pathlib import Path

import pytest

from src.models.metadata import ArticleMetadata, parse_metadata_json
from src.corpus.scanner import CorpusArticle, iter_article_dirs, count_articles


# ── fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def sample_metadata() -> dict:
    return {
        "doi": "https://doi.org/10.3390/admsci5030125",
        "retracted": False,
        "title": "Conflicting Incentives Risk Analysis: A Case Study of the Normative Peer Review Process",
        "url": "https://www.mdpi.com/2076-3387/5/3/125",
        "has_reviews": True,
        "journal": {
            "volume": 5,
            "abbrev": "admsci",
            "issue": 3,
            "title": "Administrative Sciences"
        },
        "doi_registered": True,
        "authors": ["Wangen, Gaute"],
        "keywords": [
            "conflicting incentives risk analysis",
            "human factor",
            "risk management",
            "peer review"
        ],
        "publication_date": {"month": 9, "year": 2015},
        "fulltext_pdf_url": "https://www.mdpi.com/2076-3387/5/3/125/pdf?version=1436451551",
        "fulltext_html_url": "https://www.mdpi.com/2076-3387/5/3/125/htm",
        "fulltext_xml_url": "https://www.mdpi.com/2076-3387/5/3/125/xml",
    }


@pytest.fixture
def corpus_dir(tmp_path, sample_metadata) -> Path:
    """Create a mini corpus with 3 articles."""
    articles = {
        "a11110186": {
            "metadata": sample_metadata,
            "reviews": ["Reviewer 1 says this is good.", "Reviewer 2 disagrees."],
        },
        "a11110187": {
            "metadata": {
                "doi": "10.3390/s22124429",
                "title": "Deep Learning for Sensor Networks",
                "journal": {"abbrev": "sensors", "title": "Sensors"},
                "authors": ["Smith, J", "Brown, A"],
                "keywords": ["deep learning", "sensor networks"],
                "publication_date": {"year": 2023, "month": 6},
            },
            "reviews": ["Interesting approach but lacks baselines."],
        },
        "a11110188": {
            "metadata": {},  # Minimal metadata
            "reviews": [],
        },
    }

    root = tmp_path / "corpus"
    for article_id, data in articles.items():
        art_dir = root / article_id
        art_dir.mkdir(parents=True)
        # Write metadata.json
        with open(art_dir / "metadata.json", "w") as f:
            json.dump(data["metadata"], f)
        # Write sub-articles
        if data["reviews"]:
            sub_dir = art_dir / "sub-articles"
            sub_dir.mkdir()
            for i, txt in enumerate(data["reviews"], 1):
                (sub_dir / f"{article_id}.r{i}.txt").write_text(txt, encoding="utf-8")

    return root


# ── ArticleMetadata tests ─────────────────────────────────────────────

class TestParseMetadataJson:
    def test_parse_full_metadata(self, sample_metadata):
        """Parse a complete metadata.json with all fields."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(sample_metadata, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert meta.doi == "https://doi.org/10.3390/admsci5030125"
            assert meta.title == "Conflicting Incentives Risk Analysis: A Case Study of the Normative Peer Review Process"
            assert meta.journal == "Administrative Sciences"
            assert meta.journal_abbrev == "admsci"
            assert meta.authors == ["Wangen, Gaute"]
            assert "peer review" in meta.keywords
            assert meta.publication_year == 2015
            assert meta.publication_month == 9
            assert meta.retracted is False
            assert meta.has_reviews is True
            assert "pdf?version=" in meta.fulltext_pdf_url
        finally:
            os.unlink(path)

    def test_parse_minimal_metadata(self):
        """Parse metadata with only a DOI."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"doi": "10.1234/test"}, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert meta.doi == "10.1234/test"
            assert meta.title == ""
            assert meta.authors == []
            assert meta.publication_year is None
        finally:
            os.unlink(path)

    def test_parse_missing_file(self):
        """Missing file returns empty ArticleMetadata."""
        meta = parse_metadata_json(Path("/nonexistent/metadata.json"))
        assert meta.doi == ""
        assert meta.title == ""

    def test_parse_empty_json(self):
        """Empty JSON object returns defaults."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("{}")
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert meta.doi == ""
            assert meta.journal == ""
            assert meta.authors == []
            assert meta.keywords == []
        finally:
            os.unlink(path)

    def test_to_payload_dict(self, sample_metadata):
        """to_payload_dict returns top-level keys suitable for Qdrant."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(sample_metadata, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            payload = meta.to_payload_dict()
            assert payload["doi"] == meta.doi
            assert payload["authors"] == ["Wangen, Gaute"]
            assert payload["journal_abbrev"] == "admsci"
            assert payload["publication_year"] == 2015
            assert payload["retracted"] is False
            # All keys are flat (no nesting)
            assert "article_title" in payload
            assert "doi" in payload
            assert "journal" in payload
        finally:
            os.unlink(path)

    def test_journal_not_dict(self):
        """Handle journal field that is not a dict."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"journal": "Some Journal String"}, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert meta.journal == ""
            assert meta.journal_abbrev == ""
        finally:
            os.unlink(path)

    def test_authors_as_string(self):
        """Handle authors field that is a comma-separated string."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"authors": "Smith, J, Brown, A"}, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert len(meta.authors) == 4
            assert "Smith" in meta.authors
            assert "Brown" in meta.authors
        finally:
            os.unlink(path)

    def test_keywords_as_string(self):
        """Handle keywords field that is a comma-separated string."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"keywords": "ml, ai, nlp"}, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert "ml" in meta.keywords
            assert "nlp" in meta.keywords
        finally:
            os.unlink(path)

    def test_publication_date_none(self):
        """Handle null publication_date."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump({"publication_date": None}, f)
            path = Path(f.name)
        try:
            meta = parse_metadata_json(path)
            assert meta.publication_year is None
            assert meta.publication_month is None
        finally:
            os.unlink(path)


# ── Corpus scanner tests ─────────────────────────────────────────────

class TestIterArticleDirs:
    def test_iter_articles(self, corpus_dir):
        """iter_article_dirs yields all articles with metadata."""
        articles = list(iter_article_dirs(str(corpus_dir)))
        assert len(articles) == 3

        # Find a11110186
        art = next(a for a in articles if a.article_id == "a11110186")
        assert art.metadata.doi == "https://doi.org/10.3390/admsci5030125"
        assert len(art.sub_article_paths) == 2

        # a11110187 has 1 review
        art2 = next(a for a in articles if a.article_id == "a11110187")
        assert len(art2.sub_article_paths) == 1
        assert art2.sub_article_paths[0].name == "a11110187.r1.txt"

        # a11110188 has no reviews (empty sub-articles)
        art3 = next(a for a in articles if a.article_id == "a11110188")
        assert len(art3.sub_article_paths) == 0

    def test_iter_empty_dir(self, tmp_path):
        """Empty directory with no article dirs yields nothing."""
        d = tmp_path / "empty"
        d.mkdir()
        articles = list(iter_article_dirs(str(d)))
        assert len(articles) == 0

    def test_skip_non_metadata_dirs(self, tmp_path):
        """Directories without metadata.json are skipped."""
        d = tmp_path / "nosuch"
        d.mkdir()
        articles = list(iter_article_dirs(str(tmp_path)))
        # tmp_path itself has no metadata.json
        assert len(articles) == 0

    def test_count_articles(self, corpus_dir):
        """count_articles returns correct count without parsing metadata."""
        assert count_articles(str(corpus_dir)) == 3

    def test_count_empty(self, tmp_path):
        assert count_articles(str(tmp_path / "bogus")) == 0


# ── CorpusArticle data integrity ─────────────────────────────────────

class TestCorpusArticle:
    def test_fields(self):
        """CorpusArticle stores all fields."""
        art = CorpusArticle(
            article_id="test_123",
            dir_path=Path("/tmp/corpus/test_123"),
            metadata=ArticleMetadata(doi="10.1234/test"),
            sub_article_paths=[Path("/tmp/corpus/test_123/review.txt")],
        )
        assert art.article_id == "test_123"
        assert art.metadata.doi == "10.1234/test"
        assert len(art.sub_article_paths) == 1
