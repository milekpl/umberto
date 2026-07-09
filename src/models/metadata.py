"""Metadata models for structured article metadata (DOI, journal, authors, keywords, etc.)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ArticleMetadata:
    """Structured metadata for an academic article / peer review."""

    doi: str = ""
    title: str = ""
    journal: str = ""
    journal_abbrev: str = ""
    authors: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    publication_year: Optional[int] = None
    publication_month: Optional[int] = None
    retracted: bool = False
    url: str = ""
    has_reviews: bool = False
    doi_registered: bool = False
    fulltext_pdf_url: str = ""
    fulltext_html_url: str = ""
    fulltext_xml_url: str = ""
    publisher: str = ""

    def to_payload_dict(self) -> Dict[str, Any]:
        """Flatten to top-level keys suitable for a Qdrant payload."""
        return {
            "doi": self.doi,
            "article_title": self.title,
            "journal": self.journal,
            "journal_abbrev": self.journal_abbrev,
            "authors": self.authors,
            "keywords": self.keywords,
            "publication_year": self.publication_year,
            "publication_month": self.publication_month,
            "retracted": self.retracted,
            "url": self.url,
            "has_reviews": self.has_reviews,
            "doi_registered": self.doi_registered,
            "fulltext_pdf_url": self.fulltext_pdf_url,
            "fulltext_html_url": self.fulltext_html_url,
            "fulltext_xml_url": self.fulltext_xml_url,
            "publisher": self.publisher,
        }


def parse_metadata_json(path: Path) -> ArticleMetadata:
    """Parse a metadata.json file into ArticleMetadata.

    Handles the MDPI peer-review corpus format where metadata.json
    sits alongside a ``sub-articles/`` directory.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        logger.warning("Cannot read %s: %s", path, exc)
        return ArticleMetadata()

    # --- journal ---
    journal = data.get("journal", {}) or {}
    journal_abbrev = ""
    journal_title = ""
    if isinstance(journal, dict):
        journal_abbrev = str(journal.get("abbrev", ""))
        journal_title = str(journal.get("title", ""))

    # --- publication_date ---
    pub_date = data.get("publication_date", {}) or {}
    pub_year = None
    pub_month = None
    if isinstance(pub_date, dict):
        try:
            pub_year = int(pub_date["year"]) if "year" in pub_date else None
        except (ValueError, TypeError):
            pass
        try:
            pub_month = int(pub_date["month"]) if "month" in pub_date else None
        except (ValueError, TypeError):
            pass

    # --- authors ---
    authors = data.get("authors", [])
    if isinstance(authors, str):
        authors = [a.strip() for a in authors.split(",") if a.strip()]
    elif not isinstance(authors, list):
        authors = []

    # --- keywords ---
    keywords = data.get("keywords", [])
    if isinstance(keywords, str):
        keywords = [k.strip() for k in keywords.split(",") if k.strip()]
    elif not isinstance(keywords, list):
        keywords = []

    return ArticleMetadata(
        doi=str(data.get("doi", "")),
        title=str(data.get("title", "")),
        journal=journal_title,
        journal_abbrev=journal_abbrev,
        authors=authors,
        keywords=keywords,
        publication_year=pub_year,
        publication_month=pub_month,
        retracted=bool(data.get("retracted", False)),
        url=str(data.get("url", "")),
        has_reviews=bool(data.get("has_reviews", False)),
        doi_registered=bool(data.get("doi_registered", False)),
        fulltext_pdf_url=str(data.get("fulltext_pdf_url", "")),
        fulltext_html_url=str(data.get("fulltext_html_url", "")),
        fulltext_xml_url=str(data.get("fulltext_xml_url", "")),
    )
