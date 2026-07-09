"""Scanner for peer-review corpus with directory-per-article layout.

Structure::

    <corpus-dir>/
        article_id_1/
            metadata.json
            sub-articles/
                article_id_1.r1.txt
                article_id_1.r2.txt
        article_id_2/
            metadata.json
            sub-articles/
                ...
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

from src.models.metadata import ArticleMetadata, parse_metadata_json

logger = logging.getLogger(__name__)

# Supported text extensions under sub-articles/
TEXT_EXTENSIONS = {".txt", ".md"}


@dataclass
class CorpusArticle:
    """One article directory in the corpus."""

    article_id: str
    dir_path: Path
    metadata: ArticleMetadata
    sub_article_paths: List[Path] = field(default_factory=list)


def iter_article_dirs(corpus_dir: str) -> Iterator[CorpusArticle]:
    """Yield CorpusArticle for every directory containing a metadata.json."""
    root = Path(corpus_dir)
    if not root.is_dir():
        raise ValueError(f"Corpus directory does not exist: {corpus_dir}")

    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        meta_file = child / "metadata.json"
        if not meta_file.exists():
            continue

        article_id = child.name
        meta = parse_metadata_json(meta_file)

        # Collect sub-article text files
        sub_dir = child / "sub-articles"
        sub_paths: List[Path] = []
        if sub_dir.is_dir():
            for f in sorted(sub_dir.iterdir()):
                if f.suffix.lower() in TEXT_EXTENSIONS:
                    sub_paths.append(f)

        if not sub_paths:
            # No text files to index; still yield so the caller can decide
            # (e.g. skip, or log a warning)
            pass

        yield CorpusArticle(
            article_id=article_id,
            dir_path=child,
            metadata=meta,
            sub_article_paths=sub_paths,
        )


def count_articles(corpus_dir: str) -> int:
    """Quick count of article directories (no metadata parsing)."""
    root = Path(corpus_dir)
    if not root.is_dir():
        return 0
    return sum(
        1 for child in root.iterdir()
        if child.is_dir() and (child / "metadata.json").exists()
    )
