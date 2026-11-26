"""
R5/R8: CLI search command wiring.

- --mode {hybrid,semantic,keyword} routes to UnifiedIndexService.search(mode=...)
  (--keyword-only is an alias for --mode keyword)
- keyword path must request exactly top_k results: passing
  limit=top_k+offset to TantivySearch.search (which already applies the
  offset internally) returns top_k+offset results (CODE_REVIEW.md 2.x)
"""

import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.cli import search_commands
from src.services.keyword_search import TantivyResult


def _tantivy_hits(n):
    return [
        TantivyResult(
            uuid=f"u{i}", doc_id=f"d{i}", chunk_id=f"d{i}_chunk_0",
            file_path=f"/c/d{i}.txt", title=f"T{i}", text=f"text {i}",
            score=float(n - i), rank=i + 1,
        )
        for i in range(n)
    ]


def _args(**kw):
    base = dict(
        query="q", top_k=5, offset=2, keyword_only=False, mode="hybrid",
        json=False, collection="umberto", filter=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _patch_service(monkeypatch, tantivy_hits=None, service=None):
    svc = service or MagicMock()
    svc.tantivy.search.return_value = tantivy_hits if tantivy_hits is not None else _tantivy_hits(9)
    monkeypatch.setattr(search_commands, "_create_service", lambda *a, **k: svc)
    return svc


def test_keyword_mode_requests_exactly_top_k(monkeypatch, capsys):
    """tantivy.search already applies offset internally; the CLI must pass
    limit=top_k, not limit=top_k+offset (returned too many results)."""
    svc = _patch_service(monkeypatch, tantivy_hits=_tantivy_hits(9))

    rc = search_commands.cmd_search(_args(keyword_only=True, offset=2, top_k=5))

    assert rc == 0
    call = svc.tantivy.search.call_args
    assert call.kwargs["limit"] == 5, f"limit={call.kwargs['limit']}, expected top_k=5"
    assert call.kwargs["offset"] == 2


def test_keyword_mode_returns_top_k_results(monkeypatch, capsys):
    """With offset>0 the output must contain exactly top_k results."""
    svc = _patch_service(monkeypatch, tantivy_hits=_tantivy_hits(9))

    rc = search_commands.cmd_search(_args(keyword_only=True, offset=2, top_k=5))

    assert rc == 0
    out = capsys.readouterr().out
    # 5 result blocks, each starting with "  [N] "
    import re
    blocks = re.findall(r"^  \[\d+\] ", out, flags=re.MULTILINE)
    assert len(blocks) == 5, f"expected 5 result blocks, got {len(blocks)}"


def test_hybrid_mode_passes_mode_to_service(monkeypatch):
    svc = _patch_service(monkeypatch, tantivy_hits=[])
    svc.search.return_value = []

    rc = search_commands.cmd_search(_args(mode="hybrid"))

    assert rc == 0
    assert svc.search.call_args.kwargs["mode"] == "hybrid"


def test_semantic_mode_passes_mode_to_service(monkeypatch):
    svc = _patch_service(monkeypatch, tantivy_hits=[])
    svc.search.return_value = []

    rc = search_commands.cmd_search(_args(mode="semantic"))

    assert rc == 0
    assert svc.search.call_args.kwargs["mode"] == "semantic"


def test_keyword_only_flag_implies_keyword_mode(monkeypatch):
    svc = _patch_service(monkeypatch, tantivy_hits=_tantivy_hits(3))

    rc = search_commands.cmd_search(_args(keyword_only=True, mode="hybrid"))

    assert rc == 0
    svc.search.assert_not_called()
    svc.tantivy.search.assert_called_once()
