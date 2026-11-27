"""R9 (CLI): cmd_index must only resume when the user passed --resume AND
the checkpoint's recorded input_dir matches args.input_dir. Fresh runs never
silently adopt a stale checkpoint's file list.
"""
import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import src.cli.commands as cmd_mod
from src.models.checkpoint import IndexingCheckpoint


def _args(**kw):
    base = dict(
        input_dir="/x",
        resume=False,
        clear_checkpoints=False,
        commit_every=10,
        commit_every_seconds=60,
        sync_tantivy=True,
        verbose=False,
        collection="umberto",
        new_only=False,
        prune=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _ckpt(input_dir, files, idx=0):
    return IndexingCheckpoint(
        run_id="r1",
        status="in_progress",
        input_dir=input_dir,
        files_to_index=list(files),
        current_file_index=idx,
    )


def _patch(monkeypatch, scanned_files, ckpt):
    monkeypatch.setattr(cmd_mod, "get_supported_files", lambda d: list(scanned_files))
    svc = MagicMock()
    svc.load_checkpoint.return_value = ckpt
    svc._get_indexed_files.return_value = set()
    svc.index_documents_durable.return_value = SimpleNamespace(
        total_files=2, successful_files=2, failed_files=0,
        errors=[], success=True,
    )
    monkeypatch.setattr(cmd_mod, "UnifiedIndexService", lambda config: svc)
    return svc


class TestCmdIndexResume:
    def test_resume_flag_with_matching_dir(self, monkeypatch):
        files = ["/x/a.txt", "/x/b.txt", "/x/c.txt"]
        svc = _patch(monkeypatch, files, _ckpt("/x", files, idx=1))
        rc = cmd_mod.cmd_index(_args(resume=True))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs["file_paths"] == ["/x/b.txt", "/x/c.txt"]
        assert call.kwargs["input_dir"] == "/x"

    def test_no_resume_flag_starts_fresh(self, monkeypatch):
        files = ["/x/a.txt", "/x/b.txt", "/x/c.txt"]
        svc = _patch(monkeypatch, files, _ckpt("/x", files, idx=1))
        rc = cmd_mod.cmd_index(_args(resume=False))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs["file_paths"] == files  # scanned list, not checkpoint list
        assert call.kwargs["input_dir"] == "/x"

    def test_mismatched_dir_starts_fresh(self, monkeypatch):
        files = ["/x/a.txt", "/x/b.txt"]
        svc = _patch(monkeypatch, files, _ckpt("/other", ["/other/z.txt"], idx=0))
        rc = cmd_mod.cmd_index(_args(resume=True))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs["file_paths"] == files

    def test_no_checkpoint_starts_fresh(self, monkeypatch):
        files = ["/x/a.txt"]
        svc = _patch(monkeypatch, files, None)
        rc = cmd_mod.cmd_index(_args(resume=True))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs["file_paths"] == files
        assert call.kwargs["input_dir"] == "/x"


class TestCmdIndexNewOnlySkipsResume:
    """--new_only + --resume: the new-or-changed list (sidecar-derived)
    already contains everything missing, so a stale in-progress
    checkpoint must NOT replace it with its old full file list."""

    def test_new_only_wins_over_stale_checkpoint(self, monkeypatch):
        files = ["/x/a.txt", "/x/b.txt", "/x/c.txt"]
        svc = _patch(monkeypatch, files, _ckpt("/x", files, idx=1))
        svc.get_new_or_changed_files.return_value = ["/x/new.txt"]
        rc = cmd_mod.cmd_index(_args(resume=True, new_only=True))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs["file_paths"] == ["/x/new.txt"]
        assert call.kwargs.get("resume") is False

    def test_full_run_resume_still_forwards_resume_true(self, monkeypatch):
        files = ["/x/a.txt", "/x/b.txt"]
        svc = _patch(monkeypatch, files, _ckpt("/x", files, idx=0))
        rc = cmd_mod.cmd_index(_args(resume=True, new_only=False))
        call = svc.index_documents_durable.call_args
        assert rc == 0
        assert call.kwargs.get("resume") is True
