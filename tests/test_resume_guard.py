"""Tests for safe checkpoint resume (CODE_REVIEW.md 2.9, plan R9).

Bugs fixed here:
1. The CLI resume condition was
       if checkpoint and status == "in_progress" and not args.clear_checkpoints:
           if args.resume or not args.clear_checkpoints:   # always True
       so ANY stale in-progress checkpoint silently replaced the file list
       even for a brand-new --input-dir.
2. The checkpoint did not record which input directory it was built for,
   so it was impossible to verify a match.

Resume must require BOTH an explicit --resume flag AND a checkpoint whose
input_dir matches the current --input-dir (after normalization).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.checkpoint import IndexingCheckpoint, IndexingStats, resolve_resume  # noqa: E402


def _cp(status="in_progress", input_dir=None, files=None, index=0):
    return IndexingCheckpoint(
        run_id="r1",
        status=status,
        input_dir=input_dir,
        files_to_index=files or [],
        current_file_index=index,
        stats=IndexingStats(processed_files=index, successful_files=index),
    )


class TestResolveResume:
    def test_no_checkpoint_fresh(self):
        ok, files = resolve_resume(None, resume=True, input_dir="/c")
        assert not ok and files == []

    def test_completed_checkpoint_never_resumes(self):
        ok, _ = resolve_resume(_cp(status="completed"), True, "/c")
        assert not ok

    def test_no_resume_flag_fresh(self):
        ok, _ = resolve_resume(_cp(input_dir="/c", files=["a", "b"]), False, "/c")
        assert not ok

    def test_matching_dir_with_flag_resumes(self):
        ok, files = resolve_resume(
            _cp(input_dir="/c", files=["a", "b", "c"], index=1), True, "/c"
        )
        assert ok and files == ["b", "c"]

    def test_mismatched_dir_fresh(self):
        ok, _ = resolve_resume(
            _cp(input_dir="/other", files=["a", "b"]), True, "/c"
        )
        assert not ok

    def test_dir_normalization_slashes_and_case(self):
        ok, files = resolve_resume(
            _cp(input_dir="/c/sub", files=["a", "b"], index=0), True, "C:\\sub"
        )
        # Different roots must NOT match even if tails look similar.
        assert not ok

    @pytest.mark.skipif(
        sys.platform != "win32",
        reason="Windows extended-length path prefix normalization",
    )
    def test_same_path_different_spelling_matches(self):
        ok, files = resolve_resume(
            _cp(input_dir=r"C:\docs\papers", files=["a.txt", "b.txt"], index=1),
            True,
            r"\\?\C:\docs\papers",
        )
        assert ok and files == ["b.txt"]

    def test_empty_remaining_fresh(self):
        # Checkpoint at the end has nothing to resume.
        ok, files = resolve_resume(
            _cp(input_dir="/c", files=["a"], index=1), True, "/c"
        )
        assert not ok and files == []


class TestCheckpointStoresInputDir:
    def test_input_dir_roundtrips_through_dict(self):
        cp = _cp(input_dir="/c", files=["a"])
        data = cp.to_dict()
        assert data["input_dir"] == "/c"
        cp2 = IndexingCheckpoint.from_dict(data)
        assert cp2.input_dir == "/c"

    def test_from_dict_without_input_dir_defaults_none(self):
        data = _cp(input_dir="/c").to_dict()
        del data["input_dir"]
        cp = IndexingCheckpoint.from_dict(data)
        assert cp.input_dir is None

    def test_legacy_checkpoint_never_auto_resumes(self):
        # A checkpoint from before input_dir existed must not silently
        # replace the file list.
        data = _cp(input_dir="/c", files=["a", "b"]).to_dict()
        del data["input_dir"]
        legacy = IndexingCheckpoint.from_dict(data)
        ok, _ = resolve_resume(legacy, True, "/c")
        assert not ok
