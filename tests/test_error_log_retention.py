"""Retention policy for indexing_errors_*.json dumps.

IMPROVEMENT_REPORT §2/§5.2.5 (log hygiene): the per-run error dumps in
data/logs/ accumulated without bound (498 KB and growing, one file per
failed run). save_error_log() must prune old dumps and keep only the
newest ERROR_LOG_KEEP (20).
"""
import os
import time

from src.services.error_logger import ErrorLogger, ERROR_LOG_KEEP


def test_save_error_log_prunes_old_dumps(tmp_path):
    # 25 stale dumps with staggered mtimes (oldest first).
    for i in range(25):
        p = tmp_path / f"indexing_errors_old_{i:03d}.json"
        p.write_text("{}", encoding="utf-8")
        t = time.time() - (25 - i) * 10
        os.utime(p, (t, t))

    logger = ErrorLogger(log_dir=str(tmp_path), run_id="newrun")
    path = logger.save_error_log()

    remaining = sorted(p.name for p in tmp_path.glob("indexing_errors_*.json"))
    assert os.path.basename(path) == "indexing_errors_newrun.json"
    # Fresh dump + newest 19 stale ones survive; oldest 5 are pruned.
    assert len(remaining) == ERROR_LOG_KEEP
    assert "indexing_errors_newrun.json" in remaining
    assert "indexing_errors_old_000.json" not in remaining
    assert "indexing_errors_old_004.json" not in remaining
    assert "indexing_errors_old_024.json" in remaining


def test_save_error_log_keeps_all_below_cap(tmp_path):
    for i in range(5):
        (tmp_path / f"indexing_errors_x{i}.json").write_text("{}", encoding="utf-8")

    ErrorLogger(log_dir=str(tmp_path), run_id="r").save_error_log()

    assert len(list(tmp_path.glob("indexing_errors_*.json"))) == 6


def test_save_error_log_leaves_other_files_alone(tmp_path):
    (tmp_path / "unrelated.txt").write_text("keep me", encoding="utf-8")
    (tmp_path / "indexing_errors_junk.txt").write_text("keep me", encoding="utf-8")

    ErrorLogger(log_dir=str(tmp_path), run_id="r").save_error_log()

    assert (tmp_path / "unrelated.txt").exists()
    assert (tmp_path / "indexing_errors_junk.txt").exists()
