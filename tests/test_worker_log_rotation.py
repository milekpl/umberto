"""Rotation for the in-process worker's stderr log.

IMPROVEMENT_REPORT §2 (log hygiene): worker_client spawns the worker with
stderr >> data/worker_stderr.log in append mode, so the file grew without
bound across runs. _rotate_log_if_large() must rename an oversized log to
.log.1 (single generation, overwriting the previous .1) before the spawn
opens a fresh file; it must be a no-op under the cap and on a missing file.
"""
from src.worker.worker_client import _rotate_log_if_large, WORKER_LOG_MAX_BYTES


def test_rotates_when_over_cap(tmp_path):
    p = tmp_path / "worker_stderr.log"
    p.write_bytes(b"x" * 100)

    _rotate_log_if_large(p, max_bytes=50)

    assert not p.exists()
    assert (tmp_path / "worker_stderr.log.1").read_bytes() == b"x" * 100


def test_overwritten_generation(tmp_path):
    p = tmp_path / "worker_stderr.log"
    prev = tmp_path / "worker_stderr.log.1"
    prev.write_bytes(b"old generation")
    p.write_bytes(b"x" * 100)

    _rotate_log_if_large(p, max_bytes=50)

    assert prev.read_bytes() == b"x" * 100


def test_keeps_when_under_cap(tmp_path):
    p = tmp_path / "worker_stderr.log"
    p.write_bytes(b"x" * 40)

    _rotate_log_if_large(p, max_bytes=50)

    assert p.read_bytes() == b"x" * 40
    assert not (tmp_path / "worker_stderr.log.1").exists()


def test_missing_file_is_noop(tmp_path):
    # Must not raise; spawn works on a first run with no log yet.
    _rotate_log_if_large(tmp_path / "nope.log", max_bytes=10)
    assert not (tmp_path / "nope.log").exists()


def test_default_cap_is_ten_megabytes():
    assert WORKER_LOG_MAX_BYTES == 10 * 1024 * 1024
