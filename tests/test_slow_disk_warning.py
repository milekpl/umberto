"""WP11: amortize slow-disk commit overhead and warn about slow storage.

Measured 2026-12: write+fsync(4KB) median is 182 ms on the 7200rpm HDD
holding APP_DATA_DIR vs 0.4 ms on NVMe; a Tantivy commit pays ~137 such
cycles => ~25 s fixed cost per writer session on HDD. Two responses:
(a) raise the default files-per-batch so the fixed cost amortizes,
(b) warn once at service init when the data dir probes slow.
"""
import logging

import src.utils.fs as fs
from src.services.index_service import IndexConfig


class TestDefaultBatch:
    def test_indexing_file_batch_default_amortizes_commits(self):
        assert IndexConfig().indexing_file_batch == 50


class TestProbe:
    def test_probe_returns_positive_latency(self, tmp_path):
        ms = fs.probe_write_fsync_latency_ms(str(tmp_path), samples=3)
        assert ms is not None
        assert ms > 0

    def test_probe_cleans_up_probe_file(self, tmp_path):
        fs.probe_write_fsync_latency_ms(str(tmp_path), samples=2)
        leftovers = [p for p in tmp_path.iterdir() if "fsync_probe" in p.name]
        assert leftovers == []

    def test_probe_returns_none_when_unwritable(self, tmp_path):
        blocker = tmp_path / "blocker"
        blocker.write_text("not a dir")
        assert fs.probe_write_fsync_latency_ms(str(blocker / "sub"), samples=1) is None


class TestWarnIfSlowDisk:
    def setup_method(self):
        fs._SLOW_DISK_WARNED.clear()

    def test_warns_once_above_threshold(self, tmp_path, caplog, monkeypatch):
        monkeypatch.setattr(fs, "probe_write_fsync_latency_ms",
                            lambda path, samples=5: 200.0)
        with caplog.at_level(logging.WARNING):
            assert fs.warn_if_slow_disk(str(tmp_path)) is True
            assert fs.warn_if_slow_disk(str(tmp_path)) is True  # cached verdict
        warnings = [r for r in caplog.records
                    if r.levelno >= logging.WARNING and "slow" in r.getMessage().lower()]
        assert len(warnings) == 1
        assert "UMBERTO_DATA_DIR" in warnings[0].getMessage()

    def test_no_warning_below_threshold(self, tmp_path, caplog, monkeypatch):
        monkeypatch.setattr(fs, "probe_write_fsync_latency_ms",
                            lambda path, samples=5: 0.5)
        with caplog.at_level(logging.WARNING):
            assert fs.warn_if_slow_disk(str(tmp_path)) is False
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_probe_failure_is_silent(self, tmp_path, caplog, monkeypatch):
        monkeypatch.setattr(fs, "probe_write_fsync_latency_ms",
                            lambda path, samples=5: None)
        with caplog.at_level(logging.WARNING):
            assert fs.warn_if_slow_disk(str(tmp_path)) is False
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []