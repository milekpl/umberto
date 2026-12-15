"""
Small filesystem helpers (CODE_REVIEW.md R4).
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional, Union

_log = logging.getLogger(__name__)

# Process-wide cache: normalized directory -> "slow?" verdict, so the
# probe (and its warning) run at most once per directory per process.
_SLOW_DISK_WARNED: dict = {}


def probe_write_fsync_latency_ms(path: Union[str, Path], samples: int = 5) -> Optional[float]:
    """Median wall time (ms) of a write+fsync(4 KiB) cycle inside *path*.

    Approximates the per-commit I/O cost the volume imposes on Tantivy /
    Qdrant / SQLite (measured 2026-12: ~182 ms on a 7200rpm HDD vs ~0.4 ms
    on NVMe; a Tantivy commit pays ~137 such cycles => ~25 s fixed cost).
    Returns None when the directory is not writable.
    """
    try:
        d = Path(path)
        d.mkdir(parents=True, exist_ok=True)
        probe = d / f".fsync_probe_{os.getpid()}"
        fd = os.open(probe, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            latencies = []
            for _ in range(max(1, int(samples))):
                t0 = time.perf_counter()
                os.write(fd, b"\0" * 4096)
                os.fsync(fd)
                latencies.append((time.perf_counter() - t0) * 1000.0)
        finally:
            os.close(fd)
        try:
            probe.unlink()
        except OSError:
            pass
        latencies.sort()
        return latencies[len(latencies) // 2]
    except OSError:
        return None


def warn_if_slow_disk(directory: Union[str, Path], threshold_ms: float = 50.0,
                      logger: Optional[logging.Logger] = None) -> bool:
    """Probe *directory* once per process; warn if it looks like slow storage.

    Returns True when the probed write+fsync latency exceeds the threshold.
    The warning recommends moving the data directory to an SSD via
    UMBERTO_DATA_DIR: on HDDs every index commit pays a fixed ~25 s fsync
    overhead (see probe_write_fsync_latency_ms docstring).
    """
    key = os.path.normcase(os.path.abspath(str(directory)))
    if key in _SLOW_DISK_WARNED:
        return _SLOW_DISK_WARNED[key]
    ms = probe_write_fsync_latency_ms(directory)
    slow = ms is not None and ms > threshold_ms
    _SLOW_DISK_WARNED[key] = slow
    if slow:
        (logger or _log).warning(
            "Storage at %s looks slow (write+fsync median %.0f ms; NVMe is ~0.4 ms). "
            "Index commits are dominated by disk latency (~25 s per Tantivy commit "
            "on HDD). For a major indexing speedup, move the data directory to an "
            "SSD and point UMBERTO_DATA_DIR at it.",
            directory, ms,
        )
    return slow


def atomic_write_json(path: Union[str, Path], obj: Any, *, indent: int = 2,
                      ensure_ascii: bool = False) -> None:
    """
    Write obj as JSON to path atomically.

    Writes to a temp file in the same directory, flushes + fsyncs, then
    os.replace() — a reader never observes a partial file, and a crash
    mid-write leaves the previous complete file in place.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=indent, ensure_ascii=ensure_ascii)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
