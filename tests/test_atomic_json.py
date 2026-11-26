"""
R4: JSON state files (settings.json, collections.json, index metadata
sidecar, checkpoints) are written non-atomically — a crash mid-write
leaves a truncated file that breaks the next startup.

src/utils/fs.atomic_write_json writes to a temp file in the same
directory, fsyncs, then os.replace() — readers always see either the
old or the new complete file.
"""

import json

import pytest


def test_atomic_write_json_writes_valid_json(tmp_path):
    from src.utils.fs import atomic_write_json

    path = tmp_path / "state.json"
    atomic_write_json(path, {"a": 1, "b": [1, 2, 3]})

    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 1, "b": [1, 2, 3]}


def test_atomic_write_json_creates_parent_dirs(tmp_path):
    from src.utils.fs import atomic_write_json

    path = tmp_path / "nested" / "deep" / "state.json"
    atomic_write_json(path, {"ok": True})

    assert json.loads(path.read_text(encoding="utf-8")) == {"ok": True}


def test_atomic_write_json_failure_preserves_old_content(tmp_path, monkeypatch):
    """A failed write must leave the previous complete file intact."""
    from src.utils import fs
    from src.utils.fs import atomic_write_json

    path = tmp_path / "state.json"
    atomic_write_json(path, {"version": 1})

    # Make the write to the temp file fail (e.g. disk full mid-write).
    def _boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(fs.json, "dump", _boom)

    with pytest.raises(OSError):
        atomic_write_json(path, {"version": 2})

    # Old content intact
    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 1}
    # No stray temp files left behind
    leftovers = [p for p in tmp_path.iterdir() if p.name != "state.json"]
    assert leftovers == [], f"leftover temp files: {leftovers}"


def test_atomic_write_json_replaces_existing(tmp_path):
    from src.utils.fs import atomic_write_json

    path = tmp_path / "state.json"
    atomic_write_json(path, {"version": 1})
    atomic_write_json(path, {"version": 2, "new": True})

    assert json.loads(path.read_text(encoding="utf-8")) == {"version": 2, "new": True}
