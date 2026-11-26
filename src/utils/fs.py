"""
Small filesystem helpers (CODE_REVIEW.md R4).
"""

import json
import os
from pathlib import Path
from typing import Any, Union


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
