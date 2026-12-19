"""Test-only fake OCR worker for IsolatedOcrService crash-isolation tests.

``crashing_worker_main`` speaks the same ``(request_q, result_q, ocr_kwargs)``
protocol as ``ocr_worker._worker_main``, but instead of OCR it:

* ``os._exit(3)`` on any path containing ``"CRASH"`` — simulates a NATIVE
  pdfium crash (uncatchable by Python, kills only this process), and
* otherwise returns a deterministic successful result.

It is deliberately self-contained (no ``src.*`` / numpy import) so the spawned
child process starts fast and cannot fail on import. Lives in its own
importable module because Windows ``multiprocessing`` spawn pickles the target
by reference and the child must be able to import it (the test puts this
directory on ``sys.path``; spawn inherits it).
"""

from __future__ import annotations

import os


class _Res:
    """Minimal stand-in for OcrResult (the fields the supervisor/tests read)."""

    def __init__(self, text="", success=False, error=None, metadata=None):
        self.text = text
        self.success = success
        self.error = error
        self.metadata = metadata or {}
        self.pages_ocr = 1 if success else 0


def crashing_worker_main(request_q, result_q, ocr_kwargs):
    while True:
        try:
            item = request_q.get()
        except (EOFError, OSError):
            break
        if item is None:
            break
        req_id, path = item
        if "CRASH" in path:
            os._exit(3)  # native-crash simulation: no cleanup, kills this proc
        result_q.put((req_id, path, _Res(text=f"fake ocr of {path}", success=True)))