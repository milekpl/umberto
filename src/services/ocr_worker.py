"""Subprocess-isolated OCR — crash containment for malformed PDFs.

``pdfium`` rendering crashes the *whole process* natively on malformed PDFs
(WER: faulting module ``pdfium.dll``, exception ``0x80000003``; observed
repeatedly in the 2026-12 Zotero rescue re-index, where a single corrupt scan
killed the indexer mid-batch and forced a watchdog restart). A native crash
cannot be caught by Python ``try/except``, so the only reliable containment is
to run the rendering/OCR work in a **separate process**.

``IsolatedOcrService`` is a drop-in ``OcrService`` facade that runs
``ocr_file`` in a dedicated worker subprocess:

* The worker loads the Pleias-OCR engine **once** (via ``get_ocr_service``
  inside the worker process) and serves requests over queues, so the
  per-file model-reload cost that plagued the 2026-12-18 run does not return.
* If the worker dies natively on a file, the supervisor marks **that file**
  failed (``OcrResult.error`` + ``metadata["ocr_crash"]``), respawns the
  worker, and continues — the indexer survives corrupt PDFs instead of
  crashing.
* If the worker cannot start at all (infra failure), it falls back to
  in-process OCR so OCR never silently stops working.

Set ``UMBERTO_OCR_ISOLATE=0`` to force in-process OCR (escape hatch / A-B).
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

from .ocr_service import OcrResult, OcrService, ocr_partial_path, read_partial_ocr

logger = logging.getLogger(__name__)

#: Sentinel req_id: the worker could not load the OCR engine at all.
_LOAD_ERROR_ID = -1

#: Shutdown sentinel pushed onto the request queue.
_SHUTDOWN = None


def _file_timeout_seconds() -> int:
    """Per-file OCR wall-clock backstop (seconds); 0 disables it.

    Guards against a worker that *hangs* — stays alive but never returns a
    result (a pathological or huge PDF spinning inside pdfium) — which would
    block the indexer forever. Configurable via ``UMBERTO_OCR_FILE_TIMEOUT``.
    """
    try:
        return max(0, int(os.environ.get("UMBERTO_OCR_FILE_TIMEOUT", "600")))
    except ValueError:
        return 600


def _worker_main(request_q, result_q, ocr_kwargs: Dict[str, Any]) -> None:
    """Subprocess entry point: load the engine once, then serve OCR requests.

    Runs in a spawned child process. A native pdfium crash here kills only
    this process; the supervisor detects the death and respawns. Python-level
    exceptions are converted into error ``OcrResult``s so a single bad file
    never takes the worker down.
    """
    try:
        # Construct OcrService directly: it accepts threads/model_dir, which
        # the cached get_ocr_service factory (dpi, max_pages only) does not.
        # One service per worker process; the engine loads once here and is
        # reused for every request.
        svc = OcrService(**ocr_kwargs)
        # Force engine construction now so a model failure surfaces as a load
        # error (→ supervisor falls back) instead of failing every request.
        svc._load_engine()
    except Exception as e:  # noqa: BLE001 - engine/model unavailable
        try:
            result_q.put(
                (_LOAD_ERROR_ID, None, OcrResult(error=f"OCR engine unavailable: {e}"))
            )
        except Exception:  # noqa: BLE001 - queue already gone
            pass
        return

    while True:
        try:
            item = request_q.get()
        except (EOFError, OSError):
            break  # parent gone / pipe closed
        if item is _SHUTDOWN:
            break
        req_id, path = item
        try:
            res = svc.ocr_file(path)
        except Exception as e:  # noqa: BLE001 - python-level -> error result
            res = OcrResult(error=f"OCR failed: {e}")
        try:
            result_q.put((req_id, path, res))
        except (EOFError, OSError):
            break


class IsolatedOcrService:
    """Drop-in ``OcrService`` facade backed by a persistent worker process.

    Mirrors the slice of ``OcrService`` the indexing path uses:
    ``ocr_file``, ``enabled``, ``is_ocr_candidate``, ``dpi``, ``max_pages``.
    """

    def __init__(
        self,
        dpi: int = 200,
        max_pages: int = 600,
        threads: int = 0,
        model_dir: Optional[str] = None,
        enabled: bool = True,
        worker_target: Optional[Callable] = None,
    ) -> None:
        self.dpi = dpi
        self.max_pages = max_pages
        self.threads = threads
        self.model_dir = model_dir
        self.enabled = enabled
        # Injectable for tests (a module-level fake that crashes on demand);
        # production uses the real _worker_main.
        self._worker_target = worker_target or _worker_main
        self._proc = None
        self._request_q = None
        self._result_q = None
        # One worker -> serialize requests across extraction threads (OCR was
        # already serialized by _PDFIUM_LOCK/_infer_lock, so no throughput loss).
        self._lock = threading.Lock()
        self._req_counter = 0
        self._fallback: Optional[OcrService] = None
        self._worker_broken = False

    # ---------------------------------------------------------- OcrService API

    @staticmethod
    def is_ocr_candidate(error: Optional[str], ext: str = "") -> bool:
        return OcrService.is_ocr_candidate(error, ext)

    def _ocr_kwargs(self) -> Dict[str, Any]:
        return {
            "dpi": self.dpi,
            "max_pages": self.max_pages,
            "threads": self.threads,
            "model_dir": self.model_dir,
        }

    def ocr_file(self, path: str) -> OcrResult:
        """OCR ``path``; a native worker crash yields a failed OcrResult."""
        if not self.enabled:
            return OcrResult(error="OCR disabled")
        if os.environ.get("UMBERTO_OCR_ISOLATE", "1") == "0":
            return self._get_fallback().ocr_file(path)
        with self._lock:
            return self._ocr_file_locked(path)

    # ------------------------------------------------------------- internals

    def _get_fallback(self) -> OcrService:
        if self._fallback is None:
            self._fallback = OcrService(
                dpi=self.dpi,
                max_pages=self.max_pages,
                threads=self.threads,
                model_dir=self.model_dir,
                enabled=self.enabled,
            )
        return self._fallback

    def _start_worker(self) -> bool:
        try:
            ctx = multiprocessing.get_context("spawn")
            self._request_q = ctx.Queue()
            self._result_q = ctx.Queue()
            self._proc = ctx.Process(
                target=self._worker_target,
                args=(self._request_q, self._result_q, self._ocr_kwargs()),
                daemon=True,
                name="umberto-ocr-worker",
            )
            self._proc.start()
            return True
        except Exception as e:  # noqa: BLE001 - infra failure
            logger.error(
                "OCR worker could not start (%r); falling back to in-process OCR", e
            )
            self._worker_broken = True
            return False

    def _ensure_worker(self) -> bool:
        if self._worker_broken:
            return False
        if self._proc is None or not self._proc.is_alive():
            return self._start_worker()
        return True

    def _ocr_file_locked(self, path: str) -> OcrResult:
        if not self._ensure_worker():
            return self._get_fallback().ocr_file(path)
        self._req_counter += 1
        req_id = self._req_counter
        try:
            self._request_q.put((req_id, path))
        except (EOFError, OSError):
            self._worker_broken = True
            return self._get_fallback().ocr_file(path)
        return self._await_result(req_id, path)

    def _await_result(self, req_id: int, path: str) -> OcrResult:
        """Wait for the worker's result, detecting a native crash or a hang.

        Polls the result queue with a short timeout; if the worker process is
        gone before a result arrives, it crashed natively on this file — mark
        the file failed and tear the worker down so the next call respawns it.

        A wall-clock backstop (``UMBERTO_OCR_FILE_TIMEOUT``, default 600 s)
        also covers the *hang* case: a worker that stays alive but never
        returns (pathological/huge PDF spinning in pdfium) would otherwise
        block the indexer forever. After the deadline the worker is killed and
        the file skipped, exactly like a crash. Set to 0 to disable.
        """
        budget_s = _file_timeout_seconds()
        deadline = time.monotonic() + budget_s if budget_s > 0 else None
        while True:
            try:
                item = self._result_q.get(timeout=0.5)
            except queue.Empty:
                if self._proc is not None and not self._proc.is_alive():
                    logger.warning(
                        "OCR worker crashed on %s (malformed PDF?); skipping "
                        "file and respawning worker",
                        path,
                    )
                    self._kill_worker()
                    # Crash-resilience: salvage the pages the worker persisted
                    # before it died instead of discarding all of them.
                    _ptext, _ppages = read_partial_ocr(ocr_partial_path(path))
                    if _ptext.strip():
                        logger.warning(
                            "Recovering %d partial OCR page(s) after worker crash on %s",
                            _ppages, path,
                        )
                        return OcrResult(
                            text=_ptext,
                            pages_ocr=_ppages,
                            success=True,
                            metadata={
                                "ocr": True,
                                "ocr_partial": True,
                                "ocr_crash": True,
                                "ocr_pages": _ppages,
                            },
                        )
                    return OcrResult(
                        error="OCR worker crashed (malformed PDF?); file skipped",
                        success=False,
                        metadata={"ocr_crash": True},
                    )
                if deadline is not None and time.monotonic() > deadline:
                    logger.warning(
                        "OCR worker timed out on %s (>%ss, huge/malformed "
                        "PDF?); skipping file and respawning worker",
                        path,
                        budget_s,
                    )
                    self._kill_worker()
                    # Crash-resilience: salvage the pages the worker persisted
                    # before the timeout killed it (huge scans OCR page by page).
                    _ptext, _ppages = read_partial_ocr(ocr_partial_path(path))
                    if _ptext.strip():
                        logger.warning(
                            "Recovering %d partial OCR page(s) after worker timeout on %s",
                            _ppages, path,
                        )
                        return OcrResult(
                            text=_ptext,
                            pages_ocr=_ppages,
                            success=True,
                            metadata={
                                "ocr": True,
                                "ocr_partial": True,
                                "ocr_timeout": True,
                                "ocr_pages": _ppages,
                            },
                        )
                    return OcrResult(
                        error=f"OCR worker timed out after {budget_s}s; file skipped",
                        success=False,
                        metadata={"ocr_timeout": True},
                    )
                continue  # worker still alive (OCR can take minutes)
            got_id, _got_path, res = item
            if got_id == _LOAD_ERROR_ID:
                logger.error("OCR worker engine load failed: %s", res.error)
                self._worker_broken = True
                self._kill_worker()
                return self._get_fallback().ocr_file(path)
            if got_id == req_id:
                return res
            # Mismatched/stale id: single worker makes this unreachable; ignore.

    def _kill_worker(self) -> None:
        p = self._proc
        self._proc = None
        self._request_q = None
        self._result_q = None
        if p is not None and p.is_alive():
            try:
                p.terminate()
                p.join(timeout=5)
            except Exception:  # noqa: BLE001 - best effort
                pass

    def shutdown(self) -> None:
        """Stop the worker cleanly (registered at process exit via daemon=True)."""
        with self._lock:
            if self._request_q is not None:
                try:
                    self._request_q.put(_SHUTDOWN)
                except Exception:  # noqa: BLE001 - best effort
                    pass
            self._kill_worker()


# ---------------------------------------------------------------- cache

_OCR_CLIENT_CACHE: Dict[tuple, IsolatedOcrService] = {}
_OCR_CLIENT_LOCK = threading.Lock()


def get_isolated_ocr(
    dpi: int = 200,
    max_pages: int = 600,
    threads: int = 0,
    model_dir: Optional[str] = None,
    enabled: bool = True,
) -> IsolatedOcrService:
    """Process-wide IsolatedOcrService cache keyed by (dpi, max_pages).

    Mirrors get_ocr_service so both indexing OCR call sites share ONE worker
    (and therefore ONE model load) as long as they use the same dpi/max_pages.
    """
    key = (int(dpi), int(max_pages))
    with _OCR_CLIENT_LOCK:
        svc = _OCR_CLIENT_CACHE.get(key)
        if svc is None:
            svc = IsolatedOcrService(
                dpi=key[0],
                max_pages=max_pages,
                threads=threads,
                model_dir=model_dir,
                enabled=enabled,
            )
            _OCR_CLIENT_CACHE[key] = svc
        return svc


def reset_isolated_ocr_cache() -> None:
    """Tests only: shut down cached clients so worker processes don't leak."""
    with _OCR_CLIENT_LOCK:
        for svc in _OCR_CLIENT_CACHE.values():
            try:
                svc.shutdown()
            except Exception:  # noqa: BLE001 - best effort
                pass
        _OCR_CLIENT_CACHE.clear()