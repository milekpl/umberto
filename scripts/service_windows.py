"""
Umberto Indexing Worker — Windows Service Wrapper

Wraps indexing_worker.py in a proper Windows service using pywin32.

Usage (run as Administrator):
    python scripts/service_windows.py install    # install and set to auto-start
    python scripts/service_windows.py start      # start the service
    python scripts/service_windows.py stop       # stop the service
    python scripts/service_windows.py remove     # uninstall

Or use the convenience installer:
    scripts\\install_service.bat

Requires:
    pip install pywin32
    python -m pywin32_postinstall -install   (run once after installing pywin32)
"""

import sys
import os
import threading
from pathlib import Path

# Ensure project root is on the path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

try:
    import win32serviceutil
    import win32service
    import win32event
    import servicemanager
except ImportError:
    print("pywin32 is required to run the Windows service.")
    print("Install it with:  pip install pywin32")
    print("Then run:  python -m pywin32_postinstall -install")
    sys.exit(1)

# NOTE: IndexingWorker is imported lazily inside SvcDoRun (not here at module
# level) because loading torch/sentence-transformers can take 30-60 s and
# would cause the SCM to time out with error 2186 before SERVICE_RUNNING is
# ever reported.

# Path to this script — resolved at import time so __file__ is always absolute.
_THIS_SCRIPT = str(Path(__file__).resolve())


def user_data_dir() -> str:
    """Data directory the INSTALLING interactive user's tools use.

    The SCM starts services as LocalSystem (or Local Service), whose
    %LOCALAPPDATA% points at C:\\Windows\\System32\\config\\systemprofile —
    a different home than the user who installed Umberto. Without pinning
    UMBERTO_DATA_DIR to this path, the service worker reads/writes a
    different APP_DATA_DIR than the GUI and CLI (see src/config.py).
    """
    def _is_system_profile(p: str) -> bool:
        return p.lower().startswith(r"c:\windows\system32\config")

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata and not _is_system_profile(local_appdata):
        return str(Path(local_appdata) / "Umberto" / "Umberto")
    profile = os.environ.get("USERPROFILE")
    if profile and not _is_system_profile(profile):
        return str(Path(profile) / "AppData" / "Local" / "Umberto" / "Umberto")
    return str(Path.home() / "AppData" / "Local" / "Umberto" / "Umberto")


class UmbertoIndexerService(win32serviceutil.ServiceFramework):
    _svc_name_ = "UmbertoIndexer"
    _svc_display_name_ = "Umberto Indexing Worker"
    _svc_description_ = (
        "Background service that indexes documents for the Umberto semantic search "
        "application.  Processes jobs from data/indexing_jobs.json and auto-resumes "
        "interrupted indexing runs on startup."
    )

    # Register the venv python.exe as the service host instead of pythonservice.exe.
    # When the SCM starts the service it will execute:
    #   "<python.exe>" "<this_script>"
    # with no extra arguments, so our __main__ block takes the
    # servicemanager.PrepareToHostSingle path shown below.
    _exe_name_ = sys.executable          # e.g. d:\git\umberto\.venv\Scripts\python.exe
    _exe_args_ = f'"{_THIS_SCRIPT}"'     # quoted path to this script

    def __init__(self, args):
        win32serviceutil.ServiceFramework.__init__(self, args)
        self._stop_event = win32event.CreateEvent(None, 0, 0, None)
        self._worker = None   # set in SvcDoRun after lazy import
        self._thread: threading.Thread | None = None

    def SvcStop(self):
        self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
        # Signal the worker's shutdown event if it is running
        if self._worker is not None and hasattr(self._worker, "_shutdown"):
            self._worker._shutdown.set()
        win32event.SetEvent(self._stop_event)

    def SvcDoRun(self):
        # Tell the SCM the service is running — MUST happen before any
        # slow initialisation or the SCM will kill us with error 2186.
        self.ReportServiceStatus(win32service.SERVICE_RUNNING)

        # R13: pin the data directory to the installing user's home BEFORE
        # the worker (and therefore src.config) is imported — the env var
        # is read at import time. As LocalSystem, %LOCALAPPDATA% would
        # otherwise point at systemprofile and the worker would use a
        # different APP_DATA_DIR than the GUI/CLI.
        os.environ["UMBERTO_DATA_DIR"] = user_data_dir()
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")

        servicemanager.LogMsg(
            servicemanager.EVENTLOG_INFORMATION_TYPE,
            servicemanager.PYS_SERVICE_STARTED,
            (self._svc_name_, ""),
        )
        # Change to project root so relative paths resolve correctly
        os.chdir(str(_PROJECT_ROOT))

        # Lazy import — torch and sentence-transformers load slowly; importing
        # here (after SERVICE_RUNNING) avoids the SCM start timeout.
        try:
            from src.worker.indexing_worker import IndexingWorker  # noqa: PLC0415
            self._worker = IndexingWorker()
        except Exception as exc:
            servicemanager.LogErrorMsg(f"UmbertoIndexer failed to initialise: {exc}")
            self.ReportServiceStatus(win32service.SERVICE_STOPPED)
            return

        # Run the worker in a background thread so SvcDoRun can wait on the
        # stop event without blocking the SCM.
        self._thread = threading.Thread(target=self._run_worker, daemon=True)
        self._thread.start()

        # Wait until the service stop event is signalled
        win32event.WaitForSingleObject(self._stop_event, win32event.INFINITE)

        # Give the worker thread a moment to finish cleanly
        if self._thread is not None:
            self._thread.join(timeout=30)

    def _run_worker(self):
        try:
            self._worker.start()
        except Exception as exc:
            servicemanager.LogErrorMsg(f"UmbertoIndexer worker crashed: {exc}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Called by the SCM — hand off to the service framework
        servicemanager.Initialize()
        servicemanager.PrepareToHostSingle(UmbertoIndexerService)
        servicemanager.StartServiceCtrlDispatcher()
    else:
        # Called manually: install / start / stop / remove
        win32serviceutil.HandleCommandLine(UmbertoIndexerService)
