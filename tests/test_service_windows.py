"""R13 tests: Windows service must use the installing user's data dir.

The SCM starts services as LocalSystem, whose %LOCALAPPDATA% points at
C:\\Windows\\System32\\config\\systemprofile — a different home than the
interactive user who installed Umberto. Without pinning UMBERTO_DATA_DIR,
the service worker reads/writes a different APP_DATA_DIR than GUI/CLI.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

# This module exercises scripts/service_windows.py — a Windows-only SCM service
# script whose user_data_dir() depends on Windows path semantics (LOCALAPPDATA,
# backslash paths). Those code paths do not run off-Windows, so skip the file.
pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Windows service script + Windows path semantics"
)

# scripts/ is not a package; load the module directly by path.
_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "service_windows.py"


def _load_module(monkeypatch):
    """Load service_windows.py without importing pywin32 (not installed on
    test machines) — stub the win32 modules the script imports at top level."""
    for name in ("win32serviceutil", "win32service", "win32event", "servicemanager"):
        if name not in sys.modules:
            stub = importlib.util.module_from_spec(
                importlib.machinery.ModuleSpec(name, loader=None)
            )
            monkeypatch.setitem(sys.modules, name, stub)
    # ServiceFramework is referenced in a class definition.
    sys.modules["win32serviceutil"].ServiceFramework = object
    spec = importlib.util.spec_from_file_location("umberto_service_windows", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def svc(monkeypatch):
    return _load_module(monkeypatch)


class TestUserDataDir:
    def test_prefers_user_local_appdata(self, svc, monkeypatch):
        monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\alice\AppData\Local")
        monkeypatch.setenv("USERPROFILE", r"C:\Users\alice")
        assert svc.user_data_dir() == str(
            Path(r"C:\Users\alice\AppData\Local") / "Umberto" / "Umberto"
        )

    def test_rejects_systemprofile_local_appdata(self, svc, monkeypatch):
        monkeypatch.setenv(
            "LOCALAPPDATA",
            r"C:\Windows\System32\config\systemprofile\AppData\Local",
        )
        monkeypatch.setenv("USERPROFILE", r"C:\Users\alice")
        assert svc.user_data_dir() == str(
            Path(r"C:\Users\alice\AppData\Local") / "Umberto" / "Umberto"
        )

    def test_falls_back_to_path_home(self, svc, monkeypatch):
        monkeypatch.delenv("LOCALAPPDATA", raising=False)
        monkeypatch.setenv(
            "USERPROFILE",
            r"C:\Windows\System32\config\systemprofile",
        )
        monkeypatch.setattr(
            svc.Path, "home", staticmethod(lambda: Path(r"C:\Users\alice"))
        )
        assert svc.user_data_dir() == str(
            Path(r"C:\Users\alice\AppData\Local") / "Umberto" / "Umberto"
        )

    def test_svcdo_run_pins_umberto_data_dir(self, monkeypatch):
        """SvcDoRun must set UMBERTO_DATA_DIR before importing the worker."""
        source = _SCRIPT.read_text(encoding="utf-8")
        run_idx = source.index("def SvcDoRun")
        body = source[run_idx:]
        import_idx = body.index("indexing_worker")
        env_idx = body.index('os.environ["UMBERTO_DATA_DIR"]')
        assert env_idx < import_idx, (
            "UMBERTO_DATA_DIR must be set BEFORE the worker import "
            "(src.config reads the env at import time)"
        )
