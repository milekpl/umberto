"""WP7: close() must delete the Qdrant lock file only when no other
process/context holds it.

Before:
- UnifiedIndexService.close() unconditionally unlinked {qdrant_path}/.lock
  — raced with a live worker holding the lock.
- LocalQdrantManager.close() probed with `fcntl`, which does not exist on
  Windows → ImportError → lock never cleaned ("Could not delete lock file:
  No module named 'fcntl'" in smoke logs).

Now: probe-then-delete via the platform-correct src/utils/file_lock.py
(msvcrt on Windows, flock on POSIX). Windows msvcrt.locking is per-file,
so a nested same-process probe does detect the holder (verified 2026-12).
"""
from types import SimpleNamespace

from src.services.index_service import UnifiedIndexService
from src.services.qdrant_manager import LocalQdrantManager
from src.utils.file_lock import file_lock, remove_lock_file_if_free


class TestRemoveLockFileIfFree:
    def test_deletes_when_free(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        assert remove_lock_file_if_free(str(lock)) is True
        assert not lock.exists()

    def test_survives_when_held(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        with file_lock(str(lock), blocking=False):
            assert remove_lock_file_if_free(str(lock)) is False
            assert lock.exists()

    def test_missing_file_returns_false(self, tmp_path):
        assert remove_lock_file_if_free(str(tmp_path / ".lock")) is False


def _bare_service(tmp_path):
    """UnifiedIndexService without __init__ — close() only needs these."""
    svc = object.__new__(UnifiedIndexService)
    svc.qdrant = None
    svc.tantivy = None
    svc.config = SimpleNamespace(qdrant_path=str(tmp_path))
    return svc


def _bare_manager(tmp_path, mode="local"):
    """LocalQdrantManager without __init__ — close() only needs these."""
    mgr = object.__new__(LocalQdrantManager)
    mgr._client = None
    mgr.config = SimpleNamespace(connection_mode=mode, path=str(tmp_path))
    return mgr


class TestServiceCloseLockSafety:
    def test_close_keeps_held_lock(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        with file_lock(str(lock), blocking=False):
            _bare_service(tmp_path).close()
            assert lock.exists(), "close() deleted a lock held by another context"

    def test_close_removes_free_lock(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        _bare_service(tmp_path).close()
        assert not lock.exists()

    def test_close_without_lock_file_is_noop(self, tmp_path):
        _bare_service(tmp_path).close()  # must not raise


class TestManagerCloseLockSafety:
    def test_local_close_keeps_held_lock(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        with file_lock(str(lock), blocking=False):
            _bare_manager(tmp_path).close()
            assert lock.exists()

    def test_local_close_removes_free_lock(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        _bare_manager(tmp_path).close()
        assert not lock.exists()

    def test_docker_close_never_touches_lock_file(self, tmp_path):
        lock = tmp_path / ".lock"
        lock.write_text("")
        _bare_manager(tmp_path, mode="docker").close()
        assert lock.exists(), "docker mode must not delete host-side lock files"