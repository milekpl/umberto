"""Incremental index detection (mtime + size in the indexed-files sidecar).

`umberto index --new_only` used to skip only files whose PATH was already in
the sidecar — modified files were silently skipped (stale chunks kept) and
plain `index` re-embedded the whole library. The sidecar now stores
`indexed_file_stats: {path: {"mtime": ..., "size": ...}}`, and
`get_new_or_changed_files()` returns files that are new OR changed since the
last index. Legacy sidecars (path list only) are bootstrapped from the
filesystem on first use, so they do NOT trigger a full re-index.
"""
import json
import os
from types import SimpleNamespace

from src.models.checkpoint import CheckpointConfig
from src.services.index_service import UnifiedIndexService

from conftest import make_fake_index_service


def _service(tmp_path, collection_name="incr-test"):
    svc = make_fake_index_service()
    svc.config.collection_name = collection_name
    svc.config.qdrant_path = str(tmp_path / "qdrant")
    svc.config.embedding_model = "fake-model"
    svc.embedding_dim = 8
    return svc


def _sidecar_path(svc):
    return svc._get_metadata_path()


def _write(path, content="hello"):
    path.write_text(content)
    return str(path)


def _stat_info(p):
    st = os.stat(p)
    return {"mtime": st.st_mtime, "size": st.st_size}


def _seed(svc, files, stats=None):
    svc._save_metadata(set(files), file_stats=stats)


class TestGetNewOrChanged:
    def test_new_file_detected(self, tmp_path):
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt")
        _seed(svc, [a], {a: _stat_info(a)})
        b = _write(tmp_path / "b.txt")
        assert svc.get_new_or_changed_files([a, b]) == [b]

    def test_unchanged_file_skipped(self, tmp_path):
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt")
        _seed(svc, [a], {a: _stat_info(a)})
        assert svc.get_new_or_changed_files([a]) == []

    def test_mtime_change_detected(self, tmp_path):
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt")
        _seed(svc, [a], {a: _stat_info(a)})
        # Same content/size, newer mtime only.
        os.utime(a, (2000000000.0, 2000000000.0))
        assert svc.get_new_or_changed_files([a]) == [a]

    def test_size_change_detected_even_with_restored_mtime(self, tmp_path):
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt", "hello")
        info = _stat_info(a)
        _seed(svc, [a], {a: info})
        Path_a = tmp_path / "a.txt"
        Path_a.write_text("hello world")  # size changes
        os.utime(Path_a, (info["mtime"], info["mtime"]))  # mtime restored
        assert svc.get_new_or_changed_files([a]) == [a]

    def test_missing_file_not_reported(self, tmp_path):
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt")
        _seed(svc, [a], {a: _stat_info(a)})
        os.remove(a)
        assert svc.get_new_or_changed_files([a]) == []

    def test_empty_sidecar_treats_all_as_new(self, tmp_path):
        svc = _service(tmp_path)
        svc._scroll_indexed_files = lambda: set()  # Qdrant empty too
        a = _write(tmp_path / "a.txt")
        b = _write(tmp_path / "b.txt")
        assert svc.get_new_or_changed_files([a, b]) == [a, b]

    def test_legacy_sidecar_bootstraps_without_reindex(self, tmp_path):
        """Old sidecars store only the path list. First use must bootstrap
        stats from the filesystem and NOT report existing files as changed."""
        svc = _service(tmp_path)
        a = _write(tmp_path / "a.txt")
        meta_path = _sidecar_path(svc)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps({"indexed_files": [a]}), encoding="utf-8")

        assert svc.get_new_or_changed_files([a]) == []

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert "indexed_file_stats" in meta
        assert meta["indexed_file_stats"][a]["size"] == 5


class TestDurableRecordsStats:
    def test_durable_run_persists_file_stats(self, tmp_path):
        svc = _service(tmp_path)
        svc.config.indexing_file_batch = 2
        svc._get_indexed_files = lambda: set()
        svc.sync_tantivy = lambda: None

        files = [_write(tmp_path / n, "content-%s" % n) for n in ("a.txt", "b.txt")]

        def fake_batched(paths, progress_callback=None):
            return [
                SimpleNamespace(
                    success=True, doc_id=f"doc-{os.path.basename(fp)}",
                    file_path=fp, title="t", chunk_count=1, error=None,
                )
                for fp in paths
            ]

        svc._index_documents_batched = fake_batched

        result = svc.index_documents_durable(
            files,
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                error_log_path=str(tmp_path / "logs"),
                sync_tantivy=False,
            ),
            input_dir=str(tmp_path),
        )
        assert result.successful_files == 2

        meta = json.loads(_sidecar_path(svc).read_text(encoding="utf-8"))
        stats = meta["indexed_file_stats"]
        assert set(stats) == set(files)
        for f in files:
            assert stats[f]["size"] == os.path.getsize(f)

        # And the files are now "unchanged" for the next run.
        assert svc.get_new_or_changed_files(files) == []


class TestCliNewOnly:
    def test_cli_new_only_uses_change_detection(self, monkeypatch):
        import src.cli.commands as cmd_mod

        calls = {}

        class FakeService:
            config = None
            qdrant = None
            tantivy = None

            def __init__(self, *a, **k):
                from src.services.index_service import IndexConfig
                self.config = IndexConfig()
                self.config.skip_embedding = True

            def load_checkpoint(self):
                return None

            def get_new_or_changed_files(self, files):
                calls["filter"] = list(files)
                return [f for f in files if "keep" in f]

            def index_documents_durable(self, file_paths, **kw):
                calls["durable"] = list(file_paths)
                return SimpleNamespace(
                    total_files=1, successful_files=1, failed_files=0,
                    errors=[], success=True,
                )

            def close(self):
                pass

        monkeypatch.setattr(cmd_mod, "UnifiedIndexService", lambda *a, **k: FakeService())
        monkeypatch.setattr(
            cmd_mod, "get_supported_files",
            lambda d: ["/x/keep1.txt", "/x/skip1.txt"],
        )

        args = cmd_mod.argparse.Namespace(
            input_dir="/x", collection="c", prune=False, verbose=False,
            new_only=True, clear_checkpoints=False, resume=False,
            commit_every=10, commit_every_seconds=60, sync_tantivy=False,
        )
        rc = cmd_mod.cmd_index(args)
        assert rc == 0
        assert calls["filter"] == ["/x/keep1.txt", "/x/skip1.txt"]
        assert calls["durable"] == ["/x/keep1.txt"]


class TestMissingSidecarQdrantFallback:
    """'New only' with an EMPTY/missing sidecar must fall back to the file
    paths already present in Qdrant — never treat the whole library as new
    (that is how the Zotero full-library incident started)."""

    def test_empty_sidecar_falls_back_to_qdrant_paths(self, tmp_path):
        svc = _service(tmp_path)
        paths = {name: str(tmp_path / name) for name in ("a.txt", "b.txt", "new.txt")}
        for name in paths:
            (tmp_path / name).write_text("x")
        # No sidecar exists (fresh tmp) — simulate what Qdrant contains.
        svc._scroll_indexed_files = lambda: {paths["a.txt"], paths["b.txt"]}
        got = svc.get_new_or_changed_files(
            [paths["a.txt"], paths["b.txt"], paths["new.txt"]]
        )
        assert got == [paths["new.txt"]]

    def test_empty_sidecar_no_qdrant_reports_all_new(self, tmp_path):
        svc = _service(tmp_path)
        svc.qdrant = None
        got = svc.get_new_or_changed_files(["/c/a.txt"])
        assert got == ["/c/a.txt"]
