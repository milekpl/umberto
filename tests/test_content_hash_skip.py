"""Content-hash change detection for touched-but-identical files.

`get_new_or_changed_files` compared mtime+size only, so any `touch` /
copy (mtime changes, bytes identical) forced a full re-extract +
re-embed + re-upsert of the file. Baselines now also store an md5 of
the raw file bytes (`hash`); when mtime/size differ the hash decides:
identical bytes -> skip and refresh the baseline, differing bytes ->
re-index. Legacy baselines without `hash` fall back to re-indexing
(safe default: we cannot prove the content is unchanged).
"""
import hashlib
import json
import os
from types import SimpleNamespace

from src.models.checkpoint import CheckpointConfig
from tests.conftest import make_fake_index_service


def _service(tmp_path):
    svc = make_fake_index_service()
    svc.config.collection_name = "hash-test"
    svc.config.qdrant_path = str(tmp_path / "qdrant")
    svc.embedding_dim = 8
    return svc


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _stat_info(p, with_hash=True):
    st = os.stat(p)
    info = {"mtime": st.st_mtime, "size": st.st_size}
    if with_hash:
        info["hash"] = _md5(p)
    return info


def _seed(svc, files, stats):
    svc._save_metadata(set(files), file_stats=stats)


def _sidecar(svc):
    return json.loads(svc._get_metadata_path().read_text(encoding="utf-8"))


class TestContentHashSkip:
    def test_touch_same_content_skipped(self, tmp_path):
        """mtime-only change with identical bytes -> no re-index."""
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        _seed(svc, [str(p)], {str(p): _stat_info(p)})
        os.utime(p, (2000000000.0, 2000000000.0))
        assert svc.get_new_or_changed_files([str(p)]) == []

    def test_content_change_same_size_detected(self, tmp_path):
        """Same size, different bytes -> re-index (hash branch decides).

        Note: a change that restores BOTH mtime and size is undetectable
        by design (the fast path skips hashing) — same blind spot as the
        original mtime+size heuristic.
        """
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        info = _stat_info(p)
        _seed(svc, [str(p)], {str(p): info})
        p.write_bytes(b"HELLO")  # same size, different bytes
        os.utime(p, (info["mtime"] + 100, info["mtime"] + 100))
        assert svc.get_new_or_changed_files([str(p)]) == [str(p)]

    def test_legacy_baseline_without_hash_treated_changed(self, tmp_path):
        """Baselines predating hash support cannot prove identity -> re-index."""
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        _seed(svc, [str(p)], {str(p): _stat_info(p, with_hash=False)})
        os.utime(p, (2000000000.0, 2000000000.0))
        assert svc.get_new_or_changed_files([str(p)]) == [str(p)]

    def test_hash_refresh_updates_sidecar(self, tmp_path):
        """After a skip, the refreshed mtime/size baseline is persisted so
        subsequent runs take the fast path without re-hashing."""
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        _seed(svc, [str(p)], {str(p): _stat_info(p)})
        os.utime(p, (2000000000.0, 2000000000.0))
        new_mtime = os.stat(p).st_mtime
        assert svc.get_new_or_changed_files([str(p)]) == []
        side_stats = _sidecar(svc)["indexed_file_stats"][str(p)]
        assert side_stats["mtime"] == new_mtime
        assert side_stats["hash"] == _md5(p)

    def test_untouched_file_fast_path(self, tmp_path):
        """Identical mtime+size -> skip without any hashing."""
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        _seed(svc, [str(p)], {str(p): _stat_info(p)})
        called = []
        svc._file_content_hash = lambda path: called.append(path) or "x"
        assert svc.get_new_or_changed_files([str(p)]) == []
        assert called == []

    def test_hash_failure_treated_changed(self, tmp_path):
        """Unreadable file -> cannot prove identity -> re-index (not crash)."""
        svc = _service(tmp_path)
        p = tmp_path / "a.txt"
        p.write_text("hello")
        _seed(svc, [str(p)], {str(p): _stat_info(p)})
        os.utime(p, (2000000000.0, 2000000000.0))

        def boom(path):
            raise OSError("disk gone")

        svc._file_content_hash = boom
        assert svc.get_new_or_changed_files([str(p)]) == [str(p)]


class TestDurableLoopRecordsHash:
    def test_durable_loop_writes_hash_into_baseline(self, tmp_path):
        """Real files through index_documents_durable: the sidecar baseline
        must contain the md5 of the file bytes."""
        svc = _service(tmp_path)
        svc.config.skip_embedding = True
        svc.config.indexing_file_batch = 2
        svc._get_indexed_files = lambda: set()
        svc.sync_tantivy = lambda: None

        a = tmp_path / "papers" / "a.txt"
        a.parent.mkdir(parents=True)
        a.write_text("alpha content")
        b = tmp_path / "papers" / "b.txt"
        b.write_text("beta content")

        def fake_batched(file_paths, progress_callback=None):
            return [
                SimpleNamespace(success=True, doc_id=f"doc-{fp}", file_path=fp,
                                title="t", chunk_count=1, error=None)
                for fp in file_paths
            ]

        svc._index_documents_batched = fake_batched

        result = svc.index_documents_durable(
            [str(a), str(b)],
            checkpoint_config=CheckpointConfig(
                checkpoint_dir=str(tmp_path / "ckpts"),
                error_log_path=str(tmp_path / "logs"),
                sync_tantivy=False,
            ),
            input_dir=str(a.parent),
        )
        assert result.successful_files == 2
        stats = _sidecar(svc)["indexed_file_stats"]
        assert stats[str(a)]["hash"] == _md5(a)
        assert stats[str(b)]["hash"] == _md5(b)