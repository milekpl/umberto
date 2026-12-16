"""Durable indexing should batch files into shared embedding/upsert passes.

Per-file processing issues one Qdrant upsert RPC + one Tantivy writer
session per file. Batching N files per pass (the existing
_index_documents_batched path) removes that per-file overhead while
keeping per-file checkpoint granularity. Point IDs are deterministic
(uuid5 of chunk_id), so re-processing a batch after a partial failure is
idempotent.
"""
from types import SimpleNamespace

from src.models.checkpoint import CheckpointConfig
from tests.conftest import make_fake_index_service


def _service(tmp_path, batch_size=2):
    svc = make_fake_index_service()
    svc.config.skip_embedding = True
    svc.config.collection_name = "batch-test"
    svc.config.qdrant_path = str(tmp_path / "qdrant")  # keep sidecars out of the real data dir
    svc.config.indexing_file_batch = batch_size
    svc._get_indexed_files = lambda: set()
    svc._save_metadata = lambda files=None, **kw: None
    svc.sync_tantivy = lambda: None
    return svc


def _cp_config(tmp_path):
    return CheckpointConfig(
        checkpoint_dir=str(tmp_path / "ckpts"),
        error_log_path=str(tmp_path / "logs"),
        sync_tantivy=False,
    )


def _doc_result(file_path, success=True, error=None):
    return SimpleNamespace(
        success=success,
        doc_id=f"doc-{file_path}",
        file_path=file_path,
        title="t",
        chunk_count=1,
        error=error,
    )


class TestDurableFileBatching:
    def test_groups_files_into_batched_passes(self, tmp_path):
        svc = _service(tmp_path)
        batch_calls = []

        def fake_batched(file_paths, progress_callback=None):
            batch_calls.append(list(file_paths))
            return [_doc_result(fp) for fp in file_paths]

        svc._index_documents_batched = fake_batched
        svc._process_single_document = lambda fp: (_ for _ in ()).throw(
            AssertionError(f"per-file path should not be used for {fp}")
        )

        result = svc.index_documents_durable(
            ["a.txt", "b.txt", "c.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 3
        assert batch_calls == [["a.txt", "b.txt"], ["c.txt"]]

    def test_batch_failure_falls_back_to_per_file(self, tmp_path):
        svc = _service(tmp_path)
        per_file = []

        def fake_batched(file_paths, progress_callback=None):
            raise RuntimeError("simulated batch crash")

        def fake_single(fp):
            per_file.append(fp)
            return _doc_result(fp)

        svc._index_documents_batched = fake_batched
        svc._process_single_document = fake_single

        result = svc.index_documents_durable(
            ["a.txt", "b.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 2
        assert per_file == ["a.txt", "b.txt"]

    def test_batch_failure_still_reports_per_file_errors(self, tmp_path):
        """A failed file inside a successful batched pass is still recorded
        as a failure (not silently dropped)."""
        svc = _service(tmp_path)

        def fake_batched(file_paths, progress_callback=None):
            return [
                _doc_result(fp, success=(fp != "bad.txt"),
                            error=None if fp != "bad.txt" else "extract failed")
                for fp in file_paths
            ]

        svc._index_documents_batched = fake_batched

        result = svc.index_documents_durable(
            ["a.txt", "bad.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 1
        assert result.failed_files == 1

    def test_progress_fires_during_batched_pass(self, tmp_path):
        """The progress bar must advance DURING a batched pass, not only
        after it finishes.

        User report (2026-12): with indexing_file_batch=50 the Streamlit
        progress bar looked frozen for minutes, then jumped — the durable
        loop called _index_documents_batched without forwarding any
        progress callback, so nothing was reported until the whole group
        (extraction + embedding + upsert + Tantivy commit) completed.
        """
        svc = _service(tmp_path, batch_size=2)
        seen = []
        during_batch = []
        state = {"inside": False}

        def fake_batched(file_paths, progress_callback=None):
            assert progress_callback is not None, (
                "durable loop must forward a progress callback into the "
                "batched pass so the UI advances during long groups"
            )
            state["inside"] = True
            try:
                # simulate per-file extraction progress within the group
                for completed in range(1, len(file_paths) + 1):
                    progress_callback(completed, len(file_paths))
            finally:
                state["inside"] = False
            return [_doc_result(fp) for fp in file_paths]

        def durable_cb(p, t, cur=None):
            seen.append((p, t))
            if state["inside"]:
                during_batch.append(p)

        svc._index_documents_batched = fake_batched
        svc.index_documents_durable(
            ["a.txt", "b.txt", "c.txt", "d.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
            progress_callback=durable_cb,
        )

        # Groups are [a,b] and [c,d]; intra-group 1,2 must surface as
        # GLOBAL 1,2 and 3,4 while the batched call is still running.
        assert during_batch == [1, 2, 3, 4]
        vals = [p for p, _ in seen]
        assert vals == sorted(vals), "progress must never regress"
        assert max(vals) == 4, "full run must be reported"
        assert all(t == 4 for _, t in seen), "total must stay consistent"

    def test_progress_rewinds_on_batch_failure_fallback(self, tmp_path):
        """If a batched pass fails AFTER reporting intra-group progress,
        the per-file fallback must re-emit the group's progress (guard
        rewinds to the group start) so the bar keeps moving during slow
        per-file reprocessing instead of freezing at the group end."""
        svc = _service(tmp_path, batch_size=2)
        seen = []

        def fake_batched(file_paths, progress_callback=None):
            # extraction of the whole group succeeds, then embedding fails
            for completed in range(1, len(file_paths) + 1):
                progress_callback(completed, len(file_paths))
            raise RuntimeError("embedding failed")

        svc._index_documents_batched = fake_batched
        svc.index_documents_durable(
            ["a.txt", "b.txt", "c.txt", "d.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
            progress_callback=lambda p, t, cur=None: seen.append(p),
        )

        # Batch 1 (a,b): adapter emits 1, 2, then fails -> guard rewinds
        # to 0 -> per-file fallback re-emits 1, 2.  Batch 2 (c,d): emits
        # 3, 4, fails -> rewind to 2 -> per-file emits 3, 4.  The bar may
        # step back once per failed batch (honest: the fallback redoes the
        # group) but never freezes at a group end.
        assert seen == [1, 2, 1, 2, 3, 4, 3, 4]

    def test_batch_size_one_is_per_file(self, tmp_path):
        svc = _service(tmp_path, batch_size=1)
        per_file = []
        svc._index_documents_batched = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("batch path must not be used when batch size is 1")
        )
        svc._process_single_document = lambda fp: (per_file.append(fp), _doc_result(fp))[1]

        result = svc.index_documents_durable(
            ["a.txt", "b.txt"],
            checkpoint_config=_cp_config(tmp_path),
            input_dir=str(tmp_path / "papers"),
        )

        assert result.successful_files == 2
        assert per_file == ["a.txt", "b.txt"]
