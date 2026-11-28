"""Performance regressions: no blocking waits on a busy live server.

Probed live (mcp_probe.py): every upsert with wait=True, every
create_payload_index with wait=True, and the server-wide flush in close()
each block ~10s against a loaded Qdrant, because the server is continuously
optimizing other collections. Service construction took 129s and a single
MCP search call 116s purely from these waits.
"""

import src.services.qdrant_manager as qm
from src.services.qdrant_manager import QdrantConfig, QdrantManager


def _mgr_with_fake_client(client):
    mgr = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333"))
    mgr._client = client
    mgr._collection_initialized = True
    return mgr


class TestPayloadIndexNonblocking:
    def test_create_payload_index_is_nonblocking(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.list_payload_indexes.return_value = []
        mgr = _mgr_with_fake_client(client)

        qm._PAYLOAD_INDEXES_ENSURED.discard("perf_coll")
        mgr._ensure_payload_indexes("perf_coll")

        assert client.create_payload_index.call_count == len(QdrantManager._FILTER_INDEX_FIELDS)
        for call in client.create_payload_index.call_args_list:
            assert call.kwargs.get("wait", False) is False, (
                "create_payload_index must not block on a busy server"
            )

    def test_existing_indexes_are_skipped(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock

        client = MagicMock()
        client.list_payload_indexes.return_value = [SimpleNamespace(field_name="doc_id")]
        mgr = _mgr_with_fake_client(client)

        qm._PAYLOAD_INDEXES_ENSURED.discard("perf_coll2")
        mgr._ensure_payload_indexes("perf_coll2")

        created = {c.kwargs["field_name"] for c in client.create_payload_index.call_args_list}
        assert "doc_id" not in created
        assert len(created) == len(QdrantManager._FILTER_INDEX_FIELDS) - 1

    def test_ensure_runs_once_per_process(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.list_payload_indexes.return_value = []
        mgr = _mgr_with_fake_client(client)

        qm._PAYLOAD_INDEXES_ENSURED.clear()
        mgr._ensure_payload_indexes("perf_coll3")
        client.list_payload_indexes.reset_mock()
        client.create_payload_index.reset_mock()
        mgr._ensure_payload_indexes("perf_coll3")

        # Second call is a no-op: no further RPCs at all.
        client.list_payload_indexes.assert_not_called()
        client.create_payload_index.assert_not_called()


class TestUpsertNonblocking:
    def test_upsert_does_not_wait(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        mgr = _mgr_with_fake_client(client)
        mgr.config.vector_size = 2  # match the 2-dim test vectors (R20 guard)

        mgr.upsert_embeddings([[0.1, 0.2], [0.3, 0.4]], [{"a": 1}, {"a": 2}], batch_size=8)

        for call in client.upsert.call_args_list:
            assert call.kwargs.get("wait", False) is False, (
                "upsert must not block (wait=True) on a busy server — "
                "Qdrant persists via its WAL regardless"
            )


class TestUpsertRpcBatching:
    def test_large_upsert_uses_few_rpc_calls(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        mgr = _mgr_with_fake_client(client)
        mgr.config.vector_size = 2

        n = 2048
        mgr.upsert_embeddings([[0.1, 0.2]] * n, [{"i": i} for i in range(n)])

        # 2048 points must NOT fan out into 2048/64 = 32 PUTs (~1s of RPC
        # overhead per batch on a live server). Default batching should keep
        # the RPC count in single digits.
        assert client.upsert.call_count <= 4, (
            f"{client.upsert.call_count} upsert RPCs for {n} points — "
            "default batch_size is too small; batch ~512 points per RPC"
        )
        total = sum(len(c.kwargs["points"]) for c in client.upsert.call_args_list)
        assert total == n, "every point must be sent exactly once"


class TestCloseNonblocking:
    def test_close_does_not_flush(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        mgr = _mgr_with_fake_client(client)

        mgr.close()

        assert not client.flush.called, (
            "server-wide flush on close blocks ~10s on a busy live server; "
            "Qdrant's WAL already makes writes durable"
        )
        assert mgr._client is None


class TestSharedRemoteClient:
    """Docker/cloud managers must share ONE QdrantClient per (url, api_key).

    Each QdrantClient owns an httpx connection pool with keep-alive
    connections. The MCP server and test suites create one manager per
    collection per service; without sharing, connections accumulate until
    NEW connections stall in socket.create_connection (probed: e2e hang).
    """

    def test_same_url_shares_one_client(self, monkeypatch):
        import qdrant_client as qc_module

        instances = []

        class FakeClient:
            def __init__(self, **kwargs):
                instances.append(self)

        monkeypatch.setattr(qc_module, "QdrantClient", FakeClient)
        monkeypatch.setattr(qm, "_SHARED_REMOTE_CLIENTS", {})

        c1 = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333")).client
        c2 = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333")).client

        assert c1 is c2
        assert len(instances) == 1

    def test_different_urls_get_distinct_clients(self, monkeypatch):
        import qdrant_client as qc_module

        instances = []

        class FakeClient:
            def __init__(self, **kwargs):
                instances.append(self)

        monkeypatch.setattr(qc_module, "QdrantClient", FakeClient)
        monkeypatch.setattr(qm, "_SHARED_REMOTE_CLIENTS", {})

        c1 = QdrantManager(QdrantConfig(connection_mode="docker", url="http://127.0.0.1:6333")).client
        c2 = QdrantManager(QdrantConfig(connection_mode="docker", url="http://localhost:6334")).client

        assert c1 is not c2
        assert len(instances) == 2
