"""WP-B2/B3: lean read-only MCP service + MCP launch reliability.

B2: UnifiedIndexService gains ``read_only`` (skips disk probe, document
extractor and OCR init — MCP and CLI-search never index). The MCP server
drops the ``_ensure_search_service`` close+recreate thrash in favour of a
single lean service per collection (embeddings are lazy + prewarmed).

B3: a missing ``mcp`` package must produce a friendly, actionable error
at launch (launcher path / venv / pip install) instead of a bare
ImportError traceback; the CLI gains an ``mcp`` subcommand.
"""

from argparse import Namespace
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# B2: IndexConfig.read_only
# ---------------------------------------------------------------------------

@pytest.fixture
def patched_service_init(monkeypatch):
    """Patch every heavyweight __init__ step so construction is instant."""
    import src.services.index_service as isvc

    calls = {}
    for name in ("_init_qdrant", "_init_tantivy", "_init_extractor",
                 "_init_ocr", "_init_embedding", "_prewarm_embedding"):
        mock = MagicMock(name=name)
        monkeypatch.setattr(isvc.UnifiedIndexService, name, mock, raising=False)
        calls[name] = mock
    monkeypatch.setattr(isvc.UnifiedIndexService, "_load_metadata",
                        MagicMock(return_value={}), raising=False)
    monkeypatch.setattr(isvc, "warn_if_slow_disk", MagicMock(), raising=False)
    return calls


class TestReadOnlyConfig:
    def test_read_only_skips_extractor_and_ocr(self, patched_service_init):
        from src.services.index_service import UnifiedIndexService, IndexConfig

        config = IndexConfig()
        config.collection_name = "test_ro"
        config.read_only = True

        svc = UnifiedIndexService(config)

        assert svc.extractor is None
        assert svc.ocr is None
        patched_service_init["_init_extractor"].assert_not_called()
        patched_service_init["_init_ocr"].assert_not_called()
        # Qdrant + Tantivy are still needed for search
        patched_service_init["_init_qdrant"].assert_called_once()
        patched_service_init["_init_tantivy"].assert_called_once()

    def test_default_config_initializes_extractor_and_ocr(self, patched_service_init):
        from src.services.index_service import UnifiedIndexService, IndexConfig

        config = IndexConfig()
        config.collection_name = "test_rw"

        UnifiedIndexService(config)

        patched_service_init["_init_extractor"].assert_called_once()
        patched_service_init["_init_ocr"].assert_called_once()


# ---------------------------------------------------------------------------
# B2: single lean MCP service (no close/recreate thrash)
# ---------------------------------------------------------------------------

class TestMcpServiceManagement:
    def test_get_service_single_lean_instance(self, monkeypatch):
        import src.services.index_service as isvc
        import src.mcp.server as server

        mock_cls = MagicMock(name="UnifiedIndexService")
        monkeypatch.setattr(isvc, "UnifiedIndexService", mock_cls)
        ctx = server.AppContext()

        svc1 = server._get_service("Zotero", ctx)
        svc2 = server._get_service("Zotero", ctx)

        assert svc1 is svc2
        assert mock_cls.call_count == 1
        config = mock_cls.call_args[0][0]
        assert config.skip_embedding is False, "search needs the embedding model"
        assert config.read_only is True, "MCP server never indexes"
        svc1.close.assert_not_called()

    def test_ensure_search_service_thrash_removed(self):
        import src.mcp.server as server

        assert not hasattr(server, "_ensure_search_service"), (
            "the close+recreate service thrash must stay removed"
        )


# ---------------------------------------------------------------------------
# B3: friendly error when the mcp package is missing + CLI subcommand
# ---------------------------------------------------------------------------

class TestLaunchReliability:
    def test_main_exits_friendly_without_mcp(self, monkeypatch, capsys):
        import src.mcp.server as server

        monkeypatch.setattr(server, "FastMCP", None)

        with pytest.raises(SystemExit) as excinfo:
            server.main()

        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert "mcp" in err.lower()
        assert "umberto.cmd" in err
        assert "pip install" in err

    def test_cli_parser_has_mcp_subcommand(self):
        from src.cli.commands import create_parser

        parser = create_parser()
        args = parser.parse_args(["mcp"])
        assert args.command == "mcp"

        args = parser.parse_args(["mcp", "--http", "--port", "9999", "--host", "0.0.0.0"])
        assert args.http is True
        assert args.port == 9999
        assert args.host == "0.0.0.0"

    def test_cmd_mcp_reports_missing_dependency(self, monkeypatch, capsys):
        import src.mcp.server as server
        from src.cli import commands

        monkeypatch.setattr(server, "FastMCP", None)
        args = Namespace(http=False, host="127.0.0.1", port=8765)

        rc = commands.cmd_mcp(args)

        assert rc == 1
        err = capsys.readouterr().err
        assert "umberto.cmd" in err

# ---------------------------------------------------------------------------
# Heavy-import preload (Windows stdio LoadLibraryExW deadlock workaround)
# ---------------------------------------------------------------------------

class TestHeavyImportPreload:
    def test_main_preloads_before_create_app(self, monkeypatch):
        """Preload must run BEFORE app.run() — that ordering is the fix."""
        import src.mcp.server as server

        events = []
        monkeypatch.setattr(server, "_require_fastmcp", lambda: True)
        monkeypatch.setattr(server, "_preload_heavy_imports",
                            lambda: events.append("preload"))
        fake_app = MagicMock()
        monkeypatch.setattr(
            server, "create_app",
            lambda: (events.append("create_app"), fake_app)[1],
        )

        server.main()

        fake_app.run.assert_called_once_with(transport="stdio")
        assert events == ["preload", "create_app"]

    def test_preload_survives_missing_module(self, monkeypatch):
        """A broken dependency must not raise out of the preload."""
        import builtins

        import src.mcp.server as server

        real_import = builtins.__import__
        attempted = []

        def fake_import(name, *args, **kwargs):
            if name == "time":  # let the timing helper stay real
                return real_import(name, *args, **kwargs)
            attempted.append(name)
            if name == "tantivy":
                raise ImportError("simulated missing module")
            return MagicMock(name=name)

        monkeypatch.setattr(builtins, "__import__", fake_import)

        server._preload_heavy_imports()  # must not raise

        assert attempted == ["qdrant_client", "tantivy", "torch",
                             "sentence_transformers"]


# ---------------------------------------------------------------------------
# HTTP persistent-server warmup (Claude Code 30s connect timeout workaround)
# ---------------------------------------------------------------------------

class TestHttpWarmup:
    def test_app_context_defaults(self):
        from src.mcp.server import AppContext
        ctx = AppContext()
        assert ctx.warmup_state == "pending"
        assert ctx.warmup_error is None

    def test_warmup_worker_success_sets_done(self, monkeypatch):
        import src.mcp.server as server

        ctx = server.AppContext()
        preloaded = []
        built = []
        monkeypatch.setattr(server, "_preload_heavy_imports",
                            lambda: preloaded.append(1))
        monkeypatch.setattr(server, "_default_collections",
                            lambda: ["Zotero"])
        monkeypatch.setattr(server, "_get_service",
                            lambda name, c: built.append(name))

        server._warmup_worker(ctx)

        assert preloaded == [1]
        assert built == ["Zotero"]
        assert ctx.warmup_state == "done"
        assert ctx.warmup_error is None

    def test_warmup_worker_failure_records_error(self, monkeypatch):
        import src.mcp.server as server

        ctx = server.AppContext()
        monkeypatch.setattr(server, "_preload_heavy_imports", lambda: None)
        monkeypatch.setattr(server, "_default_collections", lambda: ["Zotero"])

        def boom(name, c):
            raise RuntimeError("qdrant down")

        monkeypatch.setattr(server, "_get_service", boom)

        server._warmup_worker(ctx)

        assert ctx.warmup_state == "failed"
        assert "qdrant down" in ctx.warmup_error

    def test_get_service_serializes_construction(self, monkeypatch):
        """Warmup thread + tool call must not double-construct a service."""
        import threading
        import time as _time

        import src.services.index_service as isvc
        from src.mcp.server import AppContext, _get_service

        constructions = []
        lock = threading.Lock()

        class FakeService:
            def __init__(self, config):
                with lock:
                    constructions.append(config.collection_name)
                _time.sleep(0.05)  # widen the race window

        monkeypatch.setattr(isvc, "UnifiedIndexService", FakeService)
        ctx = AppContext()
        threads = [threading.Thread(target=_get_service, args=("Zotero", ctx))
                   for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(5)

        assert len(constructions) == 1
        assert "Zotero" in ctx.services

    def test_main_http_binds_before_warmup(self, monkeypatch):
        """main_http must not preload inline — warmup happens in lifespan."""
        import src.mcp.server as server

        monkeypatch.setattr(server, "_require_fastmcp", lambda: True)
        preloaded = []
        monkeypatch.setattr(server, "_preload_heavy_imports",
                            lambda: preloaded.append(1))
        fake_app = MagicMock()
        monkeypatch.setattr(server, "create_app", lambda: fake_app)
        monkeypatch.setattr("sys.argv",
                            ["server.py", "--http", "--port", "0",
                             "--host", "127.0.0.1"])

        server.main_http()

        fake_app.run.assert_called_once_with(transport="streamable-http")
        assert fake_app.settings.port == 0
        assert preloaded == []  # no inline preload

    def test_mcp_json_registers_http_server(self):
        """Project .mcp.json must point Claude at the persistent HTTP server."""
        import json
        from pathlib import Path

        p = Path(__file__).resolve().parent.parent / ".mcp.json"
        assert p.exists(), ".mcp.json missing — Claude cannot find umberto"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        umb = cfg["mcpServers"]["umberto"]
        assert umb["type"] == "http"
        assert "127.0.0.1:8766" in umb["url"]
        assert umb["url"].endswith("/mcp")
