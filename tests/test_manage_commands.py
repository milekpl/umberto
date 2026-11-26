"""R27: management CLI — parser registration + backup/restore round-trip."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from src.cli import commands as cli_commands
from src.cli import manage_commands as mgmt


def test_manage_subcommands_registered():
    parser = cli_commands.create_parser()
    # parse each subcommand with a dummy arg and check it dispatches
    for cmd, extra in [
        ("doctor", []),
        ("status", []),
        ("logs", []),
        ("collections", []),
    ]:
        args = parser.parse_args([cmd] + extra)
        assert args.command == cmd
        assert hasattr(args, "func")


class _FakePoint:
    def __init__(self, pid, vector, payload):
        self.id = pid
        self.vector = vector
        self.payload = payload


def _client_with_points(points, existing_collections=("col1",)):
    client = MagicMock()
    client.scroll.return_value = (points, None)
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(
            params=SimpleNamespace(
                vectors=SimpleNamespace(size=4, distance="Cosine"),
            )
        )
    )
    client.get_collections.return_value = [SimpleNamespace(name=n) for n in existing_collections]
    return client


class TestBackupRestore:
    def test_export_then_restore_roundtrip(self, tmp_path):
        points = [
            _FakePoint("p1", [0.1, 0.2, 0.3, 0.4], {"doc_id": "d1", "text": "hello"}),
            _FakePoint("p2", [0.5, 0.6, 0.7, 0.8], {"doc_id": "d2", "text": "world"}),
        ]
        src_client = _client_with_points(points)

        backup_dir = tmp_path / "backup_col1"
        exported = mgmt.export_collection(src_client, "col1", backup_dir)
        assert exported["point_count"] == 2
        assert (backup_dir / "meta.json").exists()
        assert (backup_dir / "points.jsonl").exists()

        # restore into a fresh client
        dst_client = _client_with_points([])
        restored = mgmt.restore_collection(dst_client, "col1", backup_dir)
        assert restored == 2
        dst_client.create_collection.assert_called_once()
        upserts = [c for c in dst_client.upsert.call_args_list]
        assert len(upserts) >= 1

    def test_restore_missing_backup_errors(self, tmp_path):
        client = _client_with_points([])
        try:
            mgmt.restore_collection(client, "col1", tmp_path / "nope")
            assert False, "expected error"
        except FileNotFoundError:
            pass
