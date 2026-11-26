"""R26: scripts/migrate_data_dir.py — legacy ./data → APP_DATA_DIR migration."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "migrate_data_dir.py"


def load_script():
    spec = importlib.util.spec_from_file_location("migrate_data_dir", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _layout(tmp_path: Path):
    src = tmp_path / "data"
    (src / "qdrant").mkdir(parents=True)
    (src / "qdrant" / "storage").mkdir()
    (src / "collections.json").write_text("[]")
    (src / "readme.txt").write_text("old")
    dest = tmp_path / "appdata"
    dest.mkdir()
    return src, dest


class TestPlan:
    def test_plan_moves_missing_targets(self, tmp_path):
        mod = load_script()
        src, dest = _layout(tmp_path)
        plan = mod.build_plan(src, dest)
        moves = {name: action for name, action in plan}
        assert moves["qdrant"] == "move"
        assert moves["collections.json"] == "move"
        assert moves["readme.txt"] == "move"

    def test_plan_skips_existing_targets(self, tmp_path):
        mod = load_script()
        src, dest = _layout(tmp_path)
        (dest / "qdrant").mkdir()  # already there
        (dest / "collections.json").write_text("[new]")
        plan = dict(mod.build_plan(src, dest))
        assert plan["qdrant"] == "skip"
        assert plan["collections.json"] == "skip"
        assert plan["readme.txt"] == "move"


class TestRun:
    def test_dry_run_changes_nothing(self, tmp_path, capsys):
        mod = load_script()
        src, dest = _layout(tmp_path)
        rc = mod.main([
            "--source", str(src), "--dest", str(dest),
        ])
        assert rc == 0
        # nothing moved
        assert (src / "collections.json").exists()
        assert not (dest / "collections.json").exists()
        out = capsys.readouterr().out
        assert "dry run" in out.lower() or "Dry run" in out

    def test_confirm_moves_and_preserves_dest(self, tmp_path, capsys):
        mod = load_script()
        src, dest = _layout(tmp_path)
        (dest / "qdrant").mkdir()
        (dest / "qdrant" / "new_file").write_text("new")
        rc = mod.main([
            "--source", str(src), "--dest", str(dest), "--confirm",
        ])
        assert rc == 0
        # dest entries preserved (skip, no clobber)
        assert (dest / "qdrant" / "new_file").read_text() == "new"
        # missing entries moved
        assert (dest / "collections.json").read_text() == "[]"
        assert (dest / "readme.txt").exists()
        assert not (src / "collections.json").exists()
        # src's existing-target entry was left alone (safe: no merge)
        assert (src / "qdrant").exists()

    def test_missing_source_is_noop(self, tmp_path, capsys):
        mod = load_script()
        rc = mod.main([
            "--source", str(tmp_path / "nope"), "--dest", str(tmp_path / "d2"),
            "--confirm",
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "nothing to migrate" in out.lower()
