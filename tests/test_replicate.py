"""Replication tools: checksums, repeatable archives, comparing two result files (jepa_rbd.replicate)."""
import importlib.util
import os
from pathlib import Path

import pytest

from jepa_rbd.replicate import check, checksums, compare, matches, pack, read_sums, select, sha256, write_sums


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "d").mkdir()
    for name, text in (("d/b.txt", "two"), ("d/a.txt", "one"), ("c.bin", "three")):
        (tmp_path / name).write_text(text)
    return tmp_path


def test_checksums_find_missing_and_changed(tree):
    files = select(tree, ["d/*.txt", "c.bin"])
    assert files == ["c.bin", "d/a.txt", "d/b.txt"]
    write_sums(tree / "sums", checksums(tree, files))
    sums = read_sums(tree / "sums")
    assert check(tree, sums) == ([], [])
    (tree / "d/a.txt").write_text("One")
    (tree / "c.bin").unlink()
    assert check(tree, sums) == (["c.bin"], ["d/a.txt"])
    with pytest.raises(FileNotFoundError):
        select(tree, ["nothing/*"])


def test_archive_depends_only_on_names_and_contents(tree):
    pack(tree, ["d/a.txt", "c.bin"], tree / "1.tar")
    os.utime(tree / "d/a.txt", (1, 1))
    pack(tree, ["c.bin", "d/a.txt"], tree / "2.tar")
    assert sha256(tree / "1.tar") == sha256(tree / "2.tar")


def test_compare():
    was = {"a": {"mean": 0.5, "ci95": [0.4, float("nan")], "verdict": "better"}, "n": 1000, "wall_seconds": 5, "ok": True}
    same = {"a": {"mean": 0.5004, "ci95": [0.4, float("nan")], "verdict": "better"}, "n": 1000, "wall_seconds": 9, "ok": True}
    r = compare(was, same, 1e-3)
    assert matches(r) and r["numbers"] == 4 and r["where"] == "/a/mean" and r["largest"] == pytest.approx(4e-4)
    assert not matches(compare(was, same, 1e-4))
    flipped = {**same, "a": {**same["a"], "verdict": "undecided"}}
    assert compare(was, flipped, 1e-3)["text"] == [("/a/verdict", "better", "undecided")]
    nan = {**same, "a": {**same["a"], "mean": float("nan")}}
    assert not matches(compare(was, nan, 1e-3))
    assert compare(was, {k: v for k, v in same.items() if k != "n"}, 1e-3)["structure"] == ["/n"]
    assert compare([1, 2], [1], 1e-3)["structure"] == [""]
    assert not matches(compare({}, {}, 1e-3))                  # nothing compared is not a match


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tables_resumes_a_failed_run_but_never_a_finished_one(tmp_path, monkeypatch):
    replicate = script("replicate")
    (tmp_path / "committed.json").write_text('{"x": 1.0}')
    job = tmp_path / "job.py"                                  # keeps a part, as the horizon scoring does
    job.write_text("import pathlib, sys\nout = pathlib.Path(sys.argv[1])\npart = out / 'parts' / 'a'\n"
                   "if not part.exists():\n    part.parent.mkdir(exist_ok=True)\n    part.write_text('1')\n"
                   "    (out / 'scored').open('a').write('x')\n"
                   "if (out.parent / 'crash').exists():\n    sys.exit(1)\n(out / 'committed.json').write_text('{\"x\": 1.0}')\n")
    monkeypatch.setattr(replicate, "REPO", tmp_path)
    cfg = {"tolerance": 1e-3, "tables": {"t": {"says": "", "committed": "committed.json", "minutes": 0, "run": [[str(job), "{out}"]]}}}
    scored = tmp_path / "o/t/scored"
    (tmp_path / "o").mkdir()
    (tmp_path / "o/crash").touch()
    assert not replicate.tables(cfg, ["t"], tmp_path / "o")
    (tmp_path / "o/crash").unlink()
    assert replicate.tables(cfg, ["t"], tmp_path / "o") and scored.read_text() == "x"      # resumed
    assert replicate.tables(cfg, ["t"], tmp_path / "o") and scored.read_text() == "xx"     # computed again


def test_horizon_part_is_current_only_for_its_limit_and_model(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    horizon = script("phase1_horizon")
    monkeypatch.setattr(horizon, "REPO", tmp_path)
    cfg = {"checkpoints": {4: "*_h4_seed{seed}_{kind}.pt"}, "tag": "mine"}
    model = tmp_path / "mine_h4_seed0_jepa.pt"
    model.write_bytes(b"one")
    (tmp_path / "parts").mkdir()
    for name in ("raw.0", "jepa_h4.0"):
        assert not horizon.current(cfg, tmp_path, name, None)
        np.savez(tmp_path / "parts" / f"{name}.npz", **horizon.made_from(cfg, name, None))
        assert horizon.current(cfg, tmp_path, name, None) and not horizon.current(cfg, tmp_path, name, 16)
    model.write_bytes(b"two")
    assert not horizon.current(cfg, tmp_path, "jepa_h4.0", None) and horizon.current(cfg, tmp_path, "raw.0", None)
    np.savez(tmp_path / "parts" / "raw.0.npz", device="old")                # a part from before this was recorded
    assert not horizon.current(cfg, tmp_path, "raw.0", None)
    model.rename(tmp_path / "mine_h4_seed0_jepa.pt.part")                   # still training: not a model yet
    assert horizon.checkpoint(cfg, "jepa", 4, 0) is None
