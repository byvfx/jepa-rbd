"""Replication tools: checksums, repeatable archives, comparing two result files (jepa_rbd.replicate)."""
import os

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
