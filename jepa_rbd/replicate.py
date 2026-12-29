"""Replication: checksums of the published files, repeatable archives, and comparing a rerun's JSON with the committed one."""
from __future__ import annotations

import hashlib
import math
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Keys that say where, when and how long, not what came out.
IGNORE = frozenset({"wall_seconds", "device", "versions"})


def versions() -> dict:
    """What a result depends on besides this repo; written into every new metrics file."""
    import platform

    import numpy
    import scipy
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__,
            "scipy": scipy.__version__}


def sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def select(root: Path, patterns: list[str]) -> list[str]:
    """Files under root matching any pattern, as sorted posix paths. A pattern that matches nothing is an error."""
    found = set()
    for pattern in patterns:
        hits = [p.relative_to(root).as_posix() for p in Path(root).glob(pattern) if p.is_file()]
        if not hits:
            raise FileNotFoundError(f"no file matches {pattern} in {root}")
        found.update(hits)
    return sorted(found)


def checksums(root: Path, files: list[str], jobs: int = 8) -> dict[str, str]:
    with ThreadPoolExecutor(jobs) as pool:
        return dict(zip(files, pool.map(lambda f: sha256(Path(root) / f), files)))


def write_sums(path: Path, sums: dict[str, str]) -> None:
    """The format of `sha256sum`, so that `sha256sum -c` reads it too."""
    Path(path).write_text("".join(f"{h}  {f}\n" for f, h in sorted(sums.items())), encoding="utf-8", newline="\n")


def read_sums(path: Path) -> dict[str, str]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return {f: h for h, f in (line.split("  ", 1) for line in lines if line)}


def check(root: Path, sums: dict[str, str]) -> tuple[list[str], list[str]]:
    """(missing, changed) files under root against a list of checksums."""
    missing = [f for f in sums if not (Path(root) / f).is_file()]
    here = [f for f in sums if f not in set(missing)]
    got = checksums(root, here)
    return missing, [f for f in here if got[f] != sums[f]]


def pack(root: Path, files: list[str], out: Path) -> None:
    """An uncompressed tar (.npz files are compressed already) that depends only on names and contents."""
    def plain(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.mtime = info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mode = 0o644
        return info
    tmp = Path(out).with_suffix(".tmp")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tar:
        for f in sorted(files):
            tar.add(Path(root) / f, arcname=f, recursive=False, filter=plain)
    tmp.replace(out)


def compare(was, now, tolerance: float, ignore=IGNORE) -> dict:
    """Walk two JSON trees. Numbers may differ by tolerance * max(1, |was|); text (verdicts, outcomes) must be equal.

    Returns {numbers, largest, where, outside: [(path, was, now)], text: [(path, was, now)], structure: [path]}."""
    out = {"numbers": 0, "largest": 0.0, "where": None, "outside": [], "text": [], "structure": []}

    def number(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            keys = (a.keys() | b.keys()) - ignore
            for k in sorted(keys):
                if k in a and k in b:
                    walk(a[k], b[k], f"{path}/{k}")
                else:
                    out["structure"].append(f"{path}/{k}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out["structure"].append(path)
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}/{i}")
        elif number(a) and number(b):
            out["numbers"] += 1
            if a == b or (math.isnan(a) and math.isnan(b)):
                return
            gap = abs(a - b) / max(1.0, abs(a))
            if not gap <= tolerance:                           # also when one of them is NaN
                out["outside"].append((path, a, b))
            if gap > out["largest"]:
                out["largest"], out["where"] = gap, path
        elif a != b:
            out["text"].append((path, a, b))
    walk(was, now, "")
    return out


def matches(result: dict) -> bool:
    return result["numbers"] > 0 and not (result["outside"] or result["text"] or result["structure"])
