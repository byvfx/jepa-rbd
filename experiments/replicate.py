"""Check a copy of this repo and its published files against the committed results (configs/replicate.yaml, REPLICATE.md).

    python experiments/replicate.py files [--only checkpoints data/phase0_v2]
    python experiments/replicate.py tables <name> ... | --all [--out DIR]
    python experiments/replicate.py compare <committed.json> <rerun.json> [--tolerance T]
    python experiments/replicate.py pack

files: every file of the archives against replication/files.sha256 (--only: paths that start with one of these).
tables: reruns the probes from the checkpoints and compares every number and verdict with the committed JSON. A run that
  failed is resumed (horizon's finished parts are kept); one that was compared is computed again from the start.
compare: the same comparison for two files you already have, e.g. after training from scratch with --tag.
pack: writes the archives to release/ and both checksum lists.
The exit code is 0 only if everything matches.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def report(name: str, r: dict, tolerance: float, show: int = 10) -> bool:
    from jepa_rbd.replicate import matches
    ok = matches(r)
    print(f"{'MATCHES' if ok else 'DIFFERS'}  {name}: {r['numbers']} numbers, largest difference {r['largest']:.1e}"
          + (f" at {r['where']}" if r["where"] else "") + f" (allowed {tolerance:g})", flush=True)
    for title, rows in (("outside the tolerance", r["outside"]), ("verdict or text changed", r["text"]),
                        ("only in one of the two", r["structure"])):
        if rows:
            print(f"  {title}: {len(rows)}")
            for row in rows[:show]:
                print("    " + (row if isinstance(row, str) else f"{row[0]}: {row[1]} -> {row[2]}"))
    return ok


def files(cfg: dict, only: list[str]) -> bool:
    from jepa_rbd.replicate import check, read_sums
    sums = {f: h for f, h in read_sums(REPO / cfg["files"]).items() if not only or f.startswith(tuple(only))}
    missing, changed = check(REPO, sums)
    print(f"{len(sums)} files listed, {len(missing)} missing, {len(changed)} changed", flush=True)
    for title, rows in (("missing", missing), ("changed", changed)):
        for f in rows[:10]:
            print(f"  {title}: {f}")
    return bool(sums) and not missing and not changed


def tables(cfg: dict, names: list[str], folder: Path) -> bool:
    from jepa_rbd.replicate import compare
    good = {}
    for name in names:
        t = cfg["tables"][name]
        out, committed = folder / name, REPO / t["committed"]
        out.mkdir(parents=True, exist_ok=True)
        if (out / "comparison.json").exists():                 # that run finished: nothing of it may be used again
            shutil.rmtree(out / "parts", ignore_errors=True)
            (out / "comparison.json").unlink()
        print(f"{name}: {t['says']}; about {t['minutes']} min on a laptop RTX 4000 Ada, log {out / 'run.log'}", flush=True)
        t0, code = time.perf_counter(), 0
        with (out / "run.log").open("w") as log:
            for cmd in t["run"]:
                code = code or subprocess.run([sys.executable, "-u", *(c.format(out=out) for c in cmd)], cwd=REPO,
                                              stdout=log, stderr=subprocess.STDOUT).returncode
        if code:
            print(f"FAILED   {name}: exit code {code}, see {out / 'run.log'}", flush=True)
            good[name] = False
            continue
        result = compare(json.loads(committed.read_text()), json.loads((out / committed.name).read_text()), cfg["tolerance"])
        (out / "comparison.json").write_text(json.dumps(result, indent=1))
        good[name] = report(f"{name} ({(time.perf_counter() - t0) / 60:.0f} min)", result, cfg["tolerance"])
    print(f"{sum(good.values())} of {len(good)} tables match", flush=True)
    return all(good.values())


def pack(cfg: dict) -> bool:
    from jepa_rbd.replicate import checksums, pack as write, select, sha256, write_sums
    release = REPO / cfg["release"]
    release.mkdir(exist_ok=True)
    every, archives = {}, {}
    for name, patterns in cfg["archives"].items():
        chosen = select(REPO, patterns)
        every |= checksums(REPO, chosen)
        out = release / f"{name}.tar"
        write(REPO, chosen, out)
        archives[out.name] = sha256(out)
        print(f"{out.name}: {len(chosen)} files, {out.stat().st_size / 1e6:.0f} MB", flush=True)
    write_sums(REPO / cfg["files"], every)
    write_sums(REPO / cfg["archives_sums"], archives)
    write_sums(release / "SHA256SUMS", archives)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs/replicate.yaml"))
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("files")
    p.add_argument("--only", nargs="+", default=[])
    p = sub.add_parser("tables")
    p.add_argument("names", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--out", default=str(REPO / "outputs/replicate"))
    p = sub.add_parser("compare")
    p.add_argument("committed")
    p.add_argument("rerun")
    p.add_argument("--tolerance", type=float, default=None)
    sub.add_parser("pack")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.what == "files":
        ok = files(cfg, args.only)
    elif args.what == "tables":
        names = list(cfg["tables"]) if args.all else args.names
        if not names or set(names) - set(cfg["tables"]):
            ap.error(f"name one or more tables, or --all: {', '.join(cfg['tables'])}")
        ok = tables(cfg, names, Path(args.out).resolve())
    elif args.what == "compare":
        from jepa_rbd.replicate import compare
        tolerance = cfg["tolerance"] if args.tolerance is None else args.tolerance
        ok = report(args.rerun, compare(*(json.loads(Path(p).read_text()) for p in (args.committed, args.rerun)), tolerance), tolerance)
    else:
        ok = pack(cfg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
