"""Phase 0: generate the trajectory dataset (configs/phase0_data.yaml, HANDOFF §7).

    python experiments/phase0_generate.py [--config ...] [--jobs 4] [--limit N] [--shard K/N] [--skip-houdini] [--summarize]

RODEO worlds go to <dataset>/<split>/<seed>.npz, solved by `--jobs` worker processes side by side (RODEO's solver is
launch-bound, so the GPU has room). Houdini rollouts go to <dataset>/houdini/<scene>/<rollout>.npz. Then
<dataset>/manifest.jsonl lists every trajectory and results/<date>_<name>/metrics.json sums the dataset up.
Resumable: what is on disk is not made again; a seed that failed is recorded and not retried.
--shard K/N makes only every N-th seed of the plan from the K-th on (K = 0..N-1), so N machines can split a run: each
writes its own report files, and copying every machine's <dataset> into one and running --summarize there merges them.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]


def seed_plan(cfg, limit, shard=(0, 1)):
    """[(split, seed)] for this shard (k, n): every n-th entry of the whole plan, from the k-th."""
    from jepa_rbd.data.splits import seed_ranges
    plan = []
    for split, r in seed_ranges(cfg["splits"]).items():
        seeds = list(r)[:limit] if limit else list(r)
        plan += [(split, s) for s in seeds]
    k, n = shard
    return plan[k::n]


def parse_shard(text: str) -> tuple[int, int]:
    k, n = (int(x) for x in text.split("/"))
    if not 0 <= k < n:
        raise ValueError(f"--shard {text}: need 0 <= K < N")
    return k, n


def rodeo_root() -> Path:
    return Path(os.environ.get("RODEO_REPO") or REPO.parent / "rodeo")


def rodeo_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(rodeo_root()), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() + (" (dirty)" if subprocess.run(
            ["git", "-C", str(rodeo_root()), "status", "--porcelain", "--untracked-files=no"], capture_output=True,
            text=True).stdout.strip() else "")
    except OSError:
        return "unknown"


def worker(cfg, dataset: Path, index: int, workers: int, limit, shard=(0, 1)):
    import torch
    from jepa_rbd.data.rollouts import RolloutConfig, rollout_batch
    rcfg = RolloutConfig.from_dict(cfg["rollout"])
    torch.manual_seed(0)
    name = f"worker{index}" if shard == (0, 1) else f"shard{shard[0]}of{shard[1]}_worker{index}"
    reports = dataset / "reports" / f"{name}.jsonl"
    reports.parent.mkdir(parents=True, exist_ok=True)
    failed = {json.loads(line)["seed"] for path in (dataset / "reports").glob("*.jsonl") for line in path.read_text().splitlines()
              if json.loads(line)["status"] != "complete"}
    todo = [(split, s) for split, s in seed_plan(cfg, limit, shard)[index::workers]
            if not (dataset / split / f"{s:07d}.npz").exists() and s not in failed]
    gpu, commit = torch.cuda.get_device_name(0), rodeo_commit()
    print(f"worker {index} (shard {shard[0]}/{shard[1]}): {len(todo)} seeds on {gpu}", flush=True)
    for i in range(0, len(todo), rcfg.worlds_per_batch):
        chunk = todo[i:i + rcfg.worlds_per_batch]
        split_of = dict((s, sp) for sp, s in chunk)
        t0 = time.perf_counter()
        trajs, reps = rollout_batch([s for _, s in chunk], rcfg, log=lambda m: print(f"worker {index}:{m}", flush=True))
        seconds = time.perf_counter() - t0
        for t in trajs:
            t.meta.update(split=split_of[t.meta["seed"]], gpu=gpu, shard=f"{shard[0]}/{shard[1]}", rodeo_commit=commit, scene=str(t.meta["seed"]),
                          source_group="rodeo", seconds=seconds / len(chunk), jobs=workers)
            t.save(dataset / t.meta["split"] / f"{t.meta['seed']:07d}.npz")
        with reports.open("a") as fh:
            for r in reps:
                fh.write(json.dumps({**r, "split": split_of[r["seed"]], "seconds": seconds / len(chunk), "gpu": gpu}) + "\n")
        print(f"worker {index}: {i + len(chunk)}/{len(todo)} ({seconds:.0f} s for {len(chunk)})", flush=True)


def houdini(cfg, dataset: Path):
    import torch
    from jepa_rbd.data.exports import from_export
    root = rodeo_root()
    gpu, commit = torch.cuda.get_device_name(0), rodeo_commit()
    for scene, spec in cfg["houdini"].items():
        folder = root / spec["dir"]
        scenes = [folder / s for s in spec.get("scenes", cfg["houdini_scenes"])]
        scenes = [s for s in scenes if s.exists()]
        files = sorted({Path(f) for pattern in spec["rollouts"] for f in glob.glob(str(folder / pattern))
                        if not Path(f).name.startswith(("scene", "prep"))})
        if not files:
            print(f"houdini {scene}: no rollouts in {folder}", flush=True)
        for f in files:
            rel = f.relative_to(folder)
            out = dataset / "houdini" / scene / (str(rel.with_suffix("")).replace("/", "__").replace(" ", "_") + ".npz")
            if out.exists():
                continue
            names = set(np.load(f)["names"].astype(str))
            match = next((s for s in scenes if names <= set(np.load(s)["names"].astype(str))), None)
            t0 = time.perf_counter()
            try:
                t = from_export(f, match, contact_radius=float(cfg["contact_radius"]))
            except Exception as exc:                      # recorded, the others go on
                print(f"houdini {scene}/{rel}: {type(exc).__name__}: {exc}", flush=True)
                continue
            t.meta.update(split="houdini", scene=scene, source_group="houdini", run=str(rel), gpu=gpu, rodeo_commit=commit,
                          seconds=time.perf_counter() - t0, family="houdini")
            t.save(out)
            print(f"houdini {scene}/{rel}: {t.bodies} bodies, {t.frames} frames at {t.fps:g} fps, scene file "
                  f"{None if match is None else match.name}", flush=True)


def summarize(cfg, dataset: Path, out: Path):
    from jepa_rbd.data.format import load
    from jepa_rbd.data.splits import check_manifest
    entries, commits = [], Counter()
    for path in sorted(dataset.glob("*/*.npz")) + sorted(dataset.glob("houdini/*/*.npz")):
        t = load(path)
        m = t.meta
        commits[m.get("rodeo_commit", "unknown")] += 1
        entries.append({"path": str(path.relative_to(dataset)), "split": m["split"], "scene": m["scene"],
                        "source_group": m["source_group"], "family": m["family"], "kind": m.get("kind"),
                        "solver": m.get("solver") if isinstance(m.get("solver"), str) else (m.get("solver") or {}).get("kind"),
                        "bodies": t.bodies, "frames": t.frames, "fps": t.fps, "kicks": int((np.abs(t.action).sum(-1) > 0).sum()),
                        "constraints": 0 if t.constraint_a is None else len(t.constraint_a),
                        "broken_end": int(t.broken[-1]), "contacts_per_frame": len(t.contacts) / t.frames,
                        "bytes": path.stat().st_size, "seconds": m.get("seconds")})
    check_manifest(entries)
    (dataset / "manifest.jsonl").write_text("".join(json.dumps(e) + "\n" for e in entries))
    reports = [json.loads(line) for p in (dataset / "reports").glob("*.jsonl") for line in p.read_text().splitlines()]
    failed = [r for r in reports if r["status"] != "complete"]
    by_split = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    # rodeo_commit is the checkout when the summary is written; rodeo_commits is what the trajectories record
    summary = {"name": cfg["name"], "dataset": str(dataset), "rodeo_commit": rodeo_commit(),
               "rodeo_commits": dict(commits), "config": cfg,
               "splits": {}, "failed": failed, "gpus": sorted({r.get("gpu") for r in reports if r.get("gpu")})}
    seconds_of = {(r["split"], r["seed"]): r["seconds"] for r in reports if r["status"] == "complete"}
    for e in entries:
        if e["seconds"] is None and e["source_group"] == "rodeo":
            e["seconds"] = seconds_of.get((e["split"], int(e["scene"])))
    for split, es in by_split.items():
        secs = [e["seconds"] for e in es if e["seconds"]]
        summary["splits"][split] = {
            "trajectories": len(es), "families": dict(Counter(e["family"] for e in es)),
            "bodies": {"mean": float(np.mean([e["bodies"] for e in es])), "max": max(e["bodies"] for e in es)},
            "frames": sorted({e["frames"] for e in es}), "fps": sorted({e["fps"] for e in es}),
            "with_kicks": sum(e["kicks"] > 0 for e in es), "kicks": sum(e["kicks"] for e in es),
            "with_constraints": sum(e["constraints"] > 0 for e in es), "with_breaks": sum(e["broken_end"] > 0 for e in es),
            "contacts_per_frame_mean": float(np.mean([e["contacts_per_frame"] for e in es])),
            "megabytes": sum(e["bytes"] for e in es) / 1e6,
            "seconds_per_trajectory": float(np.mean(secs)) if secs else None}
    tried = Counter(r["split"] for r in reports)
    for split, n in tried.items():
        if split in summary["splits"]:
            summary["splits"][split]["failed"] = sum(r["split"] == split for r in failed)
            summary["splits"][split]["tried"] = n
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["splits"], indent=1))
    print(f"{len(failed)} failed seeds; summary in {out / 'metrics.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase0_data.yaml"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="at most this many seeds per split")
    ap.add_argument("--shard", default="0/1", help="K/N: this machine's share of the seeds (see the module text)")
    ap.add_argument("--skip-houdini", action="store_true")
    ap.add_argument("--summarize", action="store_true", help="manifest and summary from what is on disk")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    dataset = REPO / cfg["dataset"]
    out = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    if args.worker is not None:
        worker(cfg, dataset, args.worker, args.jobs, args.limit, parse_shard(args.shard))
        return
    if not args.summarize:
        t0 = time.perf_counter()
        parse_shard(args.shard)
        extra = (["--limit", str(args.limit)] if args.limit else []) + ["--shard", args.shard]
        procs = [subprocess.Popen([sys.executable, __file__, "--config", args.config, "--jobs", str(args.jobs),
                                   "--worker", str(i), *extra]) for i in range(args.jobs)]
        codes = [p.wait() for p in procs]
        print(f"workers done in {time.perf_counter() - t0:.0f} s, exit codes {codes}", flush=True)
        if not args.skip_houdini:
            houdini(cfg, dataset)
    summarize(cfg, dataset, out)


if __name__ == "__main__":
    main()
