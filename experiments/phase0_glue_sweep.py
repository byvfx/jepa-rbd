"""Phase 0: how strong glue must be for RODEO's glued worlds to hold (configs/phase0_glue_sweep.yaml).

    python experiments/phase0_glue_sweep.py [--config ...] [--jobs 4] [--summarize]

Solves the first `worlds` glued seeds from `seeds_from` with unbreakable glue and records each world's peak bond
stress (`glue_peak_stress`). A world with strength_per_area s breaks iff s < its peak, so the summary gives the share
of worlds that break under RODEO's own strength draw and under candidate ranges. Writes worlds.jsonl, metrics.json and
peak_stress.png to results/<date>_<name>/.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiments"))
from phase0_generate import rodeo_commit  # noqa: E402


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text())
    base = yaml.safe_load((REPO / cfg["base"]).read_text())
    cfg["rollout"] = {**base["rollout"], **cfg.get("rollout", {})}
    return cfg


def glued_seeds(cfg):
    from jepa_rbd.data.rollouts import RolloutConfig, build_world
    rcfg = RolloutConfig.from_dict({**cfg["rollout"], "glue_strength": None})
    seeds, s = [], cfg["seeds_from"]
    while len(seeds) < cfg["worlds"]:
        w = build_world(s, rcfg)
        if "glue" in w["meta"]:
            seeds.append((s, float(w["meta"]["spec"]["glue"]["strength_per_area"])))   # RODEO's own draw
        s += 1
    return seeds


def worker(cfg, out: Path, index: int, workers: int):
    import torch
    from jepa_rbd.data.rollouts import RolloutConfig, rollout_batch
    rcfg = RolloutConfig.from_dict(cfg["rollout"])
    torch.manual_seed(0)
    path = out / f"worker{index}.jsonl"
    done = {json.loads(l)["seed"] for l in path.read_text().splitlines()} if path.exists() else set()
    gpu = torch.cuda.get_device_name(0)
    for seed, rodeo_strength in glued_seeds(cfg)[index::workers]:
        if seed in done:
            continue
        t0 = time.perf_counter()
        _, reps = rollout_batch([seed], rcfg, log=lambda m: print(f"worker {index}:{m}", flush=True))
        r = {**reps[0], "rodeo_strength_per_area": rodeo_strength, "seconds": time.perf_counter() - t0, "gpu": gpu}
        with path.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(f"worker {index}: seed {seed} {r['kind']} peak {r.get('glue_peak_stress', float('nan')):.3g} N/m² "
              f"({r['seconds']:.0f} s)", flush=True)


def break_share(peaks, low, high, unbreakable):
    """Expected share of worlds that break with strength log-uniform in [low, high], `unbreakable` of them never."""
    lo, hi = math.log(low), math.log(high)
    p = [min(max((math.log(x) - lo) / (hi - lo), 0.0), 1.0) if x > 0 else 0.0 for x in peaks]   # P(s < peak)
    return (1 - unbreakable) * float(np.mean(p))


def summarize(cfg, out: Path):
    rows = [json.loads(l) for p in sorted(out.glob("worker*.jsonl")) for l in p.read_text().splitlines()]
    (out / "worlds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: r["seed"])))
    ok = [r for r in rows if r["status"] == "complete" and "glue_peak_stress" in r]
    peaks = np.array([r["glue_peak_stress"] for r in ok])
    q = lambda x: {f"p{k}": float(np.percentile(x, k)) for k in (5, 25, 50, 75, 95)} if len(x) else {}  # noqa: E731
    by_kind = {k: {"worlds": int(sum(r["kind"] == k for r in ok)),
                   **q(np.array([r["glue_peak_stress"] for r in ok if r["kind"] == k]))}
               for k in sorted({r["kind"] for r in ok})}
    rodeo = [r for r in ok if math.isfinite(r["rodeo_strength_per_area"])]
    candidates = {f"[{lo:.3g}, {hi:.3g}] unbreakable {u}": break_share(peaks, lo, hi, u)
                  for lo, hi, u in cfg.get("candidates", [])}
    summary = {"name": cfg["name"], "rodeo_commit": rodeo_commit(), "config": cfg, "gpus": sorted({r["gpu"] for r in rows}),
               "worlds": len(rows), "complete": len(ok), "failed": [r for r in rows if r["status"] != "complete"],
               "seconds_per_world": float(np.mean([r["seconds"] for r in rows])) if rows else None,
               "peak_stress": q(peaks), "peak_stress_by_kind": by_kind,
               "rodeo_draw": {"finite": len(rodeo), "would_break": int(sum(r["rodeo_strength_per_area"] < r["glue_peak_stress"]
                                                                            for r in rodeo)),
                              "expected_break_share": break_share(peaks, 10 ** 3.5, 10 ** 5.0, 0.5)},
               "candidates": candidates}
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for kind in by_kind:
            x = np.sort([r["glue_peak_stress"] for r in ok if r["kind"] == kind])
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=f"{kind} ({len(x)})")
        ax.axvspan(10 ** 3.5, 10 ** 5.0, color="0.85", label="RODEO's strength draw")
        ax.set_xscale("log")
        ax.set_xlabel("peak bond stress = strength_per_area that just holds [N/m²]")
        ax.set_ylabel("share of worlds at or below")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "peak_stress.png", dpi=120)
    except ImportError:
        pass
    print(json.dumps({k: summary[k] for k in ("complete", "peak_stress", "peak_stress_by_kind", "rodeo_draw", "candidates")},
                     indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase0_glue_sweep.yaml"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    out.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        worker(cfg, out, args.worker, args.jobs)
        return
    if not args.summarize:
        t0 = time.perf_counter()
        procs = [subprocess.Popen([sys.executable, __file__, "--config", args.config, "--jobs", str(args.jobs),
                                   "--out", str(out), "--worker", str(i)]) for i in range(args.jobs)]
        codes = [p.wait() for p in procs]
        print(f"workers done in {time.perf_counter() - t0:.0f} s, exit codes {codes}", flush=True)
    summarize(cfg, out)


if __name__ == "__main__":
    main()
