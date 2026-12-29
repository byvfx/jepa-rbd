"""RODEO's own test scenes as the held-out split `rodeo_scenes` (configs/rodeo_scenes.yaml; jepa_rbd.data.rodeo_scenes).

    python experiments/rodeo_scenes.py [--config configs/rodeo_scenes.yaml] [--list] [--root <RODEO results>]

--list prints the selection without converting (no GPU). Otherwise each scene goes to <dataset>/rodeo_scenes/<scene>.npz
(existing files are kept), the same scene reached twice (same shapes and motion in every frame) is written once, and a
summary goes to results/<date>_rodeo_scenes/metrics.json. Contact labels use RODEO's detection, so this needs CUDA.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def rodeo_root() -> Path:
    return Path(os.environ.get("RODEO_REPO") or REPO.parent / "rodeo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/rodeo_scenes.yaml"))
    ap.add_argument("--root", default=None, help="the folder holding RODEO's results runs (default <RODEO>/results)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())

    from jepa_rbd.data.format import load
    from jepa_rbd.data.rodeo_scenes import constraints_path, convert, rollout_key, select

    root = Path(args.root) if args.root else rodeo_root() / cfg["root"]
    entries = select(root, cfg)
    print(f"{len(entries)} scenes under {root}: {dict(Counter(e.family for e in entries))}", flush=True)
    if args.list:
        for e in entries:
            print(f"  {e.scene:18s} {e.family:8s} {e.run}  glue state: {constraints_path(e.rollout).exists()}")
        return

    import torch
    out = REPO / cfg["dataset"] / "rodeo_scenes"
    out.mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    seen, rows, t_all = {}, [], time.perf_counter()
    for e in entries:
        path = out / f"{e.scene}.npz"
        t0 = time.perf_counter()
        if path.exists():
            t = load(path)
        else:
            try:
                t = convert(e, contact_radius=float(cfg["contact_radius"]))
            except Exception as exc:                      # recorded, the others go on
                print(f"{e.scene}: {type(exc).__name__}: {exc}", flush=True)
                rows.append({"scene": e.scene, "run": e.run, "status": f"failed: {type(exc).__name__}: {exc}"})
                continue
        key = rollout_key(t)
        if key in seen:
            print(f"{e.scene}: the same rollout as {seen[key]}, left out", flush=True)
            path.unlink(missing_ok=True)
            rows.append({"scene": e.scene, "run": e.run, "status": f"duplicate of {seen[key]}"})
            continue
        seen[key] = e.scene
        if not path.exists():
            t.meta.update(gpu=gpu, seconds=time.perf_counter() - t0)
            t.save(path)
        broken = int(t.broken[-1]) if t.constraint_active is not None else None
        rows.append({"scene": e.scene, "family": e.family, "run": e.run, "status": "complete", "bodies": t.bodies,
                     "frames": t.frames, "fps": t.fps, "static": int(t.static.sum()), "contacts": len(t.contacts),
                     "constraints": None if t.constraint_a is None else len(t.constraint_a), "broken_at_end": broken})
        print(f"{e.scene}: {t.bodies} bodies, {t.frames} frames at {t.fps:g} fps, {int(t.static.sum())} static, "
              f"broken {broken}", flush=True)

    done = [r for r in rows if r["status"] == "complete"]
    summary = {"config": cfg, "root": str(root), "gpu": gpu, "seconds": time.perf_counter() - t_all,
               "scenes": len(done), "families": dict(Counter(r["family"] for r in done)),
               "glued_with_breaks": sum(1 for r in done if r["family"] == "glued" and (r["broken_at_end"] or 0) > 0),
               "left_out": [r for r in rows if r["status"] != "complete"], "rows": rows}
    res = REPO / "results" / f"{date.today().isoformat()}_rodeo_scenes"
    res.mkdir(parents=True, exist_ok=True)
    (res / "metrics.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(done)} scenes in {out}; summary in {res / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
