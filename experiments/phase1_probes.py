"""Phase 1: probes on frozen latents, the gate table (configs/phase1_jepa.yaml, HANDOFF §6–§7).

    python experiments/phase1_probes.py --config configs/phase1_jepa.yaml --checkpoints <jepa.pt> <supervised.pt>

Representations: each checkpoint's latents (the JEPA's target encoder, the supervised model's encoder), a randomly
initialised encoder of the same size (seeded), and the raw input features. Probes (`jepa_rbd.probes.linear`) are fitted
on train scenes, their L2 picked on val scenes, scored on test scenes. Next-position decode, one frame ahead: constant
velocity (with the kick), the supervised model's head, and the JEPA's predicted latent decoded by a ridge fitted on
target latents. Every score is also broken down by the test scenes' family. `--test <folder>` scores on another set of
scenes (e.g. RODEO's test scenes, data/rodeo_scenes/rodeo_scenes) with the same probes, fitted on the config's train and
val. Writes probes.json and probes.md to results/<date>_<name>[_<folder>]/.

Gate (proposed): the JEPA beats the random encoder and the supervised model on the contact and glue probes on held-out
scenes, without collapse.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
PROBES = ("contact", "ground", "glue_broken", "rest")


def family(scene) -> str:
    return scene.meta.get("family", "unknown")


def probe_frames(scenes, every):
    return [list(range(0, s.frames - 1, every)) for s in scenes]


@torch.no_grad()
def next_position(model, kind, scenes, frames, device):
    """{f: (dp_pred or z1, z_pred) per scene}: what the decode step needs, per scene and frame."""
    from jepa_rbd.data.transitions import POS, collate, pair_features
    rows = []
    for i, (s, fs) in enumerate(zip(scenes, frames)):
        items = [{"x0": s.x[f], "x1": s.x[f + 1], "action": s.action[f], "target": s.target[f],
                  "pair0": pair_features(s.p[f], s.radius), "pair1": pair_features(s.p[f + 1], s.radius),
                  "scene": i, "frame": f} for f in fs]
        b = {k: v.to(device) for k, v in collate(items).items()}
        z0 = model.encoder(b["x0"], b["pair0"], b["mask"])
        out = model.predictor(z0, b["action"], b["pair0"], b["mask"])
        for k, f in enumerate(fs):
            row = {"scene": i, "frame": f, "true_dp": s.p[f + 1] - s.p[f]}
            if kind == "supervised":
                row["dp"] = model.head(out[k]).cpu().numpy()[:, :3] * POS
            else:
                row["z_pred"] = out[k].cpu().numpy()
                row["z1"] = model.target(b["x1"][k:k + 1], b["pair1"][k:k + 1], b["mask"][k:k + 1])[0].cpu().numpy()
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_jepa.yaml"))
    ap.add_argument("--checkpoints", nargs="*", default=[])
    ap.add_argument("--out", default=None)
    ap.add_argument("--test", default=None, help="score on every .npz in this folder instead of the config's test split "
                    "(e.g. data/rodeo_scenes/rodeo_scenes); probes are still fitted on its train and val")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    pc = cfg["probes"]

    from jepa_rbd.data.transitions import load_scenes, split_paths
    from jepa_rbd.models.jepa import JEPA, ModelConfig, effective_rank, load_model
    from jepa_rbd.probes.linear import centroid_error_mm, encode_frames, probe_sets, ridge, ridge_apply, run_probe

    from jepa_rbd.replicate import versions

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    rng = np.random.default_rng(pc["seed"])
    scenes, frames = {}, {}
    for split, n in pc["scenes"].items():
        paths = split_paths(REPO / cfg["dataset"], split)
        paths = [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]
        if split == "test" and args.test:
            paths = sorted((REPO / args.test).glob("*.npz"))
        scenes[split] = load_scenes(paths)
        frames[split] = probe_frames(scenes[split], pc["frame_every"])
    families = sorted({family(s) for s in scenes["test"]})
    print(f"probe scenes {[(k, len(v)) for k, v in scenes.items()]} in {time.perf_counter() - t0:.0f} s", flush=True)

    torch.manual_seed(pc["seed"])
    reps = {"raw": None, "random": JEPA(ModelConfig.from_dict(cfg["model"])).to(device).eval().encoder}
    models = {}
    for path in args.checkpoints:
        model, ck = load_model(path, device)
        models[ck["kind"]] = model
        reps[ck["kind"]] = model
    results = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "versions": versions(), "checkpoints": args.checkpoints,
               "test": args.test or f"{cfg['dataset']}/test", "scenes": {k: len(v) for k, v in scenes.items()},
               "test_families": {f: sum(family(s) == f for s in scenes["test"]) for f in families},
               "probes": {}, "erank": {}, "next_position_mm": {}, "next_position_mm_by_family": {}}
    for name, rep in reps.items():
        fn = None if rep is None else (rep if name == "random" else rep.latents)
        sets = {split: probe_sets(scenes[split], frames[split], encode_frames(fn, scenes[split], frames[split], device))
                for split in ("train", "val")}
        z_test = encode_frames(fn, scenes["test"], frames["test"], device)
        groups = {}                                   # the test set by family: pile500 must not swamp the contact score
        for f in families:
            idx = [i for i, s in enumerate(scenes["test"]) if family(s) == f]
            groups[f] = probe_sets([scenes["test"][i] for i in idx], [frames["test"][i] for i in idx],
                                   [z_test[i] for i in idx])
        del z_test
        results["probes"][name] = {p: run_probe(sets["train"][p], sets["val"][p], None, device=device,
                                                groups={f: groups[f][p] for f in families}) for p in PROBES}
        z = np.concatenate([groups[f]["ground"][0] for f in families])   # one row per body and frame
        results["erank"][name] = effective_rank(torch.as_tensor(z[np.random.default_rng(0).permutation(len(z))[:20000]]))
        del sets, groups, z
        print(name, json.dumps({p: {k: v for k, v in r.items() if k != "by_group"}
                                for p, r in results["probes"][name].items()}), flush=True)

    # one frame ahead: constant velocity (kick included), supervised head, JEPA predictor + ridge decode
    test, tf = scenes["test"], frames["test"]
    from jepa_rbd.data.transitions import VEL
    def record(method, rows, pred):
        """Mean error over all test bodies and frames, and per family. rows: [{"scene", "true_dp"}], pred: (B,3) each."""
        results["next_position_mm"][method] = centroid_error_mm(np.concatenate(pred),
                                                                np.concatenate([r["true_dp"] for r in rows]))
        for f in families:
            k = [j for j, r in enumerate(rows) if family(test[r["scene"]]) == f]
            results["next_position_mm_by_family"].setdefault(f, {})[method] = centroid_error_mm(
                np.concatenate([pred[j] for j in k]), np.concatenate([rows[j]["true_dp"] for j in k]))

    rows, cv = [], []
    for i, (s, fs) in enumerate(zip(test, tf)):
        for f in fs:
            v = s.v[f] + s.action[f, :, :3] * VEL
            cv.append(v * s.dt)
            rows.append({"scene": i, "true_dp": s.p[f + 1] - s.p[f]})
    record("constant_velocity", rows, cv)
    if "supervised" in models:
        rows = next_position(models["supervised"], "supervised", test, tf, device)
        record("supervised", rows, [r["dp"] for r in rows])
    if "jepa" in models:
        fit_rows = next_position(models["jepa"], "jepa", scenes["train"], frames["train"], device)
        fit = ridge(np.concatenate([r["z1"] for r in fit_rows]), np.concatenate([r["true_dp"] for r in fit_rows]))
        rows = next_position(models["jepa"], "jepa", test, tf, device)
        record("jepa_target_decode", rows, [ridge_apply(fit, r["z1"]) for r in rows])
        record("jepa_predicted", rows, [ridge_apply(fit, r["z_pred"]) for r in rows])

    suffix = f"_{Path(args.test).name}" if args.test else ""
    out = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "probes.json").write_text(json.dumps(results, indent=1, default=str))
    lines = ["| representation | " + " | ".join(f"{p} AUROC / AP" for p in PROBES) + " | eff. rank |",
             "|---" * (len(PROBES) + 2) + "|"]
    for name, pr in results["probes"].items():
        cells = [f"{pr[p]['auroc']:.3f} / {pr[p]['ap']:.3f}" if "auroc" in pr[p] else "–" for p in PROBES]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {results['erank'][name]:.1f} |")
    lines += ["", "| next position, one frame | mean error (mm) |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in results["next_position_mm"].items()]
    names = list(results["probes"])
    for p in PROBES:                                  # AUROC by test family, each family's own label balance
        lines += ["", f"| {p}: family (scenes, positive rate) | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
        for f in families:
            got = [results["probes"][n][p].get("by_group", {}).get(f) for n in names]
            if not any(got):
                continue
            rate = next(g["test_positive_rate"] for g in got if g)
            cells = [f"{g['auroc']:.3f}" if g and g["auroc"] == g["auroc"] else "–" for g in got]
            lines.append(f"| {f} ({results['test_families'][f]}, {rate:.3f}) | " + " | ".join(cells) + " |")
    methods = list(results["next_position_mm"])
    lines += ["", "| next position (mm): family | " + " | ".join(methods) + " |", "|---" * (len(methods) + 1) + "|"]
    for f, row in results["next_position_mm_by_family"].items():
        lines.append(f"| {f} | " + " | ".join(f"{row[m]:.3f}" for m in methods) + " |")
    (out / "probes.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
