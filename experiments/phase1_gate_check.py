"""Error bars for the Phase 1 gate, over training seeds and test scenes (configs/phase1_gate_check.yaml).

    python experiments/phase1_gate_check.py --config configs/phase1_gate_check.yaml [--seeds 1]

The probes are those of phase1_probes.py: same scenes, frames and fits, so seed 0 gives that script's numbers again.
Adds, per test set and probe: AUROC for every training seed; a 95% interval from resampling whole test scenes; the paired
difference JEPA − baseline with its interval; the within-scene AUROC. For broken glue also two references
(`jepa_rbd.probes.gate`): the opening of the bond from its rest layout, and a small network on one frame's raw inputs; and
the scores split by that opening. `--seeds K` uses the first K checkpoints of each model. Writes metrics.json and
probes.md to results/<date>_<name>/.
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
PROBES = ("contact", "glue_broken", "ground", "rest")
GATE = ("contact", "glue_broken")
BASELINES = ("random", "supervised")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_gate_check.yaml"))
    ap.add_argument("--seeds", type=int, default=None, help="use only the first K seeds of each model")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    base = yaml.safe_load((REPO / cfg["base"]).read_text())
    pc, bc = base["probes"], cfg["bootstrap"]

    from jepa_rbd.data.format import load
    from jepa_rbd.data.transitions import load_scenes, split_paths
    from jepa_rbd.models.jepa import JEPA, ModelConfig, load_model
    from jepa_rbd.probes.gate import (bond_inputs, bond_opening, fit_pair_mlp, interval, pooled, scene_counts, verdict,
                                      win_matrix, within)
    from jepa_rbd.probes.linear import auroc, encode_frames, fit_probe, probe_sets

    from jepa_rbd.replicate import versions

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    rng = np.random.default_rng(pc["seed"])                    # the draw of phase1_probes.py
    scenes, frames, paths = {}, {}, {}
    for split in ("train", "val"):
        p = split_paths(REPO / base["dataset"], split)
        paths[split] = [p[i] for i in sorted(rng.choice(len(p), min(pc["scenes"][split], len(p)), replace=False))]
    for name, folder in cfg["tests"].items():
        paths[name] = sorted((REPO / folder).glob("*.npz"))
    for name, p in paths.items():
        scenes[name] = load_scenes(p)
        frames[name] = [list(range(0, s.frames - 1, pc["frame_every"])) for s in scenes[name]]
    tests = list(cfg["tests"])
    print({k: len(v) for k, v in scenes.items()}, f"scenes in {time.perf_counter() - t0:.0f} s", flush=True)

    def random_encoder(seed):
        torch.manual_seed(seed)
        return JEPA(ModelConfig.from_dict(base["model"])).to(device).eval().encoder

    k = args.seeds
    encoders = {"raw": [lambda: None], "random": [lambda s=s: random_encoder(s) for s in cfg["random_seeds"][:k]]}
    for kind, files in cfg["checkpoints"].items():
        encoders[kind] = [lambda f=f: load_model(REPO / f, device)[0].latents for f in files[:k]]

    # rows[test][probe][representation] = [scores per seed]; labels and scene index are shared by all of them
    rows = {t: {p: {} for p in PROBES} for t in tests}
    labels = {t: {} for t in tests}
    for rep, makers in encoders.items():
        for make in makers:
            fn = make()
            fit = {s: probe_sets(scenes[s], frames[s], encode_frames(fn, scenes[s], frames[s], device))
                   for s in ("train", "val")}
            clf = {p: fit_probe(fit["train"][p], fit["val"][p], device=device)[0] for p in PROBES}
            del fit
            for t in tests:
                got = {p: ([], [], []) for p in PROBES}
                for i, (s, fs) in enumerate(zip(scenes[t], frames[t])):   # one scene at a time: pile500 has 125k pairs
                    sets = probe_sets([s], [fs], encode_frames(fn, [s], [fs], device))
                    for p in PROBES:
                        x, y = sets[p]
                        if len(y):
                            for store, v in zip(got[p], (clf[p].score(x), y, np.full(len(y), i))):
                                store.append(v)
                for p in PROBES:
                    score, y, idx = (np.concatenate(v) for v in got[p])
                    rows[t][p].setdefault(rep, []).append(score)
                    labels[t][p] = (y, idx)
            print(rep, {t: {p: round(auroc(rows[t][p][rep][-1], labels[t][p][0]), 3) for p in PROBES} for t in tests},
                  f"{time.perf_counter() - t0:.0f} s", flush=True)

    # references for the glue label
    opening = {}
    for t in tests:
        glued = [i for i, s in enumerate(scenes[t]) if s.constraint_active is not None and s.meta.get("family") == "glued"]
        opening[t] = np.concatenate([bond_opening(load(paths[t][i]))[frames[t][i]].ravel() for i in glued])
        rows[t]["glue_broken"]["opening_ref"] = [opening[t]]
    fit = [bond_inputs(scenes[s], frames[s]) for s in ("train", "val")]
    x_test = {t: bond_inputs(scenes[t], frames[t]) for t in tests}
    for t in tests:
        assert len(opening[t]) == len(labels[t]["glue_broken"][0])
        np.testing.assert_array_equal(x_test[t][1], labels[t]["glue_broken"][0])
    for seed in cfg["pair_mlp_seeds"][:k]:
        score = fit_pair_mlp(*fit, seed=seed, device=device)
        for t in tests:
            rows[t]["glue_broken"].setdefault("one_frame_mlp_ref", []).append(score(x_test[t][0]))

    out = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "config": cfg, "versions": versions(), "seeds": k,
           "probe_scenes": {s: len(v) for s, v in scenes.items()}, "tests": {}}
    lines = []
    for t in tests:
        res = out["tests"][t] = {}
        lines += [f"## {t} (`{cfg['tests'][t]}`)", ""]
        for p in PROBES:
            y, idx = labels[t][p]
            used, idx = np.unique(idx, return_inverse=True)       # only scenes with this label at all are resampled
            n = len(used)
            counts, one = scene_counts(n, bc["replicates"], bc["seed"]), np.ones((1, n))
            with_pos = int(len(np.unique(idx[y])))
            r = res[p] = {"scenes": n, "scenes_with_positives": with_pos, "samples": int(len(y)),
                          "positive_rate": float(y.mean()), "representations": {}, "differences": {}}
            boot = {}
            for rep, scores in rows[t][p].items():
                wins = [win_matrix(s, y, idx, n) for s in scores]
                boot[rep] = {f.__name__: (np.mean([f(w, one)[0] for w in wins]), np.mean([f(w, counts) for w in wins], 0))
                             for f in (pooled, within)}
                r["representations"][rep] = {"per_seed": [float(pooled(w, one)[0]) for w in wins], **{
                    f: {"mean": float(m), "ci95": interval(b)} for f, (m, b) in boot[rep].items()}}
            for other in [x for x in boot if x != "jepa"]:
                r["differences"][other] = {}
                for f in ("pooled", "within"):
                    d = float(boot["jepa"][f][0] - boot[other][f][0])
                    ci = interval(boot["jepa"][f][1] - boot[other][f][1])
                    r["differences"][other][f] = {"mean": d, "ci95": ci, "verdict": verdict(*ci)}
            lines += [f"### {p}: {n} scenes, {with_pos} with positives, positive rate {y.mean():.3f}", "",
                      "| representation | per seed | mean AUROC [95%] | JEPA − it [95%] | within-scene AUROC [95%] | JEPA − it, within |",
                      "|---|---|---|---|---|---|"]
            def ci(d, sign=""):
                return f"{d['mean']:{sign}.3f} [{d['ci95'][0]:{sign}.3f}, {d['ci95'][1]:{sign}.3f}]"
            for rep, v in r["representations"].items():
                diff = r["differences"].get(rep)
                cells = [", ".join(f"{a:.3f}" for a in v["per_seed"]), ci(v["pooled"]),
                         f"{ci(diff['pooled'], '+')} {diff['pooled']['verdict']}" if diff else "–", ci(v["within"]),
                         f"{ci(diff['within'], '+')} {diff['within']['verdict']}" if diff else "–"]
                lines.append(f"| {rep} | " + " | ".join(cells) + " |")
            lines.append("")
        y, idx = labels[t]["glue_broken"]
        edges = np.array(cfg["opening_bins_mm"], float) / 1000
        reps = list(rows[t]["glue_broken"])
        res["glue_by_opening"] = []
        lines += ["### glue_broken by opening: broken bonds in the bin against all intact bonds", "",
                  "| opening (mm) | broken bonds | scenes | " + " | ".join(reps) + " |", "|---" * (3 + len(reps)) + "|"]
        for lo, hi in zip(edges[:-1], edges[1:]):
            inside = y & (opening[t] >= lo) & (opening[t] < hi)
            keep = inside | ~y
            a = {rep: float(np.mean([auroc(s[keep], y[keep]) for s in ss])) for rep, ss in rows[t]["glue_broken"].items()}
            row = {"mm": [lo * 1000, hi * 1000], "bonds": int(inside.sum()), "scenes": int(len(np.unique(idx[inside]))), "auroc": a}
            res["glue_by_opening"].append(row)
            lines.append(f"| {lo * 1000:g}–{hi * 1000:g} | {row['bonds']} | {row['scenes']} | "
                         + " | ".join(f"{a[rep]:.3f}" for rep in reps) + " |")
        lines.append("")
        vs = {(p, b): res[p]["differences"][b]["pooled"]["verdict"] for p in GATE for b in BASELINES}
        gate = "pass" if set(vs.values()) == {"better"} else "fail" if "worse" in vs.values() else "undecided"
        res["gate"] = {"verdict": gate, **{f"{p} vs {b}": v for (p, b), v in vs.items()}}
        lines += [f"**Gate on {t}: {gate}** (" + "; ".join(f"{p} against {b}: {v}" for (p, b), v in vs.items()) + ").", ""]
    out["wall_seconds"] = time.perf_counter() - t0
    folder = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    (folder / "probes.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
