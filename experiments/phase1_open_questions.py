"""Phase 1's open questions, without training (configs/phase1_open_questions.yaml).

    python experiments/phase1_open_questions.py --config configs/phase1_open_questions.yaml [--limit N] [--out DIR] [--plot-only]

Uses the gate check's checkpoints, probe scenes, frames and fits; at the gate's 400 probe scenes the own-test scores
are the audit's again (checked against `reproduces`).
A. The Houdini split: the probes fitted on v2, scored on the converted Houdini runs, for all runs and by solver. The
   runs of one Houdini scene are resampled together. The files have no per-bond glue state, so no broken-glue probe.
B. Before the break: for every bond still intact at a frame, is it broken k frames later? Read from each encoder's
   latent of that frame, and from the predictors' outputs, which see the frame's action; beside the raw inputs with
   and without the action.
C. Probe data: the gate probes fitted on more and fewer scenes, scored on the own test split.
`--limit N` is a smoke test: N scenes a set, one seed, 200 resamples. Writes metrics.json, probes.md and
probe_sizes.png to results/<date>_<name>/; `--plot-only` redraws the figure from the metrics.json in `--out`.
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
KINDS = ("raw", "random", "jepa", "supervised")
PROBES = ("contact", "glue_broken", "ground", "rest")
GATE, WIDE = "sum_prod", "sum_absdiff_prod"
NAMES = {"raw": "raw inputs", "random": "random encoder", "jepa": "JEPA", "supervised": "supervised"}


def fmt(d: dict, sign: str = "") -> str:
    return f"{d['mean']:{sign}.3f} [{d['ci95'][0]:{sign}.3f}, {d['ci95'][1]:{sign}.3f}]"


def plot(out: dict, folder: Path, readout: str = WIDE):
    """probe_sizes.png: pooled AUROC on the own test split against the number of probe-training scenes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colour = dict(zip(KINDS, ("#257de0", "#f47230", "#00b894", "#f2a600")))     # fixed order, one hue a representation
    sizes = sorted(int(n) for n in out["sizes"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharex=True, sharey=True, gridspec_kw={"wspace": 0.42})
    for ax, (p, title) in zip(axes, (("contact", "Two bodies in contact"), ("glue_broken", "Glue bond broken"))):
        ends = {}
        for kind in KINDS:
            ys = [out["sizes"][str(n)][p]["scores"][f"{kind}|{readout}"]["pooled"]["mean"] for n in sizes]
            ax.plot(sizes, ys, color=colour[kind], lw=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=2, solid_capstyle="round")
            ends[kind] = ys[-1]
        at, gap = {}, 0.03                                      # name each line at its end, pushed apart where close
        for kind in sorted(ends, key=ends.get):
            at[kind] = max(ends[kind], max(at.values(), default=-1.0) + gap)
        shift = np.mean(list(ends.values())) - np.mean(list(at.values()))    # keep the stack centred on its lines
        for kind, y in at.items():
            y += shift
            ax.annotate(f"{NAMES[kind]} {ends[kind]:.3f}", (sizes[-1], y), xytext=(9, 0), textcoords="offset points",
                        va="center", color=ink, fontsize=8, annotation_clip=False)
        ax.set_title(title, loc="left", color=ink, fontsize=10)
        ax.set_xscale("log")
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.set_xlim(sizes[0] / 1.12, sizes[-1] * 1.12)
        ax.minorticks_off()
        ax.set_ylim(0.5, 1.0)
        ax.grid(axis="y", color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=soft, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(axis)
        ax.set_xlabel("scenes the probe is fitted on", color=soft)
    axes[0].set_ylabel("AUROC, pooled (0.5 is chance)", color=soft)
    handles = [plt.Line2D([], [], color=colour[k], marker="o", markersize=7, markeredgecolor="white", lw=2) for k in KINDS]
    fig.legend(handles, [NAMES[k] for k in KINDS], loc="upper left", bbox_to_anchor=(0.01, 0.905), ncols=4,
               frameon=False, labelcolor=soft, handlelength=1.6)
    fig.suptitle(f"Linear pair probes with a difference term, by probe data (own test split, mean of "
                 f"{out['seeds']['jepa']} seed{'s' if out['seeds']['jepa'] > 1 else ''}; intervals in probes.md)", x=0.015, ha="left", color=ink, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.85, top=0.74, bottom=0.15)
    fig.savefig(folder / "probe_sizes.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_open_questions.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N scenes a set, one seed, 200 resamples")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="redraw probe_sizes.png from the metrics.json in --out")
    args = ap.parse_args()
    if args.plot_only:
        plot(json.loads((Path(args.out) / "metrics.json").read_text()), Path(args.out))
        return
    cfg = yaml.safe_load(Path(args.config).read_text())
    gate = yaml.safe_load((REPO / cfg["gate_check"]).read_text())
    base = yaml.safe_load((REPO / gate["base"]).read_text())
    pc, bc, k = base["probes"], dict(gate["bootstrap"]), 1 if args.limit else None
    hc, zc, ac = cfg["houdini"], cfg["probe_sizes"], cfg["ahead"]
    if args.limit:
        bc["replicates"] = 200
    sizes = [args.limit // 2, args.limit] if args.limit else zc["scenes"]
    ref = args.limit or hc["probe_scenes"]                      # the gate's probe set

    import scipy

    from jepa_rbd.data.transitions import load_scenes, split_paths
    from jepa_rbd.models.jepa import JEPA, ModelConfig, load_model
    from jepa_rbd.probes.audit import (ahead_sets, bootstrap, difference, encode_predicted, fit_probes, score_scenes,
                                       summary)
    from jepa_rbd.probes.gate import cluster_counts, per_scene, pooled, scene_counts, win_matrix
    from jepa_rbd.probes.linear import READOUTS, encode_frames, fit_probe

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    rng = np.random.default_rng(pc["seed"])                    # the draw of phase1_probes.py and the gate check
    drawn = {}
    for split in ("train", "val"):
        p = split_paths(REPO / base["dataset"], split)
        drawn[split] = [p[i] for i in sorted(rng.choice(len(p), min(pc["scenes"][split], len(p)), replace=False))][:args.limit]
    taken = set(drawn["train"])
    rest = [p for p in split_paths(REPO / base["dataset"], "train") if p not in taken]
    srng = np.random.default_rng(zc["seed"])
    order = srng.permutation(len(drawn["train"]))
    extra = [rest[i] for i in sorted(srng.choice(len(rest), max(max(sizes) - len(drawn["train"]), 0), replace=False))]
    pool, val = load_scenes(drawn["train"] + extra), load_scenes(drawn["val"])
    tests = {"own": load_scenes(sorted((REPO / gate["tests"]["own"]).glob("*.npz"))[:args.limit]),
             "houdini": load_scenes(sorted((REPO / hc["folder"]).glob("*/*.npz"))[:args.limit])}

    def every(scenes):
        return [list(range(0, s.frames - 1, pc["frame_every"])) for s in scenes]

    def subset(n):
        """The n probe-training scenes: nested inside the gate's set, in its order; above it, that set and more."""
        m = len(drawn["train"])
        return sorted(order[:n].tolist()) if n <= m else list(range(n))

    frames = {t: every(v) for t, v in tests.items()}
    print({"pool": len(pool), "val": len(val), **{t: len(v) for t, v in tests.items()}},
          f"scenes in {time.perf_counter() - t0:.0f} s", flush=True)

    def model_of(kind, i):
        """(latent function, model or None) for training seed i."""
        if kind == "raw":
            return None, None
        if kind == "random":
            torch.manual_seed(gate["random_seeds"][i])
            return JEPA(ModelConfig.from_dict(base["model"])).to(device).eval().encoder, None
        model = load_model(REPO / gate["checkpoints"][kind][i], device)[0]
        return model.latents, model

    seeds = {"raw": 1, "random": len(gate["random_seeds"][:k]),
             **{kind: len(files[:k]) for kind, files in gate["checkpoints"].items()}}
    full = {r: tuple(p) for r, p in cfg["readouts"].items()}

    # A and C: the gate's probes at every size on the own test split; at the gate's size on the Houdini runs too
    wins, labels = {}, {t: {} for t in tests}                 # wins[(test, size)][probe][(kind, readout)] = one per seed
    for kind in KINDS:
        for i in range(seeds[kind]):
            fn = model_of(kind, i)[0]
            for n in sizes:
                fit = {"train": [pool[j] for j in subset(n)], "val": val}
                clf = fit_probes(fn, fit, {s: every(v) for s, v in fit.items()}, full, device)
                seen = {}
                for t in ["own"] + (["houdini"] if n == ref else []):
                    for r, by_probe in score_scenes(fn, clf, tests[t], frames[t], device, cfg["max_rows"]).items():
                        for p, (s, y, idx) in by_probe.items():
                            if not len(y) or (t == "houdini" and p not in hc["probes"]):
                                continue
                            if p not in labels[t]:               # only scenes with this label at all are resampled
                                used, inv = np.unique(idx, return_inverse=True)
                                labels[t][p] = (y, inv, used)
                            y0, inv, used = labels[t][p]
                            assert np.array_equal(y, y0), (t, p, kind, r)
                            w = win_matrix(s, y, inv, len(used))
                            wins.setdefault((t, n), {}).setdefault(p, {}).setdefault((kind, r), []).append(w)
                            seen[f"{t}/{p}/{r}"] = round(float(pooled(w, np.ones((1, len(used))))[0]), 3)
                print(kind, i, n, seen, f"{time.perf_counter() - t0:.0f} s", flush=True)

    def scored(ws_by_key, counts, weight=None):
        """({key: bootstrap}, {"kind|readout": per-seed values and summaries}) for one label on one set of scenes."""
        one = np.ones((1, counts.shape[1])) if weight is None else np.asarray(weight, float)[None]
        boot = {key: bootstrap(ws, counts, weight) for key, ws in ws_by_key.items()}
        table = {"|".join(key): {"per_seed": [float(pooled(w, one)[0]) for w in ws],
                                 "per_seed_per_scene": [float(per_scene(w, one)[0]) for w in ws], **summary(boot[key])}
                 for key, ws in ws_by_key.items()}
        return boot, table

    def differences(boot, pairs):
        return {f"{'|'.join(a)} - {'|'.join(b)}": difference(boot[a], boot[b]) for a, b in pairs if a in boot and b in boot}

    def versus(readouts, names=KINDS):
        return [((a, r), (b, r)) for r in readouts for a, b in
                (("jepa", "random"), ("jepa", "supervised"), ("jepa", "raw"), ("raw", "random"), ("raw", "supervised"))
                if a in names and b in names]

    # C: by probe data
    by_size = {}
    for n in sizes:
        by_size[n] = {}
        for p in ("contact", "glue_broken"):
            y, inv, used = labels["own"][p]
            boot, table = scored(wins[("own", n)][p], scene_counts(len(used), bc["replicates"], bc["seed"]))
            by_size[n][p] = {"scores": table, "differences": differences(boot, versus(full))}
    checked = [f"{a}|{r} - {b}|{r}" for r in full for a, b in (("jepa", "random"), ("jepa", "supervised"), ("jepa", "raw"))]
    top = max(sizes)
    moved = {f"{p}: {name}": [by_size[n][p]["differences"][name]["pooled"]["verdict"] for n in (ref, top)]
             for p in ("contact", "glue_broken") for name in checked}
    moved = {key: v for key, v in moved.items() if v[0] != v[1]}
    size_verdict = {"sizes": [ref, top], "holds": not moved, "changed": moved}

    # A: the Houdini runs
    solver = [s.meta["solver"] if isinstance(s.meta["solver"], str) else s.meta["solver"].get("kind") for s in tests["houdini"]]
    groups = {"all": None, **hc["groups"]}
    houdini = {}
    for p in [p for p in hc["probes"] if p in labels["houdini"]]:
        y, inv, used = labels["houdini"][p]
        counts = cluster_counts(np.array([tests["houdini"][u].meta["scene"] for u in used]), bc["replicates"], bc["seed"])
        houdini[p] = {"runs": int(len(used)), "scenes": int(len({tests['houdini'][u].meta['scene'] for u in used})),
                      "samples": int(len(y)), "positive_rate": float(y.mean()), "by_group": {}}
        for g, kinds in groups.items():
            keep = np.ones(len(used)) if kinds is None else np.array([float(solver[u] in kinds) for u in used])
            rows = keep[inv] > 0
            boot, table = scored(wins[("houdini", ref)][p], counts, keep)
            houdini[p]["by_group"][g] = {
                "runs": int(keep.sum()), "samples": int(rows.sum()),
                "positive_rate": float(y[rows].mean()) if rows.any() else float("nan"), "scores": table,
                "differences": differences(boot, versus([r for r, probes in full.items() if p in probes]))}

    # B: before the break
    H = list(ac["horizons"])

    def glued(scenes):
        return [s for s in scenes if s.constraint_active is not None and s.meta.get("family") == "glued"]

    bonds = {"train": glued([pool[j] for j in subset(ref)]), "val": glued(val), "test": glued(tests["own"])}
    when = {s: [list(range(0, x.frames - max(H), ac["frame_every"])) for x in v] for s, v in bonds.items()}

    def with_action(scenes, fs):
        return [{f: np.concatenate([s.x[f], s.action[f]], -1) for f in ff} for s, ff in zip(scenes, fs)]

    def readers(kind, i):
        """[(representation, function (scenes, frames) -> latents)] for training seed i."""
        fn, model = model_of(kind, i)
        out = [(kind, lambda ss, ff: encode_frames(fn, ss, ff, device))]
        if kind == "raw":
            out.append(("raw_action", with_action))
        if model is not None:
            out.append((kind + "_pred", lambda ss, ff: encode_predicted(model, ss, ff, device)))
        return out

    awins, alabels = {h: {} for h in H}, None
    for kind in KINDS:
        for i in range(seeds[kind]):
            for rep, encode in readers(kind, i):
                z = {s: encode(bonds[s], when[s]) for s in bonds}
                seen = {}
                for r in ac["readouts"]:
                    sets = {s: ahead_sets(bonds[s], when[s], z[s], H, READOUTS[r]) for s in bonds}
                    x, ys, idx = sets["test"]
                    if alabels is None:
                        used, inv = np.unique(idx, return_inverse=True)
                        alabels = (ys, inv, used)
                    for h in H:
                        assert np.array_equal(ys[h], alabels[0][h])
                        clf = fit_probe((sets["train"][0], sets["train"][1][h]), (sets["val"][0], sets["val"][1][h]), device=device)[0]
                        w = win_matrix(clf.score(x), ys[h], alabels[1], len(alabels[2]))
                        awins[h].setdefault((rep, r), []).append(w)
                        seen[f"{h}/{r}"] = round(float(pooled(w, np.ones((1, len(alabels[2]))))[0]), 3)
                    del sets
                print("ahead", rep, i, seen, f"{time.perf_counter() - t0:.0f} s", flush=True)
    ys, inv, used = alabels
    counts = scene_counts(len(used), bc["replicates"], bc["seed"])
    areps = ("raw", "raw_action", "random", "jepa", "jepa_pred", "supervised", "supervised_pred")
    apairs = [((a, r), (b, r)) for r in ac["readouts"] for a, b in (
        ("jepa", "raw"), ("jepa", "random"), ("jepa", "supervised"), ("jepa_pred", "raw_action"),
        ("jepa_pred", "supervised_pred"), ("jepa_pred", "jepa"), ("supervised_pred", "supervised"), ("raw_action", "raw"))]
    ahead = {}
    for h in H:
        boot, table = scored(awins[h], counts)
        d = differences(boot, apairs)

        def better(a, b):
            return d[f"{a}|{WIDE} - {b}|{WIDE}"]["pooled"]["verdict"] == "better"

        latent = all(better("jepa", b) for b in ("raw", "random", "supervised"))
        predicted = all(better("jepa_pred", b) for b in ("raw_action", "supervised_pred"))
        ahead[h] = {"rows": int(len(ys[h])), "positives": int(ys[h].sum()), "scenes": int(len(used)),
                    "scenes_with_positives": int(len(np.unique(inv[ys[h]]))), "scores": table, "differences": d,
                    "knows_before_the_break": {"latent": latent, "predicted_latent": predicted,
                                               "verdict": "shown" if latent or predicted else "not shown"}}

    out = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "config": cfg, "gate_check": gate,
           "base": {key: base[key] for key in ("name", "dataset", "model", "probes")}, "limit": args.limit,
           "versions": {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
           "seeds": seeds, "replicates": bc["replicates"],
           "scenes": {"probe_pool": len(pool), "val": len(val), **{t: len(v) for t, v in tests.items()},
                      **{f"glued_{s}": len(v) for s, v in bonds.items()}},
           "houdini": houdini, "ahead": ahead, "sizes": by_size, "sizes_verdict": size_verdict}
    if not args.limit:
        was = json.loads((REPO / cfg["reproduces"]).read_text())["tests"]["own"]
        out["audit_max_abs_difference"] = max(
            abs(a - b) for p in ("contact", "glue_broken") for key, v in by_size[ref][p]["scores"].items()
            for a, b in zip(v["per_seed"], was[p]["scores"][key]["per_seed"]))
    out["wall_seconds"] = time.perf_counter() - t0

    # tables
    lines = ["# Phase 1 open questions: the Houdini split, before the break, probe data", "",
             f"{out['device']}; {seeds['jepa']} training seeds a model; {bc['replicates']} resamples of whole scenes; "
             f"{out['wall_seconds']:.0f} s. Config `configs/{Path(args.config).name}`; the questions and how they are "
             "read were written there before this run. AUROC, mean of seeds [95%].", ""]
    if "audit_max_abs_difference" in out:
        lines += [f"Check: at {ref} probe scenes the own-test per-seed AUROCs are the audit's again, largest difference "
                  f"{out['audit_max_abs_difference']:.1e}.", ""]

    def cells(d):
        return f"{fmt(d['pooled'], '+')} {d['pooled']['verdict']} | {fmt(d['per_scene'], '+')} {d['per_scene']['verdict']}"

    lines += [f"## A. The Houdini split (`{hc['folder']}`), probes fitted on {ref} v2 scenes", "",
              "Runs of one Houdini scene are resampled together. One vote a scene means one vote a run here.", ""]
    for p, res in houdini.items():
        rs = [r for r, probes in full.items() if p in probes]
        lines += [f"### {p}: {res['runs']} runs of {res['scenes']} scenes, positive rate {res['positive_rate']:.3f}", ""]
        for g, part in res["by_group"].items():
            lines += [f"{g}: {part['runs']} runs, positive rate {part['positive_rate']:.3f}", "",
                      "| representation | " + " | ".join(f"{r}: pooled | {r}: one vote a run" for r in rs) + " |",
                      "|---" * (1 + 2 * len(rs)) + "|"]
            for kind in KINDS:
                lines.append(f"| {kind} | " + " | ".join(
                    f"{fmt(part['scores'][f'{kind}|{r}']['pooled'])} | {fmt(part['scores'][f'{kind}|{r}']['per_scene'])}"
                    for r in rs) + " |")
            lines += ["", "| a − b | readout | pooled | one vote a run |", "|---|---|---|---|"]
            lines += [f"| {name.split('|')[0]} − {name.split(' - ')[1].split('|')[0]} | {name.split('|')[1].split(' ')[0]} | {cells(d)} |"
                      for name, d in part["differences"].items()]
            lines.append("")

    lines += ["## B. Before the break: is a bond that is intact now broken k frames later?", "",
              f"Own test split, {out['scenes']['glued_test']} glued scenes, every frame; probes fitted on the glued scenes of the "
              f"{ref} probe scenes. `_pred` is the predictor's output, which sees the frame's action; `raw_action` is the raw "
              "inputs with the action appended.", ""]
    for h, res in ahead.items():
        v = res["knows_before_the_break"]
        lines += [f"### {h} frame{'s' if h > 1 else ''} ahead: {res['positives']} of {res['rows']} intact bond-frames break "
                  f"({res['positives'] / max(res['rows'], 1):.4f}), in {res['scenes_with_positives']} of {res['scenes']} scenes", "",
                  "| representation | " + " | ".join(f"{r}: pooled | {r}: one vote a scene" for r in ac["readouts"]) + " |",
                  "|---" * (1 + 2 * len(ac["readouts"])) + "|"]
        for rep in areps:
            lines.append(f"| {rep} | " + " | ".join(
                f"{fmt(res['scores'][f'{rep}|{r}']['pooled'])} | {fmt(res['scores'][f'{rep}|{r}']['per_scene'])}"
                for r in ac["readouts"]) + " |")
        lines += ["", "| a − b | readout | pooled | one vote a scene |", "|---|---|---|---|"]
        lines += [f"| {name.split('|')[0]} − {name.split(' - ')[1].split('|')[0]} | {name.split('|')[1].split(' ')[0]} | {cells(d)} |"
                  for name, d in res["differences"].items()]
        lines += ["", f"**The JEPA knows before the break, {h} frame{'s' if h > 1 else ''} ahead: {v['verdict']}** "
                  f"(its latent better than raw, random and supervised: {v['latent']}; its predicted latent better than "
                  f"raw with the action and the supervised predictor: {v['predicted_latent']}).", ""]

    lines += ["## C. Probe data: own test split, pooled, by the number of probe-training scenes", ""]
    for p in ("contact", "glue_broken"):
        for r in [r for r, probes in full.items() if p in probes]:
            lines += [f"### {p}, `{r}`", "", "| scenes | " + " | ".join(KINDS) + " | JEPA − random | JEPA − supervised | JEPA − raw |",
                      "|---" * (4 + len(KINDS)) + "|"]
            for n in sizes:
                res = by_size[n][p]
                ds = [res["differences"][f"jepa|{r} - {b}|{r}"]["pooled"] for b in ("random", "supervised", "raw")]
                lines.append(f"| {n} | " + " | ".join(fmt(res["scores"][f"{kind}|{r}"]["pooled"]) for kind in KINDS) + " | "
                             + " | ".join(f"{fmt(d, '+')} {d['verdict']}" for d in ds) + " |")
            lines.append("")
    lines += [f"**The order at {ref} probe scenes holds at {top}: {size_verdict['holds']}**"
              + ("." if not moved else " (changed: " + "; ".join(f"{key}: {a} → {b}" for key, (a, b) in moved.items()) + ")."), ""]

    folder = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    (folder / "probes.md").write_text("\n".join(lines), encoding="utf-8")
    plot(json.loads(json.dumps(out, default=str)), folder)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
