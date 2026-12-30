"""Phase 1 audit: pair readouts, per-scene averaging, encoder depth and the copy baselines (configs/phase1_audit.yaml).

    python experiments/phase1_audit.py --config configs/phase1_audit.yaml [--limit N] [--out DIR] [--plot-only]

Uses the gate check's checkpoints, scenes, frames, fits and bootstrap (configs/phase1_gate_check.yaml), so the gate's
readout `sum_prod` gives that script's per-seed AUROCs again (checked against `reproduces`). Adds:
- every pair probe under each readout of the config, for the raw inputs, random encoders, the JEPA and the supervised
  model: AUROC pooled, within scenes and with one vote a scene, each with a 95% interval from resampling test scenes;
- the same probes read after each encoder block (`Encoder.hidden`) and from the JEPA's online encoder;
- paired differences with verdicts, and the config's claims judged by the rule written there;
- on the val split, the JEPA predictor's error beside repeating the current latent, and the supervised model's loss
  beside predicting no change.
`--limit N` is a smoke test: N scenes a set, one seed, 200 resamples. Writes metrics.json, probes.md and readouts.png
to results/<date>_<name>/; `--plot-only` redraws the figure from the metrics.json in `--out`.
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
GATE = "sum_prod"


def fmt(d: dict, sign: str = "") -> str:
    return f"{d['mean']:{sign}.3f} [{d['ci95'][0]:{sign}.3f}, {d['ci95'][1]:{sign}.3f}]"


def judge(expect: str, verdict: str) -> str:
    """One comparison against what the config expects: 'as expected', 'opposite' or 'undecided'."""
    if expect == "not_better":
        return "opposite" if verdict == "better" else "as expected"
    return "as expected" if verdict == expect else "undecided" if verdict == "undecided" else "opposite"


def outcome(states: list[str]) -> str:
    return "fails" if "opposite" in states else "holds" if set(states) == {"as expected"} else "undecided"


def bound(r: dict, at_least: float | None = None, at_most: float | None = None) -> str:
    """A ratio with its interval against a threshold: decided only if the whole interval is on one side."""
    lo, hi = r["ci95"]
    if at_least is not None:
        return "as expected" if lo >= at_least else "opposite" if hi < at_least else "undecided"
    return "as expected" if hi <= at_most else "opposite" if lo > at_most else "undecided"


def plot(out: dict, folder: Path, test: str = "own", before: str = GATE, after: str = "sum_absdiff_prod"):
    """readouts.png: each representation's pooled AUROC on the two gate probes under the gate's readout and under the
    one with a difference term, with the scene-bootstrap intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    shade = {before: "#84b9f3", after: "#1b64be"}              # one hue, light to dark: the gate's readout, then the wider
    names = {"raw": "raw inputs", "random": "random encoder", "jepa": "JEPA", "supervised": "supervised"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharex=True, sharey=True)
    for ax, (p, title) in zip(axes, (("contact", "Two bodies in contact"), ("glue_broken", "Glue bond broken"))):
        scores = out["tests"][test][p]["scores"]
        for row, rep in enumerate(KINDS):
            y = len(KINDS) - 1 - row
            v = {r: scores[f"{rep}|{r}"]["pooled"] for r in (before, after)}
            for r, dy in ((before, 0.16), (after, -0.16)):
                lo, hi = v[r]["ci95"]
                ax.plot([lo, hi], [y + dy, y + dy], color=shade[r], lw=2, solid_capstyle="round", zorder=2)
                ax.scatter(v[r]["mean"], y + dy, s=70, color=shade[r], edgecolor="white", linewidth=2, zorder=3)
                left = v[r]["mean"] < v[after if r == before else before]["mean"]
                ax.annotate(f"{v[r]['mean']:.3f}", (lo if left else hi, y + dy), xytext=(-6 if left else 6, 0),
                            textcoords="offset points", ha="right" if left else "left", va="center", color=ink, fontsize=8)
        ax.set_title(title, loc="left", color=ink, fontsize=10)
        ax.set_yticks(range(len(KINDS)), [names[k] for k in reversed(KINDS)])
        ax.set_ylim(-0.6, len(KINDS) - 0.4)
        ax.set_xlim(0.5, 1.0)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.grid(axis="x", color=grid, lw=1)
        ax.set_axisbelow(True)
        ax.tick_params(colors=soft, length=0)
        for label in ax.get_yticklabels():
            label.set_color(ink)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(axis)
        ax.set_xlabel("AUROC, pooled (0.5 is chance)", color=soft)
    handles = [plt.Line2D([], [], color=shade[r], marker="o", markersize=7, markeredgecolor="white", lw=2) for r in (before, after)]
    fig.legend(handles, ["the gate's readout  [z_i + z_j, z_i · z_j]", "with a difference term  [z_i + z_j, |z_i − z_j|, z_i · z_j]"],
               loc="upper left", bbox_to_anchor=(0.01, 0.905), ncols=2, frameon=False, labelcolor=soft, handlelength=1.6)
    fig.suptitle(f"Linear pair probes on the {test} test split, by readout "
                 f"(mean of {out['seeds']['jepa']} seeds, 95% interval over test scenes)",
                 x=0.015, ha="left", color=ink, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(folder / "readouts.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_audit.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N scenes a set, one seed, 200 resamples")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot-only", action="store_true", help="redraw readouts.png from the metrics.json in --out")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.plot_only:
        plot(json.loads((Path(args.out) / "metrics.json").read_text()), Path(args.out))
        return
    gate = yaml.safe_load((REPO / cfg["gate_check"]).read_text())
    base = yaml.safe_load((REPO / gate["base"]).read_text())
    pc, bc, k = base["probes"], dict(gate["bootstrap"]), 1 if args.limit else None
    if args.limit:
        bc["replicates"] = 200

    import scipy
    from torch.utils.data import DataLoader

    from jepa_rbd.data.transitions import Transitions, collate, load_scenes, split_paths
    from jepa_rbd.models.jepa import JEPA, ModelConfig, load_model
    from jepa_rbd.probes.audit import (FEATURE_GROUPS, bootstrap, copy_errors, difference, fit_probes, no_change_errors,
                                       ratio, score_scenes, summary)
    from jepa_rbd.probes.gate import per_scene, pooled, scene_counts, win_matrix

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    rng = np.random.default_rng(pc["seed"])                    # the draw of phase1_probes.py and the gate check
    paths = {}
    for split in ("train", "val"):
        p = split_paths(REPO / base["dataset"], split)
        paths[split] = [p[i] for i in sorted(rng.choice(len(p), min(pc["scenes"][split], len(p)), replace=False))]
    for name, folder in gate["tests"].items():
        paths[name] = sorted((REPO / folder).glob("*.npz"))
    scenes = {name: load_scenes(p[:args.limit]) for name, p in paths.items()}
    frames = {name: [list(range(0, s.frames - 1, pc["frame_every"])) for s in ss] for name, ss in scenes.items()}
    tests = list(gate["tests"])
    print({n: len(v) for n, v in scenes.items()}, f"scenes in {time.perf_counter() - t0:.0f} s", flush=True)

    full, gate_only = {r: tuple(p) for r, p in cfg["readouts"].items()}, {GATE: PROBES}

    def layer(enc, n):
        return lambda x, pair, mask: enc.hidden(x, pair, mask, n)

    def variants(kind, i):
        """[(representation, latent function, readouts)] for training seed i of one kind."""
        if kind == "raw":
            return [("raw", None, full)]
        if kind == "random":
            torch.manual_seed(gate["random_seeds"][i])
            enc = JEPA(ModelConfig.from_dict(base["model"])).to(device).eval().encoder
            out = [("random", enc, full)]
        else:
            model = load_model(REPO / gate["checkpoints"][kind][i], device)[0]
            enc = model.target if kind == "jepa" else model.encoder       # the encoder `latents` reads
            out = [(kind, model.latents, full)]
            if kind == "jepa" and cfg["online_encoder"]:
                out.append(("jepa_online", model.encoder, gate_only))
        return out + [(f"{kind}@{n}", layer(enc, n), gate_only) for n in cfg["layers"]]

    seeds = {"raw": 1, "random": len(gate["random_seeds"][:k]),
             **{kind: len(files[:k]) for kind, files in gate["checkpoints"].items()}}
    wins = {t: {p: {} for p in PROBES} for t in tests}        # [test][probe][(representation, readout)] = one per seed
    labels = {t: {} for t in tests}                           # [test][probe] = (labels, scene index, scenes)
    for kind in KINDS:
        for i in range(seeds[kind]):
            for rep, fn, readouts in variants(kind, i):
                clf = fit_probes(fn, scenes, frames, readouts, device)
                seen = {}
                for t in tests:
                    for r, by_probe in score_scenes(fn, clf, scenes[t], frames[t], device, cfg["max_rows"]).items():
                        for p, (s, y, idx) in by_probe.items():
                            if p not in labels[t]:               # only scenes with this label at all are resampled
                                used, inv = np.unique(idx, return_inverse=True)
                                labels[t][p] = (y, inv, len(used))
                            y0, inv, n = labels[t][p]
                            assert np.array_equal(y, y0), (t, p, rep, r)
                            wins[t][p].setdefault((rep, r), []).append(win_matrix(s, y, inv, n))
                            seen[f"{t}/{p}/{r}"] = round(float(pooled(wins[t][p][(rep, r)][-1], np.ones((1, n)))[0]), 3)
                print(rep, i, seen, f"{time.perf_counter() - t0:.0f} s", flush=True)

    # scores, intervals and paired differences
    boot = {t: {p: {} for p in PROBES} for t in tests}
    res = {t: {} for t in tests}
    for t in tests:
        for p in PROBES:
            y, inv, n = labels[t][p]
            counts, one = scene_counts(n, bc["replicates"], bc["seed"]), np.ones((1, n))
            r = res[t][p] = {"scenes": n, "scenes_with_positives": int(len(np.unique(inv[y]))), "samples": int(len(y)),
                             "positive_rate": float(y.mean()), "scores": {}, "differences": {}}
            for key, ws in wins[t][p].items():
                boot[t][p][key] = bootstrap(ws, counts)
                r["scores"]["|".join(key)] = {"per_seed": [float(pooled(w, one)[0]) for w in ws],
                                              "per_seed_per_scene": [float(per_scene(w, one)[0]) for w in ws],
                                              **summary(boot[t][p][key])}

    def diff(t, p, a, b):
        name = f"{'|'.join(a)} - {'|'.join(b)}"
        if name not in res[t][p]["differences"]:
            res[t][p]["differences"][name] = difference(boot[t][p][tuple(a)], boot[t][p][tuple(b)])
        return res[t][p]["differences"][name]

    lays = [f"@{n}" for n in cfg["layers"]]
    for t in tests:
        for p in PROBES:
            for r in [r for r, probes in full.items() if p in probes]:
                for other in ("raw", "random", "supervised"):
                    diff(t, p, ("jepa", r), (other, r))
                for other in ("random", "supervised"):
                    diff(t, p, ("raw", r), (other, r))
                if r != GATE:
                    for rep in KINDS:
                        diff(t, p, (rep, r), (rep, GATE))
            for kind in KINDS[1:]:
                for lay in lays:
                    diff(t, p, (kind + lay, GATE), (kind, GATE))
            if cfg["online_encoder"]:
                diff(t, p, ("jepa_online", GATE), ("jepa", GATE))

    def compared(c):
        d = diff(c["test"], c["probe"], c["a"], c["b"])[c["metric"]]
        return {**c, "difference": d["mean"], "ci95": d["ci95"], "verdict": d["verdict"],
                **({"state": judge(c["expect"], d["verdict"])} if "expect" in c else {})}

    claims = {}
    for name, claim in cfg["claims"].items():
        rows = [compared(c) for c in claim["comparisons"]]
        claims[name] = {"text": claim["text"], "outcome": outcome([r["state"] for r in rows]), "comparisons": rows}
    opened = [compared(c) for c in cfg["open"]]

    # the training tasks against doing nothing
    cc = cfg["copy"]
    held = load_scenes(split_paths(REPO / base["dataset"], cc["split"], args.limit))
    data = Transitions(held)
    loader = DataLoader(data, batch_size=cc["batch"], collate_fn=collate)
    counts = scene_counts(len(held), bc["replicates"], bc["seed"])
    copy = {"split": cc["split"], "scenes": len(held), "transitions": len(data), "jepa": [], "supervised": []}
    for f in gate["checkpoints"]["jepa"][:k]:
        e = copy_errors(load_model(REPO / f, device)[0], loader, len(held), device)
        mse = {c: {g: float(v.sum() / max(e["counts"][g].sum(), 1)) for g, v in by.items()} for c, by in e["sums"].items()}
        copy["jepa"].append({
            "checkpoint": f, "target_variance": e["target_variance"], "tokens": {g: int(v.sum()) for g, v in e["counts"].items()},
            "mse": mse, "explained_by_repeat": 1 - mse["repeat"]["all"] / e["target_variance"],
            "predictor_over_repeat": {g: ratio(e["sums"]["predictor"][g], e["sums"]["repeat"][g], counts) for g in e["counts"]},
            "no_action_over_predictor": {g: ratio(e["sums"]["predictor_no_action"][g], e["sums"]["predictor"][g], counts)
                                         for g in e["counts"]}})
        print("copy", f, {c: round(v["all"], 5) for c, v in mse.items()}, f"{time.perf_counter() - t0:.0f} s", flush=True)
    for f in gate["checkpoints"]["supervised"][:k]:
        e = no_change_errors(load_model(REPO / f, device)[0], loader, len(held), device)
        total = {name: sum(by.values()) for name, by in e["sums"].items()}
        copy["supervised"].append({
            "checkpoint": f, "loss": {name: float(v.sum() / e["count"].sum()) for name, v in total.items()},
            "share": {name: {g: float(by[g].sum() / total[name].sum()) for g in FEATURE_GROUPS} for name, by in e["sums"].items()},
            "model_over_no_change": {"all": ratio(total["model"], total["no_change"], counts),
                                     **{g: ratio(e["sums"]["model"][g], e["sums"]["no_change"][g], counts) for g in FEATURE_GROUPS}}})
        print("no change", f, copy["supervised"][-1]["loss"], f"{time.perf_counter() - t0:.0f} s", flush=True)
    rule = cfg["copy_claim"]
    states = []
    for row in copy["jepa"]:
        row["states"] = {
            "explained_by_repeat": "as expected" if row["explained_by_repeat"] >= rule["explained_by_repeat_min"] else "opposite",
            "predictor_over_repeat": bound(row["predictor_over_repeat"]["all"], at_least=rule["predictor_over_repeat_min"]),
            "no_action_over_predictor": bound(row["no_action_over_predictor"]["all"], at_most=rule["no_action_over_predictor_max"])}
        states += list(row["states"].values())
    claims["C8_the_one_step_target_is_close_to_a_copy"] = {"text": rule["text"], "outcome": outcome(states)}

    out = {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "config": cfg, "gate_check": gate,
           "base": {key: base[key] for key in ("name", "dataset", "model", "probes")}, "limit": args.limit,
           "versions": {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
           "seeds": seeds, "replicates": bc["replicates"], "probe_scenes": {s: len(v) for s, v in scenes.items()},
           "claims": claims, "open": opened, "copy": copy, "tests": res}
    if not args.limit:
        ref = json.loads((REPO / cfg["reproduces"]).read_text())["tests"]
        out["gate_check_max_abs_difference"] = max(
            abs(a - b) for t in tests for p in PROBES for rep in KINDS
            for a, b in zip(res[t][p]["scores"][f"{rep}|{GATE}"]["per_seed"], ref[t][p]["representations"][rep]["per_seed"]))
    out["wall_seconds"] = time.perf_counter() - t0

    # tables
    def side(c):
        return f"{c['a'][0]} ({c['a'][1]}) − {c['b'][0]} ({c['b'][1]})" if c["a"][1] != c["b"][1] else \
            f"{c['a'][0]} − {c['b'][0]} ({c['a'][1]})"

    def row(c):
        return (f"{c['test']}, {c['probe']}, {c['metric']}: {side(c)} = {c['difference']:+.3f} "
                f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] {c['verdict']}")

    lines = [f"# Phase 1 audit: readouts, averaging, depth, copy baselines", "",
             f"{out['device']}; {seeds['jepa']} training seeds a model; {bc['replicates']} resamples of whole scenes; "
             f"{out['wall_seconds']:.0f} s. Config `configs/{Path(args.config).name}`; the claims and how they are judged "
             "were written there before this run.", ""]
    if "gate_check_max_abs_difference" in out:
        lines += [f"Check: `{GATE}` gives the gate check's per-seed AUROCs again, largest difference "
                  f"{out['gate_check_max_abs_difference']:.1e}.", ""]
    lines += ["## Claims", "", "| claim | outcome | comparisons (a − b, mean of seeds [95%]) |", "|---|---|---|"]
    for name, c in claims.items():
        if "comparisons" in c:
            cell = "<br>".join(f"{row(r)}; expected {r['expect']}: {r['state']}" for r in c["comparisons"])
        else:
            cell = "<br>".join(
                f"seed {i}: repeat explains {r['explained_by_repeat']:.4f} of the variance ({r['states']['explained_by_repeat']}); "
                f"predictor / repeat {r['predictor_over_repeat']['all']['value']:.3f} "
                f"[{r['predictor_over_repeat']['all']['ci95'][0]:.3f}, {r['predictor_over_repeat']['all']['ci95'][1]:.3f}] "
                f"({r['states']['predictor_over_repeat']}); no action / predictor {r['no_action_over_predictor']['all']['value']:.4f} "
                f"[{r['no_action_over_predictor']['all']['ci95'][0]:.4f}, {r['no_action_over_predictor']['all']['ci95'][1]:.4f}] "
                f"({r['states']['no_action_over_predictor']})" for i, r in enumerate(copy["jepa"]))
        lines.append(f"| **{name}**: {c['text']} | **{c['outcome']}** | {cell} |")
    lines += ["", "## Open comparisons (not seen before this run)", ""] + [f"- {row(c)}" for c in opened] + [""]

    lines += [f"## One-step training against doing nothing ({copy['split']}: {copy['scenes']} scenes, "
              f"{copy['transitions']} transitions)", "",
              "JEPA: mean squared error to the next frame's target latent, per latent component. `repeat` is the target "
              "encoder's latent of the current frame.", "",
              "| seed | target variance | bodies | predictor | action zeroed | repeat | predictor / repeat [95%] | action zeroed / predictor [95%] |",
              "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(copy["jepa"]):
        for g in ("all", "kicked", "moving", "slow"):
            a, b = r["predictor_over_repeat"][g], r["no_action_over_predictor"][g]
            lines.append(f"| {i} | {r['target_variance']:.3f} | {g} ({r['tokens'][g]}) | {r['mse']['predictor'][g]:.5f} | "
                         f"{r['mse']['predictor_no_action'][g]:.5f} | {r['mse']['repeat'][g]:.5f} | "
                         f"{a['value']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] | "
                         f"{b['value']:.4f} [{b['ci95'][0]:.4f}, {b['ci95'][1]:.4f}] |")
    lines += ["", "Supervised model: its training loss beside predicting no change, and each feature group's share of the loss.", "",
              "| seed | model loss | no-change loss | model / no change [95%] | "
              + " | ".join(f"{g}: share of no-change, of model" for g in FEATURE_GROUPS) + " |", "|---" * (4 + len(FEATURE_GROUPS)) + "|"]
    for i, r in enumerate(copy["supervised"]):
        m = r["model_over_no_change"]["all"]
        lines.append(f"| {i} | {r['loss']['model']:.5f} | {r['loss']['no_change']:.5f} | {m['value']:.3f} "
                     f"[{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] | "
                     + " | ".join(f"{r['share']['no_change'][g]:.3f}, {r['share']['model'][g]:.3f}" for g in FEATURE_GROUPS) + " |")
    lines.append("")

    names = {"pooled": "pooled", "per_scene": "one vote a scene", "within": "within scenes, by pairs"}
    for t in tests:
        lines += [f"## {t} (`{gate['tests'][t]}`)", ""]
        for p in PROBES:
            r = res[t][p]
            rs = [x for x, probes in full.items() if p in probes]
            lines += [f"### {p}: {r['scenes']} scenes, {r['scenes_with_positives']} with positives, "
                      f"positive rate {r['positive_rate']:.3f}", ""]
            for m in ("pooled", "per_scene"):
                lines += [f"AUROC, {names[m]}, mean of seeds [95%]:", "",
                          "| representation | " + " | ".join(f"{x}{' (gate)' if x == GATE else ''}" for x in rs) + " |",
                          "|---" * (1 + len(rs)) + "|"]
                lines += [f"| {rep} | " + " | ".join(fmt(r["scores"][f"{rep}|{x}"][m]) for x in rs) + " |" for rep in KINDS]
                lines.append("")
            lines += ["JEPA − other and raw − other under each readout (pooled; one vote a scene):", "",
                      "| a − b | readout | pooled [95%] | one vote a scene [95%] |", "|---|---|---|---|"]
            for x in rs:
                for a, b in [("jepa", o) for o in ("raw", "random", "supervised")] + [("raw", o) for o in ("random", "supervised")]:
                    d = diff(t, p, (a, x), (b, x))
                    lines.append(f"| {a} − {b} | {x} | {fmt(d['pooled'], '+')} {d['pooled']['verdict']} | "
                                 f"{fmt(d['per_scene'], '+')} {d['per_scene']['verdict']} |")
            lines.append("")
            if len(rs) > 1:
                lines += [f"The same representation, readout − `{GATE}` (pooled):", "",
                          "| representation | " + " | ".join(rs[1:]) + " |", "|---" * len(rs) + "|"]
                for rep in KINDS:
                    cells = [diff(t, p, (rep, x), (rep, GATE))["pooled"] for x in rs[1:]]
                    lines.append(f"| {rep} | " + " | ".join(f"{fmt(d, '+')} {d['verdict']}" for d in cells) + " |")
                lines.append("")
            lines += [f"By depth, `{GATE}`: pooled / one vote a scene; in brackets layer − final latent, pooled, with its verdict:",
                      "", "| read after | " + " | ".join(KINDS[1:]) + " |", "|---" * len(KINDS) + "|"]
            for lay in lays:
                cells = []
                for kind in KINDS[1:]:
                    s, d = r["scores"][f"{kind}{lay}|{GATE}"], diff(t, p, (kind + lay, GATE), (kind, GATE))["pooled"]
                    cells.append(f"{s['pooled']['mean']:.3f} / {s['per_scene']['mean']:.3f} ({d['mean']:+.3f} {d['verdict']})")
                lines.append(f"| {lay[1:]} blocks | " + " | ".join(cells) + " |")
            final = [f"{r['scores'][f'{kind}|{GATE}']['pooled']['mean']:.3f} / {r['scores'][f'{kind}|{GATE}']['per_scene']['mean']:.3f}"
                     for kind in KINDS[1:]]
            lines.append("| final latent | " + " | ".join(final) + " |")
            if cfg["online_encoder"]:
                s, d = r["scores"][f"jepa_online|{GATE}"], diff(t, p, ("jepa_online", GATE), ("jepa", GATE))["pooled"]
                lines.append(f"| final, online encoder | – | {s['pooled']['mean']:.3f} / {s['per_scene']['mean']:.3f} "
                             f"({d['mean']:+.3f} {d['verdict']}) | – |")
            lines.append("")

    folder = Path(args.out) if args.out else REPO / "results" / f"{date.today().isoformat()}_{cfg['name']}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    (folder / "probes.md").write_text("\n".join(lines), encoding="utf-8")
    plot(out, folder)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
