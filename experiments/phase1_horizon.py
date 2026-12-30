"""Phase 1 prediction-horizon ablation: the JEPA and the supervised model at 1, 4 and 16 frames (configs/phase1_horizon.yaml).

    python experiments/phase1_horizon.py [--config FILE] [--stage all|train|score|report] [--jobs N] [--out DIR] [--limit N]
                                         [--tag NAME]

train: runs experiments/phase1_train.py for every checkpoint of the config that does not exist yet.
score: fits the gate check's probes on each representation and scores both test sets, one process and one file in
  <out>/parts/ per representation and seed; finished parts are kept, so a stopped run picks up where it was, but a part
  made with another --limit or another checkpoint is scored again.
report: bootstraps the parts together, applies the config's rule, writes metrics.json, probes.md and horizon.png.
`--jobs N` runs N trainings or N parts at a time; neither affects the other's numbers, only the wall time.
`--tag NAME` trains and scores a set of your own, named NAME_... instead of <date>_..., and leaves the published models alone.
`--limit N` is a smoke test of score and report: N scenes a set, 200 resamples (give it an `--out`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
PROBES = ("contact", "glue_broken", "ground", "rest")
GATE, WIDE = "sum_prod", "sum_absdiff_prod"
GATE_PROBES = ("contact", "glue_broken")


def fmt(d: dict, sign: str = "") -> str:
    return f"{d['mean']:{sign}.3f} [{d['ci95'][0]:{sign}.3f}, {d['ci95'][1]:{sign}.3f}]"


def checkpoint(cfg: dict, kind: str, horizon: int, seed: int) -> Path | None:
    """The model whose name starts with the run's tag, or with a date if it has none."""
    pattern = cfg["checkpoints"][horizon].replace("*", cfg.get("tag") or "????-??-??")
    found = sorted(REPO.glob(pattern.format(seed=seed, kind=kind)))
    if len(found) > 1:
        raise SystemExit(f"more than one checkpoint for {kind}, horizon {horizon}, seed {seed}: {found}")
    return found[0] if found else None


def parts_of(cfg: dict, gate: dict) -> list[str]:
    """Names of the scored parts: <representation>.<seed>."""
    return ["raw.0"] + [f"random.{i}" for i in range(len(gate["random_seeds"]))] + \
        [f"{kind}_h{k}.{s}" for kind in cfg["kinds"] for k in cfg["horizons"] for s in cfg["seeds"]]


def made_from(cfg: dict, name: str, limit: int | None) -> dict:
    """What a part was scored with, stored in it: the smoke test's limit (0: none) and the model's checksum."""
    from jepa_rbd.replicate import sha256
    rep, seed = name.rsplit(".", 1)
    kind, _, k = rep.partition("_h")
    path = checkpoint(cfg, kind, int(k), int(seed)) if k else None
    return {"limit": limit or 0, "model_sha256": sha256(path) if path else ""}


def current(cfg: dict, folder: Path, name: str, limit: int | None) -> bool:
    """Is this part there, and scored with this limit and the model as it is now?"""
    path = folder / "parts" / f"{name}.npz"
    if not path.exists():
        return False
    with np.load(path) as f:
        return all(key in f.files and f[key].item() == v for key, v in made_from(cfg, name, limit).items())


def run_all(commands: list[tuple[str, list[str], Path]], jobs: int) -> None:
    """Run (name, command, log file) at most `jobs` at a time; stop with an error if one fails."""
    def one(item):
        name, cmd, log = item
        t = time.perf_counter()
        with log.open("w") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        print(f"{name}: {'done' if code == 0 else f'FAILED ({code}), see {log}'} in {time.perf_counter() - t:.0f} s", flush=True)
        return code
    with ThreadPoolExecutor(jobs) as pool:
        codes = list(pool.map(one, commands))
    if any(codes):
        raise SystemExit("a run failed")


def train(cfg: dict, gate: dict, jobs: int, folder: Path) -> None:
    logs = folder / "parts"
    logs.mkdir(parents=True, exist_ok=True)
    todo = []
    for k in cfg["horizons"]:
        for seed in cfg["seeds"]:
            for kind in cfg["kinds"]:
                if checkpoint(cfg, kind, k, seed) is None:
                    cmd = [sys.executable, "-u", str(REPO / "experiments/phase1_train.py"), "--config",
                           str(REPO / gate["base"]), "--kind", kind, "--seed", str(seed)]
                    cmd += ["--tag", cfg["tag"]] if cfg.get("tag") else []
                    todo.append((f"train {kind} h{k} seed {seed}", cmd + (["--horizon", str(k)] if k != 1 else []),
                                 logs / f"train_{kind}_h{k}_{seed}.log"))
    print(f"{len(todo)} models to train, {jobs} at a time", flush=True)
    run_all(todo, jobs)


def score_part(cfg: dict, gate: dict, base: dict, name: str, folder: Path, limit: int | None) -> None:
    """Fit the probes on one representation and seed, score both test sets, and save the win matrices."""
    import torch
    from torch.utils.data import DataLoader

    from jepa_rbd.data.transitions import Transitions, collate, load_scenes, split_paths
    from jepa_rbd.models.jepa import JEPA, ModelConfig, load_model
    from jepa_rbd.probes.audit import copy_errors, fit_probes, no_change_errors, score_scenes
    from jepa_rbd.probes.gate import win_matrix

    device, pc = "cuda" if torch.cuda.is_available() else "cpu", base["probes"]
    rep, seed = name.rsplit(".", 1)
    rng = np.random.default_rng(pc["seed"])                    # the draw of phase1_probes.py and the gate check
    paths = {}
    for split in ("train", "val"):
        p = split_paths(REPO / base["dataset"], split)
        paths[split] = [p[i] for i in sorted(rng.choice(len(p), min(pc["scenes"][split], len(p)), replace=False))]
    for test, where in gate["tests"].items():
        paths[test] = sorted((REPO / where).glob("*.npz"))
    scenes = {s: load_scenes(p[:limit]) for s, p in paths.items()}
    frames = {s: [list(range(0, x.frames - 1, pc["frame_every"])) for x in v] for s, v in scenes.items()}

    model, out = None, made_from(cfg, name, limit)
    if rep == "raw":
        fn = None
    elif rep == "random":
        torch.manual_seed(gate["random_seeds"][int(seed)])
        fn = JEPA(ModelConfig.from_dict(base["model"])).to(device).eval().encoder
    else:
        kind, k = rep.split("_h")
        path = checkpoint(cfg, kind, int(k), int(seed))
        model, ck = load_model(path, device)
        trained = ck["config"]["train"]
        if (trained.get("horizon", 1), trained["seed"]) != (int(k), int(seed)):
            raise SystemExit(f"{path} was trained with horizon {trained.get('horizon', 1)}, seed {trained['seed']}")
        fn = model.latents
        out["checkpoint"] = path.name
    clf = fit_probes(fn, scenes, frames, {r: tuple(p) for r, p in cfg["readouts"].items()}, device)
    for test in gate["tests"]:
        for r, by_probe in score_scenes(fn, clf, scenes[test], frames[test], device, cfg["max_rows"]).items():
            for p, (s, y, idx) in by_probe.items():
                used, inv = np.unique(idx, return_inverse=True)     # only scenes with this label at all are resampled
                U, pos, neg = win_matrix(s, y, inv, len(used))
                key = f"{test}/{p}/{r}"
                out |= {f"{key}/U": U, f"{key}/pos": pos, f"{key}/neg": neg,
                        f"{key}/rows": hashlib.sha1(y.tobytes() + idx.tobytes()).hexdigest()}
    if model is not None:                                      # the training task against doing nothing
        held = load_scenes(split_paths(REPO / base["dataset"], cfg["copy"]["split"], limit))
        data = Transitions(held, int(k))
        loader = DataLoader(data, batch_size=cfg["copy"]["batch"], collate_fn=collate, num_workers=2)
        if kind == "jepa":
            e = copy_errors(model, loader, len(held), device)
            out["copy/target_variance"] = e["target_variance"]
            out |= {f"copy/count/{g}": v for g, v in e["counts"].items()}
            out |= {f"copy/{c}/{g}": v for c, by in e["sums"].items() for g, v in by.items()}
        else:
            e = no_change_errors(model, loader, len(held), device)
            out["copy/count"] = e["count"]
            out |= {f"copy/{c}": sum(by.values()) for c, by in e["sums"].items()}
    out["device"] = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    tmp = folder / "parts" / f"{name}.tmp.npz"
    np.savez_compressed(tmp, **out)
    tmp.replace(folder / "parts" / f"{name}.npz")


def training_runs(cfg: dict) -> dict:
    """{kind_hK: [per seed: what the training wrote]}: machine, wall time, final val loss and the lowest val rank."""
    runs = {}
    for kind in cfg["kinds"]:
        for k in cfg["horizons"]:
            for seed in cfg["seeds"]:
                folder = REPO / "results" / checkpoint(cfg, kind, k, seed).name.removesuffix(f"_{kind}.pt")
                m = json.loads((folder / f"{kind}_metrics.json").read_text())
                val = [r for r in map(json.loads, (folder / f"{kind}_log.jsonl").read_text().splitlines()) if r["split"] == "val"]
                rank = "target_erank" if kind == "jepa" else "z_erank"
                runs.setdefault(f"{kind}_h{k}", []).append(
                    {"seed": seed, "results": folder.name, "gpu": m["gpu"], "wall_seconds": m["wall_seconds"], "steps": m["steps"],
                     "parameters": m["parameters"], "transitions": m["dataset"]["train"]["transitions"],
                     "final_val": m["final_val"], "min_val_erank": min(r[rank] for r in val)})
    return runs


def plot(out: dict, folder: Path):
    """horizon.png: pooled AUROC on the own test split by prediction horizon, for both readouts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, soft, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    colour = {"raw": "#257de0", "random": "#f47230", "jepa": "#00b894", "supervised": "#f2a600"}   # as in probe_sizes.png
    names = {"raw": "raw inputs", "random": "random encoder", "jepa": "JEPA", "supervised": "supervised"}
    ks = out["config"]["horizons"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey=True)
    for row, (r, reads) in zip(axes, ((GATE, "the gate's readout"), (WIDE, "with a difference term"))):
        for ax, (p, title) in zip(row, (("contact", "Two bodies in contact"), ("glue_broken", "Glue bond broken"))):
            scores, ends = out["tests"]["own"][p]["scores"], {}
            for kind in ("raw", "random"):                     # no horizon: a level to compare with
                ends[kind] = scores[f"{kind}|{r}"]["pooled"]["mean"]
                ax.plot([0, len(ks) - 1], [ends[kind]] * 2, color=colour[kind], lw=2, ls=(0, (4, 3)))
            for kind, dx in (("supervised", 0.03), ("jepa", -0.03)):
                v = [scores[f"{kind}_h{k}|{r}"]["pooled"] for k in ks]
                xs, ys = np.arange(len(ks)) + dx, np.array([d["mean"] for d in v])
                ax.vlines(xs, [d["ci95"][0] for d in v], [d["ci95"][1] for d in v], color=colour[kind], lw=2, alpha=0.45)
                ax.plot(xs, ys, color=colour[kind], lw=2, marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2)
                ends[kind] = ys[-1]
            at, gap = {}, 0.042                                # name each line at its end, pushed apart where close
            for kind in sorted(ends, key=ends.get):
                at[kind] = max(ends[kind], max(at.values(), default=-1.0) + gap)
            shift = np.mean(list(ends.values())) - np.mean(list(at.values()))
            for kind, y in at.items():
                ax.annotate(f"{names[kind]} {ends[kind]:.3f}", (len(ks) - 1, y + shift), xytext=(12, 0),
                            textcoords="offset points", va="center", color=ink, fontsize=8, annotation_clip=False)
            ax.set_title(f"{title}, {reads}", loc="left", color=ink, fontsize=10)
            ax.set_xticks(range(len(ks)), [str(k) for k in ks])
            ax.set_xlim(-0.15, len(ks) - 0.9)
            ax.set_ylim(0.5, 1.0)
            ax.grid(axis="y", color=grid, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(colors=soft, length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(axis)
        row[0].set_ylabel("AUROC, pooled (0.5 is chance)", color=soft)
    for ax in axes[1]:
        ax.set_xlabel("frames predicted ahead in training", color=soft)
    handles = [plt.Line2D([], [], color=colour[k], lw=2, **({"ls": (0, (4, 3))} if k in ("raw", "random") else
                                                           {"marker": "o", "markersize": 8, "markeredgecolor": "white"}))
               for k in names]
    fig.legend(handles, list(names.values()), loc="upper left", bbox_to_anchor=(0.01, 0.955), ncols=4, frameon=False,
               labelcolor=soft, handlelength=2.2)
    fig.suptitle("Linear pair probes by training horizon (own test split, mean of 3 seeds, 95% interval over test scenes)",
                 x=0.015, ha="left", color=ink, fontsize=11)
    fig.subplots_adjust(left=0.06, right=0.86, top=0.86, bottom=0.08, wspace=0.42, hspace=0.24)
    fig.savefig(folder / "horizon.png", dpi=200, facecolor="white")
    plt.close(fig)


def report(cfg: dict, gate: dict, base: dict, folder: Path, limit: int | None) -> None:
    from jepa_rbd.probes.audit import bootstrap, difference, ratio, summary
    from jepa_rbd.probes.gate import interval, per_scene, pooled, scene_counts, verdict
    from jepa_rbd.replicate import versions

    stale = [n for n in parts_of(cfg, gate) if not current(cfg, folder, n, limit)]
    if stale:
        raise SystemExit(f"not scored yet, or with another --limit or checkpoint (run --stage score): {stale}")
    reps, bc = {}, dict(gate["bootstrap"])
    if limit:
        bc["replicates"] = 200
    for name in parts_of(cfg, gate):
        with np.load(folder / "parts" / f"{name}.npz") as f:
            reps.setdefault(name.rsplit(".", 1)[0], []).append({key: f[key] for key in f.files})
    ks = [k for k in cfg["horizons"] if k != 1]
    runs = training_runs(cfg)

    def between(a, b):                                         # a paired difference of two (value, resamples)
        ci = interval(a[1] - b[1])
        return {"mean": a[0] - b[0], "ci95": ci, "verdict": verdict(*ci)}

    tests = {}
    for t in gate["tests"]:
        tests[t] = {}
        for p in PROBES:
            readouts = [r for r, probes in cfg["readouts"].items() if p in probes]
            first = reps["raw"][0]
            n = len(first[f"{t}/{p}/{GATE}/pos"])
            counts, one = scene_counts(n, bc["replicates"], bc["seed"]), np.ones((1, n))
            boot, scores = {}, {}
            for rep, seeds in reps.items():
                for r in readouts:
                    key = f"{t}/{p}/{r}"
                    assert all(s[f"{key}/rows"] == first[f"{key}/rows"] for s in seeds), (rep, key)     # the same samples
                    wins = [(s[f"{key}/U"], s[f"{key}/pos"], s[f"{key}/neg"]) for s in seeds]
                    boot[rep, r] = bootstrap(wins, counts)
                    scores[f"{rep}|{r}"] = {"per_seed": [float(pooled(w, one)[0]) for w in wins],
                                            "per_seed_per_scene": [float(per_scene(w, one)[0]) for w in wins],
                                            **summary(boot[rep, r])}
            pairs = [(f"jepa_h{k}", b) for k in cfg["horizons"] for b in dict.fromkeys(("raw", "random", "supervised_h1", f"supervised_h{k}"))]
            pairs += [(f"{kind}_h{k}", f"{kind}_h1") for kind in cfg["kinds"] for k in ks]
            res = {"scenes": n, "samples": int(first[f"{t}/{p}/{GATE}/pos"].sum() + first[f"{t}/{p}/{GATE}/neg"].sum()),
                   "scores": scores, "differences": {f"{a} - {b}|{r}": difference(boot[a, r], boot[b, r]) for r in readouts for a, b in pairs}}
            for r in readouts:                                 # does the JEPA gain more from the horizon than the baseline?
                for k in ks:
                    res["differences"][f"(jepa_h{k} - jepa_h1) - (supervised_h{k} - supervised_h1)|{r}"] = {
                        m: between(*[(boot[f"{kind}_h{k}", r][m][0] - boot[f"{kind}_h1", r][m][0],
                                      boot[f"{kind}_h{k}", r][m][1] - boot[f"{kind}_h1", r][m][1]) for kind in ("jepa", "supervised")])
                        for m in ("pooled", "within", "per_scene")}
            tests[t][p] = res

    # the config's rule
    own = tests["own"]

    def gate_result(k, supervised):
        rows = {f"{p}: jepa_h{k} - {b}": own[p]["differences"][f"jepa_h{k} - {b}|{GATE}"]["pooled"]
                for p in GATE_PROBES for b in ("random", supervised)}
        v = [d["verdict"] for d in rows.values()]
        return {"comparisons": rows, "outcome": "passes" if set(v) == {"better"} else "fails" if "worse" in v else "not passed, undecided"}

    rule = {}
    for k in cfg["horizons"]:
        lowest = min(r["min_val_erank"] for r in runs[f"jepa_h{k}"])
        rule[k] = {"R1_gate": gate_result(k, "supervised_h1"), "R2_matched_gate": gate_result(k, f"supervised_h{k}"),
                   "min_val_erank": lowest, "collapsed": lowest < cfg["min_erank"]}
        rule[k]["R3_changes_the_verdict"] = k != 1 and not rule[k]["collapsed"] and all(
            rule[k][g]["outcome"] == "passes" for g in ("R1_gate", "R2_matched_gate"))
        if k != 1:
            rule[k]["R4_helps"] = {f"{p}|{r}": {
                "gain": own[p]["differences"][f"jepa_h{k} - jepa_h1|{r}"]["pooled"],
                "beyond_supervised": own[p]["differences"][f"(jepa_h{k} - jepa_h1) - (supervised_h{k} - supervised_h1)|{r}"]["pooled"]}
                for p in GATE_PROBES for r in cfg["readouts"]}

    copy = {}
    for k in cfg["horizons"]:
        n = len(reps[f"jepa_h{k}"][0]["copy/count/all"])
        counts = scene_counts(n, bc["replicates"], bc["seed"])
        copy[k] = {"jepa": [{
            "target_variance": float(s["copy/target_variance"]),
            "explained_by_repeat": float(1 - s["copy/repeat/all"].sum() / s["copy/count/all"].sum() / s["copy/target_variance"]),
            "explained_by_predictor": float(1 - s["copy/predictor/all"].sum() / s["copy/count/all"].sum() / s["copy/target_variance"]),
            "tokens": {g: int(s[f"copy/count/{g}"].sum()) for g in ("all", "kicked", "moving", "slow")},
            "predictor_over_repeat": {g: ratio(s[f"copy/predictor/{g}"], s[f"copy/repeat/{g}"], counts) for g in ("all", "kicked", "moving", "slow")},
            "no_action_over_predictor": {g: ratio(s[f"copy/predictor_no_action/{g}"], s[f"copy/predictor/{g}"], counts) for g in ("all", "kicked")}}
            for s in reps[f"jepa_h{k}"]],
            "supervised": [{"loss": float(s["copy/model"].sum() / s["copy/count"].sum()),
                            "no_change": float(s["copy/no_change"].sum() / s["copy/count"].sum()),
                            "model_over_no_change": ratio(s["copy/model"], s["copy/no_change"], counts)} for s in reps[f"supervised_h{k}"]]}

    out = {"device": str(reps["raw"][0]["device"]), "config": cfg, "gate_check": gate, "limit": limit, "replicates": bc["replicates"],
           "versions": versions(),
           "base": {key: base[key] for key in ("name", "dataset", "model", "train", "probes")}, "training": runs,
           "rule": rule, "tests": tests, "copy": copy}
    if not limit:                                              # what was scored before must come out again
        was, gaps, seed0 = json.loads((REPO / cfg["reproduces"]).read_text())["tests"], [], {}
        for t in tests:
            for p in PROBES:
                for r in [r for r, probes in cfg["readouts"].items() if p in probes]:
                    for rep, old in (("raw", "raw"), ("random", "random"), ("jepa_h1", "jepa"), ("supervised_h1", "supervised")):
                        a, b = tests[t][p]["scores"][f"{rep}|{r}"]["per_seed"], was[t][p]["scores"][f"{old}|{r}"]["per_seed"]
                        gaps += [abs(x - y) for x, y in list(zip(a, b))[0 if rep in ("raw", "random") else 1:]]
                        if rep.endswith("_h1") and t == "own" and p in GATE_PROBES:
                            seed0[f"{p}|{old}|{r}"] = {"laptop": a[0], "compute_machine": b[0]}
        out["reproduced_max_abs_difference"], out["seed0_by_machine"] = max(gaps), seed0

    order = ["raw", "random"] + [f"{kind}_h{k}" for kind in cfg["kinds"] for k in cfg["horizons"]]
    lines = ["# Phase 1 prediction horizon: 1, 4 and 16 frames", "",
             f"{out['device']}; {len(cfg['seeds'])} training seeds a model; {bc['replicates']} resamples of whole scenes. Config "
             f"`configs/{cfg['name']}.yaml`; the rule was written there before the horizon-4 and horizon-16 models were trained. "
             "AUROC, mean of seeds [95%]. `_hK`: trained to predict K frames ahead.", ""]
    if not limit:
        lines += [f"Check: raw, random and horizon 1 seeds 1 and 2 give the audit's per-seed AUROCs again, largest difference "
                  f"{out['reproduced_max_abs_difference']:.1e}.", ""]
    lines += ["## The rule", "", "| horizon | gate (R1) | matched gate (R2) | lowest target rank on val | changes the verdict (R3) |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {v['R1_gate']['outcome']} | {v['R2_matched_gate']['outcome']} | {v['min_val_erank']:.1f} | "
              f"{'baseline' if k == 1 else 'yes, a candidate' if v['R3_changes_the_verdict'] else 'no'} |" for k, v in rule.items()]
    lines += ["", f"Gate comparisons (own test split, pooled, `{GATE}`):", "", "| label | horizon | JEPA − random | JEPA − supervised, one step | JEPA − supervised, same horizon |", "|---|---|---|---|---|"]
    for p in GATE_PROBES:
        for k in cfg["horizons"]:
            ds = [own[p]["differences"][f"jepa_h{k} - {b}|{GATE}"]["pooled"] for b in ("random", "supervised_h1", f"supervised_h{k}")]
            lines.append(f"| {p} | {k} | " + " | ".join(f"{fmt(d, '+')} {d['verdict']}" for d in ds) + " |")
    lines += ["", "Does the horizon help the JEPA (R4)?", "", "| label | readout | horizon | JEPA_k − JEPA_1 | that, less the supervised model's gain |", "|---|---|---|---|---|"]
    for k in ks:
        for name, d in rule[k]["R4_helps"].items():
            p, r = name.split("|")
            lines.append(f"| {p} | {r} | {k} | " + " | ".join(f"{fmt(d[x], '+')} {d[x]['verdict']}" for x in ("gain", "beyond_supervised")) + " |")
    for t in tests:
        lines += ["", f"## Scores: {t} test set"]
        for p in PROBES:
            readouts = [r for r, probes in cfg["readouts"].items() if p in probes]
            lines += ["", f"### {p} ({tests[t][p]['scenes']} scenes, {tests[t][p]['samples']} samples)", "",
                      "| representation | " + " | ".join(f"{r}: pooled | {r}: one vote a scene | {r}: seeds, pooled" for r in readouts) + " |",
                      "|---" * (1 + 3 * len(readouts)) + "|"]
            for rep in order:
                cells = [tests[t][p]["scores"][f"{rep}|{r}"] for r in readouts]
                lines.append(f"| {rep} | " + " | ".join(f"{fmt(c['pooled'])} | {fmt(c['per_scene'])} | " + ", ".join(f"{x:.3f}" for x in c["per_seed"])
                                                        for c in cells) + " |")
            lines += ["", "| a − b | readout | pooled | one vote a scene |", "|---|---|---|---|"]
            lines += [f"| {name.split('|')[0]} | {name.split('|')[1]} | {fmt(d['pooled'], '+')} {d['pooled']['verdict']} | "
                      f"{fmt(d['per_scene'], '+')} {d['per_scene']['verdict']} |" for name, d in tests[t][p]["differences"].items()]
    lines += ["", f"## The training task against doing nothing ({cfg['copy']['split']}, each model at its own horizon)", "",
              "JEPA: `repeat` is the target encoder's latent of the current frame. Kicked: bodies with a kick inside the window.", "",
              "| horizon | seed | variance explained by repeat | by the predictor | predictor / repeat [95%] | on moving bodies | on slow | on kicked | kicks zeroed / predictor, on kicked |",
              "|---" * 9 + "|"]

    def rat(d):
        return f"{d['value']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}]"

    for k, c in copy.items():
        for seed, r in zip(cfg["seeds"], c["jepa"]):
            lines.append(f"| {k} | {seed} | {r['explained_by_repeat']:.4f} | {r['explained_by_predictor']:.4f} | "
                         + " | ".join(rat(r["predictor_over_repeat"][g]) for g in ("all", "moving", "slow", "kicked"))
                         + f" | {rat(r['no_action_over_predictor']['kicked'])} |")
    lines += ["", "| horizon | seed | supervised loss | predicting no change | ratio [95%] |", "|---|---|---|---|---|"]
    lines += [f"| {k} | {seed} | {r['loss']:.5f} | {r['no_change']:.5f} | {rat(r['model_over_no_change'])} |"
              for k, c in copy.items() for seed, r in zip(cfg["seeds"], c["supervised"])]
    lines += ["", "## Training runs", "", "| model | seed | GPU | steps | transitions | wall s | lowest val rank | results |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {rep} | {r['seed']} | {r['gpu']} | {r['steps']} | {r['transitions']} | {r['wall_seconds']:.0f} | {r['min_val_erank']:.1f} | `{r['results']}` |"
              for rep, rs in runs.items() for r in rs]
    if not limit:
        lines += ["", "Horizon 1, seed 0 on both machines (own test split, pooled):", "", "| label, model, readout | laptop | compute machine |", "|---|---|---|"]
        lines += [f"| {key.replace('|', ', ')} | {v['laptop']:.3f} | {v['compute_machine']:.3f} |" for key, v in out["seed0_by_machine"].items()]
    (folder / "metrics.json").write_text(json.dumps(out, indent=1, default=str))
    (folder / "probes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(out, folder)
    print("\n".join(lines[:40]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_horizon.yaml"))
    ap.add_argument("--stage", choices=["all", "train", "score", "report"], default="all")
    ap.add_argument("--jobs", type=int, default=1, help="trainings, or scored parts, at a time")
    ap.add_argument("--part", default=None, help="score this one part (what --stage score starts)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: N scenes a set, 200 resamples")
    ap.add_argument("--tag", default=None, help="name of your own set of models; missing ones are trained")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.tag:
        cfg["tag"] = args.tag
    gate = yaml.safe_load((REPO / cfg["gate_check"]).read_text())
    base = yaml.safe_load((REPO / gate["base"]).read_text())
    folder = Path(args.out) if args.out else REPO / "results" / f"{args.tag or date.today().isoformat()}_{cfg['name']}"
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    if args.part:
        score_part(cfg, gate, base, args.part, folder, args.limit)
        return
    if args.stage in ("all", "train"):
        train(cfg, gate, args.jobs, folder)
    if args.stage in ("all", "score"):
        todo = [n for n in parts_of(cfg, gate) if not current(cfg, folder, n, args.limit)]
        extra = (["--limit", str(args.limit)] if args.limit else []) + (["--tag", args.tag] if args.tag else [])
        print(f"{len(todo)} parts to score, {args.jobs} at a time", flush=True)
        run_all([(f"score {n}", [sys.executable, "-u", __file__, "--config", args.config, "--part", n, "--out", str(folder), *extra],
                  folder / "parts" / f"score_{n}.log") for n in todo], args.jobs)
    if args.stage in ("all", "report"):
        report(cfg, gate, base, folder, args.limit)


if __name__ == "__main__":
    main()
