"""Audit triage (scratch, read-only on data and checkpoints; not a lab result).
A. Is the one-step latent target nearly a copy of the current latent? Does the action matter?
B. Does the gate's ordering depend on probe choices: EMA target vs online encoder, encoder layer, pair readout,
   pooled vs per-scene averaging, pile500 in RODEO's contact score?
"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, yaml
import torch.nn.functional as F
REPO = Path("/mnt/c/jepa-rbd")
OUT = Path(sys.argv[1])
from jepa_rbd.data.transitions import Transitions, collate, load_scenes, split_paths
from jepa_rbd.models.jepa import JEPA, ModelConfig, load_model
import jepa_rbd.probes.linear as L

cfg = yaml.safe_load((REPO / "configs/phase1_jepa.yaml").read_text())
pc = cfg["probes"]
device = "cuda"
CK = {"jepa": ["checkpoints/2026-12-28_phase1_jepa_jepa.pt", "checkpoints/2026-12-28_phase1_jepa_seed1_jepa.pt",
               "checkpoints/2026-12-28_phase1_jepa_seed2_jepa.pt"],
      "supervised": ["checkpoints/2026-12-28_phase1_jepa_supervised.pt", "checkpoints/2026-12-28_phase1_jepa_seed1_supervised.pt",
                     "checkpoints/2026-12-28_phase1_jepa_seed2_supervised.pt"]}
res = {"A": {}, "B": {}}
t0 = time.perf_counter()

# ---------------------------------------------------------------- A
val = load_scenes(split_paths(REPO / cfg["dataset"], "val"))
loader = torch.utils.data.DataLoader(Transitions(val), batch_size=256, collate_fn=collate)
for seed, ck in enumerate(CK["jepa"]):
    model, _ = load_model(REPO / ck, device)
    acc, cnt = defaultdict(float), defaultdict(float)
    s1 = s2 = None
    with torch.no_grad():
        for b in loader:
            b = {k: v.to(device) for k, v in b.items()}
            m = b["mask"]
            z0 = model.encoder(b["x0"], b["pair0"], m)
            z1 = model.target(b["x1"], b["pair1"], m)
            cands = {"predictor": model.predictor(z0, b["action"], b["pair0"], m),
                     "predictor_action_zeroed": model.predictor(z0, torch.zeros_like(b["action"]), b["pair0"], m),
                     "copy_current_target_latent": model.target(b["x0"], b["pair0"], m),
                     "copy_current_online_latent": z0}
            kicked_body = (b["action"].abs().sum(-1) > 0) & m
            kicked_scene = kicked_body.any(1, keepdim=True) & m
            moving = (b["x0"][..., 12:15].norm(dim=-1) * 2.0 > 0.02) & m
            groups = {"all": m, "kicked_body": kicked_body, "kicked_scene": kicked_scene, "moving": moving, "slow": m & ~moving}
            for name, c in cands.items():
                sl1 = F.smooth_l1_loss(c, z1, reduction="none").mean(-1)
                mse = ((c - z1) ** 2).mean(-1)
                for g, gm in groups.items():
                    acc[(name, g, "smooth_l1")] += float(sl1[gm].sum()); acc[(name, g, "mse")] += float(mse[gm].sum())
            for g, gm in groups.items():
                cnt[g] += float(gm.sum())
            t = z1[m].double()
            s1 = t.sum(0) if s1 is None else s1 + t.sum(0)
            s2 = (t ** 2).sum(0) if s2 is None else s2 + (t ** 2).sum(0)
    var = float((s2 / cnt["all"] - (s1 / cnt["all"]) ** 2).mean())
    out = {"target_variance_per_dim": var, "counts": dict(cnt)}
    for (name, g, k), v in acc.items():
        out.setdefault(g, {}).setdefault(name, {})[k] = v / max(cnt[g], 1)
    res["A"][f"seed{seed}"] = out
    print("A seed", seed, "var", round(var, 4), {g: {n: round(v["mse"], 5) for n, v in out[g].items()} for g in ("all", "kicked_body", "moving", "slow")}, flush=True)
    del model
del val, loader
OUT.write_text(json.dumps(res, indent=1))

# ---------------------------------------------------------------- B
rng = np.random.default_rng(pc["seed"])
paths = {}
for split in ("train", "val"):
    p = split_paths(REPO / cfg["dataset"], split)
    paths[split] = [p[i] for i in sorted(rng.choice(len(p), min(pc["scenes"][split], len(p)), replace=False))]
paths["own"] = sorted((REPO / "data/phase0_v2/test").glob("*.npz"))
paths["rodeo"] = sorted((REPO / "data/rodeo_scenes/rodeo_scenes").glob("*.npz"))
scenes = {k: load_scenes(v) for k, v in paths.items()}
frames = {k: [list(range(0, s.frames - 1, pc["frame_every"])) for s in v] for k, v in scenes.items()}
names = {k: [p.stem for p in v] for k, v in paths.items()}
print("scenes", {k: len(v) for k, v in scenes.items()}, round(time.perf_counter() - t0), "s", flush=True)

def layer_fn(enc, k):
    def fn(x, pair, mask):
        h, bias = enc.embed(x), enc.bias(pair, mask)
        for blk in enc.blocks[:k]:
            h = blk(h, bias)
        return h * mask[..., None]
    return fn

READ = {"sum_prod": lambda a, b: np.concatenate([a + b, a * b], -1),
        "absdiff_prod": lambda a, b: np.concatenate([np.abs(a - b), a * b], -1),
        "sum_absdiff_prod": lambda a, b: np.concatenate([a + b, np.abs(a - b), a * b], -1)}

def evaluate(fn, readout, probes, tests):
    L.sym = READ[readout]
    fit = {s: L.probe_sets(scenes[s], frames[s], L.encode_frames(fn, scenes[s], frames[s], device)) for s in ("train", "val")}
    clf = {p: L.fit_probe(fit["train"][p], fit["val"][p], device=device)[0] for p in probes}
    del fit
    out = {}
    for t in tests:
        got = {p: ([], [], []) for p in probes}
        for i, (s, fs) in enumerate(zip(scenes[t], frames[t])):
            sets = L.probe_sets([s], [fs], L.encode_frames(fn, [s], [fs], device))
            for p in probes:
                x, y = sets[p]
                if len(y):
                    for store, v in zip(got[p], (clf[p].score(x), y, np.full(len(y), i))):
                        store.append(v)
        out[t] = {}
        for p in probes:
            sc, y, idx = (np.concatenate(v) for v in got[p])
            per = [L.auroc(sc[idx == i], y[idx == i]) for i in np.unique(idx)]
            per = np.array([a for a in per if a == a])
            r = {"pooled": L.auroc(sc, y), "macro_per_scene": float(per.mean()), "median_per_scene": float(np.median(per)),
                 "scenes_scored": int(len(per))}
            if t == "rodeo" and p == "contact":
                keep = idx != names["rodeo"].index("pile500")
                r["pooled_without_pile500"] = L.auroc(sc[keep], y[keep])
                r["pile500_share_of_pairs"] = float((~keep).mean())
            out[t][p] = r
    return out

ALL = ("contact", "glue_broken", "ground", "rest")
def run(name, fn, readout="sum_prod", probes=ALL, tests=("own",)):
    r = evaluate(fn, readout, probes, tests)
    res["B"][f"{name}|{readout}"] = r
    OUT.write_text(json.dumps(res, indent=1))
    print(name, readout, {t: {p: (round(v["pooled"], 3), round(v["macro_per_scene"], 3)) for p, v in rt.items()} for t, rt in r.items()},
          round(time.perf_counter() - t0), "s", flush=True)

torch.manual_seed(0)
rand = JEPA(ModelConfig.from_dict(cfg["model"])).to(device).eval().encoder
jepa = [load_model(REPO / f, device)[0] for f in CK["jepa"]]
sup = [load_model(REPO / f, device)[0] for f in CK["supervised"]]
both = ("own", "rodeo")
run("raw", None, tests=both)
run("random0", rand, tests=both)
for s in range(3):
    run(f"jepa{s}_target", jepa[s].target, tests=both)
    run(f"jepa{s}_online", jepa[s].encoder, tests=both)
    run(f"supervised{s}", sup[s].encoder, tests=both)
for k in (0, 1, 2, 3, 4):
    run(f"jepa0_target_layer{k}", layer_fn(jepa[0].target, k))
    run(f"supervised0_layer{k}", layer_fn(sup[0].encoder, k))
    run(f"random0_layer{k}", layer_fn(rand, k))
for readout in ("absdiff_prod", "sum_absdiff_prod"):
    pp = ("contact", "glue_broken")
    run("raw", None, readout, pp)
    run("random0", rand, readout, pp)
    for s in range(3):
        run(f"jepa{s}_target", jepa[s].target, readout, pp)
        run(f"supervised{s}", sup[s].encoder, readout, pp)
print("done", round(time.perf_counter() - t0), "s")
