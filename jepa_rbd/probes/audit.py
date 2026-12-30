"""What the Phase 1 audit measures (experiments/phase1_audit.py, docs/audit_2026-12-28/audit.md).

Probes under several pair readouts and at several encoder depths. `fit_probes` and `score_scenes` are the fit and the
scoring of phase1_probes.py and phase1_gate_check.py with the readout as an argument, so `sum_prod` on a model's
latents gives those scripts' numbers again. `bootstrap`, `summary` and `difference` put the gate check's scene
bootstrap (`jepa_rbd.probes.gate`) into one place for any two things scored on the same scenes.

Looking ahead. `ahead_sets` labels a bond that is still intact by whether it is broken k frames later, and
`encode_predicted` gives the predictor's output for a frame, the only place a model sees the frame's action.

How close the training tasks are to doing nothing. `copy_errors`: the JEPA predictor's error against the next frame's
target latent, beside the error of repeating the current frame's target latent and of the predictor with the action
zeroed. `no_change_errors`: the supervised model's error beside predicting no change, by feature group. Both return
sums per scene, so a ratio of two of them can be resampled by scene.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from ..data.transitions import REST_SPEED, VEL, Scene, pair_features
from .gate import interval, per_scene, pooled, verdict, within
from .linear import READOUTS, encode_frames, fit_probe, probe_sets, sym

METRICS = (pooled, within, per_scene)
FEATURE_GROUPS = {"position": slice(0, 3), "A": slice(3, 12), "v": slice(12, 15), "w": slice(15, 18)}   # of DYN_DIM


def fit_probes(latents, scenes: dict[str, list[Scene]], frames: dict[str, list[list[int]]],
               readouts: dict[str, tuple[str, ...]], device="cpu") -> dict:
    """{readout: {probe: Logistic}}, fitted on scenes["train"] with the L2 picked on scenes["val"]. `readouts` names
    the probes to fit under each readout. The scenes are encoded once for all of them."""
    z = {s: encode_frames(latents, scenes[s], frames[s], device) for s in ("train", "val")}
    clf = {}
    for name, probes in readouts.items():
        sets = {s: probe_sets(scenes[s], frames[s], z[s], READOUTS[name]) for s in ("train", "val")}
        clf[name] = {p: fit_probe(sets["train"][p], sets["val"][p], device=device)[0] for p in probes}
    return clf


def score_scenes(latents, clf: dict, scenes: list[Scene], frames: list[list[int]], device="cpu",
                 max_rows: int = 200_000) -> dict:
    """{readout: {probe: (scores, labels, scene index)}} for `fit_probes`' probes on `scenes`, rows in `probe_sets`'
    order. A scene goes through a few frames at a time, at most about `max_rows` body pairs, so that a 500-body
    scene's pair features fit in memory under any readout."""
    got = {r: {p: ([], [], []) for p in by_probe} for r, by_probe in clf.items()}
    for i, (s, fs) in enumerate(zip(scenes, frames)):
        step = max(1, max_rows // max(s.bodies * (s.bodies - 1) // 2, 1))
        for k in range(0, len(fs), step):
            chunk = [fs[k:k + step]]
            z = encode_frames(latents, [s], chunk, device)
            for r, by_probe in clf.items():
                sets = probe_sets([s], chunk, z, READOUTS[r])
                for p, c in by_probe.items():
                    x, y = sets[p]
                    if len(y):
                        for store, v in zip(got[r][p], (c.score(x), y, np.full(len(y), i))):
                            store.append(v)
    return {r: {p: tuple(np.concatenate(v) if v else np.zeros(0, t) for v, t in zip(parts, (np.float32, bool, int)))
                for p, parts in by_probe.items()} for r, by_probe in got.items()}


@torch.no_grad()
def encode_predicted(model, scenes: list[Scene], frames: list[list[int]], device="cpu", batch=64) -> list[dict]:
    """As `encode_frames`, for the predictor's output at each frame: the model's encoder latents and the frame's action
    through its predictor. For a JEPA that is the predicted target latent of the next frame; for the supervised model,
    the tokens its next-state head reads."""
    out = []
    for s, fs in zip(scenes, frames):
        got = {}
        for k in range(0, len(fs), batch):
            chunk = fs[k:k + batch]
            x = torch.from_numpy(s.x[chunk]).to(device)
            action = torch.from_numpy(s.action[chunk]).to(device)
            pair = torch.from_numpy(np.stack([pair_features(s.p[f], s.radius) for f in chunk])).to(device)
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
            z = model.predictor(model.encoder(x, pair, mask), action, pair, mask)
            for f, zf in zip(chunk, z.float().cpu().numpy()):
                got[f] = zf
        out.append(got)
    return out


def ahead_sets(scenes: list[Scene], frames: list[list[int]], z: list[dict], horizons, readout=sym):
    """Will this bond break? (features (n,·), {k: labels (n,)}, scene index (n,)): one row per body–body bond of a glued
    scene that is still intact at a frame, labelled for each horizon k by whether it is broken k frames later. Every
    frame must have a frame k later."""
    xs, ys, idx = [], {k: [] for k in horizons}, []
    for i, (s, fs, zs) in enumerate(zip(scenes, frames, z)):
        if s.constraint_active is None or s.meta.get("family") != "glued":
            continue
        pairs = s.constraint_b >= 0
        a, b, active = s.constraint_a[pairs], s.constraint_b[pairs], s.constraint_active[:, pairs]
        for f in fs:
            keep = active[f]
            if keep.any():
                xs.append(readout(zs[f][a[keep]], zs[f][b[keep]]))
                idx.append(np.full(int(keep.sum()), i))
                for k in horizons:
                    ys[k].append(~active[f + k, keep])
    if not xs:
        return np.zeros((0, 1)), {k: np.zeros(0, bool) for k in horizons}, np.zeros(0, int)
    return np.concatenate(xs), {k: np.concatenate(v) for k, v in ys.items()}, np.concatenate(idx)


def bootstrap(wins: list, counts: np.ndarray, weight: np.ndarray | None = None) -> dict:
    """{metric: (value on the scenes as they are, (r,) values under each row of `counts`)}, each the mean over `wins`
    (one `win_matrix` result per training seed). Metrics: pooled, within, per_scene. `weight` (n,) of 0 and 1 keeps a
    subset of the scenes, in the value and in every resample."""
    one = np.ones((1, counts.shape[1])) if weight is None else np.asarray(weight, float)[None]
    return {f.__name__: (float(np.mean([f(w, one)[0] for w in wins])), np.mean([f(w, counts * one) for w in wins], 0))
            for f in METRICS}


def summary(boot: dict) -> dict:
    return {m: {"mean": v, "ci95": interval(b)} for m, (v, b) in boot.items()}


def difference(a: dict, b: dict) -> dict:
    """a − b for two `bootstrap` results on the same scenes and counts (paired): mean, 95% interval, verdict."""
    out = {}
    for m in a:
        ci = interval(a[m][1] - b[m][1])
        out[m] = {"mean": a[m][0] - b[m][0], "ci95": ci, "verdict": verdict(*ci)}
    return out


def _by_scene(values: torch.Tensor, where: torch.Tensor, scene: torch.Tensor, n: int) -> torch.Tensor:
    """(n,) sums of the (b,B) `values` over the tokens marked in `where`, per scene of the batch (b,)."""
    idx = scene[:, None].expand_as(where)[where]
    return torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, idx, values[where].double())


@torch.no_grad()
def copy_errors(model, batches, n_scenes: int, device="cpu") -> dict:
    """One-step latent prediction against doing nothing, on `batches` of `collate`d transitions (a JEPA).

    {"sums": {candidate: {group: (n_scenes,)}}, "counts": {group: (n_scenes,)}, "target_variance": float}. A sum is
    over body tokens of the squared error to the next frame's target latent, averaged over latent components; divide
    by the count for the mean. Candidates: `predictor`; `predictor_no_action` (the action zeroed); `repeat` (the
    target encoder's latent of the current frame). Groups: all; kicked (bodies with an action this frame); moving
    (faster than REST_SPEED) and slow (the rest). `target_variance` is the target latent's variance per component
    over all tokens: the error of predicting its mean.
    """
    sums = defaultdict(lambda: torch.zeros(n_scenes, dtype=torch.float64, device=device))
    counts = defaultdict(lambda: torch.zeros(n_scenes, dtype=torch.float64, device=device))
    s1 = s2 = n = 0
    for batch in batches:
        b = {k: v.to(device) for k, v in batch.items()}
        m, scene = b["mask"], b["scene"]
        z0 = model.encoder(b["x0"], b["pair0"], m)
        z1 = model.target(b["x1"], b["pair1"], m)
        cands = {"predictor": model.predictor(z0, b["action"], b["pair0"], m),
                 "predictor_no_action": model.predictor(z0, torch.zeros_like(b["action"]), b["pair0"], m),
                 "repeat": model.target(b["x0"], b["pair0"], m)}
        moving = (b["x0"][..., 12:15].norm(dim=-1) * VEL > REST_SPEED) & m
        groups = {"all": m, "kicked": (b["action"].abs().sum(-1) > 0) & m, "moving": moving, "slow": m & ~moving}
        for g, where in groups.items():
            counts[g] += _by_scene(torch.ones_like(m, dtype=torch.float32), where, scene, n_scenes)
            for c, z in cands.items():
                sums[(c, g)] += _by_scene(((z - z1) ** 2).mean(-1), where, scene, n_scenes)
        t = z1[m].double()
        s1, s2, n = s1 + t.sum(0), s2 + (t ** 2).sum(0), n + len(t)
    out = {"sums": defaultdict(dict), "counts": {g: v.cpu().numpy() for g, v in counts.items()},
           "target_variance": float((s2 / n - (s1 / n) ** 2).mean())}
    for (c, g), v in sums.items():
        out["sums"][c][g] = v.cpu().numpy()
    out["sums"] = dict(out["sums"])
    return out


@torch.no_grad()
def no_change_errors(model, batches, n_scenes: int, device="cpu") -> dict:
    """The supervised model's loss against predicting no change, by feature group (a Supervised model).

    {"sums": {"model"|"no_change": {group: (n_scenes,)}}, "count": (n_scenes,)}. A sum is over body tokens of the
    group's squared error divided by DYN_DIM, so the groups add up to the training loss's numerator; divide by the
    count for the loss.
    """
    sums = defaultdict(lambda: torch.zeros(n_scenes, dtype=torch.float64, device=device))
    count = torch.zeros(n_scenes, dtype=torch.float64, device=device)
    for batch in batches:
        b = {k: v.to(device) for k, v in batch.items()}
        m, scene = b["mask"], b["scene"]
        out = model.head(model.predictor(model.encoder(b["x0"], b["pair0"], m), b["action"], b["pair0"], m))
        count += _by_scene(torch.ones_like(m, dtype=torch.float32), m, scene, n_scenes)
        for name, err in (("model", (out - b["target"]) ** 2), ("no_change", b["target"] ** 2)):
            for g, sl in FEATURE_GROUPS.items():
                sums[(name, g)] += _by_scene(err[..., sl].sum(-1) / err.shape[-1], m, scene, n_scenes)
    res = {"sums": {"model": {}, "no_change": {}}, "count": count.cpu().numpy()}
    for (name, g), v in sums.items():
        res["sums"][name][g] = v.cpu().numpy()
    return res


def ratio(num: np.ndarray, den: np.ndarray, counts: np.ndarray) -> dict:
    """Σ num / Σ den over scenes, with a 95% interval from resampling scenes (`counts` rows): {"value", "ci95"}."""
    den_r = counts @ den
    boot = np.divide(counts @ num, den_r, out=np.full(len(counts), np.nan), where=den_r > 0)
    return {"value": float(num.sum() / den.sum()) if den.sum() > 0 else float("nan"), "ci95": interval(boot)}
