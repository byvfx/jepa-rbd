"""Probes on frozen per-body latents (HANDOFF §6): contacts, glue, rest, next-position decode.

A representation maps a scene's frame to (B, d) per-body vectors: a trained encoder's latents, a randomly initialised
encoder's, or the raw input features (what is linearly there before any learning). Pair probes read the symmetric
[z_i + z_j, z_i ⊙ z_j] (the Phase 1 gate's readout; `READOUTS` has two with a difference term, which that one cannot
express linearly); body probes read z_i. Each probe is a logistic regression on standardised features, its L2
weight picked on the validation scenes; scores are AUROC and average precision on the test scenes.

Labels: contact (bodies within RODEO's contact radius, `contacts`), touching the ground, resting (`Scene.resting`),
glue broken (`constraint_active` false; glued scenes only, body–body bonds only).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..data.transitions import Scene, pair_features


@torch.no_grad()
def encode_frames(latents, scenes: list[Scene], frames: list[list[int]], device="cpu", batch=64) -> list[dict]:
    """{(scene index): {frame: (B,d) array}} as a list over scenes. `latents(x, pair, mask)` is a model's latent function,
    or None for the raw features."""
    out = []
    for s, fs in zip(scenes, frames):
        got = {}
        for k in range(0, len(fs), batch):
            chunk = fs[k:k + batch]
            x = torch.from_numpy(s.x[chunk]).to(device)
            if latents is None:
                z = x
            else:
                pair = torch.from_numpy(np.stack([pair_features(s.p[f], s.radius) for f in chunk])).to(device)
                mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
                z = latents(x, pair, mask)
            for f, zf in zip(chunk, z.float().cpu().numpy()):
                got[f] = zf
        out.append(got)
    return out


def sym(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate([a + b, a * b], -1)


# Pair readouts, all symmetric in the two bodies. A linear probe on `sum_prod` sees z_i + z_j and z_i ⊙ z_j but nothing
# that grows with how different the two bodies are; |z_i − z_j| adds that (experiments/phase1_audit.py).
READOUTS = {"sum_prod": sym,
            "absdiff_prod": lambda a, b: np.concatenate([np.abs(a - b), a * b], -1),
            "sum_absdiff_prod": lambda a, b: np.concatenate([a + b, np.abs(a - b), a * b], -1)}


def probe_sets(scenes: list[Scene], frames: list[list[int]], z: list[dict],
               readout=sym) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{probe: (features (n,·), labels (n,) bool)}. `readout(z_a, z_b)` makes a pair's features."""
    acc = {k: ([], []) for k in ("contact", "ground", "rest", "glue_broken")}
    for s, fs, zs in zip(scenes, frames, z):
        B = s.bodies
        iu, ju = np.triu_indices(B, 1)
        for f in fs:
            zf, cm = zs[f], s.contact_matrix(f)
            acc["contact"][0].append(readout(zf[iu], zf[ju]))
            acc["contact"][1].append(cm[iu, ju])
            acc["ground"][0].append(zf)
            acc["ground"][1].append(cm[:, B])
            free = ~s.static
            acc["rest"][0].append(zf[free])
            acc["rest"][1].append(s.resting(f)[free])
            if s.constraint_active is not None and s.meta.get("family") == "glued":
                pairs = s.constraint_b >= 0
                a, b = s.constraint_a[pairs], s.constraint_b[pairs]
                acc["glue_broken"][0].append(readout(zf[a], zf[b]))
                acc["glue_broken"][1].append(~s.constraint_active[f, pairs])
    return {k: (np.concatenate(x) if x else np.zeros((0, 1)), np.concatenate(y) if y else np.zeros(0, bool))
            for k, (x, y) in acc.items()}


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    pos, neg = label.sum(), (~label).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    from scipy.stats import rankdata
    ranks = rankdata(score)                                # ties get their average rank
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(score: np.ndarray, label: np.ndarray) -> float:
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    hits = label[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


@dataclass
class Logistic:
    mean: torch.Tensor
    std: torch.Tensor
    w: torch.Tensor
    b: torch.Tensor

    def score(self, x: np.ndarray) -> np.ndarray:
        xt = (torch.as_tensor(x, dtype=torch.float32, device=self.w.device) - self.mean) / self.std
        return (xt @ self.w + self.b).cpu().numpy()


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float, device="cpu", iters: int = 200) -> Logistic:
    """Full-batch L-BFGS, positives weighted to balance the classes."""
    xt = torch.as_tensor(x, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.float32, device=device)
    mean, std = xt.mean(0), xt.std(0).clamp_min(1e-6)
    xt = (xt - mean) / std
    w = torch.zeros(xt.shape[1], device=device, requires_grad=True)
    b = torch.zeros((), device=device, requires_grad=True)
    pos = yt.mean().clamp(1e-6, 1 - 1e-6)
    weight = torch.where(yt > 0, 0.5 / pos, 0.5 / (1 - pos))
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt, weight=weight)
                + l2 * (w ** 2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return Logistic(mean, std, w.detach(), b.detach())


def score(s: np.ndarray, y: np.ndarray) -> dict:
    return {"auroc": auroc(s, y), "ap": average_precision(s, y), "test": int(len(y)),
            "test_positive_rate": float(y.mean()) if len(y) else float("nan")}


def fit_probe(train, val, l2s=(1e-4, 1e-3, 1e-2, 1e-1), device="cpu") -> tuple[Logistic, float]:
    """The logistic probe with the L2 (picked by val AUROC) refitted on train: (probe, l2)."""
    (xtr, ytr), (xva, yva) = train, val
    best = max(l2s, key=lambda l2: np.nan_to_num(auroc(fit_logistic(xtr, ytr, l2, device).score(xva), yva), nan=-1))
    return fit_logistic(xtr, ytr, best, device), best


def f1_threshold(s: np.ndarray, y: np.ndarray) -> float:
    """The score cut (predict s > cut) with the best F1 on (s, y): for drawing yes/no predictions of a rare label."""
    order = np.argsort(-s, kind="mergesort")
    tp = np.cumsum(y[order])
    k = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (k + y.sum())
    i = int(np.argmax(f1))
    return float(s[order[i + 1]]) if i + 1 < len(s) else float(s[order[i]]) - 1.0


def run_probe(train, val, test, l2s=(1e-4, 1e-3, 1e-2, 1e-1), device="cpu", groups=None) -> dict:
    """Pick L2 on val by AUROC, report test AUROC and AP, and the label balance. Instead of `test`, `groups`
    ({name: (x, y)}, e.g. the test set split by scene family) are scored one by one with the same fitted probe, under
    "by_group", and together as the test set (without stacking their features a second time)."""
    ytr = train[1]
    if len(ytr) == 0 or ytr.all() or (~ytr).all():
        return {"skipped": "no positives or no negatives in the probe-training set", "train": int(len(ytr))}
    clf, best = fit_probe(train, val, l2s, device)
    if groups is None:
        return {**score(clf.score(test[0]), test[1]), "l2": best, "train": int(len(ytr))}
    scored = {g: (clf.score(x), y) for g, (x, y) in groups.items() if len(y)}
    s = np.concatenate([v[0] for v in scored.values()]) if scored else np.zeros(0)
    y = np.concatenate([v[1] for v in scored.values()]) if scored else np.zeros(0, bool)
    return {**score(s, y), "l2": best, "train": int(len(ytr)), "by_group": {g: score(*v) for g, v in scored.items()}}


def ridge(x: np.ndarray, y: np.ndarray, l2: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, std, W) with y ≈ [(x − mean)/std, 1] W."""
    mean, std = x.mean(0), x.std(0) + 1e-6
    xs = np.concatenate([(x - mean) / std, np.ones((len(x), 1))], 1)
    W = np.linalg.solve(xs.T @ xs + l2 * len(x) * np.eye(xs.shape[1]), xs.T @ y)
    return mean, std, W


def ridge_apply(fit, x: np.ndarray) -> np.ndarray:
    mean, std, W = fit
    return np.concatenate([(x - mean) / std, np.ones((len(x), 1))], 1) @ W


def centroid_error_mm(pred_dp: np.ndarray, true_dp: np.ndarray) -> float:
    """Mean |error| of the predicted one-frame displacement, millimetres (inputs in metres)."""
    return float(np.linalg.norm(pred_dp - true_dp, axis=-1).mean() * 1000.0)
