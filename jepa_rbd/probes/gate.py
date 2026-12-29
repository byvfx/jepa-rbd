"""How solid the Phase 1 gate is: scene-level error bars on AUROC, and references for the broken-glue label.

Error bars. Bonds, body pairs and frames of one scene are not independent, so the bootstrap resamples whole scenes. A
pooled AUROC only needs, for every pair of scenes (s, t), how often a positive of s outscores a negative of t
(`win_matrix`); a resample with scene counts c is then cᵀUc / (c·pos)(c·neg). The same counts are used for every
representation, so a difference between two of them is a paired one. The diagonal of U gives the within-scene AUROC,
which ranking whole scenes against each other cannot raise; `within` weights a scene by its positive–negative pairs,
`per_scene` gives every scene one vote.

Glue references, neither of them a gate baseline:
- `bond_opening`: how far a bonded pair has come apart from its rest layout. It uses the rest layout, which no model
  sees, so it says how much of the label geometry holds at all.
- `fit_pair_mlp`: a small network on one frame's raw model inputs for the pair, trained on the label. It says how much
  one frame shows to a nonlinear reader (at least: more data or a larger network could read more).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..data.format import Trajectory
from ..data.transitions import Scene, pair_features
from .linear import auroc


def win_matrix(score: np.ndarray, label: np.ndarray, scene: np.ndarray, n: int):
    """(U, pos, neg): U[s, t] = Σ over positives of scene s and negatives of scene t of [pos > neg] + ½ [pos = neg]."""
    gp, sp = scene[label], score[label]
    gn, sn = scene[~label], score[~label]
    U = np.zeros((n, n))
    for t in np.unique(gn):
        neg = np.sort(sn[gn == t])
        wins = 0.5 * (np.searchsorted(neg, sp, "left") + np.searchsorted(neg, sp, "right"))
        U[:, t] = np.bincount(gp, wins, minlength=n)
    return U, np.bincount(gp, minlength=n).astype(float), np.bincount(gn, minlength=n).astype(float)


def scene_counts(n: int, replicates: int, seed: int) -> np.ndarray:
    """(replicates, n) how often each scene is drawn when n scenes are resampled with replacement."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1.0 / n), size=replicates).astype(float)


def cluster_counts(cluster: np.ndarray, replicates: int, seed: int) -> np.ndarray:
    """(replicates, n) counts for n items resampled by cluster: the clusters are drawn with replacement and every item
    takes its cluster's count. For runs that are variants of one scene, which are not independent of each other."""
    names, of = np.unique(cluster, return_inverse=True)
    return scene_counts(len(names), replicates, seed)[:, of]


def _ratio(a, b):
    return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=np.asarray(b) > 0)


def pooled(wins, counts: np.ndarray) -> np.ndarray:
    """(r,) pooled AUROC under each row of scene counts."""
    U, pos, neg = wins
    return _ratio(((counts @ U) * counts).sum(1), (counts @ pos) * (counts @ neg))


def within(wins, counts: np.ndarray) -> np.ndarray:
    """(r,) AUROC over positive–negative pairs of the same scene only."""
    U, pos, neg = wins
    return _ratio(counts @ np.diag(U), counts @ (pos * neg))


def per_scene(wins, counts: np.ndarray) -> np.ndarray:
    """(r,) mean of the scenes' own AUROCs, over the drawn scenes that have both classes: one vote a scene, however
    many pairs it has (`within` lets a 500-body pile outvote everything else)."""
    U, pos, neg = wins
    both = pos * neg > 0
    own = np.where(both, _ratio(np.diag(U), pos * neg), 0.0)
    return _ratio(counts @ own, counts @ both.astype(float))


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    q = 50 * (1 - level)
    return [float(x) for x in np.nanpercentile(values, [q, 100 - q])]


def verdict(lo: float, hi: float) -> str:
    """JEPA − baseline: 'better' or 'worse' only if the whole interval is on that side of 0."""
    return "better" if lo > 0 else "worse" if hi < 0 else "undecided"


def bond_opening(t: Trajectory) -> np.ndarray:
    """(S,K') metres, for the K' body–body bonds in stored order: the distance between where the two bodies carry the
    point midway between their rest centres. 0 while the pair moves as one rigid piece, however it moves."""
    pairs = t.constraint_b >= 0
    a, b = t.constraint_a[pairs], t.constraint_b[pairs]
    mid = (t.com_rest[a] + t.com_rest[b]) / 2

    def carried(i):
        return t.p[:, i] + np.einsum("skij,kj->ski", t.A[:, i], mid - t.com_rest[i])

    return np.linalg.norm(carried(a) - carried(b), axis=-1)


def bond_inputs(scenes: list[Scene], frames: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    """One frame's raw model inputs per bond, (n, 2, d): [x_a, x_b, pair_ab] and the same with a and b swapped; and the
    broken labels (n,). Rows are in `probe_sets`' glue order."""
    xs, ys = [], []
    for s, fs in zip(scenes, frames):
        if s.constraint_active is None or s.meta.get("family") != "glued":
            continue
        pairs = s.constraint_b >= 0
        a, b = s.constraint_a[pairs], s.constraint_b[pairs]
        for f in fs:
            x, pf = s.x[f], pair_features(s.p[f], s.radius)
            xs.append(np.stack([np.concatenate([x[a], x[b], pf[a, b]], -1),
                                np.concatenate([x[b], x[a], pf[b, a]], -1)], 1))
            ys.append(~s.constraint_active[f, pairs])
    return np.concatenate(xs), np.concatenate(ys)


def fit_pair_mlp(train, val, seed: int, device="cpu", hidden=128, epochs=40, batch=4096, lr=1e-3, weight_decay=1e-2):
    """A scorer x (n,2,d) → (n,), symmetric in the two bodies, kept at its best validation AUROC. `train`, `val`: (x, y)."""
    (xtr, ytr), (xva, yva) = train, val
    torch.manual_seed(seed)
    x = torch.as_tensor(xtr, dtype=torch.float32, device=device)
    y = torch.as_tensor(ytr, dtype=torch.float32, device=device)
    mean, std = x.mean((0, 1)), x.std((0, 1)).clamp_min(1e-6)
    net = nn.Sequential(nn.Linear(x.shape[-1], hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                        nn.Linear(hidden, 1)).to(device)
    pos = y.mean().clamp(1e-6, 1 - 1e-6)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def logits(xb):
        return net((xb - mean) / std)[..., 0].mean(1)

    @torch.no_grad()
    def score(xn: np.ndarray) -> np.ndarray:
        return logits(torch.as_tensor(xn, dtype=torch.float32, device=device)).cpu().numpy()

    best, state = -1.0, None
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(batch):
            w = torch.where(y[idx] > 0, 0.5 / pos, 0.5 / (1 - pos))
            loss = nn.functional.binary_cross_entropy_with_logits(logits(x[idx]), y[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = auroc(score(xva), yva)
        if a > best:
            best, state = a, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return score
