"""Transitions (frame t → t+1, or t+k) from Phase 0 trajectories, as padded per-body tensors (HANDOFF §5, Phase 1).

One token per body, from state and shape only; contact and glue labels ride along for the probes and are never model
input. Per body at a frame (`STATE_DIM` = 25, all scaled to order 1 by the fixed constants below):

    0:3    position, x and z relative to the frame's mean body position (y absolute: the ground is y = 0)   / POS
    3:12   A, row-major (rotation, plus RODEO's small affine stretch)
    12:15  v  / VEL          15:18  w  / ANG          (velocities before the frame's action)
    18     lowest point of the body's surface, y  / POS  (from the rest mesh: the ground clearance)
    19     log mass / LOG_MASS     20:23  rest extents / SIZE     23  radius / SIZE     24  static (0/1)

Pair features of a frame (`PAIR_DIM` = 5, for the attention bias of the encoder and predictor): relative position
p_j − p_i / POS, and the bounding-sphere gap |p_j − p_i| − r_i − r_j / POS, and that gap clamped below at zero and
mapped to exp(−gap / GAP), which is near 1 for touching bodies and near 0 for far ones. A body's pair with itself is 0.

Action: the frame's [Δv / VEL, Δω / ANG]. The supervised baseline's target is the change of the first 18 features
from t to t+1 (pose and velocities, positions relative to frame t's centre).

Horizon k (`Transitions(scenes, horizon=k)`): the later frame is t+k. The action is then the sum of the actions of
frames t … t+k−1, everything that is done to a body in between, and the target is the change from t to t+k. k = 1 is
the plain transition.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .format import Trajectory, load

POS, VEL, ANG, LOG_MASS, SIZE, GAP = 1.0, 2.0, 5.0, 3.0, 0.5, 0.05
STATE_DIM, PAIR_DIM, ACTION_DIM, DYN_DIM = 25, 5, 6, 18
REST_SPEED, REST_SPIN = 0.02, 0.1        # a free body slower than both is resting (probe label)


def lowest_points(t: Trajectory) -> np.ndarray:
    """(S,B) lowest y of each body's surface at every frame."""
    vb = t.vertex_body
    xr = t.rest_points - t.com_rest[vb]                              # (N,3) in the body frame
    y = t.p[:, vb, 1] + np.einsum("snk,nk->sn", t.A[:, vb, 1, :], xr)
    low = np.full((t.frames, t.bodies), np.inf)
    np.minimum.at(low.T, vb, y.T)
    return low


def state_features(t: Trajectory) -> np.ndarray:
    """(S,B,STATE_DIM) float32."""
    S, B = t.frames, t.bodies
    centre = t.p[:, :, [0, 2]].mean(1, keepdims=True)                # (S,1,2)
    pos = t.p.copy()
    pos[:, :, [0, 2]] -= centre
    shape = np.concatenate([np.log(np.maximum(t.mass, 1e-9))[:, None] / LOG_MASS, t.extents / SIZE,
                            t.radius[:, None] / SIZE, t.static[:, None].astype(float)], 1)
    x = np.concatenate([pos / POS, t.A.reshape(S, B, 9), t.v / VEL, t.w / ANG, lowest_points(t)[..., None] / POS,
                        np.broadcast_to(shape, (S, B, 6))], -1)
    return x.astype(np.float32)


def pair_features(p: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """(..., B, B, PAIR_DIM) from positions (..., B, 3) and radii (B,)."""
    rel = p[..., None, :, :] - p[..., :, None, :]                    # [i, j] = p_j − p_i
    gap = np.linalg.norm(rel, axis=-1) - radius[:, None] - radius[None, :]
    near = np.exp(-np.maximum(gap, 0.0) / GAP)
    out = np.concatenate([rel / POS, gap[..., None] / POS, near[..., None]], -1)
    B = p.shape[-2]
    out[..., np.arange(B), np.arange(B), :] = 0.0
    return out.astype(np.float32)


def dynamics_target(x: np.ndarray, t: Trajectory) -> np.ndarray:
    """(S−1,B,DYN_DIM): change of the pose and velocity features from frame f to f+1, both centred on frame f."""
    centre = t.p[:-1, :, [0, 2]].mean(1, keepdims=True)
    nxt = x[1:, :, :DYN_DIM].copy()
    nxt[:, :, [0, 2]] = (t.p[1:, :, [0, 2]] - centre) / POS
    return (nxt - x[:-1, :, :DYN_DIM]).astype(np.float32)


@dataclass
class Scene:
    """One trajectory's model inputs and probe labels, precomputed."""
    x: np.ndarray            # (S,B,STATE_DIM)
    action: np.ndarray       # (S,B,ACTION_DIM)
    target: np.ndarray       # (S−1,B,DYN_DIM)
    p: np.ndarray            # (S,B,3) positions, metres (for pair features and centroid errors)
    v: np.ndarray            # (S,B,3)
    radius: np.ndarray       # (B,)
    static: np.ndarray       # (B,)
    contacts: np.ndarray     # (E,3) [frame, a, b], b = −1 ground
    constraint_a: np.ndarray | None
    constraint_b: np.ndarray | None
    constraint_active: np.ndarray | None
    dt: float
    meta: dict

    @classmethod
    def from_trajectory(cls, t: Trajectory) -> "Scene":
        x = state_features(t)
        action = np.concatenate([t.action[..., :3] / VEL, t.action[..., 3:] / ANG], -1).astype(np.float32)
        return cls(x=x, action=action, target=dynamics_target(x, t), p=t.p.astype(np.float32), v=t.v.astype(np.float32),
                   radius=t.radius.astype(np.float32), static=t.static.astype(bool), contacts=t.contacts,
                   constraint_a=t.constraint_a, constraint_b=t.constraint_b, constraint_active=t.constraint_active,
                   dt=t.dt, meta=t.meta)

    @property
    def frames(self) -> int:
        return self.x.shape[0]

    @property
    def bodies(self) -> int:
        return self.x.shape[1]

    def window_action(self, f: int, k: int = 1) -> np.ndarray:
        """(B,ACTION_DIM): the actions of frames f … f+k−1, summed."""
        return self.action[f] if k == 1 else self.action[f:f + k].sum(0)

    def change(self, f: int, k: int = 1) -> np.ndarray:
        """(B,DYN_DIM): change of the pose and velocity features from frame f to f+k, both centred on frame f."""
        if k == 1:
            return self.target[f]
        nxt = self.x[f + k, :, :DYN_DIM].copy()
        nxt[:, [0, 2]] = (self.p[f + k][:, [0, 2]] - self.p[f][:, [0, 2]].mean(0)) / POS
        return nxt - self.x[f, :, :DYN_DIM]

    def contact_matrix(self, f: int) -> np.ndarray:
        """(B, B+1) bool: [i, j] bodies i and j touch at frame f; column B is the ground."""
        B = self.bodies
        m = np.zeros((B, B + 1), bool)
        c = self.contacts[self.contacts[:, 0] == f]
        b = np.where(c[:, 2] < 0, B, c[:, 2])
        m[c[:, 1], b] = True
        inner = c[:, 2] >= 0
        m[c[inner, 2], c[inner, 1]] = True
        return m

    def resting(self, f: int) -> np.ndarray:
        """(B,) bool: free bodies at rest at frame f (static bodies are not counted as resting)."""
        w = self.x[f, :, 15:18] * ANG
        return (~self.static) & (np.linalg.norm(self.v[f], axis=-1) < REST_SPEED) & (np.linalg.norm(w, axis=-1) < REST_SPIN)


def load_scenes(paths) -> list[Scene]:
    return [Scene.from_trajectory(load(p)) for p in paths]


def split_paths(dataset: Path, split: str, limit: int | None = None) -> list[Path]:
    paths = sorted((Path(dataset) / split).glob("*.npz"))
    return paths[:limit] if limit else paths


class Transitions(torch.utils.data.Dataset):
    """Every (scene, frame f) with a frame f+horizon, as one item; x1 and pair1 are that later frame's."""

    def __init__(self, scenes: list[Scene], horizon: int = 1):
        if horizon < 1:
            raise ValueError(f"horizon must be at least 1, got {horizon}")
        self.scenes, self.horizon = scenes, horizon
        self.index = [(i, f) for i, s in enumerate(scenes) for f in range(s.frames - horizon)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, n: int) -> dict:
        i, f = self.index[n]
        s, k = self.scenes[i], self.horizon
        return {"x0": s.x[f], "x1": s.x[f + k], "action": s.window_action(f, k), "target": s.change(f, k),
                "pair0": pair_features(s.p[f], s.radius), "pair1": pair_features(s.p[f + k], s.radius),
                "scene": i, "frame": f}


def collate(items: list[dict]) -> dict:
    """Pad to the largest scene of the batch. `mask` (b,B) marks real bodies."""
    b, B = len(items), max(it["x0"].shape[0] for it in items)
    out = {"mask": torch.zeros(b, B, dtype=torch.bool),
           "scene": torch.tensor([it["scene"] for it in items]), "frame": torch.tensor([it["frame"] for it in items])}
    for key, width in (("x0", STATE_DIM), ("x1", STATE_DIM), ("action", ACTION_DIM), ("target", DYN_DIM)):
        out[key] = torch.zeros(b, B, width)
    for key in ("pair0", "pair1"):
        out[key] = torch.zeros(b, B, B, PAIR_DIM)
    for k, it in enumerate(items):
        n = it["x0"].shape[0]
        out["mask"][k, :n] = True
        for key in ("x0", "x1", "action", "target"):
            out[key][k, :n] = torch.from_numpy(np.ascontiguousarray(it[key]))
        for key in ("pair0", "pair1"):
            out[key][k, :n, :n] = torch.from_numpy(it[key])
    return out
