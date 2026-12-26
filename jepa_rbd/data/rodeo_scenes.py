"""RODEO's own test scenes (its results folders, phases 1–3) as trajectories: the held-out split `rodeo_scenes`.

The rollouts are in RODEO's export format, read by `exports.from_export` without a scene file, so:
- density is RODEO's default 1000 kg/m³ for every piece (the configs' own value; a few scenes use other densities
  for one body, which the masses then miss),
- a body whose pose never changes is static (RODEO's supports and posts),
- frame 0's velocity is frame 1's (the backward difference over the first step), not zero: the impact scenes start
  with a moving ball,
- per-step glue state comes from `<rollout>_constraints.npz` where RODEO wrote one: bodies `body_a`, `body_b`
  (−1 = the world), `active` (steps+1, K), sampled at the stored frames. Joint scenes have none.
No scene has kicks (`action` is zero).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .format import Trajectory


@dataclass(frozen=True)
class Entry:
    scene: str          # unique name in the split
    family: str
    rollout: Path
    run: str            # the results folder it came from


def select(root, cfg: dict) -> list[Entry]:
    """The scenes of `configs/rodeo_scenes.yaml` that exist under `root`: later runs replace earlier ones of the same
    scene name, seeded cases add one scene per seed."""
    root = Path(root)
    chosen: dict[str, Entry] = {}
    for run in cfg.get("runs", []):
        for scene, family in run["scenes"].items():
            path = root / run["dir"] / scene / cfg["rollout"]
            if path.exists():
                chosen[scene] = Entry(scene, family, path, run["dir"])
    for run in cfg.get("seeded", []):
        for case, (scene, family) in run["cases"].items():
            for path in sorted((root / run["dir"] / case).glob(f"s*_r0/{scene}/{cfg['rollout']}")):
                seed = int(path.parts[-3].split("_")[0][1:])
                name = f"{scene}_s{seed}"
                chosen[name] = Entry(name, family, path, run["dir"])
    return [chosen[k] for k in sorted(chosen)]


def constraints_path(rollout: Path) -> Path:
    return rollout.with_name(rollout.stem + "_constraints.npz")


def constraint_state(c: dict, frames: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(constraint_a, constraint_b, constraint_active (frames, K)) from RODEO's per-step file, sampled at the stored
    frames (an integer stride: steps = stride × (frames − 1))."""
    active = np.asarray(c["active"], bool)
    steps = active.shape[0] - 1
    if frames < 2 or steps % (frames - 1):
        raise ValueError(f"{active.shape[0]} constraint steps do not divide into {frames} stored frames")
    stride = steps // (frames - 1)
    a = np.asarray(c["body_a"], np.int64)
    b = np.asarray(c["body_b"], np.int64)
    return np.where(a < 0, -1, a), np.where(b < 0, -1, b), active[::stride]


def still_bodies(p: np.ndarray, A: np.ndarray) -> np.ndarray:
    """(B,) bodies whose pose is the same at every frame."""
    return (p == p[:1]).all(axis=(0, 2)) & (A == A[:1]).all(axis=(0, 2, 3))


def finish(t: Trajectory, constraints: dict | None) -> Trajectory:
    """In place: static from still poses, frame-0 velocity from frame 1, glue state and broken counts."""
    static = still_bodies(t.p, t.A)
    t.static = t.static | static
    if t.frames > 1:
        t.v[0], t.w[0] = t.v[1], t.w[1]
    t.v[:, t.static] = 0.0
    t.w[:, t.static] = 0.0
    if constraints is not None:
        t.constraint_a, t.constraint_b, t.constraint_active = constraint_state(constraints, t.frames)
        t.broken = (~t.constraint_active).sum(1).astype(np.int64)
    return t


def rollout_key(t: Trajectory) -> str:
    """Same shapes and the same motion in every frame: the same rollout, whatever run it came from. Variants that
    start alike but play out differently (glue that holds or breaks, hard or soft joints) get different keys."""
    h = hashlib.sha1()
    for x in (t.rest_points, t.faces, t.p, t.A):
        h.update(np.ascontiguousarray(np.round(x, 9)).tobytes())
    return h.hexdigest()[:16]


def convert(entry: Entry, *, contact_radius=0.002, device="cuda") -> Trajectory:
    from .exports import from_export
    t = from_export(entry.rollout, None, contact_radius=contact_radius, device=device)
    cp = constraints_path(entry.rollout)
    constraints = dict(np.load(cp, allow_pickle=False)) if cp.exists() else None
    finish(t, constraints)
    t.meta.update(source="rodeo_scenes", scene=entry.scene, family=entry.family, run=entry.run, split="rodeo_scenes",
                  source_group="rodeo_scenes", static_from="still poses", velocity0_from="frame 1",
                  constraints_file=None if constraints is None else str(cp))
    t.validate()
    return t
