"""One trajectory per `.npz` (HANDOFF §4), from RODEO rollouts and Houdini/Bullet exports alike.

S stored frames, B bodies, N rest vertices, F triangles, K constraints, E contact labels. Up is +y; metres,
kilograms, seconds. The first block is RODEO's rollout format (`rodeo.io.export.save_rollout`), so
`rodeo.io.export.world_points` and RODEO's renderer read these files unchanged.

    names (B,) str
    p (S,B,3), A (S,B,3,3)      body pose: x = p + A (x_rest − com_rest)
    com_rest (B,3), rest_points (N,3), faces (F,3) int, vertex_body (N,) int
    dt, fps                      time between stored frames, and its inverse

    v, w (S,B,3)                 linear and angular velocity at the frame, before that frame's action
    action (S,B,6) float32       velocity change applied at the frame, [Δv (m/s), Δω (rad/s)]; it acts on the
                                 transition from frame f to f+1. Zero on most frames
    mass (B,), second_moment (B,3,3)   ∫ρ x̄ x̄ᵀ about the centre of mass, rest frame
    extents (B,3), radius (B,)   rest bounding box size and largest |x̄|
    static (B,) bool

    contacts (E,3) int32         [frame, a, b]: bodies a < b touching at that frame, or b = −1 for the ground.
                                 Labels only, never model input (`jepa_rbd.data.bodies.ContactLabeler`)
    constraint_a, constraint_b (K,) int, −1 = the world
    constraint_active (S,K) bool   None of the three when the source does not say which constraint broke
    broken (S,) int              constraints broken by that frame (−1 where unknown)

    meta                         JSON: source, scene, family, seed, split, solver, gpu, rodeo_commit, status ...
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
ACTION_DIM = 6


@dataclass
class Trajectory:
    names: np.ndarray
    p: np.ndarray
    A: np.ndarray
    com_rest: np.ndarray
    rest_points: np.ndarray
    faces: np.ndarray
    vertex_body: np.ndarray
    dt: float
    v: np.ndarray
    w: np.ndarray
    action: np.ndarray
    mass: np.ndarray
    second_moment: np.ndarray
    extents: np.ndarray
    radius: np.ndarray
    static: np.ndarray
    contacts: np.ndarray
    broken: np.ndarray
    constraint_a: np.ndarray | None = None
    constraint_b: np.ndarray | None = None
    constraint_active: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return self.p.shape[0]

    @property
    def bodies(self) -> int:
        return self.p.shape[1]

    @property
    def fps(self) -> float:
        return 1.0 / self.dt

    def contacts_at(self, frame: int) -> np.ndarray:
        """(e,2) [a, b] at one frame."""
        return self.contacts[self.contacts[:, 0] == frame, 1:]

    def validate(self) -> None:
        S, B = self.p.shape[:2]
        shapes = {"A": (S, B, 3, 3), "v": (S, B, 3), "w": (S, B, 3), "action": (S, B, ACTION_DIM), "mass": (B,),
                  "second_moment": (B, 3, 3), "extents": (B, 3), "radius": (B,), "static": (B,), "com_rest": (B, 3),
                  "names": (B,), "broken": (S,)}
        for name, shape in shapes.items():
            got = getattr(self, name).shape
            if got != shape:
                raise ValueError(f"{name}: shape {got}, expected {shape}")
        if self.vertex_body.shape != (len(self.rest_points),) or self.vertex_body.max(initial=-1) >= B:
            raise ValueError("vertex_body does not match rest_points or the body count")
        c = self.contacts
        if c.ndim != 2 or c.shape[1] != 3:
            raise ValueError(f"contacts: shape {c.shape}, expected (E,3)")
        if len(c) and ((c[:, 0] < 0).any() or (c[:, 0] >= S).any() or (c[:, 1] < 0).any() or (c[:, 2] >= B).any()
                       or ((c[:, 2] >= 0) & (c[:, 1] >= c[:, 2])).any() or (c[:, 2] < -1).any()):
            raise ValueError("contacts out of range or not ordered a < b")
        constrained = [x is None for x in (self.constraint_a, self.constraint_b, self.constraint_active)]
        if any(constrained) and not all(constrained):
            raise ValueError("constraint_a, constraint_b and constraint_active come together")
        if not any(constrained):
            K = len(self.constraint_a)
            if self.constraint_b.shape != (K,) or self.constraint_active.shape != (S, K):
                raise ValueError("constraint arrays do not match")
        for name in ("p", "A", "v", "w", "action"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} is not finite")

    def save(self, path) -> Path:
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("meta", "dt")}
        arrays = {k: v for k, v in arrays.items() if v is not None}
        arrays["action"] = arrays["action"].astype(np.float32)
        arrays["contacts"] = arrays["contacts"].astype(np.int32)
        meta = {**self.meta, "format": FORMAT_VERSION}
        np.savez_compressed(path, **arrays, dt=self.dt, fps=self.fps, meta=np.array(json.dumps(meta)))
        return path


def load(path) -> Trajectory:
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d["meta"]))
        if meta.get("format") != FORMAT_VERSION:
            raise ValueError(f"{path}: format {meta.get('format')}, this code reads {FORMAT_VERSION}")
        kw = {f.name: d[f.name] for f in fields(Trajectory) if f.name in d.files and f.name not in ("meta", "dt")}
        traj = Trajectory(**kw, dt=float(d["dt"]), meta=meta)
    traj.validate()
    return traj
