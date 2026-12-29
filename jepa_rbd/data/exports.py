"""Rollouts in RODEO's export format (`rodeo.io.export.save_rollout`) as trajectories: the Houdini bridge's RODEO runs
and `tools/houdini/solve_bullet.py`'s Bullet runs, each next to the scene file it was solved from (`rodeo.io.scene`).

Velocities are backward differences of the stored poses (frame 0: the scene's start velocities). Masses come from
the scene's densities on the rollout's own geometry (RODEO solves slightly inset pieces, Bullet the scene's own).
Neither source records which constraint broke, only (in its report) how many: `constraint_active` stays None.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.io.scene import load_scene

from .bodies import ContactLabeler, backward_velocities, body_meshes, body_properties
from .format import ACTION_DIM, Trajectory


def sha1(path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:12]


def _report(rollout: Path) -> dict:
    for candidate in (Path(f"{rollout}.json"), rollout.with_suffix(".json")):
        if candidate.exists():
            return json.loads(candidate.read_text())
    return {}


def from_export(rollout, scene=None, *, meta: dict | None = None, contact_radius=0.002, device="cuda") -> Trajectory:
    rollout = Path(rollout)
    d = dict(np.load(rollout, allow_pickle=False))
    names = d["names"].astype(str)
    p, A, dt = d["p"].astype(np.float64), d["A"].astype(np.float64), float(d["dt"])
    density = np.full(len(names), 1000.0)
    v0 = w0 = None
    s = load_scene(scene) if scene is not None else None
    if s is not None:
        index = {str(n): i for i, n in enumerate(s["names"].astype(str))}
        rows = [index.get(n, -1) for n in names]
        missing = sum(r < 0 for r in rows)
        if missing:
            raise ValueError(f"{rollout}: {missing} pieces are not in {scene}")
        density = s["density"][rows].astype(np.float64)
        v0, w0 = s["v"][rows], s["w"][rows]
    meshes, _ = body_meshes(d["rest_points"], d["faces"], d["vertex_body"])
    bodies, _ = AffineBodies.from_meshes(meshes, density.tolist(), device=device, dtype=torch.float64)
    props = body_properties(bodies)
    if s is not None:
        props["static"] = s["active"][rows] == 0
    v, w = backward_velocities(p, A, dt, v0, w0)
    report = _report(rollout)
    per_frame = report.get("broken_per_frame")
    broken = np.full(len(p), -1, np.int64)
    if per_frame is not None and len(per_frame) == len(p):
        broken = np.asarray(per_frame, np.int64)
    labels = ContactLabeler(d["rest_points"], d["faces"], d["vertex_body"], radius=contact_radius, device=device)
    contacts = labels.poses(p, A, d["com_rest"])
    info = {"source": "export", "rollout": str(rollout), "rollout_sha1": sha1(rollout),
            "scene_file": None if scene is None else str(scene), "scene_sha1": None if scene is None else sha1(scene),
            "solver": report.get("solver", eval_meta(d).get("solver", "rodeo")), "report": report,
            "density_from": "scene" if s is not None else "default 1000", "contact_radius": contact_radius,
            "status": report.get("status", "complete"), **(meta or {})}
    traj = Trajectory(names=names, p=p, A=A, com_rest=d["com_rest"], rest_points=d["rest_points"], faces=d["faces"],
                      vertex_body=d["vertex_body"], dt=dt, v=v, w=w, action=np.zeros((*p.shape[:2], ACTION_DIM), np.float32),
                      contacts=contacts, broken=broken, meta=info, **props)
    traj.validate()
    return traj


def eval_meta(d) -> dict:
    """The `meta` entry of a rollout file: a Python literal (RODEO) or a short dict string (Bullet)."""
    import ast
    try:
        value = ast.literal_eval(str(d["meta"])) if "meta" in d else {}
    except (ValueError, SyntaxError):
        return {}
    return value if isinstance(value, dict) else {}
