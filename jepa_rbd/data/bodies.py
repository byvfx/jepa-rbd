"""Per-body quantities shared by every source: body properties, angular velocity, contact labels.

Contact labels are computed from stored poses alone, with RODEO's own detection (`ContactBridge.pair_state`), so a
RODEO rollout and a Bullet export of the same scene are labelled the same way.
"""
from __future__ import annotations

import numpy as np
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.contact.nedo_bridge import ContactBridge, ContactParams


def body_meshes(rest_points, faces, vertex_body) -> tuple[list, np.ndarray]:
    """Split one surface into per-body meshes. Returns (meshes, order): `order[i]` is the file vertex that becomes
    vertex i of `AffineBodies.from_meshes(meshes)`, which concatenates bodies in order."""
    vb = np.asarray(vertex_body)
    faces = np.asarray(faces)
    meshes, order = [], []
    for b in range(int(vb.max()) + 1):
        ids = np.flatnonzero(vb == b)
        local = np.full(len(vb), -1)
        local[ids] = np.arange(len(ids))
        f = faces[vb[faces[:, 0]] == b]
        meshes.append((np.asarray(rest_points)[ids], local[f]))
        order.append(ids)
    return meshes, np.concatenate(order)


def body_properties(bodies: AffineBodies) -> dict:
    m4 = bodies.m4.double().cpu().numpy()
    xbar = bodies.xbar.double().cpu().numpy()
    vb = bodies.vertex_body.cpu().numpy()
    B = bodies.num_bodies
    lo = np.full((B, 3), np.inf)
    hi = np.full((B, 3), -np.inf)
    np.minimum.at(lo, vb, xbar)
    np.maximum.at(hi, vb, xbar)
    return {"mass": m4[:, 0, 0], "second_moment": m4[:, 1:, 1:], "extents": hi - lo,
            "radius": bodies.radius.double().cpu().numpy(), "static": bodies.static.cpu().numpy()}


def angular_velocity(A_prev: np.ndarray, A: np.ndarray, dt: float) -> np.ndarray:
    """ω with dA/dt ≈ [ω]× A, from two poses (backward difference, as implicit Euler's velocity): the skew part of
    (A − A_prev)/dt · A⁻¹. (..., 3, 3) → (..., 3)."""
    M = (A - A_prev) / dt @ np.linalg.inv(A)
    S = 0.5 * (M - np.swapaxes(M, -1, -2))
    return np.stack([S[..., 2, 1], S[..., 0, 2], S[..., 1, 0]], -1)


def backward_velocities(p: np.ndarray, A: np.ndarray, dt: float, v0=None, w0=None) -> tuple[np.ndarray, np.ndarray]:
    """(v, w) at every frame from poses alone; frame 0 takes v0, w0 (zero when not given)."""
    v = np.zeros_like(p)
    w = np.zeros_like(p)
    v[1:] = (p[1:] - p[:-1]) / dt
    w[1:] = angular_velocity(A[:-1], A[1:], dt)
    if v0 is not None:
        v[0] = v0
    if w0 is not None:
        w[0] = w0
    return v, w


class ContactLabeler:
    """Which bodies touch, per stored frame: pairs closer than the contact radius r, and bodies within r of the
    ground. The same rule as RODEO's contact energy (`ContactBridge.pair_state`, `_ground_state`)."""

    def __init__(self, rest_points, faces, vertex_body, *, radius=0.002, query_radius=0.01, ground_y: float | None = 0.0,
                 device="cuda"):
        meshes, self.order = body_meshes(rest_points, faces, vertex_body)
        self.bodies, q0 = AffineBodies.from_meshes(meshes, 1000.0, device=device, dtype=torch.float64)
        self.params = ContactParams(radius=radius, query_radius=query_radius, ground_y=ground_y)
        self.bridge = ContactBridge(self.bodies, q0, self.params, 1.0 / 120)
        self.vb = self.bodies.vertex_body
        self.rest = np.asarray(rest_points)[self.order]
        self.vertex_body = np.asarray(vertex_body)[self.order]

    @torch.no_grad()
    def frame(self, x_file: np.ndarray) -> np.ndarray:
        """(e,2) [a, b], a < b or b = −1 (ground), from world vertices in the file's order."""
        x = torch.as_tensor(np.asarray(x_file)[self.order], dtype=torch.float64, device=self.vb.device)
        snap = self.bridge.detect(x)
        state = self.bridge.pair_state(x, snap)
        a, b = self.vb[state.ids[:, 0]], self.vb[state.ids[:, -1]]
        lo, hi = torch.minimum(a, b), torch.maximum(a, b)
        keep = lo != hi
        pairs = torch.stack([lo[keep], hi[keep]], 1)
        if self.params.ground_y is not None:
            near = (x[:, 1] - self.params.ground_y) < self.params.radius
            ground = torch.unique(self.vb[near])
            pairs = torch.cat([pairs, torch.stack([ground, torch.full_like(ground, -1)], 1)])
        return torch.unique(pairs, dim=0).cpu().numpy() if len(pairs) else np.zeros((0, 2), np.int64)

    def poses(self, p: np.ndarray, A: np.ndarray, com_rest: np.ndarray) -> np.ndarray:
        """(E,3) [frame, a, b] over all frames; poses as in the file (x = p + A (x_rest − com_rest))."""
        rel = np.asarray(self.rest) - com_rest[self.vertex_body]
        inverse = np.empty_like(self.order)
        inverse[self.order] = np.arange(len(self.order))
        out = []
        for f in range(len(p)):
            x = p[f][self.vertex_body] + np.einsum("nij,nj->ni", A[f][self.vertex_body], rel)
            pairs = self.frame(x[inverse])
            out.append(np.concatenate([np.full((len(pairs), 1), f), pairs], 1))
        return np.concatenate(out).astype(np.int32) if out else np.zeros((0, 3), np.int32)
