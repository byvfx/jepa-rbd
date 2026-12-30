"""Seeded RODEO rollouts with random kicks as actions (HANDOFF §7 Phase 0).

One trajectory = one random world from `rodeo.scenes.worlds.random_world` (stacks, walls, piles, drops; with
`constraint_fraction`, glued Voronoi slabs and spring rigs), set up the way RODEO's trainer sets up a world, solved
by dense Newton. The world's seed fixes its scene, density and kicks.

Worlds can be solved several to a problem (`worlds_per_batch`), `spacing` apart on the ground, as RODEO's trainer
does. With dense Newton that was no faster (EXPERIMENTS.md 2026-12-21: a batch runs until its slowest world converges),
so the configs solve one world per problem and run workers side by side. The worlds of a batch do not interact; a
world whose body leaves its grid cell is stopped, so they never can, and that limit holds for a single world too.
Newton's tolerance is over the whole problem, so a trajectory agrees with the same seed solved in another batch to
the solver tolerance, not bit for bit; the batch is recorded in meta.

Glue strength: RODEO's `random_glued` draws strength_per_area log-uniform in [10^3.5, 10^5] N/m², or infinite in half
the worlds. `glue_strength` (a range) replaces that draw, `glue_unbreakable` of the glued worlds staying infinite; it is
drawn from its own stream (seed, 1), so a seed's scene and kicks do not change with it. Every glued trajectory records
`glue_peak_stress`: the smallest strength_per_area that would have held every bond (force and torque) over the whole
run, measured before any break. A world breaks if and only if its strength is below it (until the first break the run
is the same whatever the strength).

A kick changes the velocity of one body at a stored frame, before that frame's step: Δv in a random direction and a
random spin Δω. The trajectory stores it as that frame's action, and v, w at the frame are the velocities before it.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from rodeo.abd.bodies import AffineBodies
from rodeo.abd.energy_orth import orth_residual
from rodeo.contact.nedo_bridge import ContactParams
from rodeo.scenes.fracture import build_constraints, constraint_arrays
from rodeo.scenes.worlds import pack_worlds, random_world
from rodeo.solvers import block_descent, newton
from rodeo.solvers.problem import AbdParams, AbdProblem

from .bodies import ContactLabeler, angular_velocity, body_properties
from .format import ACTION_DIM, Trajectory


@dataclass
class RolloutConfig:
    fps: int = 120                       # simulation rate, dt = 1/fps
    stride: int = 2                      # every stride-th step is a stored frame (60 fps)
    seconds: float = 2.0
    gravity: float = 9.81
    kappa: float = 1.0e8
    density: tuple = (300.0, 3000.0)     # log-uniform per world, as RODEO's trainer
    contact: dict = field(default_factory=lambda: {"radius": 0.002, "stiffness": 1.0e6, "friction": 0.6,
                                                   "query_radius": 0.01, "dat_gamma": 0.85, "ee_mollifier": 1.0e-3})
    solver: dict = field(default_factory=lambda: {"kind": "newton", "max_iters": 300, "rel_tol": 1.0e-6})
    worlds_per_batch: int = 8
    spacing: float = 8.0                 # m between world centres; a body more than spacing/2 − cell_margin away
    cell_margin: float = 0.5             # from its world's centre (in x or z) stops that world
    # scenes (rodeo.scenes.worlds.random_world)
    stack_max: int = 12
    pile_max: int = 30
    pile_layers_max: int = 3
    constraint_fraction: float = 0.3
    # kicks
    kicks: tuple = (0, 3)                # inclusive range of kicks per trajectory
    kick_speed: tuple = (0.3, 3.0)       # |Δv| [m/s], log-uniform
    kick_spin: float = 0.5               # |Δω| up to kick_spin · |Δv| / body radius
    kick_frames: tuple = (0.1, 0.8)      # kicks fall in this part of the trajectory
    max_orth: float = 5.0                # a world whose body deforms this much is stopped
    # glue (see the module text); None keeps RODEO's own draw
    glue_strength: tuple | None = None   # strength_per_area [N/m²], log-uniform
    glue_unbreakable: float = 0.5        # share of glued worlds whose glue never breaks

    @property
    def dt(self) -> float:
        return 1.0 / self.fps

    @property
    def steps(self) -> int:
        return int(round(self.seconds * self.fps / self.stride)) * self.stride

    @classmethod
    def from_dict(cls, d: dict) -> "RolloutConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown rollout settings: {sorted(unknown)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def family(kind: str) -> str:
    """stack, wall, pile, drop, glued or springs (`random_world`'s kinds, grouped)."""
    return "pile" if kind.endswith("_pile") else kind.split("_")[0]


def build_world(seed: int, cfg: RolloutConfig) -> dict:
    """One seeded world before packing: meshes, meta and density, drawn as `rodeo.train.body_trainer.WorldBatch` draws
    them. The world's generator comes along: its kicks are drawn from it next."""
    rng = np.random.default_rng(seed)
    meshes, meta = random_world(rng, stack_max=cfg.stack_max, pile_max=cfg.pile_max, pile_layers_max=cfg.pile_layers_max,
                                constraint_fraction=cfg.constraint_fraction)
    low, high = cfg.density
    density = np.full(len(meshes), math.exp(rng.uniform(math.log(low), math.log(high))))
    if "density_factor" in meta:
        density *= np.asarray(meta["density_factor"])
    if "glue" in meta and cfg.glue_strength is not None:
        meta["spec"]["glue"]["strength_per_area"] = glue_strength(seed, cfg)
    return {"seed": seed, "meshes": meshes, "meta": meta, "density": density, "rng": rng}


def glue_strength(seed: int, cfg: RolloutConfig) -> float:
    """strength_per_area of a glued world under `cfg.glue_strength`, from the stream (seed, 1)."""
    rng = np.random.default_rng([seed, 1])
    if rng.random() < cfg.glue_unbreakable:
        return float("inf")
    low, high = cfg.glue_strength
    return float(math.exp(rng.uniform(math.log(low), math.log(high))))


def unit_strengths(meta: dict, first_body: int, shift) -> tuple[np.ndarray, np.ndarray]:
    """Force and torque strength of each of a scene's constraints at strength_per_area = 1 (inf: not glue), in
    `constraint_arrays` order. A bond's force F needs strength_per_area F / unit to hold."""
    spec = meta["spec"]
    n = len(constraint_arrays(meta, spec, first_body=first_body, shift=shift)["a"])
    if "glue" not in spec:
        return np.full(n, np.inf), np.full(n, np.inf)
    unit = {**spec, "glue": {**spec["glue"], "strength_per_area": 1.0}}
    arr = constraint_arrays({k: v for k, v in meta.items() if k != "springs"}, unit, first_body=first_body, shift=shift)
    force, torque = np.asarray(arr["strength"], float), np.asarray(arr["rot_strength"], float)
    rest = n - len(force)                                # the scene's other constraints come after the glue
    return np.concatenate([force, np.full(rest, np.inf)]), np.concatenate([torque, np.full(rest, np.inf)])


def kick_plan(rng: np.random.Generator, cfg: RolloutConfig, radius: np.ndarray, static: np.ndarray) -> dict[int, list]:
    """{stored frame: [(body in the world, Δv, Δω)]}."""
    frames = cfg.steps // cfg.stride
    count = int(rng.integers(cfg.kicks[0], cfg.kicks[1] + 1))
    free = np.flatnonzero(~static)
    lo = int(cfg.kick_frames[0] * frames)
    hi = max(int(cfg.kick_frames[1] * frames), lo + 1)
    plan: dict[int, list] = {}
    for _ in range(count if len(free) else 0):
        f = int(rng.integers(lo, hi))
        b = int(rng.choice(free))
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        speed = math.exp(rng.uniform(math.log(cfg.kick_speed[0]), math.log(cfg.kick_speed[1])))
        spin = rng.normal(size=3)
        spin *= rng.uniform(0, cfg.kick_spin) * speed / radius[b] / max(np.linalg.norm(spin), 1e-12)
        plan.setdefault(f, []).append((b, direction * speed, spin))
    return plan


def make_solve(spec: dict):
    spec = dict(spec)
    kind = spec.pop("kind")
    step = {"newton": newton.solve_step, "block": block_descent.solve_step}[kind]
    return lambda problem, q: step(problem, q, **spec)


class Batch:
    """Several worlds packed into one problem (`rodeo.scenes.worlds.pack_worlds`)."""

    def __init__(self, worlds: list[dict], cfg: RolloutConfig, device="cuda"):
        self.worlds, self.cfg, self.device = worlds, cfg, device
        meshes, world, self.metas = pack_worlds([(w["meshes"], w["meta"]) for w in worlds], cfg.spacing)
        density = np.concatenate([w["density"] for w in worlds])
        self.bodies, self.q0 = AffineBodies.from_meshes(meshes, density.tolist(), device=device, dtype=torch.float64)
        self.world = world
        self.v0 = torch.zeros_like(self.q0)
        arrays, cworld, self.centres, units = [], [], [], []
        for w, meta in enumerate(self.metas):
            first, last = meta["bodies"]
            if "velocity" in meta:
                self.v0[first:last, 0] = torch.as_tensor(np.asarray(meta["velocity"]), dtype=self.q0.dtype, device=device)
            if "spec" in meta:
                arrays.append(constraint_arrays(meta, meta["spec"], first_body=first, shift=meta["shift"]))
                units.append(unit_strengths(meta, first, meta["shift"]))
                cworld += [w] * len(arrays[-1]["a"])
            side = math.ceil(math.sqrt(len(worlds)))
            gx, gz = divmod(w, side)
            self.centres.append([(gx - (side - 1) / 2) * cfg.spacing, 0.0, (gz - (side - 1) / 2) * cfg.spacing])
        self.centres = np.asarray(self.centres)
        self.constraints = build_constraints(self.q0, arrays)
        self.constraint_world = np.asarray(cworld, np.int64)
        if units:
            self.unit_force, self.unit_torque = (torch.as_tensor(np.concatenate([u[i] for u in units]), device=device)
                                                 for i in (0, 1))
        radius = self.bodies.radius.double().cpu().numpy()
        static = self.bodies.static.cpu().numpy()
        self.plans = [kick_plan(w["rng"], cfg, radius[m["bodies"][0]:m["bodies"][1]], static[m["bodies"][0]:m["bodies"][1]])
                      for w, m in zip(worlds, self.metas)]

    def failures(self, q: torch.Tensor) -> dict[int, str]:
        """{world: reason} for worlds with a non-finite, deformed or escaped body."""
        bad = {}
        finite = torch.isfinite(q).flatten(1).all(1).cpu().numpy()
        orth = orth_residual(q).cpu().numpy()
        pos = q[:, 0].cpu().numpy()
        reach = np.abs(pos[:, [0, 2]] - self.centres[self.world][:, [0, 2]]).max(1)
        limit = self.cfg.spacing / 2 - self.cfg.cell_margin
        for w in range(len(self.worlds)):
            m = self.world == w
            if not finite[m].all():
                bad[w] = "nan"
            elif orth[m].max() > self.cfg.max_orth:
                bad[w] = "deformed"
            elif reach[m].max() > limit:
                bad[w] = "left its cell"
        return bad

    @torch.no_grad()
    def run(self):
        """(qs (S,B,4,3), vs, actions (S,B,6), active per frame or None, stats) or (None, step, {world: reason})."""
        cfg, dev = self.cfg, self.device
        params = AbdParams(dt=cfg.dt, gravity=cfg.gravity, kappa=cfg.kappa,
                           contact=ContactParams(**{k: float(v) for k, v in cfg.contact.items()}))
        cs = self.constraints
        problem = AbdProblem(self.bodies, self.q0, params, cs)
        solve = make_solve(cfg.solver)
        B, frames = self.bodies.num_bodies, cfg.steps // cfg.stride + 1
        qs = torch.empty((frames, B, 4, 3), dtype=self.q0.dtype, device=dev)
        vs = torch.empty_like(qs)
        action = np.zeros((frames, B, ACTION_DIM), np.float32)
        active = [] if cs is not None else None
        q, v = self.q0.clone(), self.v0.clone()
        iterations, unconverged = [], 0
        peak = None if cs is None else torch.zeros(len(self.constraint_world), dtype=self.q0.dtype, device=dev)
        intact = None if cs is None else torch.ones(len(self.worlds), dtype=torch.bool, device=dev)
        cworld = None if cs is None else torch.as_tensor(self.constraint_world, device=dev)
        for step in range(cfg.steps + 1):
            if step % cfg.stride == 0:
                f = step // cfg.stride
                qs[f], vs[f] = q, v
                if cs is not None:
                    active.append(cs.active.cpu().numpy().copy())
                for w, meta in enumerate(self.metas):
                    for b, dv, dw in self.plans[w].get(f, ()):
                        b += meta["bodies"][0]
                        action[f, b, :3] += dv          # two kicks on one body in one frame add up
                        action[f, b, 3:] += dw
                        v[b, 0] += torch.as_tensor(dv, dtype=v.dtype, device=dev)
                        omega = torch.as_tensor(dw, dtype=v.dtype, device=dev)
                        v[b, 1:] += torch.linalg.cross(omega[None].expand(3, 3), q[b, 1:], dim=1)
            if step == cfg.steps:
                break
            problem.begin_step(q, v)
            q_new, log = solve(problem, q)
            bad = self.failures(q_new)
            if bad:
                return None, step, bad
            v = problem.end_step(q_new)
            if cs is not None:                              # stress before the world's first break (module text)
                need = torch.maximum(cs.feedback["force"] / self.unit_force, cs.feedback["torque"] / self.unit_torque)
                peak = torch.where(intact[cworld], torch.maximum(peak, need), peak)
                gone = torch.zeros_like(intact).index_put_((cworld[~cs.active],), torch.tensor(True, device=dev))
                intact &= ~gone
            q = q_new
            iterations.append(len(log.residual) - 1)
            unconverged += log.status != "converged"
        stats = {"iterations_mean": float(np.mean(iterations)), "iterations_max": int(max(iterations)),
                 "unconverged_steps": unconverged}
        self.peak = None if peak is None else peak.cpu().numpy()
        return (qs.cpu().numpy(), vs.cpu().numpy(), action, None if active is None else np.stack(active), stats), None, {}

    def trajectories(self, result, seconds: float) -> list[Trajectory]:
        qs, vs, action, active, stats = result
        cfg = self.cfg
        p_all, A_all = qs[:, :, 0], np.swapaxes(qs[:, :, 1:], -1, -2)
        dA = np.swapaxes(vs[:, :, 1:], -1, -2)                       # dA/dt = [ω]× A  →  ω from dA A⁻¹
        w_all = angular_velocity(A_all - dA, A_all, 1.0)
        xbar = self.bodies.xbar.double().cpu().numpy()
        vb_all = self.bodies.vertex_body.cpu().numpy()
        faces_all = self.bodies.faces.cpu().numpy()
        props_all = body_properties(self.bodies)
        cs = self.constraints
        seeds = [w["seed"] for w in self.worlds]
        out = []
        for w, meta in enumerate(self.metas):
            first, last = meta["bodies"]
            body = slice(first, last)
            shift = self.centres[w]                                    # stored around the world's own origin
            p = p_all[:, body] - shift
            A = A_all[:, body]
            verts = np.flatnonzero((vb_all >= first) & (vb_all < last))
            vb = vb_all[verts] - first
            rest = p[0][vb] + np.einsum("nij,nj->ni", A[0][vb], xbar[verts])
            faces = faces_all[(faces_all[:, 0] >= verts[0]) & (faces_all[:, 0] <= verts[-1])] - verts[0]
            labels = ContactLabeler(rest, faces, vb, radius=cfg.contact["radius"],
                                    query_radius=cfg.contact["query_radius"], device=self.device)
            extra, broken, extra_meta = {}, np.zeros(len(p), np.int64), {}
            if cs is not None and (self.constraint_world == w).any():
                rows = np.flatnonzero(self.constraint_world == w)
                a, b = cs.body_a.cpu().numpy()[rows], cs.body_b.cpu().numpy()[rows]
                extra = {"constraint_a": a - first, "constraint_b": np.where(b >= 0, b - first, -1),
                         "constraint_active": active[:, rows]}
                broken = (~active[:, rows]).sum(1)
                glue = np.isfinite(self.unit_force.cpu().numpy()[rows])
                if glue.any():
                    extra_meta = {"glue_peak_stress": float(self.peak[rows][glue].max()),
                                  "glue_strength_per_area": float(meta["spec"]["glue"]["strength_per_area"])}
            kind = meta["kind"]
            traj = Trajectory(
                names=np.array([f"piece{i}" for i in range(last - first)]), p=p, A=A, com_rest=p[0].copy(),
                rest_points=rest, faces=faces, vertex_body=vb, dt=cfg.dt * cfg.stride, v=vs[:, body, 0], w=w_all[:, body],
                action=action[:, body], contacts=labels.poses(p, A, p[0]), broken=broken,
                **{k: x[body] for k, x in props_all.items()}, **extra,
                meta={"source": "rodeo", "family": family(kind), "kind": kind, "seed": self.worlds[w]["seed"],
                      "density": float(self.worlds[w]["density"][0]), "sim_dt": cfg.dt, "stride": cfg.stride,
                      "kicks": sum(len(k) for k in self.plans[w].values()), "batch_seeds": seeds,
                      "batch_bodies": int(self.bodies.num_bodies), "batch_seconds": seconds, **stats,
                      "rollout_config": asdict(cfg), "status": "complete", **extra_meta})
            out.append(traj)
        return out


def rollout_batch(seeds: list[int], cfg: RolloutConfig, device="cuda", log=print) -> tuple[list[Trajectory], list[dict]]:
    """Trajectories of the seeds that complete, and a report per seed. A world that fails is dropped and the others are
    solved again without it."""
    reports: dict[int, dict] = {}
    todo = list(seeds)
    done: list[Trajectory] = []
    while todo:
        worlds = [build_world(s, cfg) for s in todo]
        t0 = time.perf_counter()
        batch = Batch(worlds, cfg, device)
        result, step, bad = batch.run()
        seconds = time.perf_counter() - t0
        if result is None:
            for w, reason in bad.items():
                seed = todo[w]
                reports[seed] = {"seed": seed, "kind": worlds[w]["meta"]["kind"], "status": f"{reason} at step {step}"}
                log(f"  seed {seed} ({worlds[w]['meta']['kind']}): {reason} at step {step}; solving the rest again")
            todo = [s for i, s in enumerate(todo) if i not in bad]
            continue
        trajs = batch.trajectories(result, seconds)
        for t in trajs:
            reports[t.meta["seed"]] = {"seed": t.meta["seed"], "kind": t.meta["kind"], "status": "complete",
                                       "bodies": t.bodies, "frames": t.frames, "kicks": t.meta["kicks"],
                                       "broken": int(t.broken[-1]),
                                       **{k: t.meta[k] for k in ("glue_peak_stress", "glue_strength_per_area") if k in t.meta}}
        done += trajs
        todo = []
    return done, [reports[s] for s in seeds]
