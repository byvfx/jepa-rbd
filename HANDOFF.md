# JEPA-RBD: handoff for Claude Code

Spec for the repo: goal, design, phases, acceptance criteria. Anything marked *proposed* is a starting point for the owner
to confirm, not a decision. Decisions go in §9 with a date.

## 1. Goal

Find out whether an **action-conditioned JEPA** (Joint-Embedding Predictive Architecture) learns a useful **world model of
rigid-body dynamics and fracture**. It predicts the *latent* of the next state from the latent of the current one and an
action (an impulse, a kick, a set of initial conditions), rather than predicting the state itself.

The question is about representation, not speed. A solver (RODEO, Bullet) already gives exact next states. What
a JEPA could add:

- a latent space that encodes contacts, resting/moving, glue intact/broken *without being told*, which we can test because
  the simulator gives every label for free;
- cheap multi-step prediction in latent space, for planning ("which kick knocks the tower over?") or for picking shots;
- a pretrained encoder that later transfers from state tensors to renders.

**Success (proposed):**
- On held-out scenes, linear probes on the frozen latent recover contact pairs, broken glue and rest/moving better than the
  same probes on a randomly initialised encoder and on a supervised next-state model of the same size (§6).
- Latent rollouts decoded through a probe stay closer to the solver over 1 s than a constant-velocity baseline, scored with
  RODEO's metrics (penetration, rigidity drift, centroid error).
- No representation collapse: the latent's effective rank stays well above 1 throughout training.

## 2. Lessons carried over from RODEO

- RODEO's learned optimizer was a **negative result**: once the classical solver was tuned, the network no longer made it
  faster. This project must not turn into "a learned solver" again. The JEPA is judged on what its latent *knows* and
  on rollout quality against cheap baselines, not on beating the solver.
- Fair baselines, same scene, same machine, same seeds, from a config in `configs/`. A before/after claim needs both runs.
- RODEO's conventions hold: up is +y, metres, kilograms, seconds; body state is ABD (translation `p`, affine `A`).

## 3. Environment

- WSL2 Ubuntu 24.04, RODEO's conda env at `~/envs/nedo` (Python 3.14, torch + CUDA, warp-lang). No new env.
- RODEO is a dependency, installed editable from its checkout by `tools/wsl/setup_env.sh`; this repo never copies its code.
  Changes RODEO needs are made in RODEO, on its own branch.
- GPUs: laptop RTX 4000 Ada (12 GB) and the compute machine's RTX 4070 Ti SUPER (16 GB). Say which one a number comes from.
  Size models for 12 GB in bf16/fp16; no ViT-g-class models.

## 4. Data

Two sources, one format.

1. **RODEO rollouts** (`rodeo.scenes`, `rodeo.io.export.save_rollout`): stacks, piles, walls, Voronoi fracture with glue.
   Unlimited, seeded, and every label is exact: contacts, glue state, energies.
2. **Houdini Bullet exports** (RODEO's `tools/houdini/` pipeline, `rodeo.io.scene`): the user's production scenes
   (scaffolding, tube). Fewer, more realistic.

Per trajectory, per frame, per body (B bodies, S frames):

| array | shape | note |
|---|---|---|
| `p`, `A` | (S,B,3), (S,B,3,3) | ABD state, as in `rodeo.io.export` (the file is readable as a RODEO rollout) |
| `v`, `w` | (S,B,3) | velocity at the frame, before its action: the solver's (RODEO), backward differences (exports) |
| `mass`, `second_moment`, `extents`, `radius` | (B,…) | per-body shape descriptor; rest geometry is stored too |
| `contacts` | (E,3) `[frame, a, b]` | b = −1: ground. Label only, never an input |
| `constraint_active` | (S,K) bool | glue/spring intact; absent for exports, which only report a broken count (`broken`) |
| `action` | (S,B,6) | velocity change of a kick, [Δv, Δω], acting on the transition f → f+1 (zero most frames) |

The full description is the docstring of `jepa_rbd/data/format.py`. Contact labels have one definition for every
source: body pairs closer than RODEO's contact radius (2 mm), found by RODEO's detection on the stored poses
(`jepa_rbd/data/bodies.py`).

Splits by **scene seed**, never by frame, so test scenes are unseen. The user's Houdini scenes (scaffolding, tube,
hard-contact stack/chain/rubble, the 200-piece pile, the glued wall) form a separate split, `houdini`: production
scenes the model never trains on, each with its RODEO and Bullet runs. They are stored at the scene's own frame rate
(mostly 24 fps against the RODEO worlds' 60), which a model or probe has to handle.

## 5. Model (proposed)

- **Encoder:** a graph network or set transformer over bodies (one token per body, from state + shape), with proximity
  edges recomputed per frame. No contact labels as input.
- **Target encoder:** EMA copy of the encoder (stop-gradient), as in I-JEPA / V-JEPA.
- **Predictor:** takes the context latents and the action, predicts the target latents at t+1 (then t+k). Masking variant:
  hide a subset of bodies and predict their latents from the rest.
- **Loss:** L1 or smooth-L1 in latent space; watch variance/covariance for collapse (VICReg-style regulariser only if
  EMA alone collapses).
- **Baselines:** constant velocity; supervised next-state regression with the same encoder; random frozen encoder for
  the probes.

## 6. Probes and metrics

All on frozen latents, held-out scenes:

- next-state decode (linear and 2-layer MLP) → centroid error, `rodeo.metrics.rigidity_drift`, `penetration_depths`
- contact-pair classification (pairs of body latents), glue intact/broken, resting vs moving
- effective rank of the latent over a batch (collapse check)

## 7. Phases, tasks and acceptance criteria

Stop at each phase boundary and report a table plus videos.

### Phase 0: data pipeline

- Generator script: N seeded RODEO scenes per family, with random kicks as actions, exported in the §4 format.
- Loader for Houdini exports into the same format.
- Unit tests: velocities from finite differences match stored ones; contact labels match `rodeo` detection; splits do not
  share seeds.
- *Accept:* a dataset of a few thousand short trajectories on disk, sizes and generation time logged.

### Phase 1: state-based JEPA, one-step

- Encoder, EMA target, predictor, training loop; baselines from §5.
- *Gate (proposed):* the JEPA latent beats both baselines on at least the contact and glue probes on held-out scenes,
  without collapse. If it does not, write it up and stop.

### Phase 2: multi-step and fracture

- k-step latent rollouts, decoded through the Phase 1 probe; scored with RODEO metrics against constant velocity and the
  supervised model.
- Scenes where glue breaks: does the latent "know" before the break?

### Phase 3 (optional): from renders

- Pixel encoder (small ViT, V-JEPA-style tube masking) on RODEO/Houdini renders, aligned with the state latent.
  Only if Phase 1 passes.

## 8. Working rules for Claude Code

- **Never edit RODEO from this repo.** Changes it needs go to the RODEO checkout on a branch, with the user's OK.
- **Every experiment is reproducible:** a config in `configs/`, a thin script in `experiments/`, outputs in
  `results/<YYYY-MM-DD>_<name>/` (`metrics.json` + plots + mp4), and a 3–5 line entry in `EXPERIMENTS.md`.
- **Deterministic seeds.** Log GPU, dataset (families, seeds, counts), model size, steps and wall time with every result.
- **Ask before:** adding heavy dependencies, changing the data format or the success metrics.
- Small commits, no push unless asked. Work goes through branches into `main`.

## 9. Decisions already made

| Decision | Choice |
|---|---|
| Repo (2026-12-21) | Separate repo `jepa-rbd`, private on GitHub (byvfx), next to the RODEO checkout |
| RODEO (2026-12-21) | Dependency, editable install into the same WSL env; nothing copied |
| First input (2026-12-21) | Per-body state tensors; renders only in optional Phase 3 |
| Training source (2026-12-22) | RODEO rollouts only. Bullet runs stay in the `houdini` test split; no Bullet training data for now |
| Phase 1 gate (2026-12-28) | Fails on broken glue on its own test split with v1 and v2 data; written up in `results/2026-12-28_phase1_report/summary.md`. Phase 1 stops; Phase 2 not started |

## 10. Unknowns to verify early

- How many trajectories the probes need before results stop moving.
- Whether EMA alone avoids collapse at this scale.
- Which action encoding (per-body impulse vs scene-level) the predictor handles best.

## 11. References

- I-JEPA (Assran et al., 2023), V-JEPA (Bardes et al., 2024), V-JEPA 2 (2025, action-conditioned).
- https://github.com/AbdelStark/awesome-jepa (reading list, from RODEO's IDEAS.md).
- RODEO: `../rodeo`, its `HANDOFF.md`, `EXPERIMENTS.md` and `rodeo/metrics.py`.
