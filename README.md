# JEPA-RBD

An **action-conditioned JEPA world model for rigid bodies and fracture**. Given the current state of a scene and an action
(an impulse, a kick), it predicts the *latent* of the next state rather than the state itself. The question is whether that
latent learns contacts, rest and broken glue without being told, which we can check because the simulator labels
everything.

Training data comes from [RODEO](https://github.com/byvfx/rodeo) (seeded rollouts of stacks, piles, walls and Voronoi
fracture) and from Houdini Bullet exports through RODEO's bridge. RODEO is a dependency: this repo does not copy its code.

> **Status: Phase 0 of 3, nothing trained yet.** Spec in [HANDOFF.md](HANDOFF.md), lab log in [EXPERIMENTS.md](EXPERIMENTS.md).

## Setup

Inside WSL2, with RODEO's env (`~/envs/nedo`) set up and the RODEO checkout next to this one:

```bash
bash tools/wsl/setup_env.sh          # editable installs of rodeo and jepa_rbd into the env
bash tools/wsl/py.sh -m pytest       # smoke test: both packages import
```

Set `RODEO_REPO` if RODEO lives somewhere other than `../rodeo`.

## Layout

| path | what |
|---|---|
| `jepa_rbd/data/` | trajectory datasets: RODEO rollouts and Houdini exports as per-body tensors |
| `jepa_rbd/models/` | encoders, EMA target, action-conditioned predictor, baselines |
| `jepa_rbd/probes/` | probes on frozen latents and their metrics |
| `configs/` | one YAML per experiment |
| `experiments/` | thin scripts that run a config |
| `results/<date>_<name>/` | metrics.json, plots, videos |
| `tools/wsl/` | env and run wrappers |
