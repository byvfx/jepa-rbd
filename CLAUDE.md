# JEPA-RBD: an action-conditioned JEPA world model for rigid bodies and fracture

Read `HANDOFF.md` first: it is the spec (goal, data, model, phases, acceptance criteria).
`EXPERIMENTS.md` is the append-only lab log: read the latest entries before starting work.

The training data and metrics come from RODEO (`../rodeo`, package `rodeo/`). RODEO is a dependency, not part of this repo.

## Working rules (short form of HANDOFF §8)
- Never edit RODEO from here. A change it needs goes to the RODEO checkout on a branch, with the user's OK.
- Every experiment: config in `configs/`, thin script in `experiments/`, outputs in `results/<YYYY-MM-DD>_<name>/`
  (metrics.json + plots + mp4), and a 3–5 line entry in `EXPERIMENTS.md`.
- Unit tests before building on a data transform or a loss.
- Deterministic seeds. Log GPU, dataset (families, seeds, counts), model size, steps and wall time with every result.
- Splits by scene seed, never by frame.
- Stop at phase boundaries and at the Phase 1 gate; report a table + videos.
- Ask before heavy deps, changing the data format, or changing success metrics.
- Small commits, no push unless asked. Work goes through branches into `main`.

## Environment
- Runs in WSL2 Ubuntu 24.04, in RODEO's conda env at `~/envs/nedo`. One-time setup:
  `wsl -d Ubuntu -- bash /mnt/c/jepa-rbd/tools/wsl/setup_env.sh` (editable installs of RODEO and this repo).
- Run scripts through the wrapper: `wsl -d Ubuntu -- bash /mnt/c/jepa-rbd/tools/wsl/py.sh experiments/<script>.py`
- `RODEO_REPO` defaults to the `rodeo` checkout next to this one.
- GPUs: laptop RTX 4000 Ada (12 GB), compute machine RTX 4070 Ti SUPER (16 GB). Say which machine a number comes from.

## Documentation
- A change that alters a result or how something is used updates `README.md` in the same commit. `EXPERIMENTS.md` is
  append-only: a wrong entry gets a dated correction.
- A before/after claim needs both runs on the same data and machine, from a config in `configs/`.
