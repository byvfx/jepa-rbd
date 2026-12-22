# EXPERIMENTS

Append-only lab log. Each entry: date, machine, what was run (config + script), key numbers, conclusion.
Machines: **laptop** RTX 4000 Ada Generation Laptop GPU (12 GB); **compute** RTX 4070 Ti SUPER (16 GB). Both WSL2
Ubuntu 24.04, RODEO's env `~/envs/nedo`. Record the RODEO commit every dataset was generated with.

---

## 2026-12-21 · Repo created

- Scaffold only: spec (`HANDOFF.md`), env wrappers, empty package. RODEO installed editable into the shared env.
- Next: Phase 0, the data pipeline.

## 2026-12-21 · Phase 0 · Data pipeline and a timing run (laptop)

- `experiments/phase0_generate.py --jobs 4 --limit 4` with `configs/phase0_data.yaml`: 4 seeds per split of seeded RODEO
  worlds (2 s at 120 Hz, stored at 60 fps, 0–3 random kicks), and every Houdini run from RODEO's Phase 4 results. RODEO
  at `0daacfa` with uncommitted work on its `phase4-houdini` branch (solver files untouched). Output:
  `results/2026-12-21_phase0_data/metrics.json`; trajectories in `data/phase0_v1/` (not in git).
- RODEO worlds: 12 of 12 complete (stack, drop, glued, pile; 1–25 bodies). 5–194 s per trajectory per worker, mean
  72 s with 4 workers sharing the GPU, so about 200 trajectories an hour on this laptop. None of the 12 broke glue.
- Packing 8 worlds into one problem was not faster: 30 s per simulated world-second against 33 s alone. Batched Newton
  runs until the slowest world converges (mean 19 iterations a step instead of about 7), and each iteration costs more.
  Profile of one world: about 30 ms per Newton iteration, mostly RODEO's line search (`pair_state` about 4 times an
  iteration) and Hessian assembly, as many small PyTorch launches. Hence one world per problem and parallel workers.
- Houdini split: 66 runs of 12 scenes (RODEO and Bullet; 9–200 bodies, 31–121 frames at 24 fps), about 1 s each to
  convert and label; 33 of them break glue. Contact labels on the hard-contact stack: none at frame 0 (RODEO's start
  gap), the full chain ground–0–1–…–19 once settled.
- Conclusion: the pipeline works for both sources. The full config (3,400 RODEO trajectories) is about 17 h on the
  laptop alone.
