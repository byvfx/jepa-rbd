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

## 2026-12-22 · Phase 0 · Glue strength sweep (laptop)

- `experiments/phase0_glue_sweep.py` with `configs/phase0_glue_sweep.yaml`: the first 48 glued seeds from 5,000,000
  (outside every split), phase0_data rollout settings with kicks, glue unbreakable; each world records its peak bond
  stress (force and torque), the strength_per_area below which it breaks (unit test: breaks at 0.9× peak, holds at
  1.1×). RODEO `552cfd9` (reported dirty by WSL git, clean from Windows git). 47 complete, 1 left its cell; 102 s per
  world with 4 workers. Output: `results/2026-12-22_phase0_glue_sweep/` (metrics.json, worlds.jsonl, peak_stress.png).
- Peak stress, N/m²: median 2.1e4 (p5 5.1e3, p95 1.5e5); standing slabs median 1.3e4, dropped 2.7e4. RODEO's own
  draw (log-uniform 10^3.5–10^5, infinite in half the worlds) covers that spread: 15 of the 24 finite draws break, an
  expected 28% of glued worlds.
- The timing run's zero breaks were sampling: its 3 glued worlds all drew infinite glue. The strength range needs no
  change. More breaks would come from the unbreakable share (0.25: 42% of glued worlds break) or a larger
  `constraint_fraction` (glued worlds are 0.75 × 0.3 = 22.5% of all), not from the range.

## 2026-12-22 · Phase 0 · Data config v2: more breaking glue

- `configs/phase0_data.yaml` → `data/phase0_v2`: `constraint_fraction` 0.3 → 0.4, `glue_strength` RODEO's own
  range [3.16e3, 1e5] N/m², `glue_unbreakable` 0.5 → 0.25. A count over the split seeds (no solve): train has 885 glued
  worlds of 3,000 (661 with finite glue), val 58 of 200, test 63 of 200. With the sweep's 55.5% break rate for finite
  glue, about 367 / 23 / 28 trajectories should break, against about 190 in train under v1.
- v1's 12 timing trajectories stay in `data/phase0_v1` and are not mixed in. The sweep config pins
  `constraint_fraction` 0.3, so it still reproduces the same seeds.

## 2026-12-24 · Correction to 2026-12-21 (timing run): generation throughput

- The timing run's 72 s per trajectory (about 200 an hour, 17 h for 3,400) was far too optimistic. The v2 run (laptop,
  shard 0/2, 4 workers, stopped after about 18 h) averaged 499 s per trajectory, about 29 an hour: drop 153 s, stack
  321, wall 498, glued 593, springs 607, pile 670. The same seed takes the same time in both runs (train seed 0: 130 s,
  129 s), so the 12 timing seeds were simply small worlds; glued worlds that break also take more Newton iterations
  (seed 2: 9.2 a step against 5.5 with unbreakable glue). GPU use was about 18% with 4 workers, so more workers per
  GPU should help; not measured yet.
- v2 on disk so far: 519 train trajectories from the laptop; 80 of their 157 glued worlds broke; 1 failed (seed 364,
  left its cell).

## 2026-12-25 · Phase 1 · JEPA and supervised baseline on v1 data, probe gate

- Compute machine (RTX 4070 Ti SUPER), `configs/phase1_jepa_v1.yaml`, `data/phase0_v1` (RODEO `42bd960`): 2,993 train
  scenes (359,160 transitions), 200 val. Probes: 400 train, 100 val, 156 test scenes (every 8th frame). 1.64 M trainable parameters, 20k steps, batch 64,
  seed 0. JEPA 546 s, supervised 332 s. Results in `results/2026-12-25_phase1_jepa_v1/`.
- No collapse without VICReg: the JEPA's val effective rank rose from 24 (step 1k) to 61 (step 15k) and held; the
  predictor's output tracks it (58). Final val latent loss 0.0059.
- Probes on test scenes, AUROC: contact JEPA 0.864, supervised 0.855, random 0.812, raw 0.822. Broken glue JEPA 0.774,
  supervised 0.903, random 0.915, raw 0.840. Ground and rest: the JEPA is at or below raw features (ground 0.936 vs
  0.992). The proposed gate (beat random and supervised on contact and glue) fails on glue.
- The random encoder scoring 0.915 on broken glue says the label is readable from simple geometry (bonded pieces
  drifting apart), so this probe tests little on v1; v1 also has few breaks. Next position one frame ahead: constant
  velocity 0.44 mm, supervised head 1.6 mm, JEPA ridge decode 2.9 mm; one frame is too short to separate the models.

## 2026-12-26 · Phase 1 · RODEO's test scenes as a held-out split
- Laptop (RTX 4000 Ada), `configs/rodeo_scenes.yaml`, RODEO `results/` at `02faf7f`: 92 scenes in
  `data/rodeo_scenes/rodeo_scenes/` (glued 49, pile 23, joints 14, stack 3, drop, wall, springs 1 each), 46 glued with
  breaks. Summary in `results/2026-12-26_rodeo_scenes/metrics.json`; converting all 92 takes a few minutes.
- The first pass dropped 16 scenes as duplicates because the check compared only shapes and start poses. Hold/break
  and hard/soft variants start alike but end 0.08–1.8 m apart (e.g. `glass_drop` 22 breaks vs `glass_hold` 0), so the
  check now compares every frame; none of the 92 are duplicates.
- Masses come from density 1000 throughout (wrong for the slab weight and the impact ball). Not probed yet.

## 2026-12-26 · Phase 1 · Probes on RODEO's test scenes, scores by family
- Laptop (RTX 4000 Ada), `configs/phase1_jepa_v1.yaml`, the 2026-12-25 checkpoints, probes fitted on v1 (400 train,
  100 val scenes, every 8th frame) and scored on the 92 scenes in `data/rodeo_scenes/rodeo_scenes` (`--test`). Results
  in `results/2026-12-26_phase1_jepa_v1_rodeo_scenes/`. A rerun on the v1 test split on the laptop
  (`results/2026-12-26_phase1_probes_v1_laptop/`) gives the compute machine's AUROCs and next-position errors exactly.
  Effective rank now uses a random 20k body rows rather than the first 20k (JEPA 71.8 → 73.1 on v1 test).
- RODEO scenes, AUROC: contact JEPA 0.797, supervised 0.794, random 0.769, raw 0.685. Broken glue (61% of bonds
  broken) JEPA 0.769, supervised 0.736, random 0.721, raw 0.896. Ground and rest: the JEPA is lowest (0.857, 0.727).
  The proposed gate passes here by thin margins (contact by 0.003), while the raw features win glue outright.
- Within a family scores are much lower than pooled: v1 test contact pooled 0.864, per family 0.49–0.78 for every
  representation. Pooled AUROC partly rewards telling families apart (stacks touch, drops don't).
- Next position, one frame: everything trails constant velocity (0.81 mm; supervised 3.7, JEPA 6.0), worst on joints
  and springs. Most RODEO families are 1–3 scenes, too few to read alone.

## 2026-12-26 · Phase 1 · Videos: JEPA probes on RODEO's test scenes
- Laptop (RTX 4000 Ada), `configs/phase1_videos_rodeo.yaml`: 92 mp4s (truth beside the JEPA probes' reading, true
  poses in both panels), 1,276 s. Videos stay local (`*.mp4` is gitignored); per-scene scores in
  `results/2026-12-26_phase1_videos_rodeo/metrics.json`. Probes fitted as in `phase1_probes.py` (v1 train/val).
- The v1 val best-F1 cuts do not transfer: contact F1 at that cut is below 0.01 in 66 of 92 scenes (stack20 ranks contacts at
  AUROC 0.95 but every score falls below the cut), and in slab_break the glue cut marks half the bonds broken. The
  videos therefore mark each scene's top k (k = true count); both F1s are logged.
- Per-scene medians (AUROC / F1 top-k): broken glue 0.76 / 0.73, rest 0.75 / 0.82, contact 0.70 / 0.04. Contacts are
  0.2–2% of pairs in glued and pile scenes, so an AUROC of 0.66–0.78 finds almost none; stacks and the wall are better
  (0.93–0.95, F1 0.36–0.57). glass_drop contacts are below chance (0.20).
