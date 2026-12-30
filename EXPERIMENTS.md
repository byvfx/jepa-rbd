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

## 2026-12-28 · Phase 0 · v2 dataset complete
- Compute machine (RTX 4070 Ti SUPER, i9-14900K) for most of it, plus 519 train trajectories from the laptop (RTX 4000
  Ada), `configs/phase0_data.yaml`, RODEO `552cfd9` (`../rodeo-jepa` on compute). 3,392 of 3,400 trajectories: train
  2,992, val 200, test 200; 565 MB. Summary in `results/2026-12-28_phase0_data/metrics.json`.
- Breaks: 431 train, 23 val, 28 test trajectories (the 2026-12-22 count predicted about 367 / 23 / 28; v1 had about 190
  in train). 1,168 train trajectories have constraints. The 8 failures are all `glued_stand` seeds whose pieces left the
  solver's cell (steps 104–238); they are left out.
- Generation ran Dec 25–28: 8 workers on compute (about 50 trajectories an hour together), then the missing seeds with
  one worker (about 100 an hour alone). One worker crashed 8 times: a CUDA illegal memory access once, then Triton
  failing to compile RODEO's `query_contacts` kernel in a different compiler pass each time; no seed failed twice. A
  restart loop (`--jobs 1`, rerun until a clean exit) finished it. The probe run below also died there with heap
  corruption (`malloc_consolidate(): invalid chunk size`). Random failures in compilers and allocators on a 14900K
  fit Raptor Lake instability; not confirmed.

## 2026-12-28 · Phase 1 · JEPA and supervised baseline on v2, probe gate
- Compute machine (RTX 4070 Ti SUPER), `configs/phase1_jepa.yaml`, `data/phase0_v2`: 2,992 train scenes (359,040
  transitions), 200 val. Same model and training as v1: 1.64 M parameters, 20k steps, batch 64, seed 0. JEPA 548 s,
  supervised 332 s. Probes: 400 train, 100 val scenes (every 8th frame), scored on the 200 v2 test scenes
  (`results/2026-12-28_phase1_jepa/`) and on RODEO's 92 scenes (`results/2026-12-28_phase1_jepa_rodeo_scenes_laptop/`).
- The v2 test probes, rerun on the laptop with the same checkpoints and data (`results/2026-12-28_phase1_jepa_laptop/`),
  give an identical `probes.md`, so the compute machine's crashes did not change these numbers. The RODEO-scene probe
  crashed on compute and was run on the laptop only.
- No collapse: JEPA effective rank 73.3 on v2 test (supervised 53.3, random 39.2).
- v2 test, AUROC: contact JEPA 0.830, supervised 0.824, random 0.791, raw 0.799. Broken glue JEPA 0.713, supervised
  0.803, random 0.794, raw 0.813: the JEPA is last, and lower than on v1 (0.774). The proposed gate fails again on glue.
  Ground and rest: JEPA 0.915 and 0.862, below supervised (0.989, 0.898).
- RODEO scenes, AUROC: contact JEPA 0.825, supervised 0.792, random 0.785, raw 0.692. Broken glue JEPA 0.890,
  supervised 0.733, random 0.805, raw 0.891. The gate passes here, with the JEPA level with the raw features on glue.
  So the JEPA reads glue state better on unseen RODEO scenes than on its own test split; I have no explanation yet.
- Per family the contact scores are low for everyone: v2 test 0.49–0.78, except supervised on springs (0.94). Next
  position, one frame: constant velocity 0.50 mm, supervised 1.74, JEPA 3.54 (RODEO scenes 0.81 / 3.60 / 6.28).

## 2026-12-28 · Phase 1 · Videos: v2 JEPA probes on RODEO's test scenes
- Laptop (RTX 4000 Ada), `configs/phase1_videos_rodeo_v2.yaml` (v2 checkpoint, probes fitted on v2 train/val): 92 mp4s,
  1,301 s, local only. Per-scene scores in `results/2026-12-28_phase1_videos_rodeo_v2/metrics.json`; its `f1_v1_cut`
  is now the v2 val best-F1 cut.
- Per-scene medians (AUROC / F1 top-k), v1 model in brackets: broken glue 0.76 / 0.64 (0.76 / 0.73), rest 0.77 / 0.82
  (0.75 / 0.82), contact 0.72 / 0.01 (0.70 / 0.04). Pooled glue AUROC is 0.890 but the per-scene median 0.76: pooling
  rewards ranking whole scenes, not bonds within one.
- Worst scenes: contact glass_drop 0.15, wall_hold 0.30, chain_hard 0.35; glue slab_break_s8 0.36, glass_drop 0.48;
  rest cone_motor 0.36, cone_free 0.44. Below chance: contact 5 of 87 scenes, glue 2 of 46, rest 5 of 90. Best: wall
  breaks for glue (0.88–0.91), stacks and beams for contact (0.94–0.99).

## 2026-12-28 · Phase 1 · Closed: gate fails, written up, stopped
- The owner's call after the v2 run: write it up and stop. Report in `results/2026-12-28_phase1_report/summary.md`
  (gate table over v1/v2 and both test sets, failures, open questions); decision added to HANDOFF §9.
- Verdict: no collapse and first on contacts by 0.003–0.033, but last on broken glue on its own test split (v1 0.774,
  v2 0.713), last on ground contact, and behind constant velocity on next position. One seed per model; the Houdini split
  was never probed; Phase 2 not started.

## 2026-12-28 · Phase 1 · Gate check: three seeds, scene-level error bars, glue references
- Laptop (RTX 4000 Ada), `configs/phase1_gate_check.yaml`, `data/phase0_v2`. Seeds 1 and 2 trained on the laptop with
  `phase1_train.py --seed N` (same config: 2,992 train scenes, 1.64 M parameters, 20k steps; JEPA 752 and 728 s, supervised
  469 and 470 s); seed 0 is the compute machine's. Scoring 356 s for the encoders. Seed 0 reproduces the published AUROCs.
  Tables in `results/2026-12-28_phase1_gate_check/probes.md`. The pass/fail rule was fixed in the config before scoring.
- Own test split, JEPA − baseline, mean of 3 seeds [95%, whole scenes resampled]: contact +0.044 [+0.021, +0.070]
  against random, +0.018 [−0.006, +0.041] against supervised; broken glue −0.034 [−0.078, +0.010] against random, −0.094
  [−0.159, −0.025] against supervised. **The gate fails**, on glue against the supervised model; the JEPA's best seed
  (0.764) is below the supervised model's worst (0.803). "Last on glue" is not established against the random encoder.
- With seed 0 alone the verdicts on glue were the other way round (worse than random, undecided against supervised), so
  one seed was not enough to say which baseline beats it.
- Glue label: the bond's opening from its rest layout scores 0.984, so geometry holds the label, but no model sees that
  layout. A small network on one frame's raw inputs scores 0.784, near every representation (0.74–0.83). Only 28 of
  the 63 glued test scenes break.
- RODEO's scenes: the gate passes on all four, but within a scene the glue lead is gone (+0.020 [−0.002, +0.042] random,
  +0.007 [−0.016, +0.031] supervised) and raw features are better (−0.045). Many of these scenes are variants of each
  other (`slab_break_s*`), so their intervals are too narrow.

## 2026-12-28 · Corrections from the audit (`docs/audit_2026-12-28/audit.md`)
- **v1's RODEO commit** (2026-12-25 entry): all 3,349 v1 trajectories record `ee0116f`, not `42bd960` (an ancestor of
  it). Between `ee0116f` and v2's `552cfd9`, three files under `rodeo/` change (`constraints/field_keys.py`,
  `constraints/switch.py`, `solvers/problem.py`).
- **v1's breaking scenes** (2026-12-22 and 2026-12-28 entries, "about 190 in train"): the data has 230 train, 11 val
  and 9 test trajectories with breaks. v2's 431 is 1.9 times v1's train count, not "more than twice".
- **v1's test split has 156 of 200 scenes, never explained:** seeds 2000025, 2000029, … 2000197 (every fourth) are
  missing because worker 1 of 4 stopped after seed 2000021; they were never tried. 31 of the 156 are glued and 9 break,
  so the v1 broken-glue scores (2026-12-25) rest on 9 breaking test scenes.
- **The full v1 dataset had no entry or summary.** Compute machine (RTX 4070 Ti SUPER), report files end 2026-12-24.
  Its config is back as `configs/phase0_data_v1.yaml` (from commit `3c3043d`), and `--summarize` on the laptop copy gives
  `results/2026-12-28_phase0_data_v1/metrics.json`: train 2,993 of 3,000 (7 left their cell), val 200, test 156; 558 MB.
  The summary now also lists the RODEO commits the trajectories themselves record (`rodeo_commits`).
- **Timing run** (2026-12-21 entry): its files and `metrics.json` record RODEO `afb8607 (dirty)`, not `0daacfa`.
- **v2's laptop share:** the 519 laptop trajectories record `552cfd9 (dirty)`; the dirt is line endings in
  `third_party/nedo` as WSL git sees them (2026-12-22 sweep entry), and the files are byte-identical in the merged v2.
- **Gate check** (2026-12-28 entry, "rule fixed in the config before scoring"): the config and its results are in one
  commit (`ec25ef9`), so git cannot show the order.
- Stale text fixed: `rollouts.py` and `format.py` docstrings, the `phase1_jepa_v1.yaml` header, the README's data
  paragraph (v2 has no `houdini/` folder; the 66 Houdini runs are in `data/phase0_v1_laptop_smoke/houdini`).

## 2026-12-28 · Phase 1 · Audit: pair readouts, per-scene averaging, depth, copy baselines
- Laptop (RTX 4000 Ada), `configs/phase1_audit.yaml`, `experiments/phase1_audit.py`: the gate check's checkpoints (3 seeds
  a model, 1.64 M parameters, 20k steps), probes fitted on `data/phase0_v2` (400 train, 100 val scenes), both test sets,
  10,000 scene resamples. 4,043 s, inflated: another session's RODEO jobs shared the GPU. torch 2.14.1+cu126. Results in
  `results/2026-12-28_phase1_audit/` (`probes.md`, `metrics.json`, `readouts.png`). The eight claims and their rule were
  committed before the run (`75c0119`); they come from the audit's scratch run, so this confirms it with intervals
  rather than testing blind. The gate's readout gives the gate check's per-seed AUROCs again (largest difference 3e-8).
  **All eight claims hold. The gate and its metric are unchanged, and it still fails.**
- **The gate's pair readout `[z_i + z_j, z_i ⊙ z_j]` hides most of the pair signal.** Adding `|z_i − z_j|`, own test
  split, pooled AUROC, mean of seeds: contact raw 0.799 → 0.962, random 0.791 → 0.906, JEPA 0.835 → 0.889, supervised
  0.817 → 0.897; broken glue raw 0.813 → 0.940, random 0.771 → 0.830, JEPA 0.737 → 0.788, supervised 0.831 → 0.862.
  The JEPA gains least on contacts (+0.054 against +0.080 to +0.162).
- **With that readout the JEPA is not first on anything.** Contact: −0.017 [−0.030, −0.005] against the random encoder
  (worse), −0.009 [−0.024, +0.005] against supervised (undecided). Broken glue: −0.073 [−0.137, −0.014] against
  supervised (worse), −0.042 [−0.092, +0.012] against random (undecided). The raw inputs beat every encoder on both
  labels (contact by 0.056–0.073, glue by 0.078–0.151, all intervals above zero): no encoder adds to its own inputs here.
- **The contact lead was also the pooling.** One vote a scene, with the gate's own readout, the JEPA is 0.053 [0.020,
  0.086] below the supervised model on contacts (0.642 against 0.695).
- **RODEO's 92 scenes, not seen before the run:** with the wider readout the JEPA's contact lead is gone (−0.002 against
  random, +0.016 against supervised, both undecided). On glue it stays ahead pooled (+0.016 [+0.004, +0.027] random,
  +0.028 [+0.015, +0.040] supervised) but is behind with one vote a scene (−0.039, −0.034, both worse), and the raw
  inputs beat it (+0.059 pooled). The supervised model's 0.757 on glue there was the readout: 0.891 with the difference.
- **Depth.** Ground contact reads at 0.986 from the JEPA's body embedding and 0.923 from its final latent (+0.064
  [+0.050, +0.080]; RODEO's scenes 0.971 → 0.835). The supervised model keeps it (0.989 → 0.988). The online encoder
  reads the same as the EMA target (within 0.003 everywhere), so that choice does not decide the gate.
- **One-step training is close to doing nothing** (v2 val, 200 scenes, 24,000 transitions, intervals over scenes).
  Repeating the current target latent explains 98.0–98.3% of the target's variance. The predictor's error is 0.953–0.962
  of that repeat's (it removes 4–5%): better on moving bodies (0.86–0.87) and worse than repeating on the 80% that are
  slow (1.20–1.22). Zeroing the action costs 0.2% overall, 12–15% on the 302 kicked bodies (0.12% of tokens). The
  supervised model's loss is 0.73 of predicting no change, and 94% of that loss is angular velocity.
- Conclusion: the Phase 1 verdict stands and is broader than reported. Withdrawn: "first on contacts" (2026-12-28
  closing entry and the report) and "the glue label is hardly in one frame" (gate check): a linear probe on one frame's
  raw inputs reads broken glue at 0.940 once it can see a difference. The one-frame network reference (0.784) was a weak
  reader, not a limit. The result is for one configuration: one-step prediction, dim 128, 20k steps, no search.

## 2026-12-29 · Phase 1 · Open questions: the Houdini split, before the break, probe data
- Laptop (RTX 4000 Ada), `configs/phase1_open_questions.yaml`, `experiments/phase1_open_questions.py`: the gate check's
  checkpoints (3 seeds a model, 1.64 M parameters, 20k steps), no training. Probes fitted on `data/phase0_v2` (50 to 800
  train scenes, 100 val), scored on the own test split (200 scenes) and on the 66 Houdini runs of 12 scenes in
  `data/phase0_v1_laptop_smoke/houdini` (21 RODEO runs, 45 Bullet, 24 fps). 10,000 scene resamples, 4,505 s, torch
  2.14.1+cu126. Results in `results/2026-12-29_phase1_open_questions/` (`probes.md`, `metrics.json`, `probe_sizes.png`).
  The three questions and how they are read were committed before the run (`c5855df`), and none of it was run in scratch
  first. At 400 probe scenes the audit's per-seed AUROCs come out again exactly. **The gate and its metric are
  unchanged, and it still fails.**
- **A. The Houdini split (no pass or fail was set: 12 scenes, 30 of the 66 runs are one glued wall).** Contact, pooled
  over all runs (2.24 M body pairs, 1.0% in contact). With the gate's readout the JEPA reads 0.730 and the other three
  are at chance (raw 0.481, random 0.463, supervised 0.457): +0.249 [+0.078, +0.326], +0.267 [+0.154, +0.311] and
  +0.273 [+0.151, +0.310], all better. With `|z_i − z_j|` added: raw 0.890, JEPA 0.860, random 0.811, supervised 0.735;
  the JEPA is better than the random encoder (+0.049 [+0.013, +0.089]) and the supervised model (+0.126 [+0.084,
  +0.209]) and undecided against raw (−0.030 [−0.159, +0.024]). The same holds in RODEO's runs and in Bullet's. It is
  the one comparison so far where the JEPA leads both baselines under both readouts. It does not survive one vote a run
  with the wider readout: raw 0.947, random 0.763, JEPA 0.739, supervised 0.734 (JEPA − raw −0.207 worse, the other two
  undecided). Ground contact: raw 0.979, supervised 0.951, random 0.898, JEPA 0.897 (0.055 below supervised, 0.082 below
  raw; with one vote a run below all three). Rest transfers for nothing: 0.57 to 0.66 pooled, where the raw inputs read
  0.805 on the own test split. Broken glue cannot be scored: these files hold a broken count per frame, not per bond.
- **B. Does the latent know before the break? Not shown, at 1, 4 and 16 frames.** Own test split, 63 glued scenes (28
  with a break), 180,715 intact bond-frames of which 721 / 2,492 / 6,486 break within 1 / 4 / 16 frames. Wider readout,
  pooled: raw 0.882 to 0.889, random 0.911 to 0.918, JEPA 0.905 to 0.919, supervised 0.928 to 0.931. Every JEPA
  comparison is undecided pooled. With one vote a scene the JEPA is worse than the supervised model at every horizon
  (−0.050, −0.027, −0.038) and than the random encoder at 16 frames (−0.042). The predictor's output reads the same as
  the latent (within 0.004), and adding the action to the raw inputs adds 0.001. A coming break reads at about 0.9 from
  one frame for everything, the random encoder included, so with 28 breaking scenes this probe separates no model.
- **C. Probe data: by the rule the order at 400 scenes does not hold at 800. Three verdicts cross "undecided"; none
  changes sign.** Contact with the wider readout, JEPA − random: −0.017 worse → −0.010 [−0.023, +0.000] undecided. Glue
  with the gate's readout, JEPA − raw: −0.077 worse → −0.055 undecided. Glue with the wider readout, JEPA − random:
  −0.042 undecided → −0.068 [−0.126, −0.020] worse. What does not move: with the gate's readout the JEPA beats the
  random encoder on contact at every size (+0.033 to +0.049) and is undecided against the supervised model at every
  size (+0.024 [−0.001, +0.046] at 800); on glue it is worse than the supervised model from 200 scenes up under both
  readouts; with the wider readout it is worse than raw on both labels at 400 and 800. The JEPA's contact score with the
  wider readout gains most from probe data (0.829 at 50 scenes → 0.904 at 800; random 0.877 → 0.914, supervised 0.878 →
  0.904). Glue probes are unstable below 400 scenes: raw with the wider readout is 0.823 at 200 and 0.940 at 400.
- Conclusion. One statement of the 2026-12-28 audit entry is weaker than written: "worse than the random encoder on
  contacts with the wider readout" holds at 400 probe scenes and is undecided at 800. The gate fails at every probe
  size. In the JEPA's favour, and new: contacts on the Houdini runs, pooled. Limits: 12 Houdini scenes at 24 fps
  against training data at 60; intervals cover test scenes, not seeds or the probe scenes; "before the break" was probed
  on single frames, not with rollouts.

## 2026-12-29 · Phase 1 · Prediction horizon: training at 1, 4 and 16 frames ahead
- Laptop (RTX 4000 Ada), `configs/phase1_horizon.yaml`, `experiments/phase1_horizon.py --jobs 3`: JEPA and supervised
  model at horizons 1, 4 and 16 (17, 67, 267 ms), seeds 0 to 2, otherwise `configs/phase1_jepa.yaml` (`data/phase0_v2`,
  1.64 M parameters, 20k steps, batch 64). 14 new trainings; horizon 1 seeds 1 and 2 are the gate check's, seed 0 was
  retrained here because the gate check's came from the compute machine. About 2 h 10 min in all; a run's own wall time
  (693 to 2,314 s) is inflated by three sharing the GPU. torch 2.14.1+cu126. Results in
  `results/2026-12-29_phase1_horizon/` (`probes.md`, `metrics.json`, `horizon.png`). The rule was committed before any
  horizon-4 or horizon-16 model was trained (`3452896`). Raw, random and horizon 1 seeds 1 and 2 give the audit's
  per-seed AUROCs again exactly; seed 0 agrees between the two machines within 0.002.
- **By the rule the verdict does not change: no horizon passes the gate.** Horizon 1 fails, horizon 4 is undecided and
  fails against the supervised model of its own horizon, horizon 16 is undecided on both. No seed collapses (lowest
  target rank on val 20.7, limit 10). Gate metric, own test split:

  | JEPA − | horizon 1 | horizon 4 | horizon 16 |
  |---|---|---|---|
  | contact: random | +0.044 [+0.021, +0.071] better | +0.052 [+0.026, +0.081] better | +0.068 [+0.041, +0.099] better |
  | contact: supervised, one step | +0.018 [−0.005, +0.041] undecided | +0.026 [+0.000, +0.051] better | +0.042 [+0.018, +0.067] better |
  | contact: supervised, same horizon | as above | +0.019 [−0.001, +0.038] undecided | +0.064 [+0.039, +0.091] better |
  | glue: random | −0.033 [−0.078, +0.011] undecided | −0.008 [−0.076, +0.052] undecided | +0.030 [−0.028, +0.085] undecided |
  | glue: supervised, one step | −0.094 [−0.158, −0.025] worse | −0.068 [−0.135, +0.006] undecided | −0.030 [−0.085, +0.024] undecided |
  | glue: supervised, same horizon | as above | −0.056 [−0.110, −0.006] worse | −0.002 [−0.045, +0.035] undecided |

- **16 frames helps the JEPA with the gate's readout (R4), on both labels**: contact 0.835 → 0.859 (+0.024 [+0.010,
  +0.037]), glue 0.737 → 0.801 (+0.064 [+0.008, +0.122]). Both gains are better than the supervised model's (+0.046,
  +0.091 [+0.001, +0.169]), in part because that model gets worse on contact (−0.022 [−0.039, −0.007]). 4 frames: undecided.
- **It does not hold everywhere.** With `|z_i − z_j|` added neither gain is decided (+0.006, +0.026), the raw inputs stay
  ahead (contact 0.962 against 0.895, glue 0.940 against 0.815), and on glue the JEPA is still worse than the one-step
  supervised model (−0.047 [−0.087, −0.012]). With one vote a scene the contact gain holds (+0.062 [+0.041, +0.082]) and
  the glue gain does not (+0.009, undecided). The glue seeds are 0.751, 0.825, 0.827, and the intervals do not cover seeds.
- **RODEO's scenes (decides nothing).** Contact at horizon 16: the JEPA is better than the random encoder and the
  one-step and 16-frame supervised models under both readouts, pooled and with one vote a scene; at horizon 1 it was undecided with the wider
  readout. Raw is still ahead there (0.978 against 0.889). Glue gains nothing pooled (−0.007 under both readouts), and
  with the wider readout and one vote a scene the JEPA is worse than random (−0.044) and one-step supervised (−0.040).
- **Ground and rest, own split.** Ground 0.923 → 0.938, still below everything else (raw and one-step supervised 0.988,
  random 0.977). Rest 0.847 → 0.862, while the supervised model goes 0.890 → 0.936.
- **The task is less of a copy.** Repeating the current latent explains 98%, 94% and 86–87% of the target's variance at 1,
  4 and 16 frames; the predictor's error is 0.95–0.96, 0.82–0.84 and 0.76–0.77 of the repeat's. On slow bodies it stops
  being worse than repeating (1.20–1.22 → 0.98–1.03) but does not beat it.
- Conclusion: the longer horizon moves the JEPA the right way and closes most of the glue gap to the supervised model,
  but does not show a lead on glue, so the Phase 1 gate remains unpassed. Limits: 63 glued test scenes give intervals
  about 0.1 wide; this test split has been used many times; horizons above 16 were not tried.

## 2026-12-29 · Phase 1 · Replication bundle: the eight committed tables again from a clean clone
- Laptop (RTX 4000 Ada), `configs/replicate.yaml`, `experiments/replicate.py tables` in a clean clone at `1c0c188` with the
  four archives unpacked (6,939 files, all checksums right), no RODEO, torch 2.14.1+cu126, numpy 2.5.3, scipy 1.18.1. No
  training. Datasets and models are the committed tables' own (v2, v1, RODEO's 92 scenes, 66 Houdini runs; 22 checkpoints).
- **All eight tables match**: 15,494 numbers, largest difference 8e-16 (allowed 0.001), every verdict the same. The gate
  still fails and no horizon passes it. Table by table in `REPLICATE.md`.
- One failure on the way: a `horizon` scoring job (supervised, horizon 4, seed 1) stopped with `CUDA error: unknown error`
  while three such jobs, `open_questions` and Houdini shared a nearly full GPU. The cause is not proven. Run again alone it
  took 54 s, and the whole table from the start matched as well.
- Minutes with the GPU to itself: `gate_check` 7, `horizon` 12, `probes_v2` 2, `probes_v2_rodeo` 2. Sharing it, `audit` took
  153 and `open_questions` 294, against 67 and 75 in the original runs.
- Limits: the same laptop as the committed tables, so this shows the bundle is complete and repeatable, not that other
  hardware agrees. Training from scratch was only smoke-tested, and the pinned install only as a pip dry run.
