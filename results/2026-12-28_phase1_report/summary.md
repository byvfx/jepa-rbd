# Phase 1 report: the gate fails on broken glue; Phase 1 stops here

2026-12-28. Phase 1 asked whether an action-conditioned JEPA, trained on RODEO rollouts, learns a latent that a linear
probe can read contacts and broken glue from better than two baselines: a randomly initialised encoder of the same
size, and a supervised next-state model with the same encoder (HANDOFF §1, §7). **It does not.** On contacts it leads,
by thin margins. On broken glue it is last on its own test split, with both datasets. The owner decided to write it up
and stop (HANDOFF §9). A later check with three seeds and error bars is at the end: the failure on glue holds against the
supervised model, not against the random encoder.

Everything below is from configs in `configs/` and results under `results/`; the run-by-run log is `EXPERIMENTS.md`.
Losing rows and bad scenes are kept on purpose.

## What was built

- **Data:** seeded RODEO worlds (stacks, piles, walls, drops, spring rigs, glued slabs that break), 2 s at 60 fps with
  random kicks. v1: 2,993 train / 200 val / 156 test scenes. v2 (more breaking glue): 2,992 / 200 / 200, with 431
  breaking train worlds against 230 in v1. Splits by scene seed. A second held-out set: 92 of RODEO's own
  test scenes (glued 49, pile 23, joints 14, stack 3, drop, wall, springs 1 each), with RODEO's real per-step glue state.
- **Model:** per-body tokens (pose, velocity, ground clearance, shape) with pair features as attention bias; an EMA
  target encoder; a predictor that maps current latents and the kick to the next frame's target latents. 1.64 M
  parameters, 20k steps, batch 64, seed 0, about 9 minutes on an RTX 4070 Ti SUPER. The supervised baseline is the
  same encoder regressing the next state (about 5.5 minutes).
- **Probes:** logistic regression on frozen latents (class-balanced, L2 chosen on val), fitted on 400 train scenes and
  scored on held-out scenes; pairs use [z_i + z_j, z_i ⊙ z_j]. Next position one frame ahead by a ridge decode.

## The gate

Proposed gate: the JEPA beats the random encoder and the supervised model on the contact and the broken-glue probes on
held-out scenes, without collapse. AUROC (0.5 is chance), JEPA in bold, the best in each column marked ▲.

| test set | model data | raw | random | **JEPA** | supervised | gate |
|---|---|---|---|---|---|---|
| contact, own test split | v1 | 0.822 | 0.812 | **0.864** ▲ | 0.855 | pass (+0.009) |
| contact, own test split | v2 | 0.799 | 0.791 | **0.830** ▲ | 0.824 | pass (+0.006) |
| broken glue, own test split | v1 | 0.840 | 0.915 ▲ | **0.774** | 0.903 | **fail** (last) |
| broken glue, own test split | v2 | 0.813 ▲ | 0.794 | **0.713** | 0.803 | **fail** (last) |
| contact, RODEO's 92 scenes | v1 | 0.685 | 0.769 | **0.797** ▲ | 0.794 | pass (+0.003) |
| contact, RODEO's 92 scenes | v2 | 0.692 | 0.785 | **0.825** ▲ | 0.792 | pass |
| broken glue, RODEO's 92 scenes | v1 | 0.896 ▲ | 0.721 | **0.769** | 0.736 | pass, raw wins |
| broken glue, RODEO's 92 scenes | v2 | 0.891 ▲ | 0.805 | **0.890** | 0.733 | pass, raw ties |

Collapse: none. The JEPA's effective rank is the highest of the four in every run (66–73, against 51–59 for the
supervised model and 39–41 for the random encoder), without a VICReg term.

## Where it fails

1. **Broken glue on its own test split, twice.** 1.9 times the breaking scenes (v2) made it worse, 0.774 → 0.713,
   while the supervised model and the raw features stayed near 0.80–0.90. On v1 the *random* encoder scored 0.915,
   which says the label is readable from simple geometry (bonded pieces drifting apart); the JEPA's latent hides it.
2. **Contacts: leads, but by little and not within scenes.** The JEPA's margin over the supervised model is 0.003–0.033.
   There is one training seed per model, so no error bars; margins this small may not survive a second seed. Within a
   family, every representation scores 0.49–0.78 on contacts (v2 test, except supervised on springs, 0.94): pooled
   AUROC partly rewards telling families apart (stacks touch, drops don't). In the videos the probe finds almost no
   true contacts: median per-scene F1 0.01 at the true count (v2 model), because contacts are 0.2–2% of pairs.
3. **Ground contact and rest.** The JEPA is last on ground contact in every run: 0.857–0.936 against 0.98–0.99 for raw
   features and the supervised model. On rest it is below the random encoder and the supervised model in every run
   (0.727–0.872 against 0.80–0.90), above only the raw features on the two test splits.
4. **Next position one frame ahead: everything loses to "keep the same velocity".**

   | test set | constant velocity | supervised | JEPA (predicted latent, decoded) |
   |---|---|---|---|
   | v1 test | 0.44 mm | 1.60 mm | 2.94 mm |
   | v2 test | 0.50 mm | 1.74 mm | 3.54 mm |
   | RODEO scenes (v2 model) | 0.81 mm | 3.60 mm | 6.28 mm |

   Worst on joints and springs (RODEO scenes: 9.3 and 14.0 mm). One frame is short, but nothing here suggests the
   latent carries motion better than the solver's own last velocity.
5. **Scores do not transfer as yes/no.** A cut chosen on val does not carry to RODEO's scenes (contact F1 below 0.01
   in 66 of 92 scenes with the v1 model), so the videos mark each scene's top k instead.
6. **Bad scenes (v2 model, per-scene AUROC):** contact glass_drop 0.15, wall_hold 0.30, chain_hard 0.35; broken glue
   slab_break_s8 0.36, glass_drop 0.48; rest cone_motor 0.36, cone_free 0.44. Below chance in 5 of 87 scenes for
   contact, 2 of 46 for glue, 5 of 90 for rest.

## What it got right

- No collapse, and the richest latent of the four by effective rank.
- First on contacts in all four comparisons.
- Broken glue on RODEO's scenes with the v2 model: 0.890, far above the supervised model (0.733) and the random
  encoder (0.805), level with the raw features. The per-scene median is lower (0.76): the pooled number partly ranks
  whole scenes. Best scenes are the wall breaks (0.88–0.91).

## Open questions, not followed up

- **Why glue reads well on RODEO's scenes but badly on its own test split.** The two label sources differ (generated
  v2 worlds against RODEO's recorded per-step glue state), and RODEO's glued scenes break far more often (61% of bonds
  broken against 27%). Not checked.
- **Seed variance.** One seed per model; the contact margins are within what a second seed could undo.
- **The Houdini split** (the owner's production scenes, RODEO and Bullet runs) was never probed.
- **Phase 2** (k-step rollouts, "does the latent know before the break?") was not started.

## Caveats on the numbers

- Two machines. Training and the v2 test probes ran on the compute machine (RTX 4070 Ti SUPER, i9-14900K), RODEO-scene
  probes and videos on the laptop (RTX 4000 Ada). The compute machine crashed 9 times in this work (Triton compile
  failures, a CUDA illegal memory access, heap corruption), consistent with CPU instability. The v2 test probes rerun
  on the laptop with the same checkpoints give an identical table, so the reported numbers stand.
- RODEO's scenes use density 1000 for every piece, so the slab and impact-ball masses are wrong.
- 8 of 3,000 v2 train seeds failed (glued stands whose pieces left the solver's cell) and are left out.

## Where everything is

| what | where |
|---|---|
| v1 gate table | `results/2026-12-25_phase1_jepa_v1/probes.md` |
| v1 on RODEO's scenes | `results/2026-12-26_phase1_jepa_v1_rodeo_scenes/probes.md` |
| v2 gate table (compute; laptop rerun identical) | `results/2026-12-28_phase1_jepa/probes.md`, `results/2026-12-28_phase1_jepa_laptop/` |
| v2 on RODEO's scenes | `results/2026-12-28_phase1_jepa_rodeo_scenes_laptop/probes.md` |
| per-scene video scores | `results/2026-12-26_phase1_videos_rodeo/metrics.json`, `results/2026-12-28_phase1_videos_rodeo_v2/metrics.json` |
| videos (laptop only, gitignored) | the same folders, one mp4 per scene |
| datasets | v2 summary `results/2026-12-28_phase0_data/metrics.json`; v1 summary `results/2026-12-28_phase0_data_v1/metrics.json`; data gitignored |
| checkpoints (gitignored) | `checkpoints/2026-12-25_phase1_jepa_v1_*.pt`, `checkpoints/2026-12-28_phase1_jepa_*.pt` |

## Addition, 2026-12-28: is the result solid?

Checked after the report was closed: training seeds 1 and 2 for both models, 95% intervals from resampling whole test
scenes, and two references for the broken-glue label. The rule was fixed before scoring: "better" or "worse" only if the
whole interval is on that side of zero. Config `configs/phase1_gate_check.yaml`, tables (all probes, both test sets) in
`results/2026-12-28_phase1_gate_check/probes.md`. **The gate still fails on its own test split; Phase 1 stays stopped.**

| JEPA minus baseline, AUROC, mean of 3 seeds | own test split | RODEO's 92 scenes |
|---|---|---|
| contact, against random | +0.044 [+0.021, +0.070] better | +0.050 [+0.044, +0.086] better |
| contact, against supervised | +0.018 [−0.006, +0.041] undecided | +0.042 [+0.033, +0.080] better |
| broken glue, against random | −0.034 [−0.078, +0.010] undecided | +0.056 [+0.036, +0.076] better |
| broken glue, against supervised | **−0.094 [−0.159, −0.025] worse** | +0.140 [+0.097, +0.182] better |

What this changes in the report above:

- **Broken glue: the failure holds, for a narrower reason.** The supervised model is better in every seed (0.803, 0.854,
  0.837 against 0.713, 0.732, 0.764). "Last" does not hold up: against the random encoder it is undecided.
- **Contacts: the lead over the random encoder is real; over the supervised model it is not shown.** The JEPA is ahead in
  all three seeds, but the interval includes zero.
- **Ground contact and rest stay below the random encoder and the supervised model** on both test sets, with intervals
  clear of zero.
- **The glue label is in the geometry, but hardly in one frame.** How far a bond has opened from its rest layout scores
  0.984; the models never see that layout. A small network trained on one frame's raw inputs scores 0.784 (a larger one
  might read more). Broken bonds open by less than 10 mm score near chance for every representation (0.52–0.65).
- **The pass on RODEO's scenes is mostly about scenes, not bonds.** Comparing bonds only within a scene, the JEPA's glue
  lead is +0.020 [−0.002, +0.042] over random and +0.007 [−0.016, +0.031] over supervised, and the raw features beat it
  (−0.045 [−0.064, −0.028]).

Limits: three seeds, and the intervals cover the choice of test scenes, not the seed or the 400 probe-training scenes. Only 28
own test scenes have breaks. Many of RODEO's glued scenes are variants of each other, so the intervals there are too narrow.
Seed 0 was trained on the compute machine, seeds 1 and 2 on the laptop. The Houdini split is still not probed.

## Corrections, 2026-12-28 (audit)

From `docs/audit_2026-12-28/audit.md`; the log entry is `EXPERIMENTS.md`, "Corrections from the audit". Changed in the
text above:

- v1 has 230 breaking train worlds, not "about 190", so v2 has 1.9 times as many, not "more than twice".
- The baselines' range on rest is 0.80–0.90, not 0.82–0.90 (supervised on RODEO's scenes: 0.796 and 0.804).
- The v1 dataset now has its own summary and config (`configs/phase0_data_v1.yaml`); it was generated with RODEO
  `ee0116f`.

Not changed above, but to be read with it:

- **v1's test split has 156 scenes because one of four workers stopped**, and only 9 of them have breaks. The v1
  broken-glue row (0.774 against 0.903 and 0.915) rests on those 9 scenes, with one seed and no interval.
- **"v2 made it worse, 0.774 → 0.713" is not shown.** The three v2 seeds score 0.713, 0.732 and 0.764; v1's single seed
  on 9 breaking scenes is inside what that spread and that sample size allow.
- The gate check's rule and its results are in one commit, so git does not show that the rule came first.

## Addition, 2026-12-28: audit of the probes

After the corrections above, the audit's findings about the probes were rerun as an experiment: three seeds a model,
95% intervals from resampling whole scenes, the claims and their rule committed before the run (they came from a scratch
run, so this is a confirmation, not a blind test). Config `configs/phase1_audit.yaml`, tables in
`results/2026-12-28_phase1_audit/probes.md`, figure `readouts.png` there. All eight claims hold. **The gate's metric is
unchanged and the gate still fails; what changes is how much of the rest of this report stands.**

The pair probes read `[z_i + z_j, z_i ⊙ z_j]`. Contact and broken glue are about how two bodies sit relative to each
other, and a linear probe on that readout cannot see a difference. With `|z_i − z_j|` added, own test split, pooled
AUROC, mean of three seeds [95%]:

| | raw inputs | random | **JEPA** | supervised |
|---|---|---|---|---|
| contact, gate's readout | 0.799 | 0.791 | **0.835** | 0.817 |
| contact, with the difference | 0.962 ▲ | 0.906 | **0.889** | 0.897 |
| broken glue, gate's readout | 0.813 | 0.771 | **0.737** | 0.831 ▲ |
| broken glue, with the difference | 0.940 ▲ | 0.830 | **0.788** | 0.862 |

| JEPA minus, with the difference | own test split | RODEO's 92 scenes |
|---|---|---|
| contact, random | −0.017 [−0.030, −0.005] worse | −0.002 [−0.015, +0.015] undecided |
| contact, supervised | −0.009 [−0.024, +0.005] undecided | +0.016 [−0.019, +0.031] undecided |
| broken glue, random | −0.042 [−0.092, +0.012] undecided | +0.016 [+0.004, +0.027] better |
| broken glue, supervised | **−0.073 [−0.137, −0.014] worse** | +0.028 [+0.015, +0.040] better |
| contact, raw inputs | −0.073 [−0.099, −0.051] worse | −0.101 [−0.175, −0.080] worse |
| broken glue, raw inputs | −0.151 [−0.261, −0.058] worse | −0.059 [−0.082, −0.042] worse |

What this changes in the report above:

- **"First on contacts in all four comparisons" is withdrawn.** It holds only for the gate's readout and pooled
  scoring. With the difference term the JEPA is behind the random encoder on its own test split and level with the
  random encoder and the supervised model on RODEO's scenes. With one vote a scene it is behind the supervised model even
  with the gate's readout (0.642 against 0.695, −0.053 [−0.086, −0.020]).
- **No encoder adds to its own inputs on these labels.** The raw inputs read contact at 0.962 and broken glue at 0.940
  with a linear probe, above the random encoder, the JEPA and the supervised model, with every interval clear of zero.
  The probes were measuring how much each encoder loses, and the JEPA loses most.
- **"The glue label is hardly in one frame" is wrong.** One frame's raw inputs give 0.940. The small network that
  scored 0.784 was a weak reader, not a limit.
- **The pass on RODEO's scenes shrinks further.** With the difference term the contact lead is gone. The glue lead is
  +0.016 and +0.028 pooled, and with one vote a scene the JEPA is behind both baselines (−0.039, −0.034). The supervised
  model's 0.757 on glue there was the readout: it reads 0.891 with the difference.
- **Ground contact is lost with depth.** It reads at 0.986 from the JEPA's embedding of each body alone and at 0.923
  from the final latent (RODEO's scenes: 0.971 and 0.835). The supervised model keeps it (0.989 and 0.988).
- **The one-step task is close to copying.** On the val split, repeating the current target latent explains 98.0–98.3%
  of the target's variance. The predictor removes 4–5% of what is left, does worse than repeating on the 80% of bodies
  that are slow (1.20–1.22 times the error), and zeroing the action costs 0.2%: only 0.12% of body tokens carry a
  kick. The supervised baseline's task is similar: its loss is 0.73 of predicting no change, and 94% of that loss is
  angular velocity.

Limits: the claims were not blind. The readout with a difference term is one choice; a nonlinear probe was not tried.
Intervals cover the test scenes, not the seeds or the 400 probe-training scenes. The result is for one configuration
(one-step prediction, dim 128, 4 + 4 blocks, 20k steps, no search), so it says this setup fails this gate, not that a
JEPA cannot learn rigid-body structure. The audit (`docs/audit_2026-12-28/audit.md` §7) lists what was not tried,
starting with a longer prediction horizon.
