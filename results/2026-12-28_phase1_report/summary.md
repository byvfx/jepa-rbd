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
- **The Houdini split** (the owner's production scenes, RODEO and Bullet runs) was never probed. (Probed on
  2026-12-29: the last addition below.)
- **Phase 2** (k-step rollouts, "does the latent know before the break?") was not started. (The question was probed
  on single frames on 2026-12-29, without rollouts: the last addition below.)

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

## Addition, 2026-12-29: the open questions

Three of the questions above were followed up without training: the Houdini split, "does the latent know before the
break", and whether the probes had enough data. Config `configs/phase1_open_questions.yaml`, tables in
`results/2026-12-29_phase1_open_questions/probes.md`, figure `probe_sizes.png` there. Laptop (RTX 4000 Ada), three
seeds a model, 95% intervals from resampling whole scenes, 4,505 s. The questions and how each is read were committed
before the run (`c5855df`), and unlike the audit of the probes nothing was tried in scratch first. **The gate's metric
is unchanged and the gate still fails.**

### The Houdini split

66 runs of 12 scenes (21 solved by RODEO, 45 by Bullet), probes fitted on 400 v2 scenes. No pass or fail was set for
12 scenes; runs of one scene are resampled together. AUROC, mean of three seeds [95%].

| contact (1.0% of 2.24 M pairs) | raw inputs | random | JEPA | supervised |
|---|---|---|---|---|
| gate's readout, pooled | 0.481 [0.417, 0.631] | 0.463 [0.428, 0.578] | 0.730 [0.681, 0.812] | 0.457 [0.400, 0.565] |
| with the difference, pooled | 0.890 [0.855, 0.936] | 0.811 [0.728, 0.850] | 0.860 [0.770, 0.904] | 0.735 [0.639, 0.792] |
| gate's readout, one vote a run | 0.664 [0.526, 0.738] | 0.531 [0.443, 0.609] | 0.630 [0.539, 0.703] | 0.556 [0.476, 0.621] |
| with the difference, one vote a run | 0.947 [0.901, 0.967] | 0.763 [0.611, 0.845] | 0.739 [0.628, 0.809] | 0.734 [0.649, 0.784] |

| JEPA − | gate's readout, pooled | with the difference, pooled | with the difference, one vote a run |
|---|---|---|---|
| random | +0.267 [+0.154, +0.311] better | +0.049 [+0.013, +0.089] better | −0.024 [−0.065, +0.075] undecided |
| supervised | +0.273 [+0.151, +0.310] better | +0.126 [+0.084, +0.209] better | +0.005 [−0.044, +0.065] undecided |
| raw inputs | +0.249 [+0.078, +0.326] better | −0.030 [−0.159, +0.024] undecided | −0.207 [−0.293, −0.131] worse |

- **Contact, pooled, is the JEPA's one lead over both baselines under both readouts**, and it holds in RODEO's runs and
  in Bullet's separately. With the gate's readout the other three do not transfer at all (at chance).
- **It is a pooled result.** With one vote a run and the wider readout the three encoders are level and the raw inputs
  are 0.207 ahead. 30 of the 66 runs are variants of one glued wall.
- **Ground contact**: raw 0.979, supervised 0.951, random 0.898, JEPA 0.897. The JEPA is 0.055 [0.040, 0.103] below the
  supervised model, and below all three with one vote a run, consistent with the loss with depth the audit found.
- **Rest** transfers for nothing: 0.573 to 0.661 pooled, against 0.805 for the raw inputs on the own test split. These
  runs are at 24 fps and the training data at 60.
- **Broken glue could not be scored.** The Houdini files hold how many bonds are broken at each frame, not which.

### Before the break

For every glue bond still intact at a frame of the own test split: is it broken 1, 4 or 16 frames later? 63 glued
scenes, 28 with a break, 180,715 bond-frames. Pooled AUROC with the wider readout; `predicted` is the predictor's
output, the only place a model sees the frame's action.

| frames ahead (breaks) | raw | raw + action | random | JEPA | JEPA predicted | supervised | supervised predicted |
|---|---|---|---|---|---|---|---|
| 1 (721) | 0.882 | 0.883 | 0.911 | 0.905 | 0.901 | 0.928 | 0.922 |
| 4 (2,492) | 0.886 | 0.886 | 0.918 | 0.911 | 0.911 | 0.931 | 0.935 |
| 16 (6,486) | 0.889 | 0.889 | 0.917 | 0.919 | 0.920 | 0.929 | 0.927 |

**Not shown, at any horizon.** The rule asked for the JEPA's latent to beat raw, random and supervised, or for its
predicted latent to beat raw with the action and the supervised predictor. Every one of those differences is undecided
pooled (the intervals are 0.05 to 0.15 wide). With one vote a scene the JEPA is worse than the supervised model at all
three horizons (−0.050, −0.027, −0.038) and worse than the random encoder at 16 frames (−0.042). The predicted latent
reads the same as the latent (within 0.004) and the action adds 0.001 to the raw inputs. A coming break is about as
readable from one frame at about 0.9 by everything, the random encoder included, so this probe finds
no model that knows more than its inputs show. It is not a rollout test: Phase 2's k-step question is still open.

### Probe data

The gate's probes refitted on 50 to 800 scenes (the 400 of the gate check, nested subsets of them, and those plus 400
more), scored on the own test split. Pooled AUROC, mean of three seeds.

| scenes | contact, gate's readout: raw / random / JEPA / supervised | contact, with the difference | broken glue, gate's readout | broken glue, with the difference |
|---|---|---|---|---|
| 50 | 0.789 / 0.745 / 0.793 / 0.812 | 0.952 / 0.877 / 0.829 / 0.878 | 0.715 / 0.703 / 0.718 / 0.752 | 0.800 / 0.778 / 0.814 / 0.823 |
| 100 | 0.789 / 0.768 / 0.802 / 0.796 | 0.954 / 0.888 / 0.844 / 0.885 | 0.681 / 0.627 / 0.671 / 0.704 | 0.823 / 0.726 / 0.753 / 0.777 |
| 200 | 0.792 / 0.770 / 0.816 / 0.801 | 0.959 / 0.892 / 0.863 / 0.881 | 0.732 / 0.717 / 0.671 / 0.784 | 0.823 / 0.789 / 0.738 / 0.833 |
| 400 | 0.799 / 0.791 / 0.835 / 0.817 | 0.962 / 0.906 / 0.889 / 0.897 | 0.813 / 0.771 / 0.737 / 0.831 | 0.940 / 0.830 / 0.788 / 0.862 |
| 800 | 0.801 / 0.801 / 0.850 / 0.826 | 0.962 / 0.914 / 0.904 / 0.904 | 0.820 / 0.808 / 0.765 / 0.835 | 0.947 / 0.867 / 0.799 / 0.860 |

By the rule written before the run, the order at 400 scenes **does not hold** at 800: three of twelve verdicts change.
All three cross "undecided" and none changes sign.

| JEPA − | label, readout | 400 scenes | 800 scenes |
|---|---|---|---|
| random | contact, with the difference | −0.017 [−0.030, −0.005] worse | −0.010 [−0.023, +0.000] undecided |
| raw | broken glue, gate's readout | −0.077 [−0.138, −0.013] worse | −0.055 [−0.130, +0.020] undecided |
| random | broken glue, with the difference | −0.042 [−0.092, +0.012] undecided | −0.068 [−0.126, −0.020] worse |

- **The gate fails at every size.** With its own readout the JEPA beats the random encoder on contact at every size
  (+0.033 to +0.049) and is never decided against the supervised model (+0.024 [−0.001, +0.046] at 800). On broken glue
  it is worse than the supervised model from 200 scenes up, under both readouts.
- **One statement of the audit addition above is weaker than written**: "worse than the random encoder on contacts"
  with the wider readout is true at 400 probe scenes and undecided at 800. The JEPA's contact score gains most from
  probe data (0.829 → 0.904 from 50 to 800 scenes; random 0.877 → 0.914, supervised 0.878 → 0.904), which suggests its latent holds
  the contact signal in a form that takes more data to read.
- **Glue probes need at least 400 scenes.** The raw inputs with the wider readout read 0.823 at 200 scenes and 0.940
  at 400; below that the order of the four changes from size to size.

Limits: the Houdini split is 12 scenes and no claim was fixed for it in advance. Intervals cover the test scenes, not
the seeds or the choice of probe scenes. "Before the break" used single frames and 28 breaking scenes. Still open from
the list above: why glue reads better on RODEO's scenes than on the own test split, and Phase 2's rollouts.

## Addition, 2026-12-29: the prediction horizon

The one training ablation of the closing pass. One-step training is close to copying, so the JEPA and the supervised model
were also trained to predict 4 and 16 frames ahead (67 and 267 ms), three seeds each, with nothing else changed; the
predictor gets the sum of the kicks inside the window. Config `configs/phase1_horizon.yaml`, tables in
`results/2026-12-29_phase1_horizon/probes.md`, figure `horizon.png` there. Laptop (RTX 4000 Ada), about 2 h 10 min. The
rule was committed before any of the longer-horizon models was trained (`3452896`), and the gate and its metric are
unchanged. **No horizon passes the gate, so the Phase 1 verdict stands.**

| horizon | gate | gate against the supervised model of the same horizon |
|---|---|---|
| 1 | fails | fails |
| 4 | not passed, undecided | fails |
| 16 | not passed, undecided | not passed, undecided |

| own test split, gate's readout, pooled | horizon 1 | horizon 4 | horizon 16 |
|---|---|---|---|
| contact: JEPA (raw 0.799, random 0.791) | 0.835 | 0.843 | 0.859 |
| contact: supervised | 0.817 | 0.824 | 0.795 |
| contact: JEPA − random | +0.044 [+0.021, +0.071] better | +0.052 [+0.026, +0.081] better | +0.068 [+0.041, +0.099] better |
| contact: JEPA − supervised, one step | +0.018 [−0.005, +0.041] undecided | +0.026 [+0.000, +0.051] better | +0.042 [+0.018, +0.067] better |
| broken glue: JEPA (raw 0.813, random 0.771) | 0.737 | 0.763 | 0.801 |
| broken glue: supervised | 0.831 | 0.819 | 0.803 |
| broken glue: JEPA − random | −0.033 [−0.078, +0.011] undecided | −0.008 [−0.076, +0.052] undecided | +0.030 [−0.028, +0.085] undecided |
| broken glue: JEPA − supervised, one step | −0.094 [−0.158, −0.025] worse | −0.068 [−0.135, +0.006] undecided | −0.030 [−0.085, +0.024] undecided |

- **What improved.** At 16 frames the JEPA gains on both labels with the gate's readout (+0.024 [+0.010, +0.037] and
  +0.064 [+0.008, +0.122]), more than the supervised model does. Its contact lead over the supervised model, undecided
  at one step, is decided. On RODEO's scenes it leads the random encoder and the supervised models on contacts under both
  readouts and both ways of averaging.
- **What did not.** With `|z_i − z_j|` in the readout neither gain is decided, and the raw inputs stay ahead of every
  encoder (contact 0.962 against 0.895, glue 0.940 against 0.815). On glue with that readout the JEPA is still worse than
  the one-step supervised model (−0.047 [−0.087, −0.012]). The glue gain is gone with one vote a scene (+0.009, undecided)
  and does not appear on RODEO's scenes (−0.007). Ground contact is still read worst from the JEPA (0.938; raw 0.988,
  random 0.977), and on rest the supervised model gains more (0.890 → 0.936 against 0.847 → 0.862).
- **Part of the JEPA's relative gain is the supervised model's loss**: at 16 frames that model is worse on contacts than
  at one step (−0.022 [−0.039, −0.007]).
- **The task became less of a copy**: repeating the current latent explains 98%, 94% and 86–87% of the target's variance at
  1, 4 and 16 frames, and the predictor's error falls from 0.95–0.96 to 0.76–0.77 of the repeat's. On slow bodies it is
  still only level with repeating.

Limits: 63 glued test scenes leave intervals about 0.1 wide on glue, too wide to settle a difference of 0.03. The glue
seeds at 16 frames spread from 0.751 to 0.827 and the intervals do not cover that. The test split has been used
many times. Horizons above 16 were not tried.
