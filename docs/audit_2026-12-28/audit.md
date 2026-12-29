# Audit of the code, the results and the record (2026-12-28)

> **Status, 2026-12-28.** Closing-pass steps 1 and 2 (§8) are done. The record is corrected (`EXPERIMENTS.md`,
> "Corrections from the audit"). The scratch findings of §3.1–§3.3 and §3.5 were rerun as an experiment with three seeds
> and scene-level intervals (`configs/phase1_audit.yaml`, `results/2026-12-28_phase1_audit/probes.md`); all eight claims
> written before that run hold. Where a number below differs from that table, the table is the result: the scratch run
> had one random encoder and no intervals.
>
> **Status, 2026-12-29.** Step 3 is done (`configs/phase1_open_questions.yaml`,
> `results/2026-12-29_phase1_open_questions/probes.md`): the Houdini split, a "before the break" probe and probe data
> size, read by a rule committed before the run. The Houdini split gives the JEPA a pooled lead on contacts; the other
> two change nothing in its favour, and the gate fails at every probe size.
>
> Step 4 is done too (`configs/phase1_horizon.yaml`, `results/2026-12-29_phase1_horizon/probes.md`): horizons 1, 4 and 16,
> three seeds each, rule committed first. 16 frames helps the JEPA with the gate's readout, but no horizon passes the
> gate, so the verdict stands.
>
> Step 5 is built but not published (`REPLICATE.md`, `configs/replicate.yaml`): archives with checksums, pinned versions,
> a script that recomputes the tables and compares them (all eight match in a clean clone on the same laptop), training
> logs in git, `--tag` for reruns. §5's "`main` is the
> scaffold commit" is out of date: pull request 1 was merged on 2026-12-28 (`9e74ab1`), and `main` lacks only the closing
> pass. Step 6 is not started.

Branch `phase1-jepa` at `ec25ef9`, on the laptop (RTX 4000 Ada, Python 3.14.8, torch 2.14.1+cu126), RODEO checkout at
`02faf7f`. Nothing in the repo was changed by this audit except this folder.

What was done:

- Read every file under `jepa_rbd/`, `experiments/`, `configs/`, `tests/` and `tools/` (3,475 lines).
- Ran the tests: 43 of 43 pass, CUDA tests included.
- Checked every number in `EXPERIMENTS.md`, `README.md` and `results/2026-12-28_phase1_report/summary.md` against the
  JSON files (`check_claims.py`).
- Read the metadata of every trajectory in `data/phase0_v1`, `data/phase0_v2` and `data/rodeo_scenes` (`check_data.py`).
- Ran read-only diagnostics on the six v2 checkpoints (`diag_probe_choices.py`, `target_scale.py`; output in
  `diag_probe_choices.json`, printed by `show_diag.py`).

**The diagnostics in §3 are triage, not lab results.** They come from one scratch run, without intervals, and are not in
`EXPERIMENTS.md`. Each one worth quoting is listed in §8 as an experiment to run under the repo's rules first.

## 1. Short version

1. **No bug changes a reported number.** The model, the losses, the EMA update, the labels and the bootstrap do what
   their docstrings say, and an independent harness gives the published AUROCs again to three decimals for all three
   seeds.
2. **The gate fails, and under a fairer probe it fails harder.** The pair probe reads `[z_i + z_j, z_i ⊙ z_j]`, which
   cannot express a difference between two bodies. Contact and broken glue are both about differences. With
   `|z_i − z_j|` in the readout, the raw inputs score 0.96 (contact) and 0.94 (broken glue), and the JEPA is last on
   both on the pooled score, below the random encoder, in all three seeds (§3.1).
3. **Two statements in the report do not survive.** "First on contacts" depends on that readout and on pooling. "The
   glue label is hardly in one frame" is wrong: a linear probe on one frame's raw inputs reads it at 0.94.
4. **The training task is close to copying.** Predicting the next latent is only 4% better than repeating the current
   one, and the action changes the loss by 0.2% (§3.3). So the result is about this one-step setup at 60 fps, with one
   configuration and no search, not about JEPAs for rigid bodies in general.
5. **The record has four factual errors** (§4) and **nobody else can replicate the work yet** (§5): the repo is private,
   `main` holds only the scaffold, and the data and checkpoints exist on two machines.

## 2. What was checked and holds

| claim | check | result |
|---|---|---|
| tests pass | `py.sh -m pytest` on the laptop | 43 passed |
| gate tables (v1, v2, RODEO scenes) | `probes.md` and `probes.json` against the report and the README | every AUROC matches |
| laptop rerun equals compute machine | `diff` of the two v2 `probes.md` | identical |
| gate check numbers | `results/2026-12-28_phase1_gate_check/probes.md` | match the report's addition |
| published AUROCs from an independent harness | `diag_probe_choices.py`, default readout, 3 seeds | match to 3 decimals |
| no collapse; rank 24 → 61 | `jepa_log.jsonl` (v1) | 24.5 at 1k, 61.0 at 20k; predictor 57.8 |
| model size, steps, wall time | `*_metrics.json` | 1,641,096 / 1,643,418 parameters; 546–752 s |
| v2 counts and breaks | every trajectory's metadata | 2,992 / 200 / 200; breaks 431 / 23 / 28 |
| splits share no seed | file names and metadata | no overlap in v1 or v2 |
| one rollout config per dataset | `rollout_config` in every file | 1 in v1, 1 in v2 |
| laptop shard merged unchanged | SHA-1 of the 519 files | all identical |
| contact label is "closer than 2 mm" | RODEO's `pair_state`: `act = (d < r) & (d > 0)` | as documented |
| glue sweep numbers | `metrics.json` | match |
| per-scene video medians, worst scenes | both video `metrics.json` | match |

Checked in the code and found correct: the attention bias and padding mask, stop-gradient on the target, the EMA
schedule, the kick's place in time (velocity stored before it, action on the transition f → f+1), the supervised target
as a displacement, the class weighting and L2 choice of the probes, the scene bootstrap and its paired differences.

## 3. Findings that change what can be claimed

### 3.1 The pair readout hides differences, and the gate's order depends on it

`jepa_rbd/probes/linear.py::sym` gives a pair probe `[z_i + z_j, z_i ⊙ z_j]`. A linear probe on that cannot form
`z_i − z_j`. Both gate labels are thresholds on relative geometry.

v2 test split, AUROC pooled / mean over scenes. Three seeds for the trained models, one for the random encoder.

| pair readout | probe | raw | random | JEPA | supervised |
|---|---|---|---|---|---|
| `[sum, product]` (the gate's) | contact | 0.799 / 0.617 | 0.791 / 0.566 | 0.830, 0.833, 0.841 / 0.640, 0.637, 0.649 | 0.824, 0.812, 0.815 / 0.717, 0.685, 0.682 |
| `[sum, product]` (the gate's) | broken glue | 0.813 / 0.802 | 0.794 / 0.708 | 0.713, 0.732, 0.764 / 0.715, 0.710, 0.760 | 0.803, 0.854, 0.837 / 0.758, 0.779, 0.780 |
| `[\|difference\|, product]` | contact | **0.957 / 0.934** | 0.913 / 0.831 | 0.839, 0.838, 0.859 / 0.749, 0.727, 0.724 | 0.894, 0.896, 0.890 / 0.785, 0.809, 0.766 |
| `[\|difference\|, product]` | broken glue | **0.943 / 0.925** | 0.845 / 0.856 | 0.776, 0.754, 0.777 / 0.813, 0.784, 0.743 | 0.845, 0.868, 0.866 / 0.830, 0.816, 0.833 |
| `[sum, \|difference\|, product]` | contact | **0.962 / 0.932** | 0.914 / 0.838 | 0.892, 0.891, 0.882 / 0.785, 0.750, 0.751 | 0.897, 0.901, 0.895 / 0.796, 0.813, 0.764 |
| `[sum, \|difference\|, product]` | broken glue | **0.940 / 0.902** | 0.843 / 0.854 | 0.787, 0.782, 0.796 / 0.811, 0.785, 0.790 | 0.848, 0.873, 0.864 / 0.824, 0.833, 0.829 |

What follows:

- **With a difference in the readout the JEPA is last on both gate labels**, pooled, in every seed. On contact the random
  encoder beats it by 0.02–0.08 and the raw inputs by 0.07–0.12. Per scene it is last on average, not in every seed.
- **Every encoder, trained or not, reads these labels worse than the raw state does.** The raw inputs were not a gate
  baseline, so this is beside the gate, but it is the main thing the write-up should say.
- **"First on contacts in all four comparisons" (report, "What it got right") holds only for the gate's readout, and only
  pooled.** Averaged per scene, the supervised model leads on the v2 test split in all three seeds (0.68–0.72 against
  0.64–0.65) even with the gate's own readout.
- **"The glue label is in the geometry, but hardly in one frame" (report addition, README) is wrong.** One frame's raw
  inputs give 0.94 with a linear probe. The reason: every piece starts with `A = I`, so `A` is the rotation since the
  rest layout, and two pieces that still move as one have equal `A`. The one-frame network reference (0.784) did not
  find this.
- Not done here: intervals, the other readouts on RODEO's scenes, more than one random encoder.

### 3.2 The encoders lose the information with depth

Gate's readout, seed 0, v2 test split, AUROC pooled / per scene (ground and rest pooled only). Layer 0 is the per-body
embedding before any attention block.

| representation | contact | broken glue | ground | rest |
|---|---|---|---|---|
| JEPA, layer 0 | 0.836 / 0.717 | 0.746 / 0.780 | 0.984 | 0.858 |
| JEPA, after block 1 | 0.836 / 0.665 | 0.752 / 0.777 | 0.950 | 0.879 |
| JEPA, after block 2 | 0.815 / 0.648 | 0.749 / 0.729 | 0.932 | 0.871 |
| JEPA, after block 3 | 0.829 / 0.642 | 0.704 / 0.677 | 0.928 | 0.868 |
| JEPA, final (as published) | 0.830 / 0.640 | 0.713 / 0.715 | 0.915 | 0.862 |
| supervised, layer 0 | 0.843 / 0.749 | 0.762 / 0.799 | 0.989 | 0.849 |
| supervised, final (as published) | 0.824 / 0.717 | 0.803 / 0.758 | 0.989 | 0.898 |
| random, layer 0 | 0.824 / 0.676 | 0.760 / 0.783 | 0.987 | 0.863 |
| random, final (as published) | 0.791 / 0.566 | 0.794 / 0.708 | 0.975 | 0.878 |

The JEPA's own embedding layer reads ground contact (0.984 against 0.915), glue and per-scene contact better than its
final layer. The attention blocks do not build contact features that this probe can read; they remove fine geometry.
Probing the online encoder instead of the EMA target changes nothing (within 0.005 pooled and 0.01 per scene, on every probe and seed).

### 3.3 The one-step task is close to copying, and the action hardly matters

Mean squared error against the target latent of the next frame, all 200 v2 val scenes (259,320 body-transitions). The
target's variance per component is 0.84.

| prediction | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| the predictor | 0.01405 | 0.01474 | 0.01632 |
| the predictor, action set to zero | 0.01408 | 0.01477 | 0.01635 |
| repeat the current latent | 0.01460 | 0.01536 | 0.01713 |
| bodies with a kick (302): predictor / action zeroed / repeat | 0.181 / 0.208 / 0.210 | 0.191 / 0.215 / 0.216 | 0.216 / 0.243 / 0.245 |
| moving bodies (20%): predictor / repeat | 0.046 / 0.053 | 0.049 / 0.056 | 0.054 / 0.062 |
| slow bodies (80%): predictor / repeat | 0.0058 / 0.0047 | 0.0060 / 0.0050 | 0.0068 / 0.0057 |

- Repeating the current latent already explains 98.3% of the target's variance. The predictor removes 4–5% of what is left.
  On slow bodies repeating is better than the predictor.
- 1.25% of transitions carry a kick, on one body: 0.12% of tokens have a non-zero action. On kicked bodies the action
  improves the prediction by 11–13%; overall by 0.2%. "Action-conditioned" is true of the architecture and barely
  tested by the data.
- So the encoder was shaped mostly by "the next frame's latent equals this one" plus the EMA. A longer horizon is the
  obvious untried route (§7).

### 3.4 One configuration, nine minutes, no search

Every JEPA number comes from one setting: dim 128, 4 + 4 blocks, EMA 0.996 → 1, smooth-L1, 20k steps (3.6 epochs),
one-step target. HANDOFF §5 names a masking variant and §10 three unknowns (probe data size, EMA alone, action
encoding); only "EMA alone avoids collapse" was answered. The honest claim is "this setup fails this gate".

### 3.5 The supervised baseline's loss is almost all angular velocity

`dynamics_target` has 18 components scaled by fixed constants. On v2 val, the change in angular velocity is 93.8% of the
target's mean square, velocity 3.8%, `A` 2.4%, position 0.03%. "Predict no change" scores 0.0080; the model reaches
0.0038–0.0065. Its 1.7 mm position error against constant velocity's 0.5 mm reflects that weighting. The same applies
to "everything loses to constant velocity": one frame is that baseline's best case, and HANDOFF §1's criterion (1 s
rollouts scored with RODEO's metrics) was never run.

### 3.6 Smaller points

- **The v1 glue result rests on 9 test scenes with breaks** (of 31 glued). "v2 made it worse, 0.774 → 0.713" is not
  supported: the three v2 seeds span 0.713–0.764.
- **RODEO's 92 scenes:** `pile500` is 56% of all probed body pairs. Without it the JEPA's contact score is 0.74–0.77
  (not 0.81–0.84), still ahead of the supervised model (0.69–0.70). 60 of the 92 are seeds of three scenes. Per scene,
  glue is level between the JEPA (0.75–0.85) and the supervised model (0.75–0.82), with raw ahead (0.86).
- **"The rule was fixed before scoring"** cannot be shown from git: `configs/phase1_gate_check.yaml` and its results are
  in the same commit (`ec25ef9`).
- **Seed 0 was trained on the compute machine, seeds 1 and 2 on the laptop** (already in the report). No run has been
  trained twice, so whether training repeats across machines is unknown.
- **Failed worlds are left out:** 8 of 885 glued train worlds in v2, all pieces leaving the solver's cell. A small
  selection against the most violent breaks.
- 3.6% of v2 trajectories have at least one unconverged Newton step (at most 8 of 240; 0.025% of all steps).

## 4. Errors in the record

`EXPERIMENTS.md` is append-only, so each needs a dated correction; the README and the report need the same fixes.

| where | says | the data says |
|---|---|---|
| EXPERIMENTS 2026-12-25 | v1 generated with RODEO `42bd960` | every v1 trajectory records `ee0116f` (a descendant) |
| EXPERIMENTS 2026-12-22 and 12-28, README, report | v1 has "about 190" breaking train scenes; v2 "more than twice" | v1 has 230; v2 has 1.9 times as many. The 190 was a forecast |
| EXPERIMENTS 2026-12-25 | v1 test has 156 scenes (no reason given) | the 44 missing seeds are every fourth from 2000025: worker 1 of 4 stopped. Not solver failures |
| EXPERIMENTS 2026-12-21 | timing run on RODEO `0daacfa` | its files and `metrics.json` record `afb8607 (dirty)` |
| report, "Where it fails" 3 | rest: baselines 0.82–0.90 | the supervised model is 0.80 on RODEO's scenes |
| report addition, README | glue "hardly in one frame"; one-frame reference 0.784 | 0.94 from one frame's raw inputs (§3.1) |
| report, "What it got right" | first on contacts in all four comparisons | only with the gate's readout, pooled (§3.1) |

Also missing from the record: an entry and a `metrics.json` for the full v1 dataset (the 2026-12-21 one is the
12-trajectory timing run), and v1's generating config, which is only in git history (`3c3043d:configs/phase0_data.yaml`).

Stale text in the code:

- `jepa_rbd/data/rollouts.py`, module text: says packing worlds "is what makes thousands of trajectories affordable".
  The config uses one world per problem and the log says packing was not faster.
- `jepa_rbd/data/format.py`: refers to `jepa_rbd.data.labels` (the code is in `bodies.py`) and to `versions` in the
  metadata (not recorded anywhere).
- `configs/phase1_jepa_v1.yaml`: its run commands name `phase1_jepa.yaml`.
- `experiments/phase1_videos.py`: `f1_v1_cut` and "the v1 val cut" also name the v2 cut.
- README, "Data": says the generator writes `houdini/<scene>/` into `data/phase0_v2`. v2 was made with
  `--skip-houdini`; the 66 Houdini runs are in `data/phase0_v1_laptop_smoke/houdini`.

## 5. Can someone else replicate it?

Today: no. The repo is private, `main` is the scaffold commit (the work is in the open pull request 1), and the data and
checkpoints are on the laptop and the compute machine.

What works already:

- Probe tables from checkpoints repeat exactly on a second machine (v1 and v2).
- Training and probing need only torch, numpy, scipy and PyYAML plus the `.npz` data. RODEO is needed only to generate
  data, to convert scenes, and for the videos.
- Data generation is seeded and resumable; a seed gives the same trajectory twice on one machine (unit test).

What is missing:

| gap | effect | fix |
|---|---|---|
| data and checkpoints not published | regenerating v2 takes about 3 days on a 4070 Ti SUPER; the 92 RODEO scenes and the Houdini runs cannot be regenerated at all (their sources are in RODEO's untracked `results/`) | one release bundle with checksums: v2 566 MB, v1 542 MB, RODEO scenes 78 MB, Houdini 35 MB, checkpoints 63 MB |
| RODEO commit per dataset is only in the log (and wrong for v1) | a regenerated dataset may differ | state it in the README: v1 `ee0116f`, v2 `552cfd9` |
| no library versions recorded | results tied to an unnamed environment | write Python, torch, numpy, scipy versions into every `metrics.json`; add an environment file |
| output names use today's date; the gate check config names dated checkpoints | a rerun writes elsewhere and the gate check cannot find it | a `--name` or `--date` option, or one script that runs the chain |
| no check that a rerun matches | "replicated" is a judgement | a `verify` script: recompute the tables from the bundle and compare with the committed JSON |
| training logs are gitignored | the collapse curve cannot be checked from the repo | commit the six `*_log.jsonl` (40–70 kB each) |
| no figures for Phase 1 | HANDOFF §8 asks for plots; the write-up needs them | gate intervals, rank over training, glue by opening, per scene |
| retraining never repeated | unknown spread from machine and GPU | retrain seed 0 on the laptop (20 minutes) and compare |
| metadata holds machine paths (`/mnt/c/rodeo/...`) | published as is | read the Houdini and RODEO-scene metadata before publishing |

## 6. Code notes

None of these changes a number.

- `phase1_train.py`: the val loader reshuffles at every evaluation, so each one uses a different 20 batches. The val
  curve is noisier than it need be.
- `probes/linear.py::fit_logistic`: L-BFGS stops at 200 iterations without a convergence check.
- Weight decay also applies to LayerNorm weights and biases.
- No end-to-end smoke test (a few training steps, then probes), no test of `next_position` or `ridge`, no CI.
- `models/jepa.py::load_model` uses `weights_only=False`; fine for our own files, worth changing before others
  download checkpoints.

## 7. Routes not tried

On the existing checkpoints, no training:

1. The pair readout, with intervals and on both test sets (§3.1). Changes the gate's metric, so it needs the owner's OK.
2. The Houdini split: 66 runs (17 Newton, 4 CG, 45 Bullet; 9–200 bodies; 24 fps). Contact, ground and rest probes only
   need the encoder on single frames, so the frame rate does not matter. Never probed.
3. "Does the latent know before the break?" (Phase 2's question): a probe for "this intact bond breaks within k frames".
4. Probe data size (HANDOFF §10): 50 to 2,992 train scenes.
5. A 2-layer MLP probe (HANDOFF §6 names it; only linear probes were run).
6. Intervals that also resample seeds.

Short training runs (about 12 minutes each on the laptop):

7. Horizon: predict k = 4 or 16 frames ahead instead of 1 (§3.3).
8. A smaller predictor (1 block): a predictor as deep as the encoder can leave the encoder little to do.
9. The masking variant of HANDOFF §5.
10. VICReg on; L1 or a normalised loss instead of smooth-L1.
11. Inputs: bond layout, or two to four frames.
12. Probe scores over training steps (only the final checkpoint exists).
13. Balanced targets for the supervised baseline (§3.5).

Larger:

14. Phase 2 as specified: k-step latent rollouts over 1 s, scored with RODEO's metrics against constant velocity.

## 8. Proposed closing pass

1. **Correct the record** (§4): dated entries in `EXPERIMENTS.md`, the README, the report, the stale docstrings, v1's
   config back in `configs/`. No GPU.
2. **Run §3 as a proper experiment** (`configs/phase1_audit.yaml`, `experiments/phase1_audit.py`): readouts × seeds ×
   both test sets with the scene bootstrap, layers, the copy baseline. About 30 minutes on the laptop.
3. **Finish what the spec promised without training**: routes 2–5. One to two hours of GPU.
4. **One training ablation, rule committed first**: horizon 1, 4, 16 with three seeds each (about 2 hours), plus seed 0
   retrained on the laptop. Optional; it is the only step that could change the verdict.
5. **Replication bundle** (§5): release, versions, `verify` script, logs, merge into `main`.
6. **Figures and the write-up.**
