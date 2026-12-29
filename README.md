# JEPA-RBD

An **action-conditioned JEPA world model for rigid bodies and fracture**. Given the current state of a scene and an action
(an impulse, a kick), it predicts the *latent* of the next state rather than the state itself. The question is whether that
latent learns contacts, rest and broken glue without being told, which we can check because the simulator labels
everything.

Training data comes from [RODEO](https://github.com/byvfx/rodeo) (seeded rollouts of stacks, piles, walls and Voronoi
fracture). Houdini exports (RODEO and Bullet runs of production scenes) come in through RODEO's bridge as a test set
only. RODEO is a dependency: this repo does not copy its code.

> **Status: Phase 1 of 3 closed, its gate failed; Phase 2 not started.** Spec in [HANDOFF.md](HANDOFF.md), lab log in [EXPERIMENTS.md](EXPERIMENTS.md).

## Replicate it

[REPLICATE.md](REPLICATE.md): check the published data and models against their checksums, recompute the committed tables
from them, or train everything again. None of that needs RODEO.

```bash
python experiments/replicate.py files               # is every file here and unchanged?
python experiments/replicate.py tables gate_check   # recompute the main table and compare it with the committed one
```

In a clean clone, on the laptop that computed them, all eight committed tables came out again: all 15,494 numbers (largest
difference 8e-16) and every verdict. Nobody has tried it on another machine yet. The archives (1.45 GB, made by
`experiments/replicate.py pack` from `configs/replicate.yaml`) are not published yet.

## Setup

This is the full setup, for generating data and rendering videos too. Inside WSL2, with RODEO's env (`~/envs/nedo`) set up
and the RODEO checkout next to this one:

```bash
bash tools/wsl/setup_env.sh          # editable installs of rodeo and jepa_rbd into the env
bash tools/wsl/py.sh -m pytest       # smoke test: both packages import
```

Set `RODEO_REPO` if RODEO lives somewhere other than `../rodeo`.

## Data (Phase 0)

```bash
bash tools/wsl/py.sh experiments/phase0_generate.py --jobs 4            # configs/phase0_data.yaml
bash tools/wsl/py.sh experiments/phase0_generate.py --jobs 4 --limit 4  # a few per split, to time it
bash tools/wsl/py.sh experiments/phase0_generate.py --jobs 4 --shard 0/2  # half the seeds; the other machine runs 1/2
```

This makes `data/phase0_v2/` (gitignored): one `.npz` per trajectory in `train/`, `val/`, `test/` (seeded RODEO worlds
with random kicks), a `manifest.jsonl`, and a summary in `results/<date>_phase0_data/metrics.json`. Without
`--skip-houdini` it also writes `houdini/<scene>/` (the Phase 4 Houdini scenes' RODEO and Bullet runs, an
out-of-distribution test set). Resumable. Split across
machines with `--shard K/N`: copy the other machines' `train/`, `val/`, `test/` and `reports/` into one dataset folder,
then run `--summarize` there. The format is
described in [`jepa_rbd/data/format.py`](jepa_rbd/data/format.py); `jepa_rbd.data.format.load(path)` reads a file.
The Houdini runs are read from RODEO's `results/`, which is not in RODEO's git: they exist only on the machine that
made them. The merged v2 dataset has no `houdini/` folder; the 66 converted runs are in
`data/phase0_v1_laptop_smoke/houdini` on the laptop.

| dataset | config | RODEO commit | scenes (train / val / test) | with breaks | summary |
|---|---|---|---|---|---|
| v1 | `configs/phase0_data_v1.yaml` | `ee0116f` | 2,993 / 200 / 156 | 230 / 11 / 9 | `results/2026-12-28_phase0_data_v1/metrics.json` |
| v2 | `configs/phase0_data.yaml` | `552cfd9` | 2,992 / 200 / 200 | 431 / 23 / 28 | `results/2026-12-28_phase0_data/metrics.json` |

v1's test split is short by 44 scenes: one of its four workers stopped (every fourth seed from 2000025 is missing).

Glued worlds: `rollout.glue_strength` (a range, N/m²) and `rollout.glue_unbreakable` (share that never breaks) replace
RODEO's own glue strength draw without changing a seed's scene or kicks; every glued trajectory records
`meta["glue_peak_stress"]`, the strength below which it would have broken. `experiments/phase0_glue_sweep.py`
(`configs/phase0_glue_sweep.yaml`) measures that peak over glued worlds, to choose the draw.

RODEO's own test scenes (phases 1–3: stacks, piles, glued walls and slabs, joints) are a second held-out split:

```bash
bash tools/wsl/py.sh experiments/rodeo_scenes.py --list   # the selection, no GPU
bash tools/wsl/py.sh experiments/rodeo_scenes.py          # configs/rodeo_scenes.yaml -> data/rodeo_scenes/rodeo_scenes/
```

92 scenes, from the Newton reference runs in RODEO's `results/` (only on the laptop; RODEO at `02faf7f`). The glued ones carry RODEO's
per-step glue state, so `broken` is real. Bodies that never move are marked static, frame 0 takes frame 1's velocity,
and a rollout reached from two runs is written once. Every piece gets density 1000, so the slab's 125 kg weight and the
impact ball's mass are wrong; `ram` (a driven ball) is left out. The joint scenes are far from the training data.

## Phase 1

**Status (2026-12-29): stopped.** The Phase 1 gate fails on broken glue on its own test split with both datasets, and
training to predict 4 or 16 frames ahead does not get it passed; the write-up, with every losing row, is
[`results/2026-12-28_phase1_report/summary.md`](results/2026-12-28_phase1_report/summary.md).

```bash
bash tools/wsl/py.sh experiments/phase1_train.py --kind jepa         # configs/phase1_jepa.yaml
bash tools/wsl/py.sh experiments/phase1_train.py --kind supervised   # the same encoder, regressing the next state
bash tools/wsl/py.sh experiments/phase1_probes.py --checkpoints checkpoints/<jepa>.pt checkpoints/<supervised>.pt
bash tools/wsl/py.sh experiments/phase1_probes.py --checkpoints ... --test data/rodeo_scenes/rodeo_scenes  # RODEO's scenes
bash tools/wsl/py.sh experiments/phase1_train.py --kind jepa --seed 1 # another training seed, outputs named _seed1
bash tools/wsl/py.sh experiments/phase1_gate_check.py                # configs/phase1_gate_check.yaml: 3 seeds, error bars
bash tools/wsl/py.sh experiments/phase1_audit.py                     # configs/phase1_audit.yaml: readouts, depth, copy baselines
bash tools/wsl/py.sh experiments/phase1_open_questions.py            # configs/phase1_open_questions.yaml: Houdini split, before the break, probe data
bash tools/wsl/py.sh experiments/phase1_horizon.py --jobs 3          # configs/phase1_horizon.yaml: train at 1, 4, 16 frames, score, report; --tag NAME for a set of your own
```

Every probe score and next-position error is also given per scene family (`probes.md`). `--test <folder>` scores the
same probes, still fitted on the config's train and val, on another folder of scenes. `experiments/phase1_videos.py`
(`configs/phase1_videos_rodeo.yaml`, or `configs/phase1_videos_rodeo_v2.yaml` for the v2 model) renders each scene with its labels beside what the probes read from the JEPA.

Transitions (`jepa_rbd/data/transitions.py`) are per-body tokens from pose, velocity, ground clearance and shape, with
pair features (relative position, bounding-sphere gap) as attention bias; contact and glue labels are for the probes
only. The JEPA (`jepa_rbd/models/jepa.py`) predicts the EMA target encoder's latents of the next frame from the current
latents and the kick. The probes (`jepa_rbd/probes/linear.py`) score contacts, ground contact, broken glue and rest on
frozen latents against a random encoder, the supervised model and the raw features, and decode the next position.

First result (2026-12-25, compute machine, `configs/phase1_jepa_v1.yaml` on `data/phase0_v1`, table in
`results/2026-12-25_phase1_jepa_v1/probes.md`): the latent does not collapse (effective rank 61) and the JEPA leads on
contacts (AUROC 0.864 against 0.855 supervised, 0.812 random), but trails on broken glue (0.774 against 0.903 and
0.915). On RODEO's 92 test scenes (`results/2026-12-26_phase1_jepa_v1_rodeo_scenes/probes.md`) the JEPA ties the
supervised model on contacts (0.797 against 0.794) and edges it on broken glue (0.769 against 0.736), but the raw
features beat every encoder on glue there (0.896).

On v2 (2026-12-28, `configs/phase1_jepa.yaml`, `results/2026-12-28_phase1_jepa/probes.md`, 431 breaking train
trajectories against 230 in v1) the gate still fails on its own test split: the JEPA leads on contacts (0.830
against 0.824 supervised) but is last on broken glue (0.713 against 0.803 supervised, 0.794 random, 0.813 raw). On
RODEO's scenes (`results/2026-12-28_phase1_jepa_rodeo_scenes_laptop/probes.md`) it passes: contact 0.825 against
0.792, glue 0.890 against 0.733, level with the raw features (0.891). Next position one frame ahead trails constant
velocity everywhere. On a machine without the editable installs, set `PYTHONPATH` to both checkouts (`/mnt/c/jepa-rbd:/mnt/c/rodeo`).

Is that result solid (2026-12-28, `configs/phase1_gate_check.yaml`, `results/2026-12-28_phase1_gate_check/probes.md`)?
With three training seeds and 95% intervals from resampling whole test scenes, the gate still fails on its own test
split: on broken glue the JEPA is 0.094 [0.025, 0.159] below the supervised model, and undecided against the random
encoder. On contacts it beats the random encoder, but its lead over the supervised model (+0.018) is within the error.
`jepa_rbd/probes/gate.py` has the bootstrap and two references for the glue label: how far a bond has opened from its rest
layout (0.984, but no model sees that layout) and a small network on one frame's raw inputs (0.784).

Do the conclusions depend on how the probes read (2026-12-28, `configs/phase1_audit.yaml`,
`results/2026-12-28_phase1_audit/probes.md`, figure `readouts.png`)? Yes, and not in the JEPA's favour. The gate's pair
readout `[z_i + z_j, z_i ⊙ z_j]` cannot express how different two bodies are. With `|z_i − z_j|` added
(`jepa_rbd.probes.linear.READOUTS`), on the own test split:

| pooled AUROC, mean of 3 seeds | raw inputs | random | JEPA | supervised |
|---|---|---|---|---|
| contact, gate's readout | 0.799 | 0.791 | 0.835 | 0.817 |
| contact, with the difference | 0.962 | 0.906 | 0.889 | 0.897 |
| broken glue, gate's readout | 0.813 | 0.771 | 0.737 | 0.831 |
| broken glue, with the difference | 0.940 | 0.830 | 0.788 | 0.862 |

With the wider readout the JEPA is worse than the random encoder on contacts (−0.017 [−0.030, −0.005] at the gate's
400 probe scenes; undecided at 800, see below) and than the supervised model on glue (−0.073 [−0.137, −0.014]), and
the raw inputs beat every encoder on both. So "the JEPA leads
on contacts" above holds only for the gate's readout and pooled scoring: with one vote a scene the supervised model
leads even with the gate's readout (0.695 against 0.642). The gate's own metric is unchanged and still fails. The same
run shows how little the one-step task asks: repeating the current latent explains 98% of the target's variance, the
predictor removes 4–5% of the rest, and zeroing the action costs 0.2%. The claims and how they are judged were
committed before the run; they came from a scratch run in [`docs/audit_2026-12-28/`](docs/audit_2026-12-28/audit.md),
which also lists the errors found in the record and what is still missing to replicate this.

What about the questions the report left open (2026-12-29, `configs/phase1_open_questions.yaml`,
`results/2026-12-29_phase1_open_questions/probes.md`, figure `probe_sizes.png`)? Three checks without training, their
readings committed before the run and not tried in scratch first.

- **The Houdini split, probed for the first time** (66 runs of 12 scenes, RODEO's and Bullet's, probes fitted on v2).
  Contact is the one place the JEPA leads both baselines under both readouts, pooled:

  | contact, pooled AUROC | raw inputs | random | JEPA | supervised |
  |---|---|---|---|---|
  | gate's readout | 0.481 | 0.463 | 0.730 | 0.457 |
  | with the difference | 0.890 | 0.811 | 0.860 | 0.735 |
  | with the difference, one vote a run | 0.947 | 0.763 | 0.739 | 0.734 |

  With one vote a run the lead is gone and the raw inputs are 0.207 ahead. On ground contact the JEPA is level with
  the random encoder and behind the supervised model (0.897 against 0.951), and rest transfers for nothing (0.57 to
  0.66). Broken glue cannot be scored there: the Houdini files hold a broken count per frame, not per bond.
- **Does the latent know before the break?** Not shown. "This intact bond is broken 1, 4 or 16 frames later" reads at
  0.88 to 0.94 from one frame for everything, the random encoder included; no JEPA comparison is decided pooled, and
  with one vote a scene it is behind the supervised model. The predictor's output adds nothing to the latent.
- **Probe data** (50 to 800 scenes). The gate fails at every size. Three verdicts cross "undecided" between 400 and 800
  scenes and none changes sign; the one that weakens a claim above is contacts with the wider readout, where the JEPA is
  −0.010 [−0.023, +0.000] against the random encoder at 800 scenes (undecided) instead of −0.017 (worse) at 400.

Does predicting further ahead help (2026-12-29, `configs/phase1_horizon.yaml`,
`results/2026-12-29_phase1_horizon/probes.md`, figure `horizon.png`)? Some, but no horizon passes the gate. The JEPA and
the supervised model were trained to predict 1, 4 and 16 frames ahead, three seeds each, by a rule committed before
training. Own test split:

| pooled AUROC, mean of 3 seeds | raw inputs | random | JEPA 1 / 4 / 16 | supervised 1 / 4 / 16 |
|---|---|---|---|---|
| contact, gate's readout | 0.799 | 0.791 | 0.835 / 0.843 / 0.859 | 0.817 / 0.824 / 0.795 |
| broken glue, gate's readout | 0.813 | 0.771 | 0.737 / 0.763 / 0.801 | 0.831 / 0.819 / 0.803 |
| contact, with the difference | 0.962 | 0.906 | 0.889 / 0.889 / 0.895 | 0.897 / 0.899 / 0.861 |
| broken glue, with the difference | 0.940 | 0.830 | 0.788 / 0.793 / 0.815 | 0.862 / 0.854 / 0.840 |

With the gate's readout, the JEPA trained at 16 frames is better than the random encoder and the supervised model on
contacts, and undecided against both on broken glue, so the gate is not passed. Its gain over one-step training is
decided on both labels with that readout (+0.024 [+0.010, +0.037] and +0.064 [+0.008, +0.122]) and on neither with the
difference term. There the raw inputs still beat every encoder, and on glue the JEPA is still worse than the one-step
supervised model (−0.047 [−0.087, −0.012]).

## Layout

| path | what |
|---|---|
| `jepa_rbd/data/` | trajectory datasets: RODEO rollouts and Houdini exports as per-body tensors |
| `jepa_rbd/models/` | encoders, EMA target, action-conditioned predictor, baselines |
| `jepa_rbd/probes/` | probes on frozen latents and their metrics |
| `configs/` | one YAML per experiment |
| `experiments/` | thin scripts that run a config |
| `results/<date>_<name>/` | metrics.json, plots, videos |
| `replication/` | pinned versions and checksums (`REPLICATE.md`) |
| `tools/wsl/` | env and run wrappers |
