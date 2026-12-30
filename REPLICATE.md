# Replicating the Phase 1 results

Three levels, each a stronger check than the one before. Times are for a laptop RTX 4000 Ada (12 GB).

| level | what it shows | needs | time |
|---|---|---|---|
| 1. Check the files | you have exactly the data and models the results came from | the archives | a minute |
| 2. Recompute the tables | the published numbers follow from those models and that data | level 1, a CUDA GPU | 7 min for the gate, about 3 h for everything |
| 3. Train from scratch | the conclusion does not hang on our copies of the models | level 1, a CUDA GPU | about 3.5 h |

Generating the data again is a fourth step that needs RODEO and days of GPU time (last section).

## Set up

Linux or WSL2, an NVIDIA GPU, Python 3.14. RODEO is not needed for levels 1 to 3.

```bash
git clone https://github.com/byvfx/jepa-rbd && cd jepa-rbd
python -m venv .venv && source .venv/bin/activate
python -m pip install -r replication/requirements.txt
python -m pip install --no-deps -e .
```

`replication/requirements.txt` pins what the results were made with (torch 2.14.1+cu126, numpy 2.5.3, scipy 1.18.1).
`replication/pip-freeze.txt` is the full list from the machine that made them, RODEO's packages included.

Put the archives in the repo folder, check them, and unpack them there:

```bash
sha256sum -c replication/archives.sha256
for a in jepa-rbd-*.tar; do tar xf "$a"; done
```

| archive | size | holds |
|---|---|---|
| `jepa-rbd-checkpoints.tar` | 182 MB | the 22 trained models |
| `jepa-rbd-data-v2.tar` | 588 MB | dataset v2: 2,992 / 200 / 200 scenes, used by every current result |
| `jepa-rbd-data-heldout.tar` | 117 MB | RODEO's 92 test scenes and the 66 Houdini runs |
| `jepa-rbd-data-v1.tar` | 562 MB | dataset v1, only for the first (2026-12-25) result; skip it if you do not need `probes_v1*` |

The archives are not published yet. Until they are, only someone with the original files can run levels 1 to 3.

## 1. Check the files

```bash
python experiments/replicate.py files                                              # all 6,939
python experiments/replicate.py files --only checkpoints data/phase0_v2 data/rodeo_scenes data/phase0_v1_laptop_smoke   # without v1
python -m pytest                                                                   # tests that need RODEO are skipped
```

## 2. Recompute the tables

```bash
python experiments/replicate.py tables gate_check    # the main result: the Phase 1 gate fails
python experiments/replicate.py tables --all         # all eight, one after the other
```

Each table is computed again from the models and compared with the committed JSON: every number has to agree within
0.001 (relative above 1), and every verdict ("better", "worse", "undecided", "fails") has to be the same. The command prints
`MATCHES` or `DIFFERS` with the largest difference and where it is, and exits with an error if anything differs.
New files go to `outputs/replicate/<table>/`; the committed ones are not touched.

What we got on 2026-12-29 in a clean clone with the archives unpacked, without RODEO, on the laptop (RTX 4000 Ada) that
computed the committed tables:

| table | shows | numbers | largest difference | result | minutes |
|---|---|---|---|---|---|
| `gate_check` | the Phase 1 gate fails (three seeds, scene-level intervals) | 601 | 0 | matches | 7 |
| `horizon` | no training horizon (1, 4, 16 frames) passes the gate; covers all 18 v2 models | 3,896 | 8e-16 | matches | 12 |
| `audit` | the pair readout, depth and copy-baseline claims | 4,812 | 4e-16 | matches | 67 (153) |
| `open_questions` | Houdini split, before the break, probe data size | 4,347 | 0 | matches | 75 (294) |
| `probes_v2` | the first v2 table, own test split | 441 | 0 | matches | 2 |
| `probes_v2_rodeo` | the first v2 table, RODEO's scenes | 478 | 0 | matches | 2 |
| `probes_v1` | the v1 table, own test split | 441 | 0 | matches | (3) |
| `probes_v1_rodeo` | the v1 table, RODEO's scenes | 478 | 0 | matches | (28) |

Minutes are with the GPU to itself. In brackets: measured while two of these jobs shared the GPU, which is much slower. For
`audit` and `open_questions` the first figure is the original run's.

One job crashed the first time: of `horizon`'s 22 scoring jobs, one stopped with `CUDA error: unknown error` while three of
them, `open_questions` and another program shared a nearly full GPU. Alone it ran through, and so did the whole table from
the start. So run one table at a time with nothing else on the GPU. If a `horizon` job fails, give the same command again:
finished jobs in `outputs/replicate/horizon/parts/` are kept. After a completed comparison the same command computes
everything again.

On another GPU or library version small differences are possible. A verdict whose interval ends almost at zero can then
change without a number moving by 0.001; the output lists it, and `DIFFERS` with only such a line is not a failed
replication. The closest one in the record is contact, horizon 4, JEPA against the supervised model: its interval starts
at +0.0001.

## 3. Train from scratch

```bash
python experiments/phase1_horizon.py --tag rerun --jobs 1 --out outputs/rerun
```

This trains 18 models (JEPA and supervised, horizons 1, 4 and 16, seeds 0 to 2), scores them, and applies the rule in
`configs/phase1_horizon.yaml`. `--tag` names your models `rerun_...` so that they do not mix with the published ones. It
can be stopped and started again: finished models are kept, a half-trained one starts over. The table is
`outputs/rerun/probes.md`; the gate check is its horizon-1 rows.

Expect the same conclusions, not the same digits. What to compare:

- The gate: no horizon passes.
- With the gate's readout, contact is about 0.84 for the one-step JEPA and broken glue about 0.74, below the supervised
  model's 0.83. Our three seeds of one model lie up to 0.02 apart on contact and 0.03 to 0.08 on broken glue.
- The one direct comparison we have: seed 0 trained on two machines (RTX 4070 Ti SUPER, RTX 4000 Ada) differs by at most
  0.002 in AUROC.

`python experiments/replicate.py compare <committed.json> <yours.json> --tolerance 0.05` lists what is further apart.

## Generating the data

With RODEO set up (README, "Setup"), and RODEO checked out at the commit in the dataset table of [docs/data.md](docs/data.md) (`552cfd9` for v2):

```bash
bash tools/wsl/py.sh experiments/phase0_generate.py --jobs 4 --skip-houdini    # configs/phase0_data.yaml
```

About three days on an RTX 4070 Ti SUPER. A seed gives the same trajectory twice on one machine (tested); across machines
it has not been compared, so check a regenerated set by its results and not by the checksums. The 92 RODEO scenes and
the 66 Houdini runs cannot be regenerated from public files: their sources are runs kept only on the laptop.

## What this does not cover

- The checks are ours, run on the same laptop as the committed tables. They show that the bundle is complete and gives the
  same numbers again, not that another GPU does. Nobody outside has replicated this yet.
- Level 3 was only smoke-tested as a whole (`--tag`, 40-step models). The published models were trained by the same script.
- The pinned versions were checked with a pip dry run and used from an environment that already had them; the four set-up
  commands have not been run on an empty machine.
- `docs/audit_2026-12-28/` holds scratch diagnostics; the numbers to replicate are the ones in `results/`.
- The videos need RODEO and are not compared.
