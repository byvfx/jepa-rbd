# Data: how it is generated and what is in it

Moved from the README on 2026-12-29, unchanged. Commands run from the repo folder. The file format is described in
[`jepa_rbd/data/format.py`](../jepa_rbd/data/format.py).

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
described in [`jepa_rbd/data/format.py`](../jepa_rbd/data/format.py); `jepa_rbd.data.format.load(path)` reads a file.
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
