# JEPA-RBD

**Can a world model learn how things touch and break, without being told?**

[![Docs](https://img.shields.io/badge/docs-byvfx.github.io%2Fjepa--rbd-e7298a)](https://byvfx.github.io/jepa-rbd/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

![A glued wall breaking, twice side by side. On the left the simulator's true labels; on the right what a probe reads from the JEPA's latent, with its mistakes in magenta.](docs/images/wall_break.gif)

*A glued wall comes apart. Left: the simulator's own labels, with pieces orange while they move and blue once they rest,
glue bonds green while they hold and red once they break. Right: what a simple probe reads from the JEPA's latent. Magenta
is where it is wrong. Slowed down 2.4 times.*

A [JEPA](https://arxiv.org/abs/2301.08243) learns by predicting its own internal picture of what comes next, instead of
the next state itself. This project trains one on rigid-body and fracture simulations, gives it a kick as the action, and
then asks a plain question: did it pick up contacts, rest and broken glue without ever being told about them? The
simulator knows every answer, so we can check.

The simulations come from [RODEO](https://github.com/byvfx/rodeo), my rigid-body solver for destruction.

## The answer so far: no

Phase 1 had one bar to clear. A linear probe on the JEPA's latent had to read contacts *and* broken glue better than the
same probe on two baselines: an untrained encoder, and the same encoder trained the ordinary supervised way.
**It did not clear it.**

| held-out scenes, 1.0 is perfect, 0.5 is guessing | raw inputs | untrained | **JEPA** | supervised |
|---|---|---|---|---|
| Are these two touching? | 0.799 | 0.791 | **0.835** | 0.817 |
| Has this glue bond broken? | 0.813 | 0.771 | **0.737** | 0.831 |

*Pooled AUROC, mean of three training seeds
([table with error bars](results/2026-12-28_phase1_gate_check/probes.md)). On broken glue the JEPA is worse than the
supervised model by 0.094 [0.025, 0.159]. On contacts its lead over the supervised model is within the error.*

## What I learned from it failing

- **The one-step task was too easy.** One frame later, almost nothing has changed: repeating the current latent already
  explains 98% of the target. There was little left to learn from.
- **My first probe hid the signal.** It could not express how different two bodies are. With that one term added, the raw
  inputs read contacts at 0.962 and broken glue at 0.940, better than all three encoders.
- **Looking further ahead helps, not enough.** Trained to predict 16 frames ahead instead of 1, the JEPA went from 0.737
  to 0.801 on broken glue. That is still not a pass.
- **No sign that it sees a break coming.** Every model, the untrained one included, reads that about equally well.

This says that this setup fails this test, not that a JEPA cannot learn rigid bodies. Every losing number is in the
[Phase 1 report](results/2026-12-28_phase1_report/summary.md), corrections included.

![Probe scores for raw inputs, untrained encoder, JEPA and supervised model, with and without the difference term.](results/2026-12-28_phase1_audit/readouts.png)

## Check it yourself

You can recompute the committed tables from the trained models, or train everything again. None of that needs RODEO.

```bash
python experiments/replicate.py files               # is every file here and unchanged?
python experiments/replicate.py tables gate_check   # recompute the main table and compare it with the committed one
```

In a clean clone, on the laptop that computed them, all eight tables came out again: 15,494 numbers, largest difference
8e-16, every verdict the same. Nobody has tried it on another machine yet.

> [!NOTE]
> Both commands need the trained models and data (1.45 GB), which are **not published yet**. Until they are, you can read
> the code and results but not rerun them. [REPLICATE.md](REPLICATE.md) has the details.

## Where it stands

| Phase | What | State |
|---|---|---|
| 0 | Generate the data: about 3,400 simulated scenes with random kicks | Done |
| 1 | One-step JEPA, tested against the baselines | Done. **Failed its gate** |
| 2 | Predict many steps ahead, and fracture | Not started |

## Find your way around

| Read this | for |
|---|---|
| [Docs site](https://byvfx.github.io/jepa-rbd/) | the short version, with videos |
| [Phase 1 report](results/2026-12-28_phase1_report/summary.md) | the full result, with everything that did not work |
| [docs/phase1.md](docs/phase1.md) | the commands and results, run by run |
| [docs/data.md](docs/data.md) | how the data is made and what each dataset holds |
| [EXPERIMENTS.md](EXPERIMENTS.md) | the lab log |
| [HANDOFF.md](HANDOFF.md) | the spec: goal, model, phases, what counts as success |

| Folder | Holds |
|---|---|
| `jepa_rbd/data/` | trajectory datasets: RODEO rollouts and Houdini exports as per-body tensors |
| `jepa_rbd/models/` | encoders, EMA target, action-conditioned predictor, baselines |
| `jepa_rbd/probes/` | probes on frozen latents and their metrics |
| `configs/`, `experiments/` | one YAML per experiment, and the thin script that runs it |
| `results/<date>_<name>/` | metrics, tables and plots |
| `replication/` | pinned versions and checksums |

## Setup

This is the full setup, for generating data and rendering videos too. Inside WSL2, with RODEO's env (`~/envs/nedo`) set up
and the RODEO checkout next to this one:

```bash
bash tools/wsl/setup_env.sh          # editable installs of rodeo and jepa_rbd into the env
bash tools/wsl/py.sh -m pytest       # smoke test: both packages import
```

Set `RODEO_REPO` if RODEO lives somewhere other than `../rodeo`.

## Related projects

- [RODEO](https://github.com/byvfx/rodeo) — The rigid-body solver that generated the fracture simulations for this experiment.

[More experiments and software](https://byvfx.github.io/)

## License

[MIT](LICENSE)
