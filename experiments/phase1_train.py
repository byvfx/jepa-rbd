"""Phase 1: train the JEPA or the supervised baseline (configs/phase1_jepa.yaml).

    python experiments/phase1_train.py --config configs/phase1_jepa.yaml --kind jepa|supervised [--steps N] [--seed N]
                                     [--horizon K] [--tag NAME]

`--horizon K` predicts K frames ahead (train.horizon, 1 if absent) and adds _hK to <name>; the predictor then gets the
sum of the actions in between. `--seed N` replaces the config's train.seed and adds _seedN.
`--tag NAME` names the outputs NAME_... instead of <date>_..., so that a rerun does not collide with the published models.
Writes checkpoints/<date>_<name>_<kind>.pt and results/<date>_<name>/<kind>_log.jsonl (training and validation
losses, latent effective rank and std) and <kind>_metrics.json (GPU, dataset counts, model size, steps, wall time).
While training, the model is in <checkpoint>.part; the .pt appears when everything else is written, so it is always finished.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]


def batches(loader):
    while True:
        yield from loader


def to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_jepa.yaml"))
    ap.add_argument("--kind", choices=["jepa", "supervised"], required=True)
    ap.add_argument("--steps", type=int, default=None, help="override train.steps (a smoke run)")
    ap.add_argument("--seed", type=int, default=None, help="override train.seed; outputs get the suffix _seed<N>")
    ap.add_argument("--horizon", type=int, default=None, help="override train.horizon; outputs get the suffix _h<K>")
    ap.add_argument("--tag", default=None, help="use this in the output names instead of today's date")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    if args.horizon is not None:
        tc["horizon"] = args.horizon
        cfg["name"] += f"_h{args.horizon}"
    horizon = tc.setdefault("horizon", 1)
    if args.seed is not None:
        tc["seed"] = args.seed
        cfg["name"] += f"_seed{args.seed}"
    steps = args.steps or tc["steps"]
    stem = f"{args.tag or date.today().isoformat()}_{cfg['name']}"

    from jepa_rbd.data.transitions import Transitions, collate, load_scenes, split_paths
    from jepa_rbd.models.jepa import ModelConfig, build, ema_momentum, save
    from jepa_rbd.replicate import versions

    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = REPO / cfg["dataset"]
    t0 = time.perf_counter()
    scenes = {s: load_scenes(split_paths(dataset, s, cfg["limits"].get(s))) for s in ("train", "val")}
    data = {s: Transitions(sc, horizon) for s, sc in scenes.items()}
    print(f"loaded {[(s, len(sc), len(data[s])) for s, sc in scenes.items()]} (scenes, transitions) in "
          f"{time.perf_counter() - t0:.0f} s", flush=True)
    gen = torch.Generator().manual_seed(tc["seed"])
    loader = torch.utils.data.DataLoader(data["train"], batch_size=tc["batch"], shuffle=True, generator=gen,
                                         collate_fn=collate, num_workers=tc["workers"], drop_last=True,
                                         persistent_workers=tc["workers"] > 0, pin_memory=device == "cuda")
    val_loader = torch.utils.data.DataLoader(data["val"], batch_size=tc["batch"], shuffle=True,
                                             generator=torch.Generator().manual_seed(tc["seed"] + 1), collate_fn=collate)

    model = build(args.kind, ModelConfig.from_dict(cfg["model"])).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tc["warmup"]) *
                                              0.5 * (1 + math.cos(math.pi * min(s / steps, 1.0))))
    out = Path(args.out) if args.out else REPO / "results" / stem
    out.mkdir(parents=True, exist_ok=True)
    ckpt = REPO / "checkpoints" / f"{stem}_{args.kind}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    part = ckpt.with_name(ckpt.name + ".part")
    log = (out / f"{args.kind}_log.jsonl").open("w")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"{args.kind}: {n_params / 1e6:.2f} M trainable parameters on {gpu}, {steps} steps", flush=True)

    t_train = time.perf_counter()
    it = batches(loader)
    for step in range(1, steps + 1):
        model.train()
        loss, stats = model(to(next(it), device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if args.kind == "jepa":
            model.ema_update(ema_momentum(step, steps, *tc["ema"]))
        if step % 100 == 0 or step == 1:
            rec = {"step": step, "split": "train", "loss": float(loss.detach()), "lr": sched.get_last_lr()[0], **stats}
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step % tc["eval_every"] == 0 or step == steps:
            model.eval()
            vals = []
            with torch.no_grad():
                for k, b in enumerate(val_loader):
                    if k == tc["val_batches"]:
                        break
                    vals.append(model(to(b, device))[1])
            rec = {"step": step, "split": "val", **{k: float(np.mean([v[k] for v in vals])) for k in vals[0]}}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"{args.kind} step {step}: " + ", ".join(f"{k} {v:.4g}" for k, v in rec.items() if k not in ("step", "split")),
                  flush=True)
            save(model, args.kind, part, step=step, config=cfg)
    wall = time.perf_counter() - t_train
    metrics = {"kind": args.kind, "checkpoint": str(ckpt), "gpu": gpu, "versions": versions(), "parameters": n_params, "steps": steps,
               "batch": tc["batch"], "wall_seconds": wall, "seed": tc["seed"], "horizon": horizon,
               "dataset": {"path": cfg["dataset"], **{s: {"scenes": len(sc), "transitions": len(data[s]),
                                                         "families": _families(sc)} for s, sc in scenes.items()}},
               "final_val": rec, "config": cfg}
    (out / f"{args.kind}_metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    part.replace(ckpt)
    print(f"done in {wall:.0f} s; checkpoint {ckpt}", flush=True)


def _families(scenes):
    from collections import Counter
    return dict(Counter(s.meta.get("family") for s in scenes))


if __name__ == "__main__":
    main()
