"""Read-only audit of the datasets' meta (no arrays beyond meta and a few small ones)."""
import json, sys, collections
from pathlib import Path
import numpy as np
root = Path("/mnt/c/jepa-rbd/data")
def metas(folder):
    out = []
    for p in sorted(folder.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            m = json.loads(str(d["meta"]))
            m["_file"] = p.name
            m["_broken_end"] = int(d["broken"][-1])
            m["_bodies"] = int(d["p"].shape[1]); m["_frames"] = int(d["p"].shape[0])
            m["_has_c"] = "constraint_active" in d.files
            m["_dt"] = float(d["dt"])
        out.append(m)
    return out
C = collections.Counter
for ds in ("phase0_v1", "phase0_v2"):
    print("=====", ds)
    seeds = {}
    for split in ("train", "val", "test"):
        ms = metas(root / ds / split)
        seeds[split] = {m["seed"] for m in ms}
        print(split, len(ms), "families", dict(C(m["family"] for m in ms)))
        print("  rodeo_commit", dict(C(m.get("rodeo_commit") for m in ms)))
        print("  gpu", dict(C(m.get("gpu") for m in ms)), "shard", dict(C(m.get("shard") for m in ms)), "jobs", dict(C(m.get("jobs") for m in ms)))
        print("  with constraints", sum(m["_has_c"] for m in ms), "with breaks", sum(m["_broken_end"] > 0 for m in ms),
              "glued", sum(m["family"] == "glued" for m in ms), "glued with breaks", sum(m["family"] == "glued" and m["_broken_end"] > 0 for m in ms))
        print("  frames", dict(C(m["_frames"] for m in ms)), "dt", dict(C(round(m["_dt"], 6) for m in ms)), "bodies max", max(m["_bodies"] for m in ms))
        unc = [m["unconverged_steps"] for m in ms]
        print("  unconverged steps: trajectories with any", sum(u > 0 for u in unc), "max", max(unc), "total", sum(unc), "of", 240 * len(ms))
        print("  seed range", min(seeds[split]), max(seeds[split]), "split meta", dict(C(m.get("split") for m in ms)), "status", dict(C(m.get("status") for m in ms)))
        cfgs = C(json.dumps({k: m["rollout_config"].get(k) for k in ("constraint_fraction", "glue_strength", "glue_unbreakable", "worlds_per_batch", "fps", "stride", "seconds", "kicks", "solver", "contact", "density")}, sort_keys=True) for m in ms)
        print("  distinct rollout configs", len(cfgs)); [print("   ", n, c) for c, n in cfgs.items()]
        if split == "test":
            s = sorted(seeds[split]); print("  test seeds present: first", s[:5], "last", s[-5:], "missing count", 200 - len(s))
            missing = sorted(set(range(2000000, 2000200)) - seeds[split]); print("  missing", missing[:60])
    print("overlap", seeds["train"] & seeds["val"], seeds["train"] & seeds["test"], seeds["val"] & seeds["test"])
    reps = [json.loads(l) for p in (root / ds / "reports").glob("*.jsonl") for l in p.read_text().splitlines()]
    print("reports", len(reps), "status", dict(C(r["status"].split(" at ")[0] for r in reps)), "by split", dict(C((r["split"], r["status"] == "complete") for r in reps)))
    print("failed kinds", dict(C(r["kind"] for r in reps if r["status"] != "complete")))
# laptop shard copies identical to merged dataset?
import hashlib
a, b = root / "phase0_v2_laptop_shard0" / "train", root / "phase0_v2" / "train"
same = diff = miss = 0
for p in sorted(a.glob("*.npz")):
    q = b / p.name
    if not q.exists(): miss += 1; continue
    if hashlib.sha1(p.read_bytes()).digest() == hashlib.sha1(q.read_bytes()).digest(): same += 1
    else: diff += 1
print("laptop shard vs merged v2: same", same, "different", diff, "missing", miss)
# rodeo scenes
ms = metas(root / "rodeo_scenes" / "rodeo_scenes")
print("rodeo_scenes", len(ms), dict(C(m["family"] for m in ms)), "fps", dict(C(round(1 / m["_dt"], 2) for m in ms)), "frames", sorted(C(m["_frames"] for m in ms).items()))
big = sorted(ms, key=lambda m: -m["_bodies"])[:5]
print("largest", [(m["scene"], m["_bodies"], m["_frames"]) for m in big])
tot = sum(m["_bodies"] * (m["_bodies"] - 1) // 2 * len(range(0, m["_frames"] - 1, 8)) for m in ms)
for m in big[:2]:
    print(m["scene"], "share of probed pairs", m["_bodies"] * (m["_bodies"] - 1) // 2 * len(range(0, m["_frames"] - 1, 8)) / tot)
