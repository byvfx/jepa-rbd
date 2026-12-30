import json, numpy as np
from pathlib import Path
R = Path("/mnt/c/jepa-rbd/results")
# training logs
for run in ("2026-12-25_phase1_jepa_v1",):
    for kind in ("jepa", "supervised"):
        rows = [json.loads(l) for l in (R / run / f"{kind}_log.jsonl").read_text().splitlines()]
        val = [r for r in rows if r["split"] == "val"]
        keys = [k for k in val[0] if k not in ("step", "split")]
        print(run, kind, "val rows", len(val), keys)
        for r in val:
            if r["step"] in (1000, 2000, 5000, 10000, 15000, 18000, 19000, 20000):
                print("  ", r["step"], {k: round(r[k], 4) for k in keys})
for f in sorted(R.glob("*/*_metrics.json")):
    d = json.load(open(f))
    print(f.parent.name, d["kind"], d["gpu"], d["parameters"], d["steps"], round(d["wall_seconds"]), "seed", d["seed"],
          {k: (v["scenes"], v["transitions"]) for k, v in d["dataset"].items() if isinstance(v, dict)},
          {k: round(v, 4) for k, v in d["final_val"].items() if isinstance(v, float)})
# videos: medians and worst
for run in ("2026-12-26_phase1_videos_rodeo", "2026-12-28_phase1_videos_rodeo_v2"):
    d = json.load(open(R / run / "metrics.json"))
    sc = d["scenes"]
    print(run, len(sc), "seconds", round(d["seconds"]), "cuts", d["cuts"])
    for p in ("glue_broken", "rest", "contact"):
        a = np.array([v["probes"][p]["auroc"] for v in sc.values() if p in v["probes"]], float)
        f = np.array([v["probes"][p]["f1_top_k"] for v in sc.values() if p in v["probes"]], float)
        c = np.array([v["probes"][p]["f1_v1_cut"] for v in sc.values() if p in v["probes"]], float)
        ok = ~np.isnan(a)
        print("  ", p, "n", int(ok.sum()), "median auroc", round(float(np.nanmedian(a)), 3), "median f1 topk", round(float(np.nanmedian(f)), 3),
              "below chance", int((a[ok] < 0.5).sum()), "f1 at cut < 0.01:", int((np.nan_to_num(c) < 0.01).sum()), "of", len(c))
        worst = sorted(((v["probes"][p]["auroc"], k) for k, v in sc.items() if p in v["probes"] and v["probes"][p]["auroc"] == v["probes"][p]["auroc"]))[:4]
        print("     worst", [(k, round(x, 2)) for x, k in worst])
    print("   pile500", {p: {k: round(x, 3) for k, x in v.items()} for p, v in sc["pile500"]["probes"].items()})
# phase0 data summaries
for run in ("2026-12-21_phase0_data", "2026-12-28_phase0_data"):
    d = json.load(open(R / run / "metrics.json"))
    print(run, d.get("rodeo_commit"), d.get("gpus"), "failed", len(d["failed"]))
    for s, v in d["splits"].items():
        print("  ", s, {k: v[k] for k in ("trajectories", "families", "with_constraints", "with_breaks", "megabytes", "seconds_per_trajectory", "failed", "tried") if k in v})
d = json.load(open(R / "2026-12-22_phase0_glue_sweep/metrics.json"))
print("glue sweep", d["rodeo_commit"], d["worlds"], d["complete"], round(d["seconds_per_world"]), d["peak_stress"], d["peak_stress_by_kind"], d["rodeo_draw"], d["candidates"])
d = json.load(open(R / "2026-12-26_rodeo_scenes/metrics.json"))
print("rodeo scenes", d["scenes"], d["families"], d["glued_with_breaks"], round(d["seconds"]), len(d["left_out"]), d["gpu"])
g = json.load(open(R / "2026-12-28_phase1_gate_check/metrics.json"))
print("gate", g["device"], g["seeds"], g["probe_scenes"], round(g["wall_seconds"]), {t: v["gate"] for t, v in g["tests"].items()})
for name in ("2026-12-25_phase1_jepa_v1", "2026-12-26_phase1_probes_v1_laptop", "2026-12-28_phase1_jepa", "2026-12-28_phase1_jepa_laptop", "2026-12-28_phase1_jepa_rodeo_scenes_laptop", "2026-12-26_phase1_jepa_v1_rodeo_scenes"):
    d = json.load(open(R / name / "probes.json"))
    print(name, d["device"], d["scenes"], d.get("test"), d["checkpoints"], {k: round(v, 1) for k, v in d["erank"].items()},
          "glue test n", d["probes"]["jepa"]["glue_broken"]["test"], "pos rate", round(d["probes"]["jepa"]["glue_broken"]["test_positive_rate"], 3),
          "l2", {r: {p: v[p].get("l2") for p in v} for r, v in d["probes"].items()})
