"""Phase 1 videos: each scene's true motion, its labels on the left and the JEPA probes' reading on the right.

    python experiments/phase1_videos.py [--config configs/phase1_videos_rodeo.yaml] [--only <scene> ...]

Probes (contact, glue broken, rest) are fitted on the frozen JEPA latents as in phase1_probes.py (the base config's
probes: section) and applied to every frame. Both panels show the true poses, so the comparison is what the latent
says about the scene, not a rollout. Drawn: body colour (static grey, resting blue, moving orange), body–body contacts
as black lines between centres, glue bonds green (intact) or red (broken; hidden once the pieces are far apart). On the
right, a wrong yes/no is drawn in magenta: a missed or false contact, a bond with the wrong state, a body.
Yes/no on the right: each scene's top k scores per probe, k its true positive count (see read_scene); the best-F1 cut
from the base config's val scenes is reported too (key `f1_v1_cut`, named when only v1 existed). Writes <scene>.mp4 and metrics.json to results/<date>_<name>/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
PROBES = ("contact", "glue_broken", "rest")
STATIC, REST, MOVING, WRONG = "#7f7f7f", "#9ecae1", "#fdae6b", "#e7298a"


def fit_probes(cfg, model, device):
    """{probe: (Logistic, cut)} fitted on the base config's train scenes, L2 and cut picked on its val scenes."""
    from jepa_rbd.data.transitions import load_scenes, split_paths
    from jepa_rbd.probes.linear import encode_frames, f1_threshold, fit_probe, probe_sets
    pc = cfg["probes"]
    rng = np.random.default_rng(pc["seed"])
    sets = {}
    for split in ("train", "val"):                    # the same scenes as phase1_probes.py: same seed, drawn in the same order
        paths = split_paths(REPO / cfg["dataset"], split)
        n = pc["scenes"][split]
        paths = [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]
        scenes = load_scenes(paths)
        frames = [list(range(0, s.frames - 1, pc["frame_every"])) for s in scenes]
        sets[split] = probe_sets(scenes, frames, encode_frames(model.latents, scenes, frames, device))
    out = {}
    for p in PROBES:
        clf, l2 = fit_probe(sets["train"][p], sets["val"][p], device=device)
        out[p] = (clf, f1_threshold(clf.score(sets["val"][p][0]), sets["val"][p][1]))
        print(f"{p}: l2 {l2:g}, cut {out[p][1]:.3f}", flush=True)
    return out


def f1(pred, true):
    tp = (pred & true).sum()
    return float(2 * tp / max(pred.sum() + true.sum(), 1)) if true.any() or pred.any() else float("nan")


def top_k_cut(score, label):
    """The cut that marks exactly as many positives as the labels have (ties aside): what ranking alone gets right."""
    k = int(label.sum())
    if k == 0:
        return float("inf")
    s = np.sort(score)[::-1]
    return float(s[k]) if k < len(s) else float(s[-1]) - 1.0


def read_scene(s, z, probes):
    """Per frame: true and predicted contact pairs, bond states, resting bodies; and per-scene scores.

    Predictions use a per-scene cut at the true positive count (`top_k_cut`): the val cut does not transfer to these
    scenes (the score scale shifts), so a fixed cut shows calibration, not what the latent knows. F1 at the val cut is
    reported beside it (`f1_v1_cut`)."""
    from jepa_rbd.probes.linear import auroc, sym
    B, free = s.bodies, ~s.static
    iu, ju = np.triu_indices(B, 1)
    glued = s.constraint_active is not None and s.meta.get("family") == "glued"
    bonds = (s.constraint_a[s.constraint_b >= 0], s.constraint_b[s.constraint_b >= 0]) if glued else None
    sc = {p: [] for p in PROBES}
    lab = {p: [] for p in PROBES}
    for f in range(s.frames):
        zf, cm = z[f], s.contact_matrix(f)
        clf = probes["contact"][0]
        sc["contact"].append(np.concatenate([clf.score(sym(zf[iu[k:k + 200_000]], zf[ju[k:k + 200_000]]))
                                             for k in range(0, max(len(iu), 1), 200_000)]))   # pile500: 125k pairs
        lab["contact"].append(cm[iu, ju])
        sc["rest"].append(probes["rest"][0].score(zf))
        lab["rest"].append(s.resting(f))
        if glued:
            a, b = bonds
            sc["glue_broken"].append(probes["glue_broken"][0].score(sym(zf[a], zf[b])))
            lab["glue_broken"].append(~s.constraint_active[f, s.constraint_b >= 0])
    scores, pred = {}, {}
    for p in PROBES:
        if not sc[p]:
            continue
        S, L = np.stack(sc[p]), np.stack(lab[p])
        keep = np.broadcast_to(free, S.shape) if p == "rest" else np.ones(S.shape, bool)
        cut = top_k_cut(S[keep], L[keep])
        pred[p] = (S > cut) & keep
        scores[p] = {"auroc": auroc(S[keep], L[keep]), "f1_top_k": f1(pred[p][keep], L[keep]),
                     "f1_v1_cut": f1(S[keep] > probes[p][1], L[keep]), "positive_rate": float(L[keep].mean())}
    rows = []
    for f in range(s.frames):
        row = {"contact": lab["contact"][f], "contact_pred": pred["contact"][f],
               "rest": lab["rest"][f], "rest_pred": pred["rest"][f]}
        if glued:
            row["broken"], row["broken_pred"] = lab["glue_broken"][f], pred["glue_broken"][f]
        rows.append(row)
    return rows, (iu, ju), bonds, scores


def render(t, s, rows, pairs, bonds, out_path, size, title):
    import imageio_ffmpeg
    import pyvista as pv
    from rodeo.io.export import world_points

    data = {"vertex_body": t.vertex_body, "rest_points": t.rest_points, "com_rest": t.com_rest, "p": t.p, "A": t.A}
    faces = t.faces
    cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
    body_of_face = t.vertex_body[faces[:, 0]]
    p0 = world_points(data, 0)
    lo, hi = p0.min(0), p0.max(0)
    lo[1] = min(lo[1], 0.0)
    centre, span = (lo + hi) / 2, max(float((hi - lo).max()), 0.3)
    cam = [tuple(centre + span * np.array([1.3, 0.8, 1.7])), tuple(centre), (0, 1, 0)]
    near = 1.5 * (s.radius[:, None] + s.radius[None, :])

    plot = pv.Plotter(shape=(1, 2), window_size=tuple(size), off_screen=True, border=False)
    meshes = []
    for col, label in ((0, "truth"), (1, "JEPA probes (magenta: wrong)")):
        plot.subplot(0, col)
        plot.set_background("white")
        m = pv.PolyData(p0.copy(), cells)
        m.cell_data["rgb"] = np.zeros((len(faces), 3), np.uint8)
        plot.add_mesh(m, scalars="rgb", rgb=True, opacity=0.55, show_edges=False, smooth_shading=False)
        plot.add_mesh(pv.Plane(center=(centre[0], 0.0, centre[2]), direction=(0, 1, 0), i_size=4 * span,
                               j_size=4 * span), color="#e5e5e5")
        plot.add_text(f"{title}\n{label}" if col == 0 else label, font_size=9, color="black")
        if col == 0:
            plot.add_text("bodies: blue resting, orange moving, grey static   lines: black contact, green bond, red broken",
                          position="lower_left", font_size=8, color="black")
        else:
            plot.add_text("probe marks each scene's top k (k = true count)", position="lower_left", font_size=8,
                          color="black")
        plot.camera_position = cam
        meshes.append(m)
    plot.link_views()

    rgb = lambda hexes: (np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in hexes], np.uint8))
    palette = {k: rgb([v])[0] for k, v in (("static", STATIC), ("rest", REST), ("moving", MOVING), ("wrong", WRONG))}

    def lines(i, j, colours, p, name, col):
        plot.subplot(0, col)
        if len(i) == 0:
            plot.remove_actor(name)
            return
        pts = np.concatenate([p[i], p[j]])
        n = len(i)
        poly = pv.PolyData(pts, lines=np.column_stack([np.full(n, 2), np.arange(n), np.arange(n) + n]).ravel())
        poly.cell_data["rgb"] = colours
        plot.add_mesh(poly, scalars="rgb", rgb=True, line_width=3, name=name, reset_camera=False)

    w, h = size
    proc = subprocess.Popen(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(float(t.fps)), "-i", "-", "-pix_fmt", "yuv420p", str(out_path)],
        stdin=subprocess.PIPE)
    iu, ju = pairs
    black, green, red = rgb(["#000000"])[0], rgb(["#2ca02c"])[0], rgb(["#d62728"])[0]
    for f, r in enumerate(rows):
        pts = world_points(data, f)
        p = t.p[f]
        for col, (m, rest) in enumerate(zip(meshes, (r["rest"], r["rest_pred"]))):
            body = np.where(s.static[:, None], palette["static"], np.where(rest[:, None], palette["rest"], palette["moving"]))
            if col == 1:
                body = np.where(((r["rest_pred"] != r["rest"]) & ~s.static)[:, None], palette["wrong"], body)
            m.points[:] = pts
            m.cell_data["rgb"] = body[body_of_face].astype(np.uint8)
        true_c = r["contact"]
        lines(iu[true_c], ju[true_c], np.tile(black, (true_c.sum(), 1)), p, "contacts", 0)
        shown = true_c | r["contact_pred"]
        ok = (r["contact_pred"] == true_c)[shown]
        lines(iu[shown], ju[shown], np.where(ok[:, None], black, palette["wrong"]), p, "contacts", 1)
        if bonds is not None:
            a, b = bonds
            keep = ~r["broken"] | (np.linalg.norm(p[a] - p[b], axis=-1) < near[a, b])
            lines(a[keep], b[keep], np.where(r["broken"][keep, None], red, green), p, "bonds", 0)
            pred = r["broken_pred"][keep]
            colours = np.where(pred[:, None], red, green)
            colours = np.where((pred != r["broken"][keep])[:, None], palette["wrong"], colours)
            lines(a[keep], b[keep], colours, p, "bonds", 1)
        plot.render()
        proc.stdin.write(np.ascontiguousarray(plot.screenshot(return_img=True)[:, :, :3]).tobytes())
    proc.stdin.close()
    proc.wait()
    plot.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs/phase1_videos_rodeo.yaml"))
    ap.add_argument("--only", nargs="*", default=None, help="scene names (file stems) to render")
    args = ap.parse_args()
    vc = yaml.safe_load(Path(args.config).read_text())
    cfg = yaml.safe_load((REPO / vc["base"]).read_text())

    from jepa_rbd.data.format import load
    from jepa_rbd.data.transitions import Scene
    from jepa_rbd.models.jepa import load_model
    from jepa_rbd.probes.linear import encode_frames

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model, _ = load_model(REPO / vc["checkpoint"], device)
    probes = fit_probes(cfg, model, device)
    out = REPO / "results" / f"{date.today().isoformat()}_{vc['name']}"
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((REPO / vc["scenes"]).glob("*.npz"))
    if args.only:
        paths = [p for p in paths if p.stem in set(args.only)]
    summary = {"config": vc, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
               "cuts": {p: probes[p][1] for p in PROBES}, "scenes": {}}
    for path in paths:
        ts = time.perf_counter()
        t = load(path)
        s = Scene.from_trajectory(t)
        z = encode_frames(model.latents, [s], [list(range(s.frames))], device, batch=max(1, 4096 // s.bodies))[0]
        rows, pairs, bonds, scores = read_scene(s, z, probes)
        fam = s.meta.get("family", "?")
        title = f"{path.stem} ({fam}, {s.bodies} bodies)  AUROC " + "  ".join(
            f"{k} {v['auroc']:.2f}" for k, v in scores.items())
        render(t, s, rows, pairs, bonds, out / f"{path.stem}.mp4", vc["size"], title)
        summary["scenes"][path.stem] = {"family": fam, "bodies": s.bodies, "frames": s.frames, "probes": scores,
                                        "seconds": time.perf_counter() - ts}
        print(f"{path.stem}: {json.dumps({p: round(v['auroc'], 3) for p, v in scores.items()})} in {time.perf_counter() - ts:.0f} s", flush=True)
    summary["seconds"] = time.perf_counter() - t0
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"{len(paths)} videos in {out} ({summary['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
