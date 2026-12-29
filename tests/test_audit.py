"""The audit's measurements: pair readouts, per-scene AUROC, layer latents, copy baselines (CPU only)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_rbd.data.transitions import DYN_DIM, Scene, Transitions, collate  # noqa: E402
from jepa_rbd.models.jepa import JEPA, ModelConfig, Supervised  # noqa: E402
from jepa_rbd.probes.audit import (FEATURE_GROUPS, ahead_sets, bootstrap, copy_errors, difference,  # noqa: E402
                                   encode_predicted, fit_probes, no_change_errors, ratio, score_scenes, summary)
from jepa_rbd.probes.gate import cluster_counts, per_scene, scene_counts, win_matrix, within  # noqa: E402
from jepa_rbd.probes.linear import READOUTS, Logistic, auroc, encode_frames, probe_sets, sym  # noqa: E402
from test_gate import scored  # noqa: E402
from test_phase1 import cube_traj, small_batch  # noqa: E402


def test_readouts_are_symmetric_and_the_gate_one_is_sym():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    np.testing.assert_array_equal(READOUTS["sum_prod"](a, b), sym(a, b))
    for name, width in (("sum_prod", 8), ("absdiff_prod", 8), ("sum_absdiff_prod", 12)):
        assert READOUTS[name](a, b).shape == (5, width)
        np.testing.assert_array_equal(READOUTS[name](a, b), READOUTS[name](b, a))


def test_a_difference_label_needs_the_difference_readout():
    """'The two bodies differ' is linear in |a − b| but, for inputs symmetric about zero, not in [a + b, a ⊙ b]."""
    from jepa_rbd.probes.linear import fit_logistic
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(4000, 1)), rng.normal(size=(4000, 1))
    y = np.abs(a - b)[:, 0] > 1.0
    got = {}
    for name in ("sum_prod", "sum_absdiff_prod"):
        x = READOUTS[name](a, b)
        got[name] = auroc(fit_logistic(x[:3000], y[:3000], 1e-3).score(x[3000:]), y[3000:])
    assert got["sum_absdiff_prod"] > 0.99 and got["sum_prod"] < 0.9


def test_per_scene_is_the_mean_of_the_scenes_own_aurocs():
    score, label, scene = scored()
    wins = win_matrix(score, label, scene, 6)
    own = [auroc(score[scene == s], label[scene == s]) for s in range(1, 6)]     # scene 0 has no positives
    assert per_scene(wins, np.ones((1, 6)))[0] == pytest.approx(np.mean(own), abs=1e-12)
    c = np.array([[3.0, 0, 2, 0, 0, 1]])                                         # scene 0 drawn, but it has no vote
    assert per_scene(wins, c)[0] == pytest.approx((2 * own[1] + own[4]) / 3, abs=1e-12)
    shifted = win_matrix(score + 10.0 * scene, label, scene, 6)                  # ranking whole scenes changes nothing
    assert per_scene(shifted, c)[0] == pytest.approx(per_scene(wins, c)[0], abs=1e-12)
    assert np.isnan(per_scene(wins, np.eye(6)[:1])[0])


def test_per_scene_gives_a_large_scene_one_vote():
    rng = np.random.default_rng(0)
    scene = np.concatenate([np.zeros(2000, int), np.ones(40, int)])
    label = rng.random(len(scene)) < 0.5
    score = np.where(scene == 0, label + 0.0, -(label + 0.0))                    # scene 0 perfect, scene 1 reversed
    wins, one = win_matrix(score, label, scene, 2), np.ones((1, 2))
    assert per_scene(wins, one)[0] == pytest.approx(0.5)
    assert within(wins, one)[0] > 0.99


def test_bootstrap_summary_and_paired_difference():
    score, label, scene = scored()
    counts = scene_counts(6, 200, seed=0)
    a = bootstrap([win_matrix(score, label, scene, 6)], counts)
    b = bootstrap([win_matrix(score - 5.0 * label, label, scene, 6)], counts)     # positives pushed below negatives
    assert set(a) == {"pooled", "within", "per_scene"} and a["pooled"][0] == pytest.approx(auroc(score, label))
    assert summary(a)["pooled"]["ci95"][0] <= a["pooled"][0] <= summary(a)["pooled"]["ci95"][1]
    d = difference(a, b)
    assert d["pooled"]["verdict"] == "better" and d["per_scene"]["verdict"] == "better"
    assert difference(a, a)["pooled"] == {"mean": 0.0, "ci95": [0.0, 0.0], "verdict": "undecided"}


def test_hidden_is_the_encoder_cut_before_the_norm():
    torch.manual_seed(0)
    enc = JEPA(ModelConfig(dim=32, depth=2, heads=4, predictor_depth=1)).eval().encoder
    b = small_batch()
    args = (b["x0"], b["pair0"], b["mask"])
    torch.testing.assert_close(enc.norm(enc.hidden(*args, 2)) * b["mask"][..., None], enc(*args))
    torch.testing.assert_close(enc.hidden(*args, 0), enc.embed(b["x0"]) * b["mask"][..., None])
    assert not torch.allclose(enc.hidden(*args, 0), enc.hidden(*args, 1))


def test_score_scenes_in_chunks_matches_probe_sets():
    torch.manual_seed(0)
    enc = JEPA(ModelConfig(dim=16, depth=1, heads=4, predictor_depth=1)).eval().encoder
    scenes = [Scene.from_trajectory(cube_traj(B=3)), Scene.from_trajectory(cube_traj(B=2))]
    frames = [[0, 1, 2], [0, 2]]
    g = torch.Generator().manual_seed(1)
    clf = {r: {p: Logistic(torch.zeros(w), torch.ones(w), torch.randn(w, generator=g), torch.zeros(()))
               for p in ("contact", "glue_broken")} for r, w in (("sum_prod", 32), ("sum_absdiff_prod", 48))}
    whole = score_scenes(enc, clf, scenes, frames)
    chunked = score_scenes(enc, clf, scenes, frames, max_rows=1)                 # one frame at a time
    for r in clf:
        sets = probe_sets(scenes, frames, encode_frames(enc, scenes, frames), READOUTS[r])
        for p in clf[r]:
            s, y, idx = whole[r][p]
            np.testing.assert_allclose(s, clf[r][p].score(sets[p][0]), atol=1e-5)
            np.testing.assert_array_equal(y, sets[p][1])
            np.testing.assert_allclose(chunked[r][p][0], s, atol=1e-5)
            np.testing.assert_array_equal(chunked[r][p][2], idx)
    assert whole["sum_prod"]["contact"][2].tolist() == [0] * 9 + [1] * 2         # 3 pairs × 3 frames, 1 pair × 2


def test_fit_probes_fits_what_is_asked():
    torch.manual_seed(0)
    enc = JEPA(ModelConfig(dim=16, depth=1, heads=4, predictor_depth=1)).eval().encoder
    scenes = {s: [Scene.from_trajectory(cube_traj(B=3))] for s in ("train", "val")}
    frames = {s: [[0, 1, 2]] for s in scenes}
    clf = fit_probes(enc, scenes, frames, {"sum_prod": ("contact", "glue_broken"), "absdiff_prod": ("contact",)})
    assert {r: sorted(v) for r, v in clf.items()} == {"sum_prod": ["contact", "glue_broken"], "absdiff_prod": ["contact"]}
    assert clf["sum_prod"]["contact"].w.shape == (32,)


def test_copy_errors_against_a_direct_sum():
    torch.manual_seed(0)
    model = JEPA(ModelConfig(dim=16, depth=1, heads=4, predictor_depth=1)).eval()
    b = small_batch()                                                            # scenes 0 (2 bodies) and 1 (3 bodies)
    got = copy_errors(model, [b], n_scenes=2)
    m = b["mask"]
    with torch.no_grad():
        z0 = model.encoder(b["x0"], b["pair0"], m)
        z1 = model.target(b["x1"], b["pair1"], m)
        err = ((model.predictor(z0, b["action"], b["pair0"], m) - z1) ** 2).mean(-1)
    assert got["counts"]["all"].tolist() == [6.0, 9.0]                           # 3 transitions × bodies
    assert got["sums"]["predictor"]["all"].sum() == pytest.approx(float(err[m].sum()), rel=1e-5)
    np.testing.assert_array_equal(got["counts"]["moving"] + got["counts"]["slow"], got["counts"]["all"])
    assert got["counts"]["kicked"].tolist() == [1.0, 1.0]                        # cube_traj kicks body 0 at frame 1
    assert got["sums"]["predictor_no_action"]["kicked"].sum() != got["sums"]["predictor"]["kicked"].sum()
    assert got["target_variance"] == pytest.approx(float(z1[m].double().var(0, correction=0).mean()), rel=1e-6)
    still = {**b, "x1": b["x0"], "pair1": b["pair0"]}                            # nothing changes: repeating is exact
    assert copy_errors(model, [still], n_scenes=2)["sums"]["repeat"]["all"].sum() == pytest.approx(0.0, abs=1e-9)


def test_no_change_errors_add_up_to_the_training_loss():
    torch.manual_seed(0)
    model = Supervised(ModelConfig(dim=16, depth=1, heads=4, predictor_depth=1)).eval()
    b = small_batch()
    got = no_change_errors(model, [b], n_scenes=2)
    with torch.no_grad():
        loss, _ = model(b)
    total = sum(got["sums"]["model"][g].sum() for g in FEATURE_GROUPS)
    assert total / got["count"].sum() == pytest.approx(float(loss), rel=1e-5)
    nothing = float(((b["target"] ** 2).sum(-1) / DYN_DIM)[b["mask"]].sum())
    assert sum(got["sums"]["no_change"][g].sum() for g in FEATURE_GROUPS) == pytest.approx(nothing, rel=1e-5)


def test_ratio_with_interval():
    num, den = np.array([1.0, 2.0, 3.0]), np.array([2.0, 4.0, 6.0])
    r = ratio(num, den, scene_counts(3, 100, seed=0))
    assert r["value"] == pytest.approx(0.5) and r["ci95"] == pytest.approx([0.5, 0.5])


def test_cluster_counts_move_a_scenes_runs_together():
    cluster = np.array(["wall", "tube", "wall", "pile", "wall"])
    c = cluster_counts(cluster, 300, seed=0)
    assert c.shape == (300, 5)
    np.testing.assert_array_equal(c[:, 0], c[:, 2])
    np.testing.assert_array_equal(c[:, 0], c[:, 4])
    np.testing.assert_array_equal(c[:, [0, 1, 3]].sum(1), np.full(300, 3.0))     # three clusters drawn each time
    assert (c[:, 0] != c[:, 1]).any()


def test_ahead_sets_label_intact_bonds_by_what_comes():
    s = Scene.from_trajectory(cube_traj())                                       # the bond is intact at frames 0, 1 only
    z = [{f: s.x[f] for f in range(4)}]
    x, y, idx = ahead_sets([s], [[0, 1]], z, horizons=(1, 2))
    assert y[1].tolist() == [False, True] and y[2].tolist() == [True, True] and idx.tolist() == [0, 0]
    np.testing.assert_array_equal(x[1], sym(s.x[1, 0], s.x[1, 1]))
    x, y, idx = ahead_sets([s], [[0, 1, 2]], z, horizons=(1,))                   # at frame 2 it is already broken
    assert len(x) == 2
    with pytest.raises(IndexError):
        ahead_sets([s], [[1]], z, horizons=(3,))
    s.meta = {"family": "stack"}
    assert len(ahead_sets([s], [[0, 1]], z, horizons=(1,))[0]) == 0


def test_encode_predicted_sees_the_action():
    torch.manual_seed(0)
    model = JEPA(ModelConfig(dim=16, depth=1, heads=4, predictor_depth=1)).eval()
    s = Scene.from_trajectory(cube_traj())                                       # body 0 is kicked at frame 1
    got = encode_predicted(model, [s], [[0, 1, 2]])[0]
    b = collate([Transitions([s])[1]])
    with torch.no_grad():
        z0 = model.encoder(b["x0"], b["pair0"], b["mask"])
        want = model.predictor(z0, b["action"], b["pair0"], b["mask"])[0]
        blind = model.predictor(z0, torch.zeros_like(b["action"]), b["pair0"], b["mask"])[0]
    np.testing.assert_allclose(got[1], want.numpy(), atol=1e-5)
    assert np.abs(got[1] - blind.numpy()).max() > 1e-4
    assert sorted(got) == [0, 1, 2] and got[0].shape == (2, 16)


def test_bootstrap_weight_keeps_a_subset_of_scenes():
    score, label, scene = scored()
    wins, counts = [win_matrix(score, label, scene, 6)], scene_counts(6, 50, seed=0)
    keep = np.array([0, 1, 1, 0, 0, 1])
    part = np.isin(scene, [1, 2, 5])
    got = bootstrap(wins, counts, keep)
    assert got["pooled"][0] == pytest.approx(auroc(score[part], label[part]), abs=1e-12)
    np.testing.assert_allclose(got["pooled"][1], bootstrap(wins, counts * keep)["pooled"][1])
