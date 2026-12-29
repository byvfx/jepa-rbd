"""The gate check's scene bootstrap and its broken-glue references (CPU only)."""
import numpy as np
import pytest

pytest.importorskip("torch")

from jepa_rbd.data.transitions import Scene  # noqa: E402
from jepa_rbd.probes.gate import (bond_inputs, bond_opening, fit_pair_mlp, interval, pooled, scene_counts,  # noqa: E402
                                  verdict, win_matrix, within)
from jepa_rbd.probes.linear import auroc, probe_sets  # noqa: E402
from test_phase1 import cube_traj  # noqa: E402


def scored(n=6, seed=0):
    rng = np.random.default_rng(seed)
    scene = np.repeat(np.arange(n), 50)
    label = rng.random(len(scene)) < 0.1 + 0.1 * scene
    label[scene == 0] = False                                       # a scene with no positives, as most glued ones
    return np.round(rng.normal(size=len(scene)) + label, 1), label, scene    # rounded: ties


def test_pooled_equals_auroc_with_ties():
    score, label, scene = scored()
    wins = win_matrix(score, label, scene, 6)
    assert pooled(wins, np.ones((1, 6)))[0] == pytest.approx(auroc(score, label), abs=1e-12)


def test_resample_equals_auroc_of_the_repeated_scenes():
    score, label, scene = scored()
    wins = win_matrix(score, label, scene, 6)
    for c in scene_counts(6, 5, seed=1):
        idx = np.concatenate([np.flatnonzero(scene == s) for s in range(6) for _ in range(int(c[s]))])
        assert pooled(wins, c[None])[0] == pytest.approx(auroc(score[idx], label[idx]), abs=1e-12)


def test_within_ignores_scene_offsets():
    score, label, scene = scored()
    one = np.ones((1, 6))
    shifted = score + 10.0 * scene                                  # ranks whole scenes, nothing inside them
    assert within(win_matrix(score, label, scene, 6), one)[0] == pytest.approx(
        within(win_matrix(shifted, label, scene, 6), one)[0], abs=1e-12)


def test_scene_counts_and_no_positives():
    c = scene_counts(7, 100, seed=0)
    assert c.shape == (100, 7) and (c.sum(1) == 7).all()
    score, label, scene = scored()
    only_first = np.eye(6)[:1]                                      # a resample of the scene without positives
    assert np.isnan(pooled(win_matrix(score, label, scene, 6), only_first)[0])


def test_interval_and_verdict():
    lo, hi = interval(np.arange(1001) / 1000)
    assert (lo, hi) == pytest.approx((0.025, 0.975))
    assert [verdict(0.1, 0.2), verdict(-0.2, -0.1), verdict(-0.1, 0.1)] == ["better", "worse", "undecided"]


def test_opening_is_zero_under_a_shared_rigid_motion():
    t = cube_traj()
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    t.A[:] = R
    t.p[:] = t.com_rest @ R.T + [3.0, 1.0, -2.0]
    np.testing.assert_allclose(bond_opening(t), 0.0, atol=1e-12)
    t.p[2, 1] += [0, 0.05, 0]                                       # pull the second body 5 cm away at frame 2
    np.testing.assert_allclose(bond_opening(t)[:, 0], [0, 0, 0.05, 0], atol=1e-12)


def test_opening_sees_a_hinge():
    t = cube_traj()                                                 # the second cube spins in place, 0.3 rad a frame
    t.p[:] = t.com_rest
    np.testing.assert_allclose(bond_opening(t)[:, 0], [2 * 0.25 * np.sin(0.15 * f) for f in range(4)], atol=1e-12)


def test_bond_inputs_match_the_probe_rows():
    s = Scene.from_trajectory(cube_traj())
    x, y = bond_inputs([s], [[0, 2]])
    np.testing.assert_array_equal(y, probe_sets([s], [[0, 2]], [{0: s.x[0], 2: s.x[2]}])["glue_broken"][1])
    np.testing.assert_array_equal(x[1, 0, :25], s.x[2, 0])
    np.testing.assert_array_equal(x[1, 1, :25], s.x[2, 1])          # the swapped copy


def test_pair_mlp_learns_a_nonlinear_symmetric_label():
    rng = np.random.default_rng(0)
    half = rng.normal(size=(3000, 2, 1)).astype(np.float32)
    x = np.concatenate([half, half[:, ::-1]], -1)
    y = np.abs(half[:, 0, 0] - half[:, 1, 0]) > 1.0
    score = fit_pair_mlp((x[:2000], y[:2000]), (x[2000:2500], y[2000:2500]), seed=0, batch=256, epochs=20)
    assert auroc(score(x[2500:]), y[2500:]) > 0.95
    np.testing.assert_allclose(score(x[:5]), score(x[:5, ::-1].copy()), atol=1e-5)
