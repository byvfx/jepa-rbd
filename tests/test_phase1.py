"""Phase 1: transition features, collation, model losses, EMA, collapse metric, probe scores (CPU only)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jepa_rbd.data.format import Trajectory  # noqa: E402
from jepa_rbd.data.transitions import (ANG, DYN_DIM, PAIR_DIM, POS, STATE_DIM, VEL, Scene, Transitions, collate,  # noqa: E402
                                       lowest_points, pair_features)
from jepa_rbd.models.jepa import JEPA, ModelConfig, Supervised, effective_rank, ema_momentum  # noqa: E402
from jepa_rbd.probes.linear import auroc, average_precision, f1_threshold, fit_logistic, probe_sets, run_probe  # noqa: E402


def cube_traj(S=4, B=2, dt=1 / 60):
    """Unit-ish cubes (8 corners, half-size h) moving in +x at 1 m/s, the second spinning about y."""
    h = 0.1
    corners = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])
    rest = np.concatenate([corners + [0.5 * b, h, 0] for b in range(B)])
    vb = np.repeat(np.arange(B), 8)
    com = np.array([[0.5 * b, h, 0] for b in range(B)])
    p = np.stack([com + [f * dt, 0, 0] for f in range(S)])
    A = np.broadcast_to(np.eye(3), (S, B, 3, 3)).copy()
    for f in range(S):
        c, s = np.cos(0.3 * f), np.sin(0.3 * f)
        A[f, 1] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    v = np.zeros((S, B, 3))
    v[..., 0] = 1.0
    action = np.zeros((S, B, 6), np.float32)
    action[1, 0] = [0.5, 0, 0, 0, 2.0, 0]
    return Trajectory(names=np.array([f"b{i}" for i in range(B)]), p=p, A=A, com_rest=com, rest_points=rest,
                      faces=np.zeros((1, 3), np.int64), vertex_body=vb, dt=dt, v=v, w=np.zeros((S, B, 3)), action=action,
                      mass=np.full(B, 2.0), second_moment=np.broadcast_to(np.eye(3), (B, 3, 3)).copy(),
                      extents=np.full((B, 3), 2 * h), radius=np.full(B, h * np.sqrt(3)), static=np.zeros(B, bool),
                      contacts=np.array([[0, 0, -1], [0, 1, -1], [2, 0, 1]], np.int32), broken=np.zeros(S, np.int64),
                      constraint_a=np.array([0]), constraint_b=np.array([1]),
                      constraint_active=np.array([[True], [True], [False], [False]]), meta={"family": "glued"})


def test_lowest_point_rotated_cube():
    t = cube_traj()
    low = lowest_points(t)
    np.testing.assert_allclose(low[:, 0], 0.0, atol=1e-12)              # resting on the ground
    np.testing.assert_allclose(low[:, 1], 0.0, atol=1e-12)              # rotation about y keeps it there


def test_state_features_and_action_scaling():
    t = cube_traj()
    s = Scene.from_trajectory(t)
    assert s.x.shape == (4, 2, STATE_DIM)
    np.testing.assert_allclose(s.x[:, :, [0, 2]].mean(1), 0.0, atol=1e-6)   # x, z centred per frame
    np.testing.assert_allclose(s.x[:, :, 12], 1.0 / VEL, rtol=1e-6)
    np.testing.assert_allclose(s.action[1, 0], [0.5 / VEL, 0, 0, 0, 2.0 / ANG, 0], rtol=1e-6)
    np.testing.assert_allclose(s.x[2, 1, 3:12].reshape(3, 3), t.A[2, 1], atol=1e-6)


def test_dynamics_target_is_displacement():
    t = cube_traj()
    s = Scene.from_trajectory(t)
    assert s.target.shape == (3, 2, DYN_DIM)
    np.testing.assert_allclose(s.target[:, :, 0], t.dt / POS, rtol=1e-5)    # moved dt in x
    np.testing.assert_allclose(s.target[:, :, 12:15], 0.0, atol=1e-6)       # velocity unchanged


def test_pair_features():
    p = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    pf = pair_features(p, np.array([0.2, 0.3]))
    assert pf.shape == (2, 2, PAIR_DIM)
    np.testing.assert_allclose(pf[0, 1, :3], [1, 0, 0])
    np.testing.assert_allclose(pf[1, 0, :3], [-1, 0, 0])
    np.testing.assert_allclose(pf[0, 1, 3], 0.5 / POS)
    assert pf[0, 0].sum() == 0


def test_labels():
    s = Scene.from_trajectory(cube_traj())
    m0, m2 = s.contact_matrix(0), s.contact_matrix(2)
    assert m0[0, 2] and m0[1, 2] and not m0[0, 1]
    assert m2[0, 1] and m2[1, 0] and not m2[0, 2]
    assert not s.resting(0).any()                                            # moving at 1 m/s
    sets = probe_sets([s], [[0, 2]], [{0: s.x[0], 2: s.x[2]}])
    np.testing.assert_array_equal(sets["glue_broken"][1], [False, True])
    np.testing.assert_array_equal(sets["contact"][1], [False, True])
    np.testing.assert_array_equal(sets["ground"][1], [True, True, False, False])


def test_collate_pads_and_masks():
    a, b = Scene.from_trajectory(cube_traj(B=2)), Scene.from_trajectory(cube_traj(B=3))
    data = Transitions([a, b])
    assert len(data) == 6
    batch = collate([data[0], data[3]])
    assert batch["x0"].shape == (2, 3, STATE_DIM) and batch["pair0"].shape == (2, 3, 3, PAIR_DIM)
    assert batch["mask"].tolist() == [[True, True, False], [True, True, True]]
    assert batch["x0"][0, 2].abs().sum() == 0


def small_batch():
    data = Transitions([Scene.from_trajectory(cube_traj(B=2)), Scene.from_trajectory(cube_traj(B=3))])
    return collate([data[i] for i in range(len(data))])


def test_padding_does_not_change_latents():
    torch.manual_seed(0)
    model = JEPA(ModelConfig(dim=32, depth=2, heads=4, predictor_depth=1)).eval()
    one = collate([Transitions([Scene.from_trajectory(cube_traj(B=2))])[0]])
    batch = collate([Transitions([Scene.from_trajectory(cube_traj(B=2))])[0],
                     Transitions([Scene.from_trajectory(cube_traj(B=3))])[0]])
    z1 = model.encoder(one["x0"], one["pair0"], one["mask"])
    z2 = model.encoder(batch["x0"], batch["pair0"], batch["mask"])
    torch.testing.assert_close(z1[0], z2[0, :2], atol=1e-5, rtol=1e-5)
    assert z2[0, 2].abs().sum() == 0


def test_jepa_step_and_ema():
    torch.manual_seed(0)
    model = JEPA(ModelConfig(dim=32, depth=1, heads=4, predictor_depth=1))
    loss, stats = model(small_batch())
    assert torch.isfinite(loss) and {"z_erank", "target_erank", "pred_erank"} <= set(stats)
    loss.backward()
    assert all(p.grad is None for p in model.target.parameters())           # stop-gradient
    assert model.encoder.embed[0].weight.grad is not None
    before = [p.clone() for p in model.target.parameters()]
    with torch.no_grad():
        for p in model.encoder.parameters():
            p.add_(1.0)
    model.ema_update(0.9)
    for b, t, s in zip(before, model.target.parameters(), model.encoder.parameters()):
        torch.testing.assert_close(t, 0.9 * b + 0.1 * s)


def test_supervised_step():
    torch.manual_seed(0)
    model = Supervised(ModelConfig(dim=32, depth=1, heads=4, predictor_depth=1))
    loss, _ = model(small_batch())
    loss.backward()
    assert torch.isfinite(loss)


def test_ema_schedule():
    assert ema_momentum(0, 100) == pytest.approx(0.996)
    assert ema_momentum(100, 100) == pytest.approx(1.0)


def test_effective_rank():
    torch.manual_seed(0)
    assert effective_rank(torch.randn(1000, 1) @ torch.randn(1, 16)) == pytest.approx(1.0, abs=1e-3)
    assert effective_rank(torch.randn(5000, 16)) > 15


def test_probe_scores():
    label = np.array([False, False, True, True])
    assert auroc(np.array([0.1, 0.2, 0.8, 0.9]), label) == 1.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), label) == 0.5
    assert average_precision(np.array([0.1, 0.2, 0.8, 0.9]), label) == 1.0
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    y = x[:, 0] + 0.1 * rng.normal(size=400) > 0
    assert auroc(fit_logistic(x, y, 1e-3).score(x), y) > 0.95


def test_f1_threshold():
    s = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert f1_threshold(s, np.array([True, True, False, False, False])) == 0.7     # cut between 0.8 and 0.7
    assert f1_threshold(s, np.array([True, True, True, True, True])) < 0.1         # all positive


def test_run_probe_groups_match_the_whole_test_set():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 3))
    y = x[:, 0] + 0.5 * rng.normal(size=600) > 0
    tr, va, te = (x[:300], y[:300]), (x[300:400], y[300:400]), (x[400:], y[400:])
    whole = run_probe(tr, va, te)
    split = run_probe(tr, va, None, groups={"a": (x[400:450], y[400:450]), "b": (x[450:], y[450:]),
                                            "empty": (x[:0], y[:0])})
    assert split["auroc"] == pytest.approx(whole["auroc"]) and split["test"] == 200
    assert set(split["by_group"]) == {"a", "b"} and split["by_group"]["a"]["test"] == 50


def test_horizon_one_is_the_plain_transition():
    s = Scene.from_trajectory(cube_traj())
    for a, b in zip(Transitions([s]), Transitions([s], horizon=1)):
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    item = Transitions([s])[1]
    np.testing.assert_array_equal(item["action"], s.action[1])
    np.testing.assert_array_equal(item["target"], s.target[1])
    np.testing.assert_array_equal(item["x1"], s.x[2])


def test_horizon_targets_actions_and_index():
    t = cube_traj(S=6)
    t.action[3, 0] = [0.25, 0, 0, 0, 0, 0]                                   # besides [0.5, …, ω 2] at frame 1
    t.v[4:, 0, 0] = 1.75
    s = Scene.from_trajectory(t)
    data = Transitions([s], horizon=3)
    assert [f for _, f in data.index] == [0, 1, 2]                           # frame f+3 must exist
    item = data[1]                                                           # frames 1 → 4, actions of 1, 2 and 3
    np.testing.assert_array_equal(item["x1"], s.x[4])
    np.testing.assert_array_equal(item["pair1"], pair_features(s.p[4], s.radius))
    np.testing.assert_allclose(item["action"][0], [0.75 / VEL, 0, 0, 0, 2.0 / ANG, 0], rtol=1e-6)
    np.testing.assert_allclose(data[2]["action"][0], [0.25 / VEL, 0, 0, 0, 0, 0], rtol=1e-6)     # frame 5's is not in it
    np.testing.assert_allclose(item["target"][:, 0], 3 * t.dt / POS, rtol=1e-4)
    np.testing.assert_allclose(item["target"][0, 12], 0.75 / VEL, rtol=1e-6)
    np.testing.assert_allclose(item["target"][:, 3:12], s.x[4, :, 3:12] - s.x[1, :, 3:12])


def test_change_adds_up_over_one_step_changes():
    s = Scene.from_trajectory(cube_traj(S=6))
    np.testing.assert_allclose(s.change(1, 3), s.target[1:4].sum(0), atol=1e-6)     # positions: the centre's drift cancels
    with pytest.raises(ValueError):
        Transitions([s], horizon=0)
