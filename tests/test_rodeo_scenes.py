"""RODEO test scenes as trajectories (jepa_rbd.data.rodeo_scenes): selection, glue state, static and start velocity."""
import numpy as np
import pytest

from jepa_rbd.data.rodeo_scenes import constraint_state, finish, rollout_key, select, still_bodies
from test_phase1 import cube_traj

CFG = {"rollout": "newton.npz",
       "runs": [{"dir": "old", "scenes": {"stack20": "stack", "wall": "wall", "gone": "pile"}},
                {"dir": "new", "scenes": {"stack20": "stack"}}],
       "seeded": [{"dir": "seeds", "cases": {"wall_break": ["wall_break", "glued"]}}]}


def touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_select_latest_run_and_seeds(tmp_path):
    for rel in ("old/stack20", "old/wall", "new/stack20", "seeds/wall_break/s0_r0/wall_break",
                "seeds/wall_break/s12_r0/wall_break", "seeds/wall_break/s3_r1/wall_break"):
        touch(tmp_path / rel / "newton.npz")
    got = {e.scene: e for e in select(tmp_path, CFG)}
    assert sorted(got) == ["stack20", "wall", "wall_break_s0", "wall_break_s12"]     # no "gone", no repeat r1
    assert got["stack20"].run == "new"                                                 # the later run wins
    assert got["wall_break_s12"].family == "glued"
    assert got["wall_break_s12"].rollout == tmp_path / "seeds/wall_break/s12_r0/wall_break/newton.npz"


def test_constraint_state_samples_stored_frames():
    active = np.ones((9, 3), bool)
    active[5:, 1] = False                         # bond 1 breaks at step 5
    a, b, act = constraint_state({"body_a": np.array([0, 1, -1]), "body_b": np.array([1, 2, 0]), "active": active}, 5)
    np.testing.assert_array_equal(a, [0, 1, -1])
    assert act.shape == (5, 3)                    # steps 0, 2, 4, 6, 8
    np.testing.assert_array_equal(act[:, 1], [True, True, True, False, False])
    with pytest.raises(ValueError):
        constraint_state({"body_a": a, "body_b": b, "active": active}, 4)            # 8 steps into 3 gaps


def test_finish_static_velocity_and_breaks():
    t = cube_traj(S=4, B=3)
    t.p[:, 2] = t.p[0, 2]                         # body 2 never moves: a support
    t.A[:, 2] = np.eye(3)
    t.v[0] = 0.0
    t.v[1:, :, 0] = 1.0
    t.v[:, 2] = 0.0
    assert still_bodies(t.p, t.A).tolist() == [False, False, True]
    active = np.ones((7, 2), bool)
    active[3:, 0] = False
    finish(t, {"body_a": np.array([0, 1]), "body_b": np.array([1, -1]), "active": active})
    assert t.static.tolist() == [False, False, True]
    np.testing.assert_allclose(t.v[0, :2, 0], 1.0)                               # frame 0 from frame 1
    np.testing.assert_allclose(t.v[:, 2], 0.0)
    np.testing.assert_array_equal(t.broken, [0, 0, 1, 1])                        # steps 0, 2, 4, 6
    np.testing.assert_array_equal(t.constraint_b, [1, -1])
    t.validate()


def test_finish_without_constraints_keeps_none():
    t = cube_traj()
    t.constraint_a = t.constraint_b = t.constraint_active = None
    finish(t, None)
    assert t.constraint_active is None
    t.validate()


def test_rollout_key_tells_variants_apart():
    t, u = cube_traj(), cube_traj()
    assert rollout_key(t) == rollout_key(u)        # the same rollout from two runs
    u.p[1:] += 1.0                                 # same start, different motion: a variant, kept
    assert rollout_key(t) != rollout_key(u)
