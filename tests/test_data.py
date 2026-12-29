"""Phase 0 data: format, velocities, contact labels, splits, Houdini exports (HANDOFF §7)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import yaml

from jepa_rbd.data import splits
from jepa_rbd.data.format import Trajectory, load

REPO = Path(__file__).resolve().parents[1]
torch = pytest.importorskip("torch")
no_rodeo = importlib.util.find_spec("rodeo") is None
needs_rodeo = pytest.mark.skipif(no_rodeo, reason="needs RODEO")
cuda = pytest.mark.skipif(no_rodeo or not torch.cuda.is_available(), reason="needs RODEO and CUDA (its contact kernels)")


def tiny(S=3, B=2) -> Trajectory:
    eye = np.broadcast_to(np.eye(3), (S, B, 3, 3)).copy()
    return Trajectory(names=np.array([f"b{i}" for i in range(B)]), p=np.zeros((S, B, 3)), A=eye, com_rest=np.zeros((B, 3)),
                      rest_points=np.zeros((4 * B, 3)), faces=np.zeros((2, 3), np.int64), vertex_body=np.repeat(np.arange(B), 4),
                      dt=1 / 60, v=np.zeros((S, B, 3)), w=np.zeros((S, B, 3)), action=np.zeros((S, B, 6), np.float32),
                      mass=np.ones(B), second_moment=np.broadcast_to(np.eye(3), (B, 3, 3)).copy(), extents=np.ones((B, 3)),
                      radius=np.ones(B), static=np.zeros(B, bool), contacts=np.array([[0, 0, 1], [1, 0, -1]], np.int32),
                      broken=np.zeros(S, np.int64), meta={"source": "test"})


def test_round_trip(tmp_path):
    t = tiny()
    t2 = load(t.save(tmp_path / "t.npz"))
    assert t2.meta["source"] == "test" and t2.constraint_a is None
    np.testing.assert_array_equal(t2.contacts, t.contacts)
    np.testing.assert_array_equal(t2.contacts_at(1), [[0, -1]])


def test_validate_rejects_bad_contacts():
    t = tiny()
    t.contacts = np.array([[0, 1, 0]], np.int32)            # a > b
    with pytest.raises(ValueError):
        t.validate()
    t.contacts = np.array([[5, 0, 1]], np.int32)            # frame out of range
    with pytest.raises(ValueError):
        t.validate()


def test_splits_disjoint():
    with pytest.raises(ValueError):
        splits.seed_ranges({"train": [0, 10], "test": [5, 20]})
    r = splits.seed_ranges({"train": [0, 10], "test": [10, 20]})
    assert splits.split_of(3, r) == "train" and splits.split_of(10, r) == "test"
    with pytest.raises(ValueError):
        splits.split_of(25, r)
    cfg = yaml.safe_load((REPO / "configs/phase0_data.yaml").read_text())
    splits.seed_ranges(cfg["splits"])


def test_manifest_scene_in_one_split():
    e = {"source_group": "rodeo", "scene": "1", "split": "train"}
    splits.check_manifest([e, dict(e)])
    with pytest.raises(ValueError):
        splits.check_manifest([e, {**e, "split": "test"}])


@needs_rodeo
def test_angular_velocity_exact_rotation():
    from scipy.spatial.transform import Rotation
    from jepa_rbd.data.bodies import angular_velocity
    w, dt = np.array([0.3, -1.2, 2.0]), 1e-4
    A0 = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()
    A1 = Rotation.from_rotvec(w * dt).as_matrix() @ A0
    np.testing.assert_allclose(angular_velocity(A0, A1, dt), w, rtol=1e-3)


@cuda
def test_contact_labels_two_boxes():
    """Bottom box 1 mm above the ground; a second box above it 1 mm (touching: < r = 2 mm), then 5 mm (not)."""
    from rodeo.scenes.primitives import box, transform
    from jepa_rbd.data.bodies import ContactLabeler

    def labels(gap):
        a = transform(box([0.1, 0.1, 0.1], 0.035), None, [0, 0.051, 0])
        b = transform(box([0.1, 0.1, 0.1], 0.035), None, [0.01, 0.101 + gap + 0.05, 0])
        pts = np.concatenate([a[0], b[0]])
        faces = np.concatenate([a[1], b[1] + len(a[0])])
        vb = np.repeat([0, 1], [len(a[0]), len(b[0])])
        return {tuple(x) for x in ContactLabeler(pts, faces, vb).frame(pts)}

    assert labels(0.001) == {(0, -1), (0, 1)}
    assert labels(0.005) == {(0, -1)}


@cuda
def test_rodeo_rollout_velocities_and_kicks():
    """Stride 1: the stored velocities are the backward differences of the stored poses (implicit Euler), and the
    kicks are where the plan put them."""
    from jepa_rbd.data.bodies import backward_velocities
    from jepa_rbd.data.rollouts import RolloutConfig, rollout_batch
    cfg = RolloutConfig(seconds=0.1, stride=1, kicks=(2, 2), kick_frames=(0.2, 0.6))
    (t,), (report,) = rollout_batch([1], cfg)                    # seed 1: a dropped box
    assert report["status"] == "complete" and t.meta["kind"] == "drop"
    v, w = backward_velocities(t.p, t.A, t.dt)
    kicked = np.abs(t.action).sum(-1) > 0
    after = np.roll(kicked, 1, axis=0)                          # v at f+1 includes the kick at f; v at f does not
    np.testing.assert_allclose(v[1:], t.v[1:], atol=1e-9)
    np.testing.assert_allclose(w[1:], t.w[1:], atol=1e-6)
    assert t.meta["kicks"] == 2 and 1 <= kicked.sum() <= 2 and not after[0].any()
    # one body: the kicks' velocity changes are in `action`, summed when two fall on one frame
    f = int(np.flatnonzero(kicked[:, 0])[0])
    assert np.linalg.norm(t.action[f, 0, :3]) > 0.1
    t.validate()


@cuda
def test_seed_reproducible():
    from jepa_rbd.data.rollouts import RolloutConfig, rollout_batch
    cfg = RolloutConfig(seconds=0.05)
    (a,), _ = rollout_batch([3], cfg)
    (b,), _ = rollout_batch([3], cfg)
    np.testing.assert_allclose(a.p, b.p, atol=1e-9)
    np.testing.assert_array_equal(a.action, b.action)


EXPORT = Path("/mnt/c/rodeo/results/2026-12-19_phase4_hard_contacts/stack")


@cuda
@pytest.mark.skipif(not (EXPORT / "rodeo.npz").exists(), reason="the Phase 4 stack export is only on the machine that made it")
def test_houdini_export():
    from jepa_rbd.data.exports import from_export
    t = from_export(EXPORT / "rodeo.npz", EXPORT / "scene.npz")
    assert t.bodies == 20 and (t.mass > 0).all() and len(t.contacts)
    # frame 0: the pieces start just outside the contact radius; once settled, a chain from the ground up
    assert len(t.contacts_at(0)) == 0
    assert {tuple(x) for x in t.contacts_at(t.frames - 1)} == {(0, -1)} | {(i, i + 1) for i in range(19)}
    np.testing.assert_allclose(t.v[1:], (t.p[1:] - t.p[:-1]) / t.dt)


def test_shards_split_the_plan():
    import sys
    sys.path.insert(0, str(REPO / "experiments"))
    from phase0_generate import parse_shard, seed_plan
    cfg = yaml.safe_load((REPO / "configs/phase0_data.yaml").read_text())
    whole = seed_plan(cfg, None)
    parts = [seed_plan(cfg, None, (k, 2)) for k in range(2)]
    assert sorted(parts[0] + parts[1]) == sorted(whole) and not set(parts[0]) & set(parts[1])
    assert abs(len(parts[0]) - len(parts[1])) <= 1
    assert parse_shard("1/2") == (1, 2)
    with pytest.raises(ValueError):
        parse_shard("2/2")
