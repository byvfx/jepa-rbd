"""Glue strength override and peak bond stress (jepa_rbd.data.rollouts; EXPERIMENTS.md 2026-12-22)."""
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rodeo")                                  # generating data needs RODEO, the rest of the repo does not
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (RODEO's contact kernels)")

from jepa_rbd.data.rollouts import RolloutConfig, build_world, glue_strength, unit_strengths  # noqa: E402


def first_glued(cfg, start=5_000_000, want=None):
    s = start
    while True:
        w = build_world(s, cfg)
        if "glue" in w["meta"] and (want is None or w["meta"]["kind"] == want):
            return s
        s += 1


def test_override_keeps_scene_and_kicks():
    base = RolloutConfig(constraint_fraction=0.3)
    seed = first_glued(base)
    tuned = RolloutConfig(constraint_fraction=0.3, glue_strength=(100.0, 1000.0), glue_unbreakable=0.0)
    a, b = build_world(seed, base), build_world(seed, tuned)
    for (va, fa), (vb, fb) in zip(a["meshes"], b["meshes"]):
        np.testing.assert_array_equal(va, vb)
        np.testing.assert_array_equal(fa, fb)
    np.testing.assert_array_equal(a["density"], b["density"])
    assert a["rng"].random() == b["rng"].random()                    # the kick stream is where it was
    s = b["meta"]["spec"]["glue"]["strength_per_area"]
    assert 100.0 <= s <= 1000.0 and s == glue_strength(seed, tuned)


def test_unbreakable_share():
    cfg = RolloutConfig(glue_strength=(1.0, 2.0), glue_unbreakable=0.3)
    draws = np.array([glue_strength(s, cfg) for s in range(4000)])
    assert abs(np.isinf(draws).mean() - 0.3) < 0.03
    finite = draws[np.isfinite(draws)]
    assert finite.min() >= 1.0 and finite.max() <= 2.0


def test_unit_strengths_scale_rodeo_arrays():
    from rodeo.scenes.fracture import constraint_arrays
    cfg = RolloutConfig(constraint_fraction=0.3, glue_strength=(3000.0, 3000.0), glue_unbreakable=0.0)
    meta = build_world(first_glued(cfg), cfg)["meta"]
    arr = constraint_arrays(meta, meta["spec"])
    force, torque = unit_strengths(meta, 0, 0.0)
    np.testing.assert_allclose(3000.0 * force, arr["strength"])
    np.testing.assert_allclose(3000.0 * torque, arr["rot_strength"])


@cuda
def test_breaks_iff_strength_below_peak():
    from jepa_rbd.data.rollouts import rollout_batch
    kw = dict(seconds=0.25, worlds_per_batch=1, constraint_fraction=0.3, kicks=(0, 0))
    seed = first_glued(RolloutConfig(**kw))
    (t,), _ = rollout_batch([seed], RolloutConfig(**kw, glue_strength=(1.0, 1.0), glue_unbreakable=1.0))
    peak = t.meta["glue_peak_stress"]
    assert t.broken[-1] == 0 and peak > 0 and math.isfinite(peak)
    for factor, breaks in ((0.9, True), (1.1, False)):
        s = factor * peak
        (u,), _ = rollout_batch([seed], RolloutConfig(**kw, glue_strength=(s, s), glue_unbreakable=0.0))
        assert (u.broken[-1] > 0) == breaks, (factor, u.broken[-1])
        if not breaks:
            assert u.meta["glue_peak_stress"] == pytest.approx(peak, rel=1e-6)
