import numpy as np
from pathlib import Path
from jepa_rbd.data.transitions import load_scenes, split_paths, VEL
val = load_scenes(split_paths(Path("/mnt/c/jepa-rbd/data/phase0_v2"), "val"))
T = np.concatenate([s.target.reshape(-1, 18) for s in val])
print("supervised target: mean square per group (the loss of predicting 'no change'):")
for name, sl in (("position", slice(0, 3)), ("A", slice(3, 12)), ("v", slice(12, 15)), ("w", slice(15, 18))):
    print(f"  {name:9s} {np.mean(T[:, sl] ** 2):.6f}   share of total {np.sum(T[:, sl] ** 2) / np.sum(T ** 2):.3f}")
print("  all 18   ", float(np.mean(T ** 2)), "(final val dyn_loss of the supervised model: 0.0038)")
# constant-velocity in the same units: position change predicted as v*dt (+kick), others unchanged
num = den = 0.0
for s in val:
    v = s.v[:-1] + s.action[:-1, :, :3] * VEL
    pred = np.zeros_like(s.target); pred[..., :3] = v * s.dt
    num += float(((pred - s.target) ** 2).sum()); den += s.target.size
print("  'constant velocity, nothing else changes' loss:", num / den)
moving = np.concatenate([(np.linalg.norm(s.v[:-1], axis=-1) > 0.02).ravel() for s in val])
print("share of body-frames moving (>2 cm/s):", moving.mean())
