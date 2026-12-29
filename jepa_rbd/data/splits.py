"""Train/validation/test splits by scene seed, never by frame (HANDOFF §4).

A config gives each split a half-open seed range; the ranges must not overlap, so no scene is in two splits.
The Houdini scenes are a separate test set (`houdini`), split by scene, never by solver: a scene's RODEO and
Bullet runs are always in the same split.
"""
from __future__ import annotations


def seed_ranges(spec: dict) -> dict[str, range]:
    ranges = {name: range(int(lo), int(hi)) for name, (lo, hi) in spec.items()}
    names = sorted(ranges, key=lambda n: ranges[n].start)
    for a, b in zip(names, names[1:]):
        if ranges[a].stop > ranges[b].start:
            raise ValueError(f"splits {a} {list(spec[a])} and {b} {list(spec[b])} share seeds")
    return ranges


def split_of(seed: int, ranges: dict[str, range]) -> str:
    hits = [name for name, r in ranges.items() if seed in r]
    if len(hits) != 1:
        raise ValueError(f"seed {seed} is in {len(hits)} splits")
    return hits[0]


def check_manifest(entries: list[dict]) -> None:
    """Every scene (seed, or Houdini scene name) in exactly one split."""
    seen: dict = {}
    for e in entries:
        key = (e["source_group"], e["scene"])
        if seen.setdefault(key, e["split"]) != e["split"]:
            raise ValueError(f"scene {key} is in splits {seen[key]} and {e['split']}")
