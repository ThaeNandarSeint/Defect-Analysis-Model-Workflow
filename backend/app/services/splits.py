"""Deterministic, group-aware train/val/test assignment.

Every image carries a split_group (its video, or itself). Whole groups are assigned, so frames from one video never
straddle splits. The order groups are considered in comes from sha256(seed:group): independent of database order,
so the same inputs always give the same split.
"""
import hashlib

SPLITS = ("train", "val", "test")


def _h(seed: int, group: str) -> str:
    return hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()


def assign(groups: dict[str, int], ratios: dict[str, float], seed: int, strategy: str) -> dict[str, str]:
    """groups: group -> image count. Returns group -> split."""
    order = sorted(groups, key=lambda g: (_h(seed, g), g))
    active = [s for s in SPLITS if ratios.get(s, 0) > 0]
    out: dict[str, str] = {}
    if strategy == "stable":
        # Each group's split depends only on (seed, group): adding data never moves an existing image.
        for g in order:
            u = int(_h(seed, g)[:15], 16) / 16 ** 15
            acc = 0.0
            out[g] = active[-1]
            for s in active:
                acc += ratios[s]
                if u < acc:
                    out[g] = s
                    break
        return out
    if strategy != "balanced":
        raise ValueError(f"unknown split strategy {strategy!r}")
    # Balanced. 1) If there are enough groups, give each non-train split the group whose size is closest to its
    # target, so val/test are never starved by a few big videos. 2) Place the rest largest-first wherever the relative
    # shortfall *after* placing it is largest, which avoids dumping a big video into a small split.
    total = sum(groups.values()) or 1
    target = {s: ratios[s] * total for s in active}
    have = dict.fromkeys(active, 0)
    rank = {g: i for i, g in enumerate(order)}
    free = list(order)
    if len(free) >= len(active):
        for s in sorted(active[1:], key=lambda k: -target[k]) if active[0] == "train" else []:
            g = min(free, key=lambda x: (abs(groups[x] - target[s]), rank[x]))
            out[g] = s
            have[s] += groups[g]
            free.remove(g)
    for g in sorted(free, key=lambda x: (-groups[x], rank[x])):
        s = max(active, key=lambda k: ((target[k] - have[k] - groups[g]) / target[k], -active.index(k)))
        out[g] = s
        have[s] += groups[g]
    return out
