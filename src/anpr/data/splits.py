"""Leakage-free, reproducible train/val/test splits by group.

Each group (vehicle, plate or video) is assigned by hashing its id with a seed,
so the assignment does not depend on record order and a group keeps its split
when new data is added.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import TypeVar

R = TypeVar("R")


def _unit_interval(group: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{group}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def group_split(
    records: Iterable[R],
    group_of: Callable[[R], str],
    ratios: Mapping[str, float],
    seed: int = 0,
) -> dict[str, list[R]]:
    """Assign every record to a split so that no group spans two splits.

    Args:
        records: Items to split.
        group_of: Returns the group id of a record.
        ratios: Split name to fraction; fractions must sum to 1.
        seed: Changes the assignment while keeping it deterministic.
    """
    names: Sequence[str] = list(ratios)
    if not names or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("ratios must be non-empty and sum to 1")
    if any(value < 0 for value in ratios.values()):
        raise ValueError("ratios must be non-negative")
    bounds: list[float] = []
    running = 0.0
    for name in names:
        running += ratios[name]
        bounds.append(running)
    result: dict[str, list[R]] = {name: [] for name in names}
    for record in records:
        u = _unit_interval(group_of(record), seed)
        index = next((i for i, bound in enumerate(bounds) if u < bound), len(names) - 1)
        result[names[index]].append(record)
    return result


def leaked_groups(splits: Mapping[str, Iterable[R]], group_of: Callable[[R], str]) -> set[str]:
    """Group ids that appear in more than one split (should be empty)."""
    seen: dict[str, str] = {}
    leaked: set[str] = set()
    for name, records in splits.items():
        for record in records:
            group = group_of(record)
            if seen.setdefault(group, name) != name:
                leaked.add(group)
    return leaked
