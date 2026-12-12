"""Unfold a rectified two-row plate into one row for a single-line recognizer.

The plate is cut at the emptiest image row between the two text rows (the
valley of the horizontal ink profile, searched in a window around the expected
split), and the bottom row is placed to the right of the top row. A plate of
aspect about 2:1 becomes about 8:1, so the recognizer reads top row then bottom
row as one sequence.

These functions work on plain nested sequences so their behaviour can be tested
without NumPy; the production path applies the same split index to a NumPy or
GPU tensor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RowSplit:
    """Where to cut a two-row plate.

    Attributes:
        index: First image row of the bottom text row.
        method: ``"valley"`` when a clear gap was found, else ``"fallback"``
            (the expected position was used; worth logging as a quality signal).
        contrast: ``(peak - valley) / peak`` of the ink profile, 0 to 1.
    """

    index: int
    method: Literal["valley", "fallback"]
    contrast: float


def row_ink_profile(gray: Sequence[Sequence[float]], background: float = 255.0) -> list[float]:
    """Darkness per image row for dark characters on a light plate."""
    return [sum(max(0.0, background - value) for value in row) for row in gray]


def find_row_split(
    profile: Sequence[float],
    expected: float = 0.5,
    window: float = 0.2,
    min_contrast: float = 0.15,
) -> RowSplit:
    """Pick the split row from a horizontal ink profile.

    Args:
        profile: Ink per image row, top to bottom (see :func:`row_ink_profile`).
        expected: Expected split as a fraction of plate height.
        window: Half-width of the search window, as a fraction of height.
        min_contrast: Below this valley contrast the expected split is used.

    Raises:
        ValueError: For profiles shorter than 4 rows or out-of-range arguments.
    """
    height = len(profile)
    if height < 4:
        raise ValueError("profile needs at least 4 rows")
    if not 0.0 < expected < 1.0 or not 0.0 < window < 0.5:
        raise ValueError("expected must be in (0, 1) and window in (0, 0.5)")
    center = expected * height
    fallback_index = min(height - 1, max(1, round(center)))
    peak = max(profile)
    if peak <= 0:
        return RowSplit(fallback_index, "fallback", 0.0)
    low = max(1, round((expected - window) * height))
    high = min(height - 1, round((expected + window) * height))
    best = min(range(low, high + 1), key=lambda row: (profile[row], abs(row - center)))
    contrast = (peak - profile[best]) / peak
    if contrast < min_contrast:
        return RowSplit(fallback_index, "fallback", contrast)
    return RowSplit(best, "valley", contrast)


def unfold_two_row(image: Sequence[Sequence[T]], split: int, fill: T) -> list[list[T]]:
    """Place rows ``[split:]`` to the right of rows ``[:split]``.

    The shorter half is padded at its bottom with ``fill`` so both halves share
    one height; the result is ``max(top, bottom)`` rows by twice the width.

    Raises:
        ValueError: If either half would be empty or rows differ in width.
    """
    if not 0 < split < len(image):
        raise ValueError("split must leave rows on both sides")
    width = len(image[0])
    if any(len(row) != width for row in image):
        raise ValueError("all rows must have the same width")
    top = [list(row) for row in image[:split]]
    bottom = [list(row) for row in image[split:]]
    height = max(len(top), len(bottom))
    for half in (top, bottom):
        half.extend([fill] * width for _ in range(height - len(half)))
    return [upper + lower for upper, lower in zip(top, bottom, strict=True)]
