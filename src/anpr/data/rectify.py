"""Perspective rectification of a plate quadrilateral into an upright crop.

The deployed pipeline rectifies each plate with the four corners the detector
predicts, and those corners are never exact. Training crops are therefore made
the same way, with optional corner jitter, so the recognizer learns from what
it will see rather than from perfect crops.

Uses PIL only. ``corners`` are clockwise from top-left, as everywhere else in
this project.
"""

from __future__ import annotations

import math
import random

from PIL import Image, ImageStat

Point = tuple[float, float]
Quad = tuple[Point, Point, Point, Point]


def edge_aspect(corners: Quad) -> float:
    """Mean top/bottom edge length over mean left/right edge length."""
    tl, tr, br, bl = corners
    width = (math.dist(tl, tr) + math.dist(bl, br)) / 2
    height = (math.dist(tl, bl) + math.dist(tr, br)) / 2
    return width / height if height > 0 else 0.0


def jitter_corners(corners: Quad, rng: random.Random, amount: float) -> Quad:
    """Move each corner by up to ``amount`` times the plate's edge size.

    Horizontal moves scale with the plate width and vertical moves with its
    height, so a jitter of 0.05 means "corners off by 5% of the plate".
    """
    tl, tr, br, bl = corners
    width = (math.dist(tl, tr) + math.dist(bl, br)) / 2
    height = (math.dist(tl, bl) + math.dist(tr, br)) / 2
    return tuple(  # type: ignore[return-value]
        (x + rng.uniform(-amount, amount) * width, y + rng.uniform(-amount, amount) * height)
        for x, y in corners
    )


def jitter_by_height(corners: Quad, rng: random.Random, amount: float) -> Quad:
    """Move each corner by up to ``amount`` times the plate height, along x and y.

    This is how the detector's corner errors are measured (report, §6.4): a corner
    off by a fifth of the plate height already cuts into a character or a row.
    """
    tl, tr, br, bl = corners
    height = (math.dist(tl, bl) + math.dist(tr, br)) / 2
    return tuple(  # type: ignore[return-value]
        (x + rng.uniform(-amount, amount) * height, y + rng.uniform(-amount, amount) * height)
        for x, y in corners
    )


def misplace_corners(crop: Image.Image, rng: random.Random, amount: float) -> Image.Image:
    """``crop`` cut again as if its corners were off by up to ``amount`` of its height.

    The size of the error is drawn per crop, from none to ``amount``. Where the new
    corners reach outside the crop, the crop's median colour fills in.
    """
    width, height = crop.size
    tl, tr, br, bl = jitter_by_height(
        ((0, 0), (width, 0), (width, height), (0, height)), rng, rng.uniform(0.0, amount)
    )
    median = [int(v) for v in ImageStat.Stat(crop).median]
    fill = median[0] if len(median) == 1 else tuple(median)
    return crop.transform(
        (width, height), Image.QUAD, (*tl, *bl, *br, *tr), Image.BILINEAR, fillcolor=fill
    )


def rectify(
    image: Image.Image,
    corners: Quad,
    out_height: int = 64,
    aspect: float | None = None,
    max_aspect: float = 8.0,
) -> Image.Image:
    """Warp the quadrilateral ``corners`` of ``image`` to an upright rectangle.

    The output is ``out_height`` pixels tall and ``aspect`` times as wide; by
    default the aspect is measured from the corners' edges, clamped to
    ``[1, max_aspect]``.
    """
    ratio = edge_aspect(corners) if aspect is None else aspect
    ratio = min(max(ratio, 1.0), max_aspect)
    width = max(1, round(out_height * ratio))
    tl, tr, br, bl = corners
    # PIL's QUAD order: upper-left, lower-left, lower-right, upper-right.
    data = (*tl, *bl, *br, *tr)
    return image.transform((width, out_height), Image.QUAD, data, resample=Image.BILINEAR)
