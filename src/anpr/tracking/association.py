"""Link each detected plate to the vehicle that carries it."""

from __future__ import annotations

from collections.abc import Sequence

from anpr.eval.detection_metrics import Box, box_area, intersection_area


def containment(inner: Box, outer: Box) -> float:
    """Share of ``inner``'s area that lies inside ``outer`` (0 to 1)."""
    area = box_area(inner)
    return intersection_area(inner, outer) / area if area > 0 else 0.0


def assign_plates(
    plates: Sequence[Box],
    vehicles: Sequence[Box],
    min_containment: float = 0.6,
) -> list[int | None]:
    """Return, per plate, the index of its vehicle or ``None``.

    The vehicle that contains the largest share of the plate wins. Ties go to
    the smaller vehicle box (in MLFF a plate inside a truck's box may belong to
    a smaller vehicle in front of it), then to the lower index for determinism.
    """
    assignments: list[int | None] = []
    for plate in plates:
        best: int | None = None
        best_key: tuple[float, float, int] | None = None
        for index, vehicle in enumerate(vehicles):
            share = containment(plate, vehicle)
            if share < min_containment:
                continue
            key = (share, -box_area(vehicle), -index)
            if best_key is None or key > best_key:
                best, best_key = index, key
        assignments.append(best)
    return assignments
