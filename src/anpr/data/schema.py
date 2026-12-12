"""One annotation schema for every source dataset, plus anomaly checks.

Every parser emits :class:`ImageRecord` objects, so EDA, splitting and training
code never see a source-specific format. ``group_id`` identifies the vehicle or
plate; all records sharing it must land in the same split.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from anpr.eval.detection_metrics import Box, box_area
from anpr.postprocess.text import ALPHABET, join_rows
from anpr.tracking.association import containment

Point = tuple[float, float]
Layout = Literal["one_row", "two_row", "unknown"]
VehicleClass = Literal["car", "two_wheeler", "three_wheeler", "bus", "truck", "unknown"]
Capture = Literal["day", "night_ir", "unknown"]


@dataclass(frozen=True)
class PlateAnnotation:
    """A plate: corners clockwise from top-left, text and layout.

    ``text`` holds the source's own characters (CCPD keeps its province glyph);
    ``rows`` holds the per-row text of stacked plates when the source has it.
    """

    corners: tuple[Point, Point, Point, Point]
    text: str
    layout: Layout = "unknown"
    rows: tuple[str, ...] = ()
    legible: bool = True

    @property
    def box(self) -> Box:
        """Axis-aligned box around the four corners."""
        xs = [x for x, _ in self.corners]
        ys = [y for _, y in self.corners]
        return (min(xs), min(ys), max(xs), max(ys))

    @property
    def edge_size(self) -> tuple[float, float]:
        """Plate width and height in pixels, measured along its corner edges.

        Width is the mean of the top and bottom edges, height the mean of the
        left and right edges, so tilt does not inflate either the way the
        axis-aligned box would.
        """
        tl, tr, br, bl = self.corners
        width = (math.dist(tl, tr) + math.dist(bl, br)) / 2
        height = (math.dist(tl, bl) + math.dist(tr, br)) / 2
        return width, height

    @property
    def aspect_ratio(self) -> float:
        """Edge width over edge height; 0 if degenerate.

        A tilted one-row plate keeps its one-row shape here, where its
        axis-aligned box would make it look two-row.
        """
        width, height = self.edge_size
        return width / height if height > 0 else 0.0


@dataclass(frozen=True)
class VehicleAnnotation:
    """A vehicle box and its class."""

    box: Box
    vehicle_class: VehicleClass = "unknown"


@dataclass(frozen=True)
class ImageRecord:
    """One annotated image in the unified schema.

    ``subset`` is the source's own grouping, such as a CCPD difficulty folder
    (``ccpd_blur``) or a RodoSol vehicle and layout folder; EDA reports by it.
    """

    image_path: str
    width: int
    height: int
    source: str
    split: str
    group_id: str
    plates: tuple[PlateAnnotation, ...] = ()
    vehicles: tuple[VehicleAnnotation, ...] = ()
    capture: Capture = "unknown"
    subset: str = ""


def _orientation(p: Point, q: Point, r: Point) -> float:
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def _segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True when segments ab and cd properly intersect."""
    d1, d2 = _orientation(c, d, a), _orientation(c, d, b)
    d3, d4 = _orientation(a, b, c), _orientation(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def is_self_intersecting(corners: tuple[Point, Point, Point, Point]) -> bool:
    """True for a 'bow-tie' quadrilateral, a sign of wrongly ordered corners."""
    p0, p1, p2, p3 = corners
    return _segments_cross(p0, p1, p2, p3) or _segments_cross(p1, p2, p3, p0)


def find_anomalies(
    record: ImageRecord,
    alphabet: str = ALPHABET,
    two_row_max_aspect: float = 2.5,
    min_containment: float = 0.6,
) -> list[str]:
    """Return human-readable problems found in one record (empty if clean).

    ``two_row_max_aspect`` separates the layouts by corner-edge shape. The
    default 2.5 sits between nominal two-row (about 2.0) and one-row (about
    3.1) plate shapes, lower than the midpoint because perspective shortens
    plates; set it from the EDA aspect-ratio histogram rather than trusting it.
    """
    problems: list[str] = []
    if record.width <= 0 or record.height <= 0:
        return [f"invalid image size {record.width}x{record.height}"]
    allowed = set(alphabet)

    for v_index, vehicle in enumerate(record.vehicles):
        x1, y1, x2, y2 = vehicle.box
        if box_area(vehicle.box) <= 0:
            problems.append(f"vehicle[{v_index}]: zero-area box")
        if x1 < 0 or y1 < 0 or x2 > record.width or y2 > record.height:
            problems.append(f"vehicle[{v_index}]: box outside image")

    for p_index, plate in enumerate(record.plates):
        name = f"plate[{p_index}]"
        if any(not (0 <= x <= record.width and 0 <= y <= record.height) for x, y in plate.corners):
            problems.append(f"{name}: corner outside image")
        if box_area(plate.box) <= 0:
            problems.append(f"{name}: zero-area box")
        elif is_self_intersecting(plate.corners):
            problems.append(f"{name}: self-intersecting corners")
        if plate.legible and not plate.text:
            problems.append(f"{name}: legible plate without text")
        bad = sorted(set(plate.text) - allowed)
        if bad:
            problems.append(f"{name}: characters outside alphabet {bad}")
        if plate.rows and join_rows(plate.rows) != join_rows([plate.text]):
            problems.append(f"{name}: rows do not join to text")
        aspect = plate.aspect_ratio
        if plate.layout == "one_row" and 0 < aspect <= two_row_max_aspect:
            problems.append(f"{name}: one_row label but aspect {aspect:.2f} looks two-row")
        if plate.layout == "two_row" and aspect > two_row_max_aspect:
            problems.append(f"{name}: two_row label but aspect {aspect:.2f} looks one-row")
        if record.vehicles and all(
            containment(plate.box, v.box) < min_containment for v in record.vehicles
        ):
            problems.append(f"{name}: not inside any vehicle box")
    return problems
