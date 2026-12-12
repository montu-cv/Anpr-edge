"""Pick and draw sample images for the EDA report.

Samples are chosen by rule, never by hand, so the grids cannot be
cherry-picked: the extremes come from sorting (smallest plate, lowest aspect
ratio, strongest tilt) and the rest from a seeded hash order.

Each tile embeds the original image bytes and crops them with an SVG viewBox
around the plate, with the plate's corner polygon drawn on top. No pixels are
decoded, so this needs no imaging library; the cost is that the report carries
whole images. An image shown in two buckets is embedded once and reused with
``<use>``, and ``max_total_bytes`` caps what is embedded.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from html import escape
from pathlib import Path

from anpr.data.imagesize import PNG_SIGNATURE
from anpr.data.schema import ImageRecord, PlateAnnotation, find_anomalies

TILE_ASPECT = 1.5  # width / height of every tile
PLATE_MARGIN = 0.6  # crop margin around a plate, in plate lengths
SCENE_MARGIN = 2.5  # wider crop for subset samples, so the scene condition shows
MAX_SUBSET_BUCKETS = 10
MIN_TILT = 1.0  # degrees; flatter plates never count as tilted
_PLATE_INDEX = re.compile(r"^plate\[(\d+)\]")


@dataclass(frozen=True)
class Sample:
    """One tile: an image, the plate to centre on (``None``: whole image), a note."""

    record: ImageRecord
    plate_index: int | None
    note: str = ""

    @property
    def plate(self) -> PlateAnnotation | None:
        """The plate this tile centres on, if any."""
        return None if self.plate_index is None else self.record.plates[self.plate_index]


@dataclass(frozen=True)
class SampleBucket:
    """A titled group of tiles, the rule that chose them, and the crop margin."""

    title: str
    rule: str
    samples: tuple[Sample, ...]
    margin: float = PLATE_MARGIN


def _hash_order(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def tilt_degrees(plate: PlateAnnotation) -> float:
    """Largest angle of any plate edge off its axis, in degrees.

    Top and bottom edges are measured against the horizontal, left and right
    edges against the vertical, so rotation, shear and perspective all count.
    """
    tl, tr, br, bl = plate.corners
    across = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in ((tl, tr), (bl, br))]
    down = [math.atan2(b[0] - a[0], b[1] - a[1]) for a, b in ((tl, bl), (tr, br))]
    return max(abs(math.degrees(angle)) for angle in across + down)


def _first_plate(record: ImageRecord, note: str = "") -> Sample:
    return Sample(record, 0 if record.plates else None, note)


def _flagged_sample(record: ImageRecord, problems: Sequence[str]) -> Sample:
    """Centre on the plate the first problem names, if it names one."""
    match = _PLATE_INDEX.match(problems[0])
    index = int(match.group(1)) if match else None
    if index is None or index >= len(record.plates):
        return _first_plate(record, problems[0])
    return Sample(record, index, problems[0])


def pick_samples(
    records: Sequence[ImageRecord],
    per_bucket: int = 6,
    seed: int = 0,
    alphabet: str | None = None,
    two_row_max_aspect: float = 2.5,
) -> list[SampleBucket]:
    """Choose the sample buckets shown in the report; empty buckets are dropped."""
    plates = [(r, i, p) for r in records for i, p in enumerate(r.plates)]
    buckets: list[SampleBucket] = []

    def add(title: str, rule: str, chosen: Iterable[Sample], margin=PLATE_MARGIN) -> None:
        picked = []
        for sample in chosen:
            if len(picked) == per_bucket:
                break
            picked.append(sample)
        if picked:
            buckets.append(SampleBucket(title, rule, tuple(picked), margin))

    smallest = sorted(plates, key=lambda t: (t[2].edge_size[1], t[0].image_path))
    add(
        "Smallest plates",
        "lowest plate height in pixels (edge height, so tilt does not count)",
        (Sample(r, i) for r, i, _ in smallest),
    )
    one_row = [t for t in plates if t[2].layout == "one_row" and t[2].aspect_ratio > 0]
    one_row.sort(key=lambda t: (t[2].aspect_ratio, t[0].image_path))
    add(
        "Squattest one-row plates",
        "lowest aspect ratio among one-row labels: possible two-row plates or wrong labels",
        (Sample(r, i) for r, i, _ in one_row),
    )
    tilts = [(tilt_degrees(p), r, i) for r, i, p in plates]
    tilted = sorted((t for t in tilts if t[0] >= MIN_TILT), key=lambda t: (-t[0], t[1].image_path))
    add(
        "Most tilted plates",
        f"largest angle of any plate edge off its axis, {MIN_TILT:g}° or more",
        (Sample(r, i, f"tilt {angle:.0f}°") for angle, r, i in tilted),
    )
    two_row = [t for t in plates if t[2].layout == "two_row"]
    two_row.sort(key=lambda t: _hash_order(f"{t[0].image_path}#{t[1]}", seed))
    add("Two-row plates", f"seeded sample (seed {seed})", (Sample(r, i) for r, i, _ in two_row))

    options: dict[str, object] = {"two_row_max_aspect": two_row_max_aspect}
    if alphabet is not None:
        options["alphabet"] = alphabet
    flagged = [(r, find_anomalies(r, **options)) for r in records]
    flagged = sorted(
        ((r, p) for r, p in flagged if p), key=lambda t: _hash_order(t[0].image_path, seed)
    )
    add(
        "Flagged by anomaly rules",
        f"seeded sample of flagged images (seed {seed})",
        (_flagged_sample(r, p) for r, p in flagged),
    )

    by_subset: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        by_subset[record.subset or "(none)"].append(record)
    for subset in sorted(by_subset)[:MAX_SUBSET_BUCKETS]:
        members = sorted(by_subset[subset], key=lambda r: _hash_order(r.image_path, seed))
        add(
            f"Subset: {subset}",
            f"seeded sample (seed {seed}), wider crop",
            (_first_plate(r) for r in members),
            SCENE_MARGIN,
        )
    return buckets


def crop_box(
    sample: Sample, margin: float = PLATE_MARGIN, aspect: float = TILE_ASPECT
) -> tuple[float, float, float, float]:
    """``(x, y, width, height)`` around the plate, at ``aspect``, inside the image.

    The plate box grows by ``margin`` times its larger side on every side, is
    widened or heightened to the tile aspect, then shrunk to fit the image if
    needed and shifted to lie inside it. Without a plate the crop is the
    largest box of that aspect, centred in the image.
    """
    img_w, img_h = float(sample.record.width), float(sample.record.height)
    plate = sample.plate
    if plate is None:
        x1, y1, x2, y2 = 0.0, 0.0, img_w, img_h
        width, height = img_w, img_h
    else:
        x1, y1, x2, y2 = plate.box
        pad = margin * max(x2 - x1, y2 - y1)
        width, height = (x2 - x1) + 2 * pad, (y2 - y1) + 2 * pad
    if width / height < aspect:
        width = height * aspect
    else:
        height = width / aspect
    if width > img_w:
        width, height = img_w, img_w / aspect
    if height > img_h:
        width, height = img_h * aspect, img_h
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x = min(max(cx - width / 2, 0.0), img_w - width)
    y = min(max(cy - height / 2, 0.0), img_h - height)
    return (x, y, width, height)


def _mime(data: bytes) -> str | None:
    if data.startswith(PNG_SIGNATURE):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    return None


def _num(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def image_element(record: ImageRecord, image_id: str, data: bytes, mime: str) -> str:
    """The SVG ``<image>`` that embeds an image the first time it is shown."""
    encoded = base64.b64encode(data).decode("ascii")
    return (
        f'<image id="{image_id}" href="data:{mime};base64,{encoded}" '
        f'width="{record.width}" height="{record.height}"/>'
    )


def caption(sample: Sample) -> str:
    """Plate text, height, aspect, the sample's note and the subset, joined by dots."""
    record, plate = sample.record, sample.plate
    bits = []
    if plate is not None:
        bits += [
            plate.text or "(no text)",
            f"{plate.edge_size[1]:.0f} px tall",
            f"aspect {plate.aspect_ratio:.2f}",
        ]
    if sample.note:
        bits.append(sample.note)
    bits.append(record.subset or record.source)
    return " · ".join(bits)


def render_tile(sample: Sample, image_svg: str, margin: float = PLATE_MARGIN) -> str:
    """One tile: ``image_svg`` cropped by viewBox, the plate outline, a caption."""
    x, y, w, h = crop_box(sample, margin)
    outline = ""
    if sample.plate is not None:
        points = " ".join(f"{_num(px)},{_num(py)}" for px, py in sample.plate.corners)
        outline = (
            f'<polygon class="plate-halo" points="{points}"/>'
            f'<polygon class="plate-outline" points="{points}"/>'
        )
    label, path = escape(caption(sample)), escape(sample.record.image_path)
    return (
        '<figure class="tile">'
        f'<svg viewBox="{_num(x)} {_num(y)} {_num(w)} {_num(h)}" role="img" '
        f'aria-label="{label}" style="--outline:{_num(max(w, h) / 160)}px">'
        f"{image_svg}{outline}</svg>"
        f"<figcaption><span>{label}</span>"
        f'<span class="path" title="{path}">{path}</span></figcaption></figure>'
    )


def render_buckets(
    buckets: Sequence[SampleBucket],
    image_root: Path,
    max_image_bytes: int = 2_000_000,
    max_total_bytes: int = 16_000_000,
    resolve: Callable[[str], Path] | None = None,
) -> tuple[str, list[str]]:
    """HTML for every bucket and notes about tiles that were skipped.

    ``max_total_bytes`` caps the base64 text embedded in the report; an image
    shown again in a later bucket costs nothing. ``resolve`` maps an image
    path to its file when the images sit under more than one root.
    """
    parts: list[str] = []
    notes: list[str] = []
    embedded: dict[str, str] = {}  # image path -> element id
    used = 0
    full = False
    for bucket in buckets:
        tiles: list[str] = []
        for sample in bucket.samples:
            name = sample.record.image_path
            if name in embedded:
                tiles.append(render_tile(sample, f'<use href="#{embedded[name]}"/>', bucket.margin))
                continue
            if full:
                continue
            path = resolve(name) if resolve else image_root / name
            try:
                size = path.stat().st_size
            except OSError:
                notes.append(f"missing image {name}")
                continue
            if size > max_image_bytes:
                notes.append(f"skipped {name}: {size:,} bytes is over the per-image limit")
                continue
            cost = 4 * math.ceil(size / 3)
            if used + cost > max_total_bytes:
                notes.append("stopped embedding images: the report size limit was reached")
                full = True
                continue
            data = path.read_bytes()
            mime = _mime(data)
            if mime is None:
                notes.append(f"skipped {name}: not a PNG or JPEG file")
                continue
            used += cost
            embedded[name] = f"img-{len(embedded)}"
            tiles.append(
                render_tile(
                    sample, image_element(sample.record, embedded[name], data, mime), bucket.margin
                )
            )
        if tiles:
            parts.append(
                f"<h3>{escape(bucket.title)}</h3>"
                f'<p class="caption">Chosen by rule: {escape(bucket.rule)}.</p>'
                f'<div class="tiles">{"".join(tiles)}</div>'
            )
    return "".join(parts), notes
