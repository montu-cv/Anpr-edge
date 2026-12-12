"""Load the Indian data into the unified schema, so the CCPD report code can describe it.

Four sources, each optional:

``indian_real_photos``  real photos (``anpr.data.indian_real``): train and val from
                        the detector labels, test from ``indian_real/meta.tsv``;
``indian_real_crops``   real plate crops with their text, all three splits;
``extra``               box-only plate photos (``anpr.data.extra_plates collect``);
``hetra``               IITM-HeTra CCTV frames with vehicle classes.

Image paths are stored with a prefix (``bundle/``, ``extra/``, ``hetra/``) so a
report never shows where the data sits on this machine; :func:`resolver` turns
them back into real paths. DCL is left out on purpose: its licence (CC BY-NC-ND)
forbids sharing derivatives, and a report with its photos would be one.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable
from pathlib import Path

from anpr.data.imagesize import image_size
from anpr.data.schema import ImageRecord, PlateAnnotation, VehicleAnnotation
from anpr.train.vehicles import frame_number, read_hetra

LAYOUTS = ("one_row", "two_row")  # detector classes 0 and 1
REPEAT = re.compile(r"_r\d+$")  # hard-linked repeats of a training photo
Errors = list[tuple[str, str]]


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _box_corners(x1: float, y1: float, x2: float, y2: float):
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def pose_plates(label: Path, width: int, height: int) -> list[PlateAnnotation]:
    r"""Plates of one detector label: corners if visible, else the box corners.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = Path(tmp) / "a.txt"
    ...     _ = path.write_text("1 0.5 0.5 0.2 0.2 0.4 0.4 2 0.6 0.4 2 0.6 0.6 2 0.4 0.6 2\n"
    ...                         "0 0.5 0.1 0.4 0.1 0 0 0 0 0 0 0 0 0 0 0 0\n")
    ...     plates = pose_plates(path, 100, 50)
    >>> [(p.layout, p.corners[0], p.legible) for p in plates]
    [('two_row', (40.0, 20.0), False), ('one_row', (30.0, 2.5), False)]
    """
    plates = []
    for line in label.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        kind = LAYOUTS[int(parts[0])]
        cx, cy, w, h = (float(v) for v in parts[1:5])
        points = [float(v) for v in parts[5:17]]
        if len(points) == 12 and all(points[k] > 0 for k in (2, 5, 8, 11)):
            corners = tuple((points[k] * width, points[k + 1] * height) for k in (0, 3, 6, 9))
        else:
            corners = _box_corners(
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        plates.append(PlateAnnotation(corners, "", kind, legible=False))  # type: ignore[arg-type]
    return plates


def load_indian_real(bundle: Path) -> tuple[list[ImageRecord], Errors]:
    """Photos (with layouts) and crops (with text) of the real Indian set."""
    records: list[ImageRecord] = []
    errors: Errors = []
    for split in ("train", "val"):
        for label in sorted((bundle / "det" / "labels" / split).glob("ri_*.txt")):
            if REPEAT.search(label.stem):
                continue
            image = bundle / "det" / "images" / split / f"{label.stem}.jpg"
            name = f"bundle/det/images/{split}/{image.name}"
            try:
                width, height = image_size(image)
            except (OSError, ValueError) as error:
                errors.append((name, str(error)))
                continue
            records.append(
                ImageRecord(
                    name,
                    width,
                    height,
                    "indian_real_photos",
                    split,
                    label.stem,
                    tuple(pose_plates(label, width, height)),
                    subset="photos",
                )
            )
    meta = bundle / "indian_real" / "meta.tsv"
    if meta.is_file():
        by_file: dict[str, list[dict]] = {}
        for row in _rows(meta):
            by_file.setdefault(row["file"], []).append(row)
        for file, rows in sorted(by_file.items()):
            name = f"bundle/indian_real/images/{file}"
            try:
                width, height = image_size(bundle / "indian_real" / "images" / file)
            except (OSError, ValueError) as error:
                errors.append((name, str(error)))
                continue
            plates = tuple(
                PlateAnnotation(
                    _box_corners(*(float(r[k]) for k in ("x1", "y1", "x2", "y2"))),
                    r["text"],
                    r["layout"],
                    legible=bool(r["text"]),
                )
                for r in rows
            )  # type: ignore[arg-type]
            records.append(
                ImageRecord(
                    name,
                    width,
                    height,
                    "indian_real_photos",
                    "test",
                    rows[0]["text"] or file,
                    plates,
                    subset=rows[0]["source"],
                )
            )
    for split in ("train", "val", "test"):
        labels = bundle / "ocr" / f"indian_real_{split}" / "labels.tsv"
        if not labels.is_file():
            continue
        for row in _rows(labels):
            name = f"bundle/ocr/indian_real_{split}/{row['file']}"
            try:
                width, height = image_size(labels.parent / row["file"])
            except (OSError, ValueError) as error:
                errors.append((name, str(error)))
                continue
            plate = PlateAnnotation(
                _box_corners(0, 0, width, height),
                row["text"],
                row["layout"],  # type: ignore[arg-type]
                legible=bool(row["text"]),
            )
            records.append(
                ImageRecord(
                    name,
                    width,
                    height,
                    "indian_real_crops",
                    split,
                    row["text"] or name,
                    (plate,),
                    subset=row["source"],
                )
            )
    return records, errors


def load_extra(extra: Path) -> tuple[list[ImageRecord], Errors]:
    """Box-only plate photos; layouts are unknown until the detector labels them."""
    records: list[ImageRecord] = []
    errors: Errors = []
    for row in _rows(extra / "boxes.tsv"):
        name = f"extra/images/{row['file']}"
        try:
            width, height = image_size(extra / "images" / row["file"])
        except (OSError, ValueError) as error:
            errors.append((name, str(error)))
            continue
        plates = tuple(
            PlateAnnotation(
                _box_corners(*(float(v) for v in box.split(","))), "", "unknown", legible=False
            )
            for box in row["boxes"].split(";")
            if box
        )
        subset = row["source"] + (" (stretched)" if row["stretched"] == "1" else "")
        records.append(
            ImageRecord(name, width, height, "extra", "train", row["file"], plates, subset=subset)
        )
    return records, errors


def load_hetra(hetra: Path, val_share: float = 0.1) -> tuple[list[ImageRecord], Errors]:
    """IITM-HeTra Dataset-2 frames with our vehicle classes, split as in training."""
    base = next(p for p in sorted(hetra.rglob("Dataset-2")) if (p / "xmls").is_dir())
    trainval = sorted((base / "xmls").glob("*.xml"), key=frame_number)
    cut = round(len(trainval) * (1 - val_share))
    parts = (
        ("train", "images", trainval[:cut]),
        ("val", "images", trainval[cut:]),
        ("test", "images_test", sorted((base / "xmls_test").glob("*.xml"), key=frame_number)),
    )
    records: list[ImageRecord] = []
    errors: Errors = []
    for split, folder, xmls in parts:
        for xml in xmls:
            name = f"hetra/{base.relative_to(hetra).as_posix()}/{folder}/{xml.stem}.jpg"
            try:
                width, height, objects = read_hetra(xml)
            except (OSError, ValueError) as error:
                errors.append((name, str(error)))
                continue
            vehicles = tuple(
                VehicleAnnotation(box, kind) for kind, box in objects  # type: ignore[arg-type]
            )
            records.append(
                ImageRecord(
                    name,
                    width,
                    height,
                    "hetra",
                    split,
                    xml.stem,
                    vehicles=vehicles,
                    capture="day",
                    subset="cctv",
                )
            )
    return records, errors


def resolver(roots: dict[str, Path]) -> Callable[[str], Path]:
    """Map ``prefix/rest`` back to ``roots[prefix] / rest``.

    >>> resolver({"extra": Path("/data/x")})("extra/images/a.jpg").as_posix()
    '/data/x/images/a.jpg'
    """

    def resolve(name: str) -> Path:
        prefix, _, rest = name.partition("/")
        return roots[prefix] / rest

    return resolve
