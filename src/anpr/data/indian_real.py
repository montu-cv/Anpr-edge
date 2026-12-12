r"""Real Indian plates from three openly licensed Kaggle datasets.

The first training run showed that synthetic plates are not enough: on real
Indian photos the detector found 44% of plates and the reader got 12% right.
These sets add real Indian photos and plate crops:

``suprabhosaha``   car photos, one box and the text per plate (Apache 2.0);
``ankitbarai507``  car photos, one box per plate, no text (CC0);
``kp00011``        plate crops with their text (MIT).

The licences are as the uploaders declare them on Kaggle; the photos look
collected from the web, so where they first came from cannot be checked.

Labels are boxes, not corners: the detector's corner loss ignores these plates
(visibility 0) and still learns their boxes and layout. Layouts are not in the
labels and the shape of a box or crop does not tell them apart reliably, so
every plate whose crop is squat enough to be two-row (width at most 2.6 times
height) was checked by eye, once per plate text, into
``configs/indian_real_layouts.tsv``; wider plates are one-row. Two odd plates
that neither layout reads in order are kept for the detector only.

Everything is split 80/10/10 by plate text, the two text sources together, so
a plate never appears in two splits. Plates whose text is in the DCL test set,
and photos that look like a DCL photo, are dropped, so DCL stays unseen.

Usage::

    python -m anpr.data.indian_real --bundle /tmp/bundle --suprabhosaha DIR \
        --kp00011 DIR --ankitbarai507 DIR --dcl /tmp/dcl --repeat 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

from anpr.data.bundle import OCR_HEIGHT, pose_label
from anpr.data.rectify import rectify
from anpr.data.splits import group_split, leaked_groups
from anpr.data.voc import parse_voc
from anpr.postprocess.text import canonicalize

SOURCES = {
    "suprabhosaha": (
        "https://www.kaggle.com/datasets/suprabhosaha/"
        "indian-vehicle-number-plate-detection-dataset",
        "Apache 2.0",
    ),
    "ankitbarai507": (
        "https://www.kaggle.com/datasets/ankitbarai507/indian-vehicle-license-plates",
        "CC0",
    ),
    "kp00011": (
        "https://www.kaggle.com/datasets/kp00011/"
        "indian-vehical-number-plate-ocr-labeled-dataset",
        "MIT",
    ),
}
PLATE = re.compile(r"[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{1,4}|\d{2}BH\d{4}[A-Z]{1,2}")
REVIEWED_MAX_ASPECT = 2.6  # plates this squat or squatter had their layout checked by eye
LAYOUTS = Path(__file__).resolve().parents[3] / "configs" / "indian_real_layouts.tsv"
MAX_SIDE = 1280  # training photos are shrunk to this; the detector sees 640
PAD = 0.08  # crop margin around a box, as a share of its size
RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Photo:
    """A photo with its plates: pixel boxes and texts ('' when unknown)."""

    path: Path
    boxes: tuple[Box, ...]
    texts: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class Crop:
    """A plate crop and its text."""

    path: Path
    text: str
    source: str


def plate_text(raw: str) -> str:
    """Canonical text if it has the form of an Indian plate, else ''.

    >>> plate_text("MH.01.AV.7461"), plate_text("KA19/TR01/2010-2011")
    ('MH01AV7461', '')
    """
    text = canonicalize(raw)
    return text if PLATE.fullmatch(text) else ""


def read_layouts(path: Path = LAYOUTS) -> dict[str, str]:
    """Checked layouts by key (plate text, or ``file:<source>/<name>``)."""
    if not path.is_file():
        return {}
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return {key: layout for key, layout, *_ in (row.split("\t") for row in rows if row)}


def layout_of(key: str, width: float, height: float, layouts: dict[str, str]) -> str:
    """``one_row``, ``two_row`` or ``skip``: checked by eye, else one row if wide.

    Raises:
        KeyError: for a squat plate nobody checked (add it to the layouts file).
    """
    if key in layouts:
        return layouts[key]
    if width > REVIEWED_MAX_ASPECT * height:
        return "one_row"
    raise KeyError(f"layout of {key!r} was never checked; add it to {LAYOUTS.name}")


def photo_key(photo: Photo, text: str) -> str:
    """Layout key of one plate in a photo."""
    return text or f"file:{photo.source}/{photo.path.name}"


def _size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).size


def read_suprabhosaha(root: Path) -> list[Photo]:
    """``dataset/input_images`` and ``dataset/annotations``: ``TEXT cx cy w h`` lines."""
    base = next(root.rglob("input_images")).parent
    photos = []
    for path in sorted((base / "input_images").iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = next(
            (
                c
                for c in (
                    base / "annotations" / f"{path.name}.txt",
                    base / "annotations" / f"{path.stem}.txt",
                )
                if c.is_file()
            ),
            None,
        )
        if label is None:
            continue
        width, height = _size(path)
        boxes, texts = [], []
        for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cx, cy, w, h = (float(v) for v in parts[-4:])
            boxes.append(
                (
                    (cx - w / 2) * width,
                    (cy - h / 2) * height,
                    (cx + w / 2) * width,
                    (cy + h / 2) * height,
                )
            )
            texts.append(plate_text("".join(parts[:-4])))
        if boxes:
            photos.append(Photo(path, tuple(boxes), tuple(texts), "suprabhosaha"))
    return photos


def read_ankitbarai507(root: Path) -> list[Photo]:
    """``images/N.jpg`` with ``images/N.txt``: ``x1 y1 x2 y2`` lines, in [0, 1]."""
    photos = []
    for label in sorted(root.rglob("*.txt")):
        path = next(
            (label.with_suffix(s) for s in IMAGE_SUFFIXES if label.with_suffix(s).is_file()), None
        )
        if path is None:
            continue
        width, height = _size(path)
        boxes = []
        for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) == 4:
                x1, y1, x2, y2 = (float(v) for v in parts)
                boxes.append((x1 * width, y1 * height, x2 * width, y2 * height))
        if boxes:
            photos.append(Photo(path, tuple(boxes), ("",) * len(boxes), "ankitbarai507"))
    return photos


def read_kp00011(root: Path) -> list[Crop]:
    """``{train,valid,test}_labels.txt`` (``file<TAB>text``) and ``images/<split>/``."""
    crops = []
    for labels in sorted(root.rglob("*_labels.txt")):
        split = labels.name.removesuffix("_labels.txt")
        for line in re.split(r"\r\n|\n|\r", labels.read_text(encoding="utf-8")):
            name, _, raw = line.partition("\t")
            path = labels.parent / "images" / split / name
            if raw and path.is_file():
                crops.append(Crop(path, plate_text(raw), "kp00011"))
    return crops


def average_hash(path: Path) -> int:
    """64-bit average hash of the upright grey image, for finding near copies."""
    with Image.open(path) as image:
        small = ImageOps.exif_transpose(image).convert("L").resize((8, 8), Image.BILINEAR)
    pixels = list(small.getdata())
    mean = sum(pixels) / 64
    return sum(1 << k for k, value in enumerate(pixels) if value > mean)


def near_copies(hashes: Iterable[int], others: Iterable[int], bits: int = 3) -> set[int]:
    """Hashes in ``hashes`` within ``bits`` differing bits of one in ``others``."""
    others = list(others)
    return {h for h in hashes if any(bin(h ^ o).count("1") <= bits for o in others)}


def is_copy(photo: Photo, other: Photo, hashes: dict[Path, int], bits: int = 3) -> bool:
    """Near-identical photos whose known plate texts do not disagree."""
    if bin(hashes[photo.path] ^ hashes[other.path]).count("1") > bits:
        return False
    texts, other_texts = {t for t in photo.texts if t}, {t for t in other.texts if t}
    return not (texts and other_texts and texts != other_texts)


def dcl_reference(dcl: Path | None) -> tuple[set[str], set[int]]:
    """Plate texts and photo hashes of the DCL test set (empty if not given)."""
    if dcl is None or not (dcl / "Annotations").is_dir():
        return set(), set()
    texts, hashes = set(), set()
    for xml in sorted((dcl / "Annotations").glob("*.xml")):
        record = parse_voc(xml)
        texts.update(p.text for p in record.plates if p.text)
        if (dcl / "images" / record.image_path).is_file():
            hashes.add(average_hash(dcl / "images" / record.image_path))
    return texts, hashes


def _padded(box: Box, width: int, height: int) -> tuple[tuple[float, float], ...]:
    x1, y1, x2, y2 = box
    dx, dy = PAD * (x2 - x1), PAD * (y2 - y1)
    x1, y1 = max(0.0, x1 - dx), max(0.0, y1 - dy)
    x2, y2 = min(float(width), x2 + dx), min(float(height), y2 + dy)
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))


def _name(item: Photo | Crop) -> str:
    """Source and file name: the same on every machine, unlike the full path."""
    return f"{item.source}/{item.path.parent.name}/{item.path.name}"


def _group(item: Photo | Crop) -> str:
    if isinstance(item, Crop):
        return item.text or f"file:{_name(item)}"
    return next((t for t in item.texts if t), f"file:{_name(item)}")


def build(
    bundle: Path,
    photos: list[Photo],
    crops: list[Crop],
    dcl: Path | None = None,
    repeat: int = 1,
    seed: int = 0,
    layouts: dict[str, str] | None = None,
) -> dict:
    """Write training photos, crops and the test set into ``bundle``; return counts."""
    layouts = read_layouts() if layouts is None else layouts
    dcl_texts, dcl_hashes = dcl_reference(dcl)
    hashes = {photo.path: average_hash(photo.path) for photo in photos}
    # The same photo can be in two sources: keep the copy that has text.
    kept: list[Photo] = []
    for photo in sorted(photos, key=lambda p: (p.source != "suprabhosaha", _name(p))):
        if not any(is_copy(photo, other, hashes) for other in kept):
            kept.append(photo)
    copies = len(photos) - len(kept)
    looks_like_dcl = near_copies(hashes.values(), dcl_hashes)
    photos = [
        p for p in kept if hashes[p.path] not in looks_like_dcl and not dcl_texts & set(p.texts)
    ]
    crops = [c for c in crops if c.text not in dcl_texts]
    splits = group_split([*photos, *crops], _group, RATIOS, seed)
    if leaked_groups(splits, _group):
        raise RuntimeError("a plate text is in two splits")

    det, ocr = bundle / "det", bundle / "ocr"
    lines = {
        name: ["file\ttext\tlayout\tsplit_row\tsubset\tplate_height\tsource"] for name in RATIOS
    }
    test_meta = ["file\ttext\tlayout\tx1\ty1\tx2\ty2\tsource"]
    counts: dict[str, int] = {}
    for split, items in splits.items():
        folder = ocr / f"indian_real_{split}"
        folder.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(sorted(items, key=_name)):
            name = f"ri_{split}_{index:05d}"
            with Image.open(item.path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            if isinstance(item, Crop):
                layout = layout_of(item.text, *image.size, layouts) if item.text else "skip"
                if layout != "skip":
                    image.save(folder / f"{name}.jpg", "JPEG", quality=95)
                    lines[split].append(
                        f"{name}.jpg\t{item.text}\t{layout}\t0\tindian_real\t"
                        f"{image.height}\t{item.source}"
                    )
                    counts[f"crops_{split}"] = counts.get(f"crops_{split}", 0) + 1
                continue
            kinds = [
                layout_of(photo_key(item, text), box[2] - box[0], box[3] - box[1], layouts)
                for box, text in zip(item.boxes, item.texts, strict=True)
            ]
            rows = zip(item.boxes, item.texts, kinds, strict=True)
            for k, (box, text, layout) in enumerate(rows):
                if text and layout != "skip":
                    corners = _padded(box, *image.size)
                    crop = rectify(image, corners, OCR_HEIGHT)
                    crop.save(folder / f"{name}_{k}.jpg", "JPEG", quality=95)
                    lines[split].append(
                        f"{name}_{k}.jpg\t{text}\t{layout}\t0\tindian_real\t"
                        f"{box[3] - box[1]:.0f}\t{item.source}"
                    )
                    counts[f"crops_{split}"] = counts.get(f"crops_{split}", 0) + 1
            if split == "test":  # full resolution: the reader crops from the original
                folder_test = bundle / "indian_real" / "images"
                folder_test.mkdir(parents=True, exist_ok=True)
                image.save(folder_test / f"{name}.jpg", "JPEG", quality=95)
                for box, text, layout in zip(item.boxes, item.texts, kinds, strict=True):
                    test_meta.append(
                        f"{name}.jpg\t{text if layout != 'skip' else ''}\t"
                        f"{layout if layout != 'skip' else 'one_row'}\t"
                        + "\t".join(f"{v:.1f}" for v in box)
                        + f"\t{item.source}"
                    )
                counts["test_photos"] = counts.get("test_photos", 0) + 1
                continue
            scale = min(1.0, MAX_SIDE / max(image.size))
            small = (
                image.resize(
                    (round(image.width * scale), round(image.height * scale)), Image.LANCZOS
                )
                if scale < 1
                else image
            )
            label = (
                "\n".join(
                    pose_label(
                        ((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
                        *small.size,
                        "two_row" if kind == "two_row" else "one_row",
                        visible=False,
                    )
                    for (x1, y1, x2, y2), kind in zip(
                        ((v * scale for v in b) for b in item.boxes), kinds, strict=True
                    )
                )
                + "\n"
            )
            images, labels = det / "images" / split, det / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)
            small.save(images / f"{name}.jpg", "JPEG", quality=92)
            (labels / f"{name}.txt").write_text(label, encoding="utf-8")
            # Real photos are few next to CCPD: repeat them in training.
            for copy in range(1, repeat if split == "train" else 1):
                os.link(images / f"{name}.jpg", images / f"{name}_r{copy}.jpg")
                (labels / f"{name}_r{copy}.txt").write_text(label, encoding="utf-8")
            counts[f"photos_{split}"] = counts.get(f"photos_{split}", 0) + 1
    for split in RATIOS:
        (ocr / f"indian_real_{split}" / "labels.tsv").write_text(
            "\n".join(lines[split]) + "\n", encoding="utf-8"
        )
    (bundle / "indian_real").mkdir(parents=True, exist_ok=True)
    (bundle / "indian_real" / "meta.tsv").write_text("\n".join(test_meta) + "\n", encoding="utf-8")
    counts.update(
        duplicate_photos_dropped=copies, dcl_lookalikes_dropped=len(looks_like_dcl), repeat=repeat
    )
    summary = {"counts": counts, "sources": SOURCES}
    (bundle / "indian_real" / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.data.indian_real",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--suprabhosaha", type=Path, required=True)
    parser.add_argument("--ankitbarai507", type=Path, required=True)
    parser.add_argument("--kp00011", type=Path, required=True)
    parser.add_argument("--dcl", type=Path, default=None, help="test set to keep unseen")
    parser.add_argument("--repeat", type=int, default=3, help="copies of each training photo")
    args = parser.parse_args(argv)
    photos = read_suprabhosaha(args.suprabhosaha) + read_ankitbarai507(args.ankitbarai507)
    summary = build(args.bundle, photos, read_kp00011(args.kp00011), args.dcl, args.repeat)
    print(json.dumps(summary["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
