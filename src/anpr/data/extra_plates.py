r"""More real Indian plates: Roboflow Universe projects and Kaggle sets, boxes only.

Two steps, because the second needs a trained detector and a GPU:

``collect`` (on any machine) reads every source, keeps one image per original
photo, drops near-copies across sources and anything that looks like a test
photo (the held-out ``indian_real`` test set and DCL), and writes a compact
folder: images (longest side at most 1280 px) and ``boxes.tsv``.

``label`` (next to the GPU) gives every box a layout. The sources only say
"plate", so the detector from the previous run, which learned one- and
two-row plates as classes, labels them: a box takes the class of the
predicted box it overlaps (IoU 0.5 or more). A box the detector misses falls
back to its shape when the image was not stretched (two-row at most 1.6
wide per unit height, one-row at least 2.6); otherwise its image is dropped,
since a wrong class would teach the wrong layout.

Roboflow exports need care:

* Augmented copies. A version may hold several copies of each training photo
  (flipped, rotated, blurred). ``tools/fetch_roboflow.py`` picks the least
  augmented version, and here only one copy per original is kept: Roboflow
  names every copy ``<original>.rf.<hash>``. Copies from validation and test
  splits are preferred, as Roboflow only augments the training split.
* Stretching. Many versions are resized to 640 x 640 without keeping the
  aspect ratio. Such images are recorded as stretched: their boxes are fine
  for detection, but their shapes say nothing about the layout.
* Mirrored plates (horizontal flips) are harmless for the detector, which
  flips its training images anyway; none of these images feed the reader.

Usage::

    python -m anpr.data.extra_plates collect --out data/extra --roboflow data/roboflow \
        --yolo deepakat002=DIR gujarat=DIR --ban DIR [DIR ...]
    python -m anpr.data.extra_plates label --extra DIR --bundle /tmp/bundle --model best.pt
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

from PIL import Image, ImageOps

from anpr.data.bundle import pose_label
from anpr.data.indian_real import IMAGE_SUFFIXES, average_hash

Box = tuple[float, float, float, float]
PLATE_CLASS = re.compile(r"plate|number|licen|anpr|\blp\b|\bnp\b", re.I)
MAX_SIDE = 1280
TWO_ROW_AT_MOST, ONE_ROW_AT_LEAST = 1.6, 2.6
FINE_BITS = 64  # of 256: stretched or recompressed copies of one photo stay well below
CLOSE_UP_SHARE = 0.5  # a plate filling half the image is a close-up, not a scene
SPLIT_PREFERENCE = ("valid", "test", "train")  # Roboflow augments only "train"


@dataclass(frozen=True)
class Source:
    """One image with its plate boxes (pixels)."""

    path: Path
    boxes: tuple[Box, ...]
    source: str
    original: str  # the photo it was made from: augmented copies share it
    stretched: bool


def label_boxes(label_file: Path, width: int, height: int, classes: set[int]) -> list[Box]:
    """Pixel boxes of ``classes`` in a YOLO label (boxes or polygons)."""
    boxes = []
    if not label_file.is_file():
        return boxes
    for line in label_file.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 5 or not parts[0].isdigit() or int(parts[0]) not in classes:
            continue
        values = [float(v) for v in parts[1:]]
        if len(values) == 4:
            cx, cy, w, h = values
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        else:  # polygon: x y pairs
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        x1, y1 = max(0.0, x1) * width, max(0.0, y1) * height
        x2, y2 = min(1.0, x2) * width, min(1.0, y2) * height
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            boxes.append((x1, y1, x2, y2))
    return boxes


def plate_classes(names: Sequence[str]) -> set[int]:
    """Class ids that mean "plate"; a one-class set counts as plates.

    >>> sorted(plate_classes(["car", "number_plate"])), plate_classes(["objects"])
    ([1], {0})
    >>> plate_classes(list("0123456789"))
    set()
    """
    found = {k for k, name in enumerate(names) if PLATE_CLASS.search(str(name))}
    return found or ({0} if len(names) == 1 else set())


def original_of(path: Path) -> str:
    """The photo a Roboflow image was made from.

    >>> original_of(Path("car_12_jpg.rf.3f9a.jpg"))
    'car_12_jpg'
    """
    return re.sub(r"\.rf\.[0-9A-Za-z]+$", "", path.stem)


def _names(data_yaml: Path) -> list[str]:
    import yaml  # pylint: disable=import-outside-toplevel

    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8")).get("names") or []
    return list(names.values()) if isinstance(names, dict) else list(names)


def _size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).size


def read_roboflow(folder: Path) -> list[Source]:
    """One image per original photo from a ``tools/fetch_roboflow.py`` download."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    resize = ((manifest.get("version_info") or {}).get("preprocessing") or {}).get("resize") or {}
    stretched = str(resize.get("format", "")).lower().startswith("stretch")
    root = folder / "yolov8"
    classes = plate_classes(_names(root / "data.yaml"))
    if not classes:
        return []
    name = f"roboflow:{manifest['workspace']}/{manifest['project']}/{manifest['version']}"
    copies: dict[str, list[Path]] = defaultdict(list)
    for split in SPLIT_PREFERENCE:
        for path in sorted((root / split / "images").glob("*")):
            if path.suffix.lower() in IMAGE_SUFFIXES:
                copies[original_of(path)].append(path)
    sources = []
    for original, paths in sorted(copies.items()):
        path = paths[0]  # validation or test copies come first: never augmented
        boxes = label_boxes(
            path.parent.parent / "labels" / f"{path.stem}.txt", *_size(path), classes
        )
        if boxes:
            sources.append(Source(path, tuple(boxes), name, f"{name}:{original}", stretched))
    return sources


def read_yolo(root: Path, name: str) -> list[Source]:
    """Plates of a plain YOLO set.

    Each image's label is the same name with ``.txt``, either beside it or in
    the matching ``labels`` folder.
    """
    names_file = next(iter(sorted(root.rglob("classes.txt"))), None)
    data_yaml = next(iter(sorted(root.rglob("data.yaml"))), None)
    if names_file is not None:
        names = names_file.read_text(encoding="utf-8").split()
    elif data_yaml is not None:
        names = _names(data_yaml)
    else:
        names = ["plate"]
    classes = plate_classes(names)
    sources = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        beside = path.with_suffix(".txt")
        parts = list(path.parts)
        if "images" in parts:
            parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        label_file = beside if beside.is_file() else Path(*parts).with_suffix(".txt")
        boxes = label_boxes(label_file, *_size(path), classes)
        if boxes:
            sources.append(Source(path, tuple(boxes), name, f"{name}:{path.stem}", False))
    return sources


def hash_bands(value: int) -> list[tuple[int, int]]:
    """Four 16-bit bands: hashes within 3 bits of each other share at least one."""
    return [(k, (value >> (16 * k)) & 0xFFFF) for k in range(4)]


def unique(
    sources: Iterable[Source],
    banned: Iterable[int],
    hash_of: Callable[[Path], int],
    bits: int = 3,
    fine_of: Callable[[Path], int] | None = None,
    fine_bits: int = FINE_BITS,
) -> tuple[list[Source], dict[str, int]]:
    """Drop near-copies of each other and of ``banned`` hashes; count what went.

    Two kept candidates are copies when their 64-bit average hashes are within
    ``bits`` AND, if ``fine_of`` is given, their 256-bit difference hashes are
    within ``fine_bits``: the coarse hash alone pairs different close-up
    plates. A banned (test set) photo needs only the coarse match, so the
    guard against test leakage stays strict.
    """
    buckets: dict[tuple[int, int], list[tuple[int, int | None]]] = defaultdict(list)

    def near(value: int, fine: int | None) -> bool:
        return any(
            bin(value ^ other).count("1") <= bits
            and (
                fine is None or other_fine is None or bin(fine ^ other_fine).count("1") <= fine_bits
            )
            for band in hash_bands(value)
            for other, other_fine in buckets[band]
        )

    def add(value: int, fine: int | None) -> None:
        for band in hash_bands(value):
            buckets[band].append((value, fine))

    banned = list(banned)
    for value in banned:
        add(value, None)
    kept, dropped = [], {"near_copy": 0}
    for source in sources:
        value = hash_of(source.path)
        fine = fine_of(source.path) if fine_of else None
        if near(value, fine):
            dropped["near_copy"] += 1
            continue
        add(value, fine)
        kept.append(source)
    dropped["banned_reference_photos"] = len(banned)
    return kept, dropped


def difference_hash(path: Path) -> int:
    """256-bit difference hash (16 x 16 left-right brightness steps)."""
    with Image.open(path) as image:
        grey = ImageOps.exif_transpose(image).convert("L").resize((17, 16), Image.BILINEAR)
    pixels = list(grey.getdata())
    return sum(
        1 << (row * 16 + col)
        for row in range(16)
        for col in range(16)
        if pixels[row * 17 + col] > pixels[row * 17 + col + 1]
    )


def _fingerprint(path: Path) -> tuple[int, int, int, int]:
    width, height = _size(path)
    return average_hash(path), difference_hash(path), width, height


def plate_share(source: Source, width: int, height: int) -> float:
    """Largest plate box area over the image area.

    >>> plate_share(Source(Path("a"), ((0, 0, 50, 20),), "s", "a", False), 100, 40)
    0.25
    """
    return max((b[2] - b[0]) * (b[3] - b[1]) for b in source.boxes) / max(width * height, 1)


def hash_all(paths: Sequence[Path], workers: int | None = None) -> dict[Path, int]:
    """Average hashes of ``paths``, on every core."""
    with Pool(workers or os.cpu_count()) as pool:
        return dict(zip(paths, pool.map(average_hash, paths, chunksize=32), strict=True))


def _shrink(job: tuple[Path, Path]) -> float:
    """Save ``source`` as a JPEG at most ``MAX_SIDE`` px; return the scale used."""
    source, target = job
    with Image.open(source) as opened:
        if opened.format == "JPEG":  # decode big photos at a reduced size directly
            opened.draft("RGB", (MAX_SIDE, MAX_SIDE))
        full = max(_size(source))
        image = ImageOps.exif_transpose(opened).convert("RGB")
    scale = min(1.0, MAX_SIDE / full)
    size = (
        round(image.width * full * scale / max(image.size)),
        round(image.height * full * scale / max(image.size)),
    )
    if size != image.size:
        image = image.resize(size, Image.LANCZOS)
    image.save(target, "JPEG", quality=92)
    return scale


def collect(out: Path, sources: list[Source], banned: Iterable[int]) -> dict:
    """Write the kept images (shrunk) and ``boxes.tsv``; return counts."""
    # Sources with stretched images go last, so a copy that kept its shape wins.
    ordered = sorted(sources, key=lambda s: (s.stretched, s.source, s.original))
    with Pool(os.cpu_count()) as pool:
        prints = dict(
            zip(
                [s.path for s in ordered],
                pool.map(_fingerprint, [s.path for s in ordered], chunksize=32),
                strict=True,
            )
        )
    scenes = [s for s in ordered if plate_share(s, *prints[s.path][2:]) <= CLOSE_UP_SHARE]
    kept, dropped = unique(scenes, banned, lambda p: prints[p][0], fine_of=lambda p: prints[p][1])
    dropped["plate_close_ups"] = len(ordered) - len(scenes)
    (out / "images").mkdir(parents=True, exist_ok=True)
    names = [f"ex_{index:06d}.jpg" for index in range(len(kept))]
    with Pool(os.cpu_count()) as pool:
        scales = pool.map(
            _shrink,
            [(item.path, out / "images" / name) for item, name in zip(kept, names, strict=True)],
            chunksize=16,
        )
    lines = ["file\tsource\tstretched\tboxes"]
    per_source: dict[str, int] = defaultdict(int)
    for item, name, scale in zip(kept, names, scales, strict=True):
        boxes = ";".join(",".join(f"{v * scale:.1f}" for v in box) for box in item.boxes)
        lines.append(f"{name}\t{item.source}\t{int(item.stretched)}\t{boxes}")
        per_source[item.source] += 1
    (out / "boxes.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "images": len(kept),
        "read": len(sources),
        "dropped": dropped,
        "per_source": dict(sorted(per_source.items())),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def layout_for(box: Box, predicted: Sequence[tuple[Box, str]], stretched: bool) -> str | None:
    """Layout from the best-overlapping prediction, else from the shape, else ``None``.

    >>> layout_for((0, 0, 40, 10), [((1, 0, 40, 10), "two_row")], False)
    'two_row'
    >>> layout_for((0, 0, 40, 10), [], False), layout_for((0, 0, 20, 10), [], False)
    ('one_row', None)
    """
    overlap, layout = max(((iou(box, b), kind) for b, kind in predicted), default=(0.0, ""))
    if overlap >= 0.5:
        return layout
    if stretched:
        return None
    aspect = (box[2] - box[0]) / max(box[3] - box[1], 1e-6)
    if aspect <= TWO_ROW_AT_MOST:
        return "two_row"
    if aspect >= ONE_ROW_AT_LEAST:
        return "one_row"
    return None


def label(extra: Path, bundle: Path, predict: Callable[[Path], list[tuple[Box, str]]]) -> dict:
    """Write labelled training images into ``bundle``'s detector set."""
    images, labels = bundle / "det" / "images" / "train", bundle / "det" / "labels" / "train"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    counts = {
        "images": 0,
        "boxes": 0,
        "by_detector": 0,
        "by_shape": 0,
        "dropped_images": 0,
        "two_row": 0,
    }
    rows = (extra / "boxes.tsv").read_text(encoding="utf-8").splitlines()[1:]
    for row in rows:
        name, _, stretched, boxes_text = row.split("\t")
        boxes = [tuple(float(v) for v in b.split(",")) for b in boxes_text.split(";")]
        path = extra / "images" / name
        predicted = predict(path)
        kinds = [layout_for(b, predicted, stretched == "1") for b in boxes]
        if any(kind is None for kind in kinds):
            counts["dropped_images"] += 1
            continue
        width, height = _size(path)
        lines = [
            pose_label(((x1, y1), (x2, y1), (x2, y2), (x1, y2)), width, height, kind, visible=False)
            for (x1, y1, x2, y2), kind in zip(boxes, kinds, strict=True)
        ]
        (images / name).symlink_to(path.resolve())
        (labels / f"{Path(name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        counts["images"] += 1
        counts["boxes"] += len(boxes)
        counts["two_row"] += sum(kind == "two_row" for kind in kinds)
        for box in boxes:
            matched = max((iou(box, b) for b, _ in predicted), default=0.0) >= 0.5
            counts["by_detector" if matched else "by_shape"] += 1
    return counts


def _ultralytics_predictor(model: str) -> Callable[[Path], list[tuple[Box, str]]]:
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    detector = YOLO(model)

    def predict(path: Path) -> list[tuple[Box, str]]:
        result = detector.predict(
            str(path), imgsz=640, conf=0.25, verbose=False, agnostic_nms=True
        )[0]
        return [
            (tuple(box), ("one_row", "two_row")[int(kind)])
            for box, kind in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), strict=True)
        ]

    return predict


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.data.extra_plates",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    gather = commands.add_parser("collect")
    gather.add_argument("--out", type=Path, required=True)
    gather.add_argument("--roboflow", type=Path, default=None, help="folder of downloads")
    gather.add_argument("--yolo", nargs="*", default=[], help="name=folder of a YOLO set")
    gather.add_argument(
        "--ban", nargs="*", type=Path, default=[], help="folders of photos to keep out (test sets)"
    )
    tag = commands.add_parser("label")
    tag.add_argument("--extra", type=Path, required=True)
    tag.add_argument("--bundle", type=Path, required=True)
    tag.add_argument("--model", required=True, help="detector that knows the two layouts")
    args = parser.parse_args(argv)
    if args.command == "label":
        counts = label(args.extra, args.bundle, _ultralytics_predictor(args.model))
        (args.bundle / "extra_label_counts.json").write_text(json.dumps(counts, indent=2))
        print(json.dumps(counts, indent=2))
        return 0
    sources: list[Source] = []
    if args.roboflow is not None:
        for folder in sorted(args.roboflow.glob("*__v*")):
            if (folder / "manifest.json").is_file():
                found = read_roboflow(folder)
                print(f"{folder.name}: {len(found)} originals", flush=True)
                sources += found
    for spec in args.yolo:
        name, _, folder = spec.partition("=")
        found = read_yolo(Path(folder), name)
        print(f"{name}: {len(found)} images", flush=True)
        sources += found
    banned = list(
        hash_all(
            [
                p
                for folder in args.ban
                for p in sorted(folder.rglob("*"))
                if p.suffix.lower() in IMAGE_SUFFIXES
            ]
        ).values()
    )
    print(json.dumps(collect(args.out, sources, banned), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
