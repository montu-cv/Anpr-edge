"""Build the compact training bundle (CCPD + DCL) for the GPU notebook.

``python -m anpr.data.bundle --ccpd DATA/CCPD2019 --out data/bundle`` writes:

``det/``
    YOLO-pose data: images resized so the long side is 640 px, and one label
    line per plate, ``0 cx cy w h x1 y1 2 ... x4 y4 2`` (box and the four
    corners, normalised, clockwise from top-left). ``ccpd_np`` images (no
    plate) go into val and test with empty labels, to measure false alarms.
    ``data.yaml`` and ``test_meta.tsv`` (subset and text per test image).
``det/originals/``
    The full-resolution test images, so end-to-end evaluation can detect on
    the small image and read the plate from the original ("detect low, read
    high").
``ocr/ccpd_<split>/``
    Plate crops rectified from the labelled corners, 64 px tall; training
    crops use jittered corners, as the detector's corners will be off.
    ``labels.tsv``: file, text, layout, split_row, subset, plate height.
``ocr/dcl_eval/``
    Crops of the text-labelled DCL Indian plates (evaluation only: the licence
    is CC BY-NC-ND, so never train on it or publish it).

Splits come from CCPD's own lists (``splits/train.txt`` and so on); the test
side is sampled per subset so every condition is measured. Plate texts drawn
for training are removed from validation and test, so a plate seen in
training never inflates a test score. All sampling is seeded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import random
import shutil
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps

from anpr.data.ccpd import parse_ccpd_name
from anpr.data.imagesize import PNG_SIGNATURE
from anpr.data.rectify import edge_aspect, jitter_corners, rectify
from anpr.data.voc import parse_voc
from anpr.postprocess.text import canonicalize

DET_SIZE = 640
OCR_HEIGHT = 64
TEST_SUBSETS = (
    "ccpd_blur",
    "ccpd_challenge",
    "ccpd_db",
    "ccpd_fn",
    "ccpd_rotate",
    "ccpd_tilt",
    "ccpd_weather",
)
YAML = """# YOLO-pose dataset: plates by layout, each with its four corners.
path: {path}
train: images/train
val: images/val
test: images/test
kpt_shape: [4, 3]
flip_idx: [1, 0, 3, 2]  # a horizontal flip swaps left and right corners
names:
  0: plate_1row
  1: plate_2row
"""


def image_id(path: str) -> str:
    """A short, file-system-safe id for a CCPD path (names contain '&')."""
    return hashlib.sha1(path.encode()).hexdigest()[:16]


def _order(paths: Sequence[str], seed: int) -> list[str]:
    return sorted(paths, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode()).hexdigest())


def _read_list(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_image(path: Path) -> bool:
    """True when the file starts like a JPEG or PNG.

    CCPD has macOS metadata files named ``*.jpg``.
    """
    try:
        with path.open("rb") as handle:
            head = handle.read(8)
    except OSError:
        return False
    return head.startswith(b"\xff\xd8") or head == PNG_SIGNATURE


def _text_of(path: str) -> str:
    return canonicalize(parse_ccpd_name(path).text)


def pose_label(
    corners, width: int, height: int, layout: str = "one_row", visible: bool = True
) -> str:
    """One YOLO-pose line for a plate in an image of ``width`` x ``height``.

    Class 0 is a one-row plate, class 1 a two-row plate. The layout is learned
    rather than guessed from the shape: 20% of CCPD's one-row plates, and 69% of
    its rotated ones, are squat enough (2.5 or less) to pass for two-row.
    ``visible=False`` marks the corners unknown (a box-only label): the corner
    loss then skips them and only the box and class are learned.
    """
    kind = 1 if layout == "two_row" else 0
    xs = [min(max(x / width, 0.0), 1.0) for x, _ in corners]
    ys = [min(max(y / height, 0.0), 1.0) for _, y in corners]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    flag = 2 if visible else 0
    points = " ".join(f"{x:.6f} {y:.6f} {flag}" for x, y in zip(xs, ys, strict=True))
    return f"{kind} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f} {points}"


def _safely(work, job):
    """Run one job; ``None`` if its image is truncated (an interrupted extraction)."""
    try:
        return work(job)
    except OSError:
        return None


def _try_det(job):
    return _safely(_det_job, job)


def _try_ocr(job):
    return _safely(_ocr_job, job)


def _det_job(job: tuple[str, str, str, str]) -> bool:
    root, relative, out, split = job
    target = Path(out, "det", "images", split, image_id(relative) + ".jpg")
    with Image.open(Path(root, relative)) as source:
        image = source.convert("RGB")
    scale = DET_SIZE / max(image.size)
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)), Image.BILINEAR
    )
    resized.save(target, "JPEG", quality=88)
    if split == "test":  # detect on the small image, read the plate from the original
        original = Path(out, "det", "originals", image_id(relative) + ".jpg")
        shutil.copyfile(Path(root, relative), original)
    label = Path(out, "det", "labels", split, image_id(relative) + ".txt")
    if relative.startswith("ccpd_np/"):
        label.write_text("", encoding="utf-8")
        return True
    corners = parse_ccpd_name(relative).corners
    label.write_text(pose_label(corners, image.width, image.height) + "\n", encoding="utf-8")
    return True


def _ocr_job(job: tuple[str, str, str, str, float, int]) -> str:
    root, relative, out, folder, jitter, seed = job
    label = parse_ccpd_name(relative)
    corners = label.corners
    if jitter > 0:
        corners = jitter_corners(corners, random.Random(f"{seed}:{relative}"), jitter)
    with Image.open(Path(root, relative)) as source:
        crop = rectify(source.convert("RGB"), corners, OCR_HEIGHT)
    name = image_id(relative) + ".jpg"
    crop.save(Path(out, "ocr", folder, name), "JPEG", quality=90)
    tl, tr, br, bl = label.corners
    height = (abs(bl[1] - tl[1]) + abs(br[1] - tr[1])) / 2
    subset = relative.split("/", 1)[0]
    return f"{name}\t{canonicalize(label.text)}\tone_row\t0\t{subset}\t{height:.0f}\t{relative}"


def _dcl_crops(dcl: Path, out: Path) -> int:
    """Crop the text-labelled DCL plates (padded box, no corners in VOC)."""
    folder = out / "ocr" / "dcl_eval"
    folder.mkdir(parents=True, exist_ok=True)
    # Layouts checked by eye: the box-shape guess fails on tilted plates.
    overrides_path = dcl / "layout_overrides.tsv"
    overrides = {}
    if overrides_path.is_file():
        for line in overrides_path.read_text(encoding="utf-8").splitlines()[1:]:
            name, layout, *_ = line.split("\t")
            overrides[name] = layout
    lines = ["file\ttext\tlayout\tsplit_row\tsubset\tplate_height\tsource"]
    for xml_path in sorted((dcl / "Annotations").glob("*.xml")):
        record = parse_voc(xml_path)
        image_path = dcl / "images" / record.image_path
        if not image_path.is_file():
            continue
        with Image.open(image_path) as source:
            # Phone photos are stored sideways with an EXIF rotation tag; the
            # VOC boxes are in the displayed (rotated) frame.
            image = ImageOps.exif_transpose(source).convert("RGB")
        for index, plate in enumerate(record.plates):
            if not plate.text:
                continue
            _, y1, _, y2 = plate.box
            crop = rectify(image, plate.corners, OCR_HEIGHT, aspect=edge_aspect(plate.corners))
            name = f"{xml_path.stem}_{index}.jpg"
            crop.save(folder / name, "JPEG", quality=92)
            layout = overrides.get(name, plate.layout)
            # split_row 0: the row boundary is found from the image, as at inference.
            lines.append(
                f"{name}\t{plate.text}\t{layout}\t0\tdcl\t" f"{y2 - y1:.0f}\t{record.image_path}"
            )
    (folder / "labels.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "LICENCE.txt").write_text(
        "DCL Indian number plate sample, CC BY-NC-ND 4.0: evaluation only. "
        "Do not train on, modify for redistribution, or publish these crops.\n",
        encoding="utf-8",
    )
    return len(lines) - 1


def build(
    ccpd: Path,
    out: Path,
    det_train: int,
    det_val: int,
    det_test: int,
    ocr_train: int,
    ocr_val: int,
    ocr_test: int,
    seed: int,
    workers: int,
    dcl: Path | None = None,
    jitter: float = 0.04,
) -> dict:
    """Write the bundle; return the manifest (also saved as ``manifest.json``)."""
    lists = ccpd / "splits"
    train_all = _order(_read_list(lists / "train.txt"), seed)
    val_all = _order(_read_list(lists / "val.txt"), seed)
    by_subset = {
        s: _order(_read_list(lists / f"{s}.txt"), seed)
        for s in TEST_SUBSETS
        if (lists / f"{s}.txt").is_file()
    }
    if "ccpd_weather" not in by_subset and (ccpd / "ccpd_weather").is_dir():
        by_subset["ccpd_weather"] = _order(
            [f"ccpd_weather/{p.name}" for p in (ccpd / "ccpd_weather").glob("*.jpg")], seed
        )
    no_plate = _order([f"ccpd_np/{p.name}" for p in (ccpd / "ccpd_np").glob("*.jpg")], seed)

    rejected: list[str] = []

    def exists(paths: Sequence[str]) -> list[str]:
        kept = []
        for path in paths:
            if is_image(ccpd / path):
                kept.append(path)
            elif (ccpd / path).is_file():
                rejected.append(path)
        return kept

    no_plate = exists(no_plate[: 400 + det_test])

    det = {"train": exists(train_all[:det_train])}
    ocr = {"train": exists(train_all[:ocr_train])}
    seen = {_text_of(p) for p in det["train"] + ocr["train"]}
    dropped: Counter[str] = Counter()

    def unseen(paths: Sequence[str], limit: int, tag: str) -> list[str]:
        """The first ``limit`` readable images whose plate text is not in training."""
        kept = []
        for path in paths:
            if len(kept) == limit:
                break
            if not exists([path]):
                continue
            if _text_of(path) in seen:
                dropped[tag] += 1
                continue
            kept.append(path)
        return kept

    det["val"] = unseen(val_all, det_val, "val") + no_plate[:200]
    ocr["val"] = unseen(val_all[det_val:], ocr_val, "val")
    det["test"], ocr["test"] = [], []
    for subset, paths in by_subset.items():
        det["test"] += unseen(paths, det_test, subset)
        ocr["test"] += unseen(paths[det_test:], ocr_test, subset)
    det["test"] += no_plate[200 : 200 + det_test]

    (out / "det" / "originals").mkdir(parents=True, exist_ok=True)
    for split in det:
        (out / "det" / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "det" / "labels" / split).mkdir(parents=True, exist_ok=True)
    for split in ocr:
        (out / "ocr" / f"ccpd_{split}").mkdir(parents=True, exist_ok=True)
    det_jobs = [(str(ccpd), p, str(out), split) for split, paths in det.items() for p in paths]
    ocr_jobs = [
        (str(ccpd), p, str(out), f"ccpd_{split}", jitter if split == "train" else 0.0, seed)
        for split, paths in ocr.items()
        for p in paths
    ]
    with multiprocessing.Pool(workers) as pool:
        det_done = pool.map(_try_det, det_jobs, chunksize=64)
        ocr_lines = pool.map(_try_ocr, ocr_jobs, chunksize=64)
    jobs, done = det_jobs + ocr_jobs, det_done + ocr_lines
    truncated = sorted({job[1] for job, ok in zip(jobs, done, strict=True) if ok is None})
    unusable = set(truncated)
    header = "file\ttext\tlayout\tsplit_row\tsubset\tplate_height\tsource"
    start = 0
    for split, paths in ocr.items():
        lines = [x for x in ocr_lines[start : start + len(paths)] if x is not None]
        start += len(paths)
        (out / "ocr" / f"ccpd_{split}" / "labels.tsv").write_text(
            "\n".join([header, *lines]) + "\n", encoding="utf-8"
        )
    det = {k: [p for p in v if p not in unusable] for k, v in det.items()}
    ocr = {k: [p for p in v if p not in unusable] for k, v in ocr.items()}
    meta = ["file\tsubset\ttext\tsource"]
    for path in det["test"]:
        text = "" if path.startswith("ccpd_np/") else _text_of(path)
        meta.append(f"{image_id(path)}.jpg\t{path.split('/', 1)[0]}\t{text}\t{path}")
    (out / "det" / "test_meta.tsv").write_text("\n".join(meta) + "\n", encoding="utf-8")
    (out / "det" / "data.yaml").write_text(YAML.format(path="."), encoding="utf-8")
    dcl_count = _dcl_crops(dcl, out) if dcl is not None and dcl.is_dir() else 0
    manifest = {
        "seed": seed,
        "det_images": {k: len(v) for k, v in det.items()},
        "ocr_crops": {k: len(v) for k, v in ocr.items()},
        "test_subsets": {
            s: sum(1 for p in det["test"] if p.startswith(s + "/")) for s in [*by_subset, "ccpd_np"]
        },
        "dropped_seen_plate_texts": dict(dropped),
        "skipped_not_an_image": sorted(set(rejected)),
        "skipped_truncated": truncated,
        "train_jitter": jitter,
        "dcl_eval_crops": dcl_count,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.data.bundle",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ccpd", type=Path, required=True, help="CCPD2019 folder")
    parser.add_argument("--out", type=Path, default=Path("data/bundle"))
    parser.add_argument("--dcl", type=Path, default=None, help="DCL sample folder (eval only)")
    parser.add_argument("--det-train", type=int, default=10000)
    parser.add_argument("--det-val", type=int, default=1000)
    parser.add_argument("--det-test", type=int, default=300, help="per test subset")
    parser.add_argument("--ocr-train", type=int, default=60000)
    parser.add_argument("--ocr-val", type=int, default=3000)
    parser.add_argument("--ocr-test", type=int, default=1000, help="per test subset")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args(argv)
    manifest = build(
        args.ccpd,
        args.out,
        args.det_train,
        args.det_val,
        args.det_test,
        args.ocr_train,
        args.ocr_val,
        args.ocr_test,
        args.seed,
        args.workers,
        args.dcl,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
