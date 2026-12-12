"""Score the trained models: detection, OCR, end to end, and failure causes.

Four test sets, never mixed into one number:

``ccpd``         real plates, real photos, per CCPD condition (one-row, Chinese;
                 only the six Latin characters are read);
``indian_semi``  Indian plates pasted into real CCPD test photos: one-row vs
                 two-row, end to end (the plate is synthetic);
``indian_real``  real Indian photos held out from the Kaggle sets of
                 ``anpr.data.indian_real`` (boxes, not corners);
``dcl``          47 real Indian photos: plate recall on all labelled plates,
                 and reading accuracy on the 25 with text. Small, so accuracy
                 comes with a 95% interval.

Detection runs on the full-resolution photo resized by Ultralytics to 640 px;
the plate is then cropped from the original pixels ("detect low, read high").
``--reader paddle`` scores PaddleOCR's ready-made recognizer on the same crops.
Writes ``eval.json``, ``reads.tsv`` (one row per plate), ``failures.jpg`` (wrong
reads, cropped) and ``scenes_wins.jpg`` / ``scenes_failures.jpg`` (whole photos,
true plate green, found plate red). DCL photos are never drawn: their licence
forbids redistribution.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps

from anpr.data.ocr_input import INPUT_HEIGHT, INPUT_WIDTH, prepare
from anpr.data.rectify import edge_aspect, rectify
from anpr.data.voc import parse_voc
from anpr.eval.detection_metrics import (
    Detection,
    average_precision,
    average_precision_range,
    iou,
)
from anpr.eval.end_to_end import PlateRead, evaluate_end_to_end
from anpr.eval.failures import breakdown, failure_cause, height_bucket
from anpr.eval.paddle_reader import PaddleReader
from anpr.eval.text_metrics import confusion_pairs, evaluate_ocr
from anpr.models import PlateRecognizer
from anpr.postprocess.indian_format import correct_plate
from anpr.synth.plate_swap import read_corners
from anpr.tracking.association import assign_plates
from anpr.train.ocr import greedy_texts

COCO_VEHICLES = {2: "car", 3: "two_wheeler", 5: "bus", 7: "truck"}
CROP_HEIGHT = 64
LAYOUTS = ("one_row", "two_row")  # detector classes 0 and 1
BOX_ONLY = ("indian_real", "dcl")  # test sets labelled with boxes, not corners


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion."""
    if total == 0:
        return (math.nan, math.nan)
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z / (1 + z * z / total) * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2))
    return (round(max(centre - half, 0.0), 4), round(min(centre + half, 1.0), 4))


def box_of(corners) -> tuple[float, float, float, float]:
    """Axis-aligned box around corner points."""
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def usable_corners(points, box) -> list[tuple[float, float]]:
    """The predicted corners, or the box's own when Ultralytics zeroed a doubtful one."""
    corners = [tuple(p) for p in points]
    if (0.0, 0.0) in corners:
        x1, y1, x2, y2 = box
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return corners


class Reader:
    """The trained recognizer: rectified crops in, texts out."""

    def __init__(self, checkpoint: Path, device: str) -> None:
        """Load a checkpoint written by ``anpr.train.ocr``."""
        state = torch.load(checkpoint, map_location=device)
        self.device = device
        self.model = PlateRecognizer(width=state["width"]).to(device).eval()
        self.model.load_state_dict(state["model"])

    def read(self, crops: list[Image.Image], layouts: list[str | None]) -> list[str]:
        """Texts for ``crops``; a ``None`` layout is guessed from the crop shape."""
        return [text for text, _ in self.read_scored(crops, layouts)]

    @torch.no_grad()
    def read_scored(
        self, crops: list[Image.Image], layouts: list[str | None]
    ) -> list[tuple[str, float]]:
        """Text and confidence (product of the best step probabilities) per crop."""
        scored: list[tuple[str, float]] = []
        for start in range(0, len(crops), 256):
            chunk = [
                prepare(c, k)
                for c, k in zip(
                    crops[start : start + 256], layouts[start : start + 256], strict=True
                )
            ]
            batch = torch.stack(
                [
                    torch.frombuffer(bytearray(c.tobytes()), dtype=torch.uint8).view(
                        1, INPUT_HEIGHT, INPUT_WIDTH
                    )
                    for c in chunk
                ]
            )
            logits = self.model(batch.to(self.device).float() / 255.0)
            best = logits.float().log_softmax(dim=2).amax(dim=2).sum(dim=1).exp()
            scored += zip(greedy_texts(logits), best.tolist(), strict=True)
        return scored


def load_rgb(path: str) -> Image.Image:
    """Open an image upright (EXIF applied) as RGB."""
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def gather(bundle: Path, dcl: Path | None) -> dict[str, list[dict]]:
    """Test plates per set: image path, corners, text, group and layout."""
    sets: dict[str, list[dict]] = {"ccpd": [], "indian_semi": [], "indian_real": [], "dcl": []}
    det = bundle / "det"
    with (det / "test_meta.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            path = det / "originals" / row["file"]
            with Image.open(path) as image:
                size = image.size
            corners = read_corners(det / "labels" / "test" / f"{path.stem}.txt", *size)
            sets["ccpd"].append(
                {
                    "path": str(path),
                    "corners": corners,
                    "text": row["text"],
                    "group": row["subset"],
                    "layout": "one_row",
                }
            )
    with (bundle / "det_in" / "meta.tsv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            path = bundle / "det_in" / "images" / row["file"]
            with Image.open(path) as image:
                size = image.size
            corners = read_corners(bundle / "det_in" / "labels" / f"{path.stem}.txt", *size)
            sets["indian_semi"].append(
                {
                    "path": str(path),
                    "corners": corners,
                    "text": row["text"],
                    "group": row["layout"],
                    "layout": row["layout"],
                }
            )
    real = bundle / "indian_real" / "meta.tsv"
    if real.is_file():
        with real.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
                sets["indian_real"].append(
                    {
                        "path": str(bundle / "indian_real" / "images" / row["file"]),
                        "corners": ((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
                        "text": row["text"],
                        "group": row["layout"],
                        "layout": row["layout"],
                    }
                )
    if dcl is not None and dcl.is_dir():
        overrides = {}
        if (dcl / "layout_overrides.tsv").is_file():
            for line in (dcl / "layout_overrides.tsv").read_text("utf-8").splitlines()[1:]:
                name, layout, *_ = line.split("\t")
                overrides[name] = layout
        for xml in sorted((dcl / "Annotations").glob("*.xml")):
            record = parse_voc(xml)
            path = dcl / "images" / record.image_path
            for index, plate in enumerate(record.plates if path.is_file() else ()):
                layout = overrides.get(f"{xml.stem}_{index}.jpg", plate.layout)
                sets["dcl"].append(
                    {
                        "path": str(path),
                        "corners": plate.corners,
                        "text": plate.text,
                        "group": layout,
                        "layout": layout,
                    }
                )
    return sets


def run_set(
    name: str,
    rows: list[dict],
    detector,
    vehicles,
    reader: Reader | PaddleReader,
    conf: float,
    device,
) -> tuple[dict, list[dict]]:
    """Detect, read and score one test set; return (summary, per-plate rows)."""
    by_image: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_image[row["path"]].append(row)
    detections: list[Detection] = []
    crops, owners, layouts = [], [], []  # predicted crops, their detections and layouts
    oracle_crops, oracle_rows = [], []
    boxes_by_image: dict[str, list[tuple[float, tuple, list, str]]] = {}
    in_vehicle = plates_seen = 0
    for path, truths in by_image.items():
        image = load_rgb(path)
        # One box per plate whatever its class, so a plate is never read twice.
        result = detector.predict(
            image, imgsz=640, conf=0.01, verbose=False, device=device, agnostic_nms=True
        )[0]
        found = []
        for box, score, points, kind in zip(
            result.boxes.xyxy.tolist(),
            result.boxes.conf.tolist(),
            result.keypoints.xy.tolist(),
            result.boxes.cls.tolist(),
            strict=True,
        ):
            detections.append(Detection(path, score, tuple(box)))
            if score >= conf:
                corners = usable_corners(points, box)
                layout = LAYOUTS[int(kind)]
                found.append((score, tuple(box), corners, layout))
                layouts.append(layout)
                crops.append(rectify(image, corners, CROP_HEIGHT))
                owners.append((path, len(found) - 1))
        boxes_by_image[path] = found
        if found and vehicles is not None:
            seen = vehicles.predict(
                image,
                imgsz=640,
                conf=0.25,
                verbose=False,
                device=device,
                classes=list(COCO_VEHICLES),
            )[0]
            owner = assign_plates(
                [b for _, b, _, _ in found], [tuple(b) for b in seen.boxes.xyxy.tolist()]
            )
            in_vehicle += sum(o is not None for o in owner)
            plates_seen += len(owner)
        for row in truths:
            if row["corners"] and row["text"]:
                oracle_crops.append(rectify(image, row["corners"], CROP_HEIGHT))
                oracle_rows.append(row)
    read_texts = dict(zip(owners, reader.read(crops, layouts), strict=True)) if crops else {}
    for row, text in zip(
        oracle_rows, reader.read(oracle_crops, [r["layout"] for r in oracle_rows]), strict=True
    ):
        row["oracle"] = text

    out_rows: list[dict] = []
    errors = []
    for path, truths in by_image.items():
        free = set(range(len(boxes_by_image[path])))
        for row in truths:
            if not row["corners"]:
                continue
            truth_box = box_of(row["corners"])
            ranked = sorted(
                ((iou(boxes_by_image[path][k][1], truth_box), k) for k in free), reverse=True
            )
            hit = ranked[0][1] if ranked and ranked[0][0] >= 0.5 else None
            height = (
                math.dist(row["corners"][0], row["corners"][3])
                + math.dist(row["corners"][1], row["corners"][2])
            ) / 2
            entry = {
                "set": name,
                "group": row["group"],
                "layout": row["layout"],
                "file": Path(path).name,
                "truth": row["text"],
                "plate_height": round(height),
                "detected": int(hit is not None),
                "prediction": "",
                "oracle": row.get("oracle", ""),
                "corner_error": "",
                "read_layout": "",
                "shape_layout": "",
                "found_corners": None,
            }
            if hit is not None:
                free.discard(hit)
                _, _, corners, entry["read_layout"] = boxes_by_image[path][hit]
                entry["found_corners"] = corners
                entry["prediction"] = read_texts.get((path, hit), "")
                entry["shape_layout"] = "two_row" if edge_aspect(corners) <= 2.5 else "one_row"
                if name not in BOX_ONLY:
                    pairs = zip(corners, row["corners"], strict=True)
                    error = sum(math.dist(a, b) for a, b in pairs) / 4
                    entry["corner_error"] = round(error / max(height, 1), 4)
                    errors.append(error / max(height, 1))
            out_rows.append(entry)

    truth_boxes = {
        p: [box_of(r["corners"]) for r in t if r["corners"]] for p, t in by_image.items()
    }
    reads = [
        PlateRead(p, box, read_texts.get((p, k), ""), score)
        for p, found in boxes_by_image.items()
        for k, (score, box, _, _) in enumerate(found)
    ]
    plates = [r for r in out_rows if r["truth"]]
    summary: dict = {
        "images": len(by_image),
        "plates": len(out_rows),
        "plates_with_text": len(plates),
        "box_ap50": average_precision(detections, truth_boxes),
        "box_ap50_95": average_precision_range(detections, truth_boxes),
        "recall_at_conf": sum(r["detected"] for r in out_rows) / max(len(out_rows), 1),
        "confidence": conf,
    }
    empty = [p for p, boxes in truth_boxes.items() if not boxes]
    if empty:
        summary["false_plates_per_empty_image"] = sum(len(boxes_by_image[p]) for p in empty) / len(
            empty
        )
    if errors:
        summary["median_corner_error_in_plate_heights"] = sorted(errors)[len(errors) // 2]
    if plates_seen:
        summary["plates_inside_a_vehicle_box"] = in_vehicle / plates_seen
    if plates:
        texted = {r["path"] for r in rows if r["text"]}
        report = evaluate_end_to_end(
            [r for r in reads if r.image_id in texted],
            [
                PlateRead(r["path"], box_of(r["corners"]), r["text"])
                for r in rows
                if r["text"] and r["corners"]
            ],
        )
        right = round(report.read_accuracy * len(plates))
        summary["end_to_end"] = {
            "read_accuracy": report.read_accuracy,
            "ci95": wilson(right, len(plates)),
            "read_precision": report.read_precision,
        }
        ocr = evaluate_ocr([(r["oracle"], r["truth"]) for r in plates])
        summary["ocr_on_labelled_corners"] = {
            "exact_match": ocr.exact_match,
            "cer": ocr.cer_micro,
            "ci95": wilson(round(ocr.exact_match * ocr.count), ocr.count),
            "edit_distance_0_1_2_3plus": dict(ocr.distance_buckets),
        }
        found_plates = [r for r in plates if r["detected"]]
        if found_plates:
            for key, field in (
                ("layout_accuracy_detector", "read_layout"),
                ("layout_accuracy_shape_rule", "shape_layout"),
            ):
                summary[key] = sum(r[field] == r["layout"] for r in found_plates) / len(
                    found_plates
                )
        if name != "ccpd":  # the format rules are Indian
            fixed = [(correct_plate(r["prediction"]).text, r["truth"]) for r in plates]
            summary["end_to_end"]["after_format_correction"] = evaluate_ocr(fixed).exact_match
            summary["end_to_end"]["before_format_correction"] = evaluate_ocr(
                [(r["prediction"], r["truth"]) for r in plates]
            ).exact_match

        def table(key, field="prediction"):
            return {
                str(k): {
                    "plates": v.reads,
                    "accuracy": round(v.accuracy, 4),
                    "causes": dict(v.causes),
                }
                for k, v in sorted(
                    breakdown(plates, key, field).items(), key=lambda item: str(item[0])
                )
            }

        summary["by_group"] = table(lambda r: r["group"])
        summary["by_group_labelled_corners"] = table(lambda r: r["group"], "oracle")
        summary["by_height"] = table(lambda r: height_bucket(float(r["plate_height"])))
        missed = sum(not r["detected"] for r in plates)
        causes: dict[str, int] = {"not_detected": missed} if missed else {}
        for r in found_plates:
            cause = failure_cause(r["prediction"], r["truth"])
            if cause:
                causes[cause] = causes.get(cause, 0) + 1
        summary["failure_causes"] = causes
        summary["top_confusions"] = [
            [t, p, n]
            for (t, p), n in confusion_pairs(
                [(r["prediction"], r["truth"]) for r in found_plates]
            ).most_common(12)
        ]
    return summary, out_rows


def failure_sheet(rows: list[dict], folders: dict[str, Path], out: Path, limit: int = 24) -> None:
    """A contact sheet of wrong reads (never DCL: its licence forbids reuse)."""
    wrong = [
        r
        for r in rows
        if r["set"] in folders
        and r["detected"]
        and r["truth"]
        and failure_cause(r["prediction"], r["truth"])
    ]
    by_cause: dict[tuple, list[dict]] = defaultdict(list)
    for row in wrong:
        by_cause[(row["set"], failure_cause(row["prediction"], row["truth"]))].append(row)
    picked: list[dict] = []
    while len(picked) < limit and any(by_cause.values()):
        for bucket in by_cause.values():
            if bucket and len(picked) < limit:
                picked.append(bucket.pop(0))
    if not picked:
        return
    sheet = Image.new("RGB", (4 * 300, math.ceil(len(picked) / 4) * 110), "white")
    for index, row in enumerate(picked):
        image = load_rgb(str(folders[row["set"]] / row["file"]))
        crop = rectify(image, row["corners"], 64)
        crop.thumbnail((290, 64))
        x, y = (index % 4) * 300, (index // 4) * 110
        sheet.paste(crop, (x + 4, y + 4))
        text = f"true {row['truth']}  read {row['prediction'] or '-'}"
        draw = ImageDraw.Draw(sheet)
        draw.text((x + 4, y + 72), text, fill="black")
        draw.text(
            (x + 4, y + 88),
            f"{failure_cause(row['prediction'], row['truth'])}, " f"{row['group']}",
            fill="black",
        )
    sheet.save(out, "JPEG", quality=90)


def pick_scenes(
    rows: list[dict], folders: dict[str, Path], wins: bool, limit: int = 12
) -> list[dict]:
    """Plates to show: right reads (``wins``) or misses and wrong reads.

    Takes them in turn from each (set, layout, cause) group, so two-row
    plates and every kind of failure appear, not only the commonest.

    >>> rows = [{"set": "ccpd", "layout": "one_row", "truth": "A1", "prediction": p,
    ...          "detected": 1, "corners": [(0, 0)] * 4} for p in ("A1", "A7", "A1")]
    >>> [r["prediction"] for r in pick_scenes(rows, {"ccpd": Path(".")}, wins=True)]
    ['A1', 'A1']
    >>> [r["prediction"] for r in pick_scenes(rows, {"ccpd": Path(".")}, wins=False)]
    ['A7']
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        if row["set"] not in folders or not row["truth"] or not row.get("corners"):
            continue
        right = bool(row["detected"]) and row["prediction"] == row["truth"]
        if right != wins:
            continue
        cause = (
            "right"
            if right
            else (
                "not_detected"
                if not row["detected"]
                else failure_cause(row["prediction"], row["truth"])
            )
        )
        groups[(row["set"], row["layout"], cause)].append(row)
    picked: list[dict] = []
    while len(picked) < limit and any(groups.values()):
        for bucket in groups.values():
            if bucket and len(picked) < limit:
                picked.append(bucket.pop(0))
    return picked


def scene_sheet(
    rows: list[dict],
    folders: dict[str, Path],
    out: Path,
    wins: bool,
    limit: int = 12,
    tile: tuple[int, int] = (480, 360),
) -> None:
    """Whole photos with the true plate (green) and the found plate (red), and both texts."""
    picked = pick_scenes(rows, folders, wins, limit)
    if not picked:
        return
    columns = 3
    sheet = Image.new(
        "RGB", (columns * tile[0], math.ceil(len(picked) / columns) * (tile[1] + 40)), "white"
    )
    draw = ImageDraw.Draw(sheet)
    for index, row in enumerate(picked):
        image = load_rgb(str(folders[row["set"]] / row["file"]))
        scale = min(tile[0] / image.width, tile[1] / image.height)
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        )
        frame = ImageDraw.Draw(image)
        # Thick green under thin red, so both show where they agree.
        for corners, colour, width in (
            (row["corners"], (0, 200, 0), 6),
            (row.get("found_corners"), (230, 30, 30), 2),
        ):
            if corners:
                points = [(x * scale, y * scale) for x, y in corners]
                frame.line(points + points[:1], fill=colour, width=width)
        x, y = (index % columns) * tile[0], (index // columns) * (tile[1] + 40)
        sheet.paste(image, (x, y))
        verdict = (
            "not found"
            if not row["detected"]
            else (
                "right"
                if row["prediction"] == row["truth"]
                else failure_cause(row["prediction"], row["truth"])
            )
        )
        draw.text(
            (x + 4, y + tile[1] + 2), f"{row['set']}, {row['layout']}: {verdict}", fill="black"
        )
        draw.text(
            (x + 4, y + tile[1] + 18),
            f"true {row['truth']}   read {row['prediction'] or '-'}",
            fill="black",
        )
    sheet.save(out, "JPEG", quality=88)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--reader", choices=("ours", "paddle"), default="ours")
    parser.add_argument("--ocr", type=Path, default=None, help="our recognizer's best.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dcl", type=Path, default=None)
    parser.add_argument("--vehicles", default="yolov8n.pt", help="COCO vehicle detector, or none")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--limit", type=int, default=None, help="plates per set (smoke runs)")
    args = parser.parse_args(argv)
    if args.reader == "ours" and args.ocr is None:
        parser.error("--reader ours needs --ocr")
    cuda = torch.cuda.is_available()
    detector = YOLO(args.detector)
    vehicles = None if args.vehicles == "none" else YOLO(args.vehicles)
    reader = (
        PaddleReader.download()
        if args.reader == "paddle"
        else Reader(args.ocr, "cuda" if cuda else "cpu")
    )
    args.out.mkdir(parents=True, exist_ok=True)
    results, every = {}, []
    for name, rows in gather(args.bundle, args.dcl).items():
        rows = rows[: args.limit] if args.limit else rows
        if not rows:
            continue
        corners_of = {(Path(r["path"]).name, r["text"]): r["corners"] for r in rows}
        results[name], out_rows = run_set(
            name, rows, detector, vehicles, reader, args.conf, 0 if cuda else "cpu"
        )
        for row in out_rows:
            row["corners"] = corners_of.get((row["file"], row["truth"]))
        every += out_rows
        print(name, json.dumps(results[name], indent=1), flush=True)
        (args.out / "eval.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    fields = [k for k in every[0] if k not in ("corners", "found_corners")]
    with (args.out / "reads.tsv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(every)
    folders = {
        "ccpd": args.bundle / "det" / "originals",
        "indian_semi": args.bundle / "det_in" / "images",
        "indian_real": args.bundle / "indian_real" / "images",
    }  # never DCL
    failure_sheet(every, folders, args.out / "failures.jpg")
    for kind in ("wins", "failures"):
        scene_sheet(every, folders, args.out / f"scenes_{kind}.jpg", wins=kind == "wins")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
