"""Fine-tune the vehicle detector on Indian CCTV traffic (IITM-HeTra).

The pipeline's vehicle detector is YOLOv8n trained on COCO, which has no
auto-rickshaw class and has seen little Indian traffic. IITM-HeTra holds 1,415
frames from a road camera in Chennai (Kaggle ``deepak242424/iitmhetra``,
GPL-2 as the uploader declares), with an official train/test split. Its
``Dataset-2`` labels are used, as they mark auto-rickshaws apart from cars:

``Car`` -> car (it includes vans and small trucks; there is no truck class),
``Auto`` -> three_wheeler, ``Bus`` -> bus, ``Person`` -> two_wheeler (the box
covers the motorbike and its rider).

Both detectors are scored on the same held-out frames with the project's own
AP code: the fine-tuned one, and COCO's YOLOv8n with its classes mapped
(car and truck -> car, motorcycle -> two_wheeler, bus -> bus; COCO has no
three-wheeler, so it scores 0 there). Frames are 640 x 482, too small to read
plates: this set is for vehicles only.

Usage::

    python -m anpr.train.vehicles --hetra DIR --out results/vehicles --epochs 40
    python -m anpr.train.vehicles --hetra DIR --out results/vehicles --weights best.pt
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from anpr.eval.detection_metrics import Detection, average_precision, average_precision_range

CLASSES = ("car", "two_wheeler", "three_wheeler", "bus")
HETRA_TO_OURS = {"Car": "car", "Auto": "three_wheeler", "Bus": "bus", "Person": "two_wheeler"}
COCO_TO_OURS = {2: "car", 7: "car", 3: "two_wheeler", 5: "bus"}

Box = tuple[float, float, float, float]


def read_hetra(xml_path: Path) -> tuple[int, int, list[tuple[str, Box]]]:
    """Image size and ``(class, box)`` pairs of one VOC file, in our classes."""
    root = ET.parse(xml_path).getroot()
    width, height = int(root.findtext("size/width")), int(root.findtext("size/height"))
    objects = []
    for node in root.iter("object"):
        kind = HETRA_TO_OURS.get((node.findtext("name") or "").strip())
        if kind is None:
            continue
        box = tuple(float(node.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax"))
        if box[2] > box[0] and box[3] > box[1]:
            objects.append((kind, box))
    return width, height, objects  # type: ignore[return-value]


def yolo_line(kind: str, box: Box, width: int, height: int) -> str:
    """One YOLO detection label line.

    >>> yolo_line("bus", (0, 0, 64, 48), 640, 480)
    '3 0.050000 0.050000 0.100000 0.100000'
    """
    x1, y1, x2, y2 = box
    return (
        f"{CLASSES.index(kind)} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}"
    )


def frame_number(path: Path) -> int:
    """``frame_123.xml`` -> 123."""
    return int(path.stem.rsplit("_", 1)[-1])


def convert(hetra: Path, out: Path, val_share: float = 0.1) -> dict[str, list[Path]]:
    """Write a YOLO dataset; return the image paths per split.

    The official test frames stay the test set. The latest ``val_share`` of
    the training frames (by frame number, so later in time) choose the best
    epoch, so the test set plays no part in training.
    """
    base = next(p for p in sorted(hetra.rglob("Dataset-2")) if (p / "xmls").is_dir())
    trainval = sorted((base / "xmls").glob("*.xml"), key=frame_number)
    cut = round(len(trainval) * (1 - val_share))
    splits = {
        "train": ("images", trainval[:cut]),
        "val": ("images", trainval[cut:]),
        "test": ("images_test", sorted((base / "xmls_test").glob("*.xml"), key=frame_number)),
    }
    written: dict[str, list[Path]] = {}
    for split, (images, xml_paths) in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        written[split] = []
        for xml_path in xml_paths:
            image = base / images / f"{xml_path.stem}.jpg"
            if not image.is_file():
                continue
            width, height, objects = read_hetra(xml_path)
            target = out / "images" / split / image.name
            if not target.exists():
                target.symlink_to(image.resolve())
            (out / "labels" / split / f"{xml_path.stem}.txt").write_text(
                "".join(yolo_line(k, b, width, height) + "\n" for k, b in objects), encoding="utf-8"
            )
            written[split].append(target)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {k}: {name}\n" for k, name in enumerate(CLASSES)),
        encoding="utf-8",
    )
    return written


def score(predict, images: list[Path], labels: Path) -> dict:
    """AP50 and AP50-95 per class, with the project's own metric code.

    ``predict(path)`` returns ``(class name, score, box)`` triples.
    """
    detections: dict[str, list[Detection]] = {k: [] for k in CLASSES}
    truths: dict[str, dict[str, list[Box]]] = {k: {} for k in CLASSES}
    for path in images:
        for kind in CLASSES:
            truths[kind][path.name] = []
        from PIL import Image  # pylint: disable=import-outside-toplevel

        with Image.open(path) as image:
            width, height = image.size
        for line in (labels / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines():
            k, cx, cy, w, h = line.split()
            cx, cy = float(cx) * width, float(cy) * height
            w, h = float(w) * width, float(h) * height
            truths[CLASSES[int(k)]][path.name].append(
                (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            )
        for kind, confidence, box in predict(path):
            detections[kind].append(Detection(path.name, confidence, box))
    result = {}
    for kind in CLASSES:
        count = sum(len(v) for v in truths[kind].values())
        result[kind] = {
            "objects": count,
            "ap50": round(average_precision(detections[kind], truths[kind]), 4) if count else None,
            "ap50_95": (
                round(average_precision_range(detections[kind], truths[kind]), 4) if count else None
            ),
        }
    means = {}
    for metric in ("ap50", "ap50_95"):
        scored = [result[kind][metric] for kind in CLASSES if result[kind][metric] is not None]
        means[f"mean_{metric}"] = round(sum(scored) / len(scored), 4) if scored else None
    return {**result, **means}


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--hetra", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/tmp/hetra_yolo"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--weights", type=Path, default=None, help="score this checkpoint instead of training"
    )
    args = parser.parse_args(argv)
    out = args.out.resolve()
    images = convert(args.hetra, args.data)
    weights = args.weights
    if weights is None:
        YOLO("yolov8n.pt").train(
            data=str(args.data / "data.yaml"),
            epochs=args.epochs,
            imgsz=640,
            batch=32,
            seed=0,
            deterministic=True,
            cos_lr=True,
            patience=15,
            fraction=args.fraction,
            project=str(out),
            name="train",
            exist_ok=True,
            device=args.device,
            plots=True,
        )
        weights = out / "train" / "weights" / "best.pt"
    out.mkdir(parents=True, exist_ok=True)
    tuned, coco = YOLO(str(weights)), YOLO("yolov8n.pt")

    def ours(path: Path):
        result = tuned.predict(str(path), imgsz=640, conf=0.001, verbose=False)[0]
        return [
            (CLASSES[int(k)], s, tuple(b))
            for k, s, b in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            )
        ]

    def coco_mapped(path: Path):
        result = coco.predict(
            str(path), imgsz=640, conf=0.001, verbose=False, classes=list(COCO_TO_OURS)
        )[0]
        return [
            (COCO_TO_OURS[int(k)], s, tuple(b))
            for k, s, b in zip(
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                result.boxes.xyxy.tolist(),
                strict=True,
            )
        ]

    labels = args.data / "labels" / "test"
    summary = {
        "test_frames": len(images["test"]),
        "train_frames": len(images["train"]),
        "fine_tuned": score(ours, images["test"], labels),
        "coco_yolov8n": score(coco_mapped, images["test"], labels),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
