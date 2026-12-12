"""Train the plate detector: YOLOv8n-pose, one- and two-row plates with corners.

The four keypoints are the plate corners, so the detector's output feeds
perspective rectification directly. Needs Ultralytics (AGPL-3.0: fine for this
assignment, but a product needs its commercial licence or another detector).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def data_yaml(bundle: Path, out: Path) -> Path:
    """Write the dataset file with an absolute root; return its path."""
    det = (bundle / "det").resolve()
    text = (det / "data.yaml").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    target = out / "data.yaml"
    target.write_text(text.replace("path: .", f"path: {det}"), encoding="utf-8")
    return target


def train(args: argparse.Namespace) -> dict:
    """Train, then score the best checkpoint on the real CCPD test images."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

    out = args.out.resolve()
    data = data_yaml(args.bundle, out)
    YOLO(args.model).train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        seed=args.seed,
        deterministic=True,
        cos_lr=True,
        close_mosaic=min(5, args.epochs // 2),
        patience=10,
        fraction=args.fraction,
        project=str(out),
        name="train",
        exist_ok=True,
        plots=True,
        device=args.device,
    )
    best = out / "train" / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(
        data=str(data),
        split="test",
        imgsz=args.imgsz,
        project=str(out),
        name="test",
        exist_ok=True,
        device=args.device,
    )
    summary = {
        "weights": str(best),
        "test_images": "CCPD test sample, real plates, 640 px copies",
        "box_ap50": float(metrics.box.map50),
        "box_ap50_95": float(metrics.box.map),
        "corner_ap50": float(metrics.pose.map50),
        "corner_ap50_95": float(metrics.pose.map),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "seed": args.seed,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="yolov8n-pose.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0, help="share of training images")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
