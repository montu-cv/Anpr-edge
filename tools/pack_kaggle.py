"""Pack the Kaggle uploads: ``anpr_data.zip`` (images) and ``anpr_code.zip`` (code).

The code is separate so a fix needs only a small upload. Images are stored
uncompressed: JPEGs do not shrink, and it keeps the load on this machine low.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from anpr.synth.indian import find_fonts  # noqa: E402  pylint: disable=wrong-import-position


def pack(target: Path, marker: str, members: list[tuple[Path, str]], method: int) -> None:
    """Write ``members`` to ``target`` through a temporary file."""
    temporary = target.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", method) as bundle:
        bundle.writestr(marker, "This file marks the upload's top folder.\n")
        for path, name in members:
            bundle.write(path, name)
    with zipfile.ZipFile(temporary) as bundle:
        bad = bundle.testzip()
    if bad:
        raise RuntimeError(f"corrupt member {bad}")
    shutil.move(temporary, target)
    print(f"{target}: {len(members):,} files, {target.stat().st_size / 1e6:.1f} MB")


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "kaggle_bundle")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "kaggle_upload")
    parser.add_argument("--code-only", action="store_true")
    parser.add_argument(
        "--extra",
        type=Path,
        default=None,
        help="folder from anpr.data.extra_plates collect: pack it alone",
    )
    parser.add_argument(
        "--detector",
        type=Path,
        default=None,
        help="pack only this detector (best.pt), which labels the extra photos' layouts",
    )
    parser.add_argument(
        "--vehicles",
        type=Path,
        default=None,
        help="pack only this vehicle detector (best.pt), to score it without retraining",
    )
    parser.add_argument(
        "--models",
        action="store_true",
        help="pack only the submitted checkpoints (models/*.pt), for the video run",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.models:
        models = [(p, p.name) for p in sorted((ROOT / "models").glob("*.pt"))]
        pack(args.out / "anpr_models.zip", "anpr_models.marker", models, zipfile.ZIP_STORED)
        return 0
    if args.extra is not None:
        extra = [
            (p, str(p.relative_to(args.extra)))
            for p in sorted(args.extra.rglob("*"))
            if p.is_file()
        ]
        pack(args.out / "anpr_extra.zip", "anpr_extra.marker", extra, zipfile.ZIP_STORED)
        return 0
    if args.detector is not None:  # the model that labels layouts in the extra photos
        pack(
            args.out / "anpr_run2.zip",
            "anpr_run2.marker",
            [(args.detector, "run2_detector.pt")],
            zipfile.ZIP_STORED,
        )
        return 0
    if args.vehicles is not None:
        pack(
            args.out / "anpr_run3.zip",
            "anpr_run3.marker",
            [(args.vehicles, "run3_vehicles.pt")],
            zipfile.ZIP_STORED,
        )
        return 0
    code = [
        (p, str(p.relative_to(ROOT)))
        for folder in ("src", "tests", "tools")
        for p in sorted((ROOT / folder).rglob("*.py"))
    ]
    page = ROOT / "src" / "anpr" / "video" / "ui.html"
    code.append((page, str(page.relative_to(ROOT))))
    code += [(p, str(p.relative_to(ROOT))) for p in sorted((ROOT / "samples").glob("*.mp4"))]
    code.append((ROOT / "pyproject.toml", "pyproject.toml"))
    code += [(p, str(p.relative_to(ROOT))) for p in sorted((ROOT / "configs").glob("*.tsv"))]
    code += [(p, f"fonts/{p.name}") for p in find_fonts()]
    overrides = ROOT / "data" / "dcl_indian" / "layout_overrides.tsv"
    if overrides.is_file():
        code.append((overrides, "dcl_layout_overrides.tsv"))
    pack(args.out / "anpr_code.zip", "anpr_code.marker", code, zipfile.ZIP_DEFLATED)
    if not args.code_only:
        if not (args.data / "manifest.json").is_file():
            raise SystemExit(f"{args.data} is incomplete: run anpr.data.bundle first")
        data = [
            (p, str(p.relative_to(args.data)))
            for p in sorted(args.data.rglob("*"))
            if p.is_file() and p.suffix != ".cache"
        ]
        pack(args.out / "anpr_data.zip", "anpr_data.marker", data, zipfile.ZIP_STORED)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
