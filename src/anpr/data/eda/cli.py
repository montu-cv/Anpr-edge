"""Command line for the EDA report.

``python -m anpr.data.eda ccpd --root DATA --out reports/eda.html`` parses every
CCPD image under ``DATA``, assigns leakage-free splits by plate text, and writes
an HTML report plus a JSON summary. ``python -m anpr.data.eda fixture --root DIR``
writes a small synthetic CCPD-style fixture for smoke runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from anpr.data.ccpd import ADS, PROVINCES, to_record
from anpr.data.eda import indian
from anpr.data.eda.report import render_report
from anpr.data.eda.samples import pick_samples, render_buckets
from anpr.data.eda.stats import compute_stats, to_json
from anpr.data.fixture import make_ccpd_fixture
from anpr.data.imagesize import image_size
from anpr.data.schema import ImageRecord
from anpr.data.splits import group_split

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
SPLIT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def load_ccpd(
    root: Path, limit: int | None = None, seed: int = 0
) -> tuple[list[ImageRecord], list[tuple[str, str]]]:
    """Parse CCPD images under ``root``; return records and (file, error) pairs.

    Paths in records and errors are relative to ``root``. With ``limit``, a
    seeded hash picks the files, so the sample is reproducible and spread over
    every subset folder rather than taken from the first one.
    """
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
    if limit is not None:

        def key(path: Path) -> str:
            return hashlib.sha256(f"{seed}:{path.relative_to(root)}".encode()).hexdigest()

        paths = sorted(sorted(paths, key=key)[:limit])
    records: list[ImageRecord] = []
    errors: list[tuple[str, str]] = []
    for path in paths:
        relative = path.relative_to(root)
        subset = relative.parts[0] if len(relative.parts) > 1 else ""
        try:
            width, height = image_size(path)
            records.append(to_record(str(relative), width, height, "", subset))
        except ValueError as error:
            errors.append((str(relative), str(error).replace(str(path), str(relative))))
    return records, errors


def assign_splits(records: Sequence[ImageRecord], seed: int = 0) -> list[ImageRecord]:
    """Split by ``group_id`` so all images of one plate share a split."""
    splits = group_split(records, lambda r: r.group_id, SPLIT_RATIOS, seed=seed)
    return [replace(r, split=name) for name, members in splits.items() for r in members]


def read_split_files(
    split_dir: Path, names: Sequence[str] = ("train", "val", "test")
) -> dict[str, str]:
    """Map each listed image path to its split, from ``<name>.txt`` files.

    CCPD's ``split/`` folder lists one path per line, relative to the dataset
    root (``ccpd_base/....jpg``). A path listed twice keeps its first split.
    """
    mapping: dict[str, str] = {}
    for name in names:
        path = split_dir / f"{name}.txt"
        if not path.is_file():
            raise ValueError(f"missing split file {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry:
                mapping.setdefault(entry, name)
    return mapping


def apply_split_files(records: Sequence[ImageRecord], mapping: dict[str, str]) -> list[ImageRecord]:
    """Set each record's split from ``mapping``; unlisted images get ``unlisted``."""
    return [replace(r, split=mapping.get(r.image_path, "unlisted")) for r in records]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m anpr.data.eda", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ccpd = commands.add_parser("ccpd", help="report on a CCPD folder")
    ccpd.add_argument("--root", type=Path, required=True, help="folder holding CCPD images")
    ccpd.add_argument("--out", type=Path, default=Path("reports/eda.html"))
    ccpd.add_argument("--json", type=Path, default=None, help="default: --out with .json")
    ccpd.add_argument("--limit", type=int, default=None, help="sample this many images")
    ccpd.add_argument("--seed", type=int, default=0)
    ccpd.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="folder with train.txt, val.txt and test.txt (CCPD's split/); "
        "default: group split by plate text",
    )
    ccpd.add_argument("--two-row-max-aspect", type=float, default=2.5)
    ccpd.add_argument(
        "--samples-per-bucket",
        type=int,
        default=6,
        help="sample tiles per group in the report; 0 leaves the image grids out",
    )
    ccpd.add_argument(
        "--samples-max-mb",
        type=float,
        default=16.0,
        help="cap on image data embedded in the report, in megabytes",
    )
    indian_cmd = commands.add_parser("indian", help="report on the Indian training and test data")
    indian_cmd.add_argument(
        "--bundle",
        type=Path,
        default=None,
        help="bundle built by anpr.data.indian_real (photos and crops)",
    )
    indian_cmd.add_argument(
        "--extra", type=Path, default=None, help="folder written by anpr.data.extra_plates collect"
    )
    indian_cmd.add_argument("--hetra", type=Path, default=None, help="IITM-HeTra download")
    indian_cmd.add_argument("--out", type=Path, default=Path("reports/eda-indian.html"))
    indian_cmd.add_argument("--json", type=Path, default=None, help="default: --out with .json")
    indian_cmd.add_argument("--seed", type=int, default=0)
    indian_cmd.add_argument("--two-row-max-aspect", type=float, default=2.5)
    indian_cmd.add_argument("--samples-per-bucket", type=int, default=6)
    indian_cmd.add_argument("--samples-max-mb", type=float, default=16.0)
    fixture = commands.add_parser("fixture", help="write the synthetic CCPD-style fixture")
    fixture.add_argument("--root", type=Path, required=True)
    fixture.add_argument("--count", type=int, default=20)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = _build_parser().parse_args(argv)
    if args.command == "fixture":
        paths = make_ccpd_fixture(args.root, count=args.count)
        print(f"wrote {len(paths)} fixture files to {args.root}")
        return 0

    if args.command == "indian":
        return indian_report(args)
    if not args.root.is_dir():
        print(f"error: {args.root} is not a folder", file=sys.stderr)
        return 2
    records, errors = load_ccpd(args.root, args.limit, args.seed)
    if args.split_dir is not None:
        try:
            records = apply_split_files(records, read_split_files(args.split_dir))
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        split_note = (
            f"Splits: CCPD's official split files from {args.split_dir.name}/ "
            "(train, val, test); leaked groups are plate texts found in more than one split."
        )
    else:
        records = assign_splits(records, args.seed)
        split_note = (
            f"Splits: by plate text, 80/10/10, seed {args.seed}; pass --split-dir to use "
            "CCPD's own split files."
        )
    alphabet = "".join(PROVINCES) + "".join(ADS)
    stats = compute_stats(
        records,
        parse_errors=errors,
        alphabet=alphabet,
        two_row_max_aspect=args.two_row_max_aspect,
    )
    samples_html, sample_notes = "", []
    if args.samples_per_bucket > 0:
        buckets = pick_samples(
            records, args.samples_per_bucket, args.seed, alphabet, args.two_row_max_aspect
        )
        samples_html, sample_notes = render_buckets(
            buckets, args.root, max_total_bytes=int(args.samples_max_mb * 1_000_000)
        )
    notes = [
        f"Source: CCPD, {stats.images:,} images parsed from file names"
        + (f" (seeded sample of {args.limit:,})" if args.limit else "")
        + ".",
        split_note,
        "Not covered: pixel checks (brightness, blur, near-duplicate images) need an "
        "imaging library.",
    ]
    html = render_report(
        stats, "EDA report: CCPD", notes, args.two_row_max_aspect, samples_html, sample_notes
    )
    json_path = args.json or args.out.with_suffix(".json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    json_path.write_text(json.dumps(to_json(stats), indent=2, ensure_ascii=False), "utf-8")
    print(
        f"{stats.images:,} images, {stats.plates:,} plates, {len(errors):,} unreadable, "
        f"{len(stats.anomalies):,} anomalies -> {args.out}"
    )
    return 0


def indian_report(args: argparse.Namespace) -> int:
    """``python -m anpr.data.eda indian``: one report over every Indian source given."""
    roots = {
        k: v
        for k, v in (("bundle", args.bundle), ("extra", args.extra), ("hetra", args.hetra))
        if v is not None
    }
    if not roots:
        print("error: give at least one of --bundle, --extra, --hetra", file=sys.stderr)
        return 2
    missing = [str(v) for v in roots.values() if not v.is_dir()]
    if missing:
        print(f"error: not a folder: {', '.join(missing)}", file=sys.stderr)
        return 2
    records: list[ImageRecord] = []
    errors: list[tuple[str, str]] = []
    loaders = {
        "bundle": indian.load_indian_real,
        "extra": indian.load_extra,
        "hetra": indian.load_hetra,
    }
    for key, root in roots.items():
        found, failed = loaders[key](root)
        records += found
        errors += failed
    stats = compute_stats(records, parse_errors=errors, two_row_max_aspect=args.two_row_max_aspect)
    samples_html, sample_notes = "", []
    if args.samples_per_bucket > 0:
        plated = [r for r in records if r.plates and r.source != "indian_real_crops"]
        buckets = pick_samples(
            plated, args.samples_per_bucket, args.seed, two_row_max_aspect=args.two_row_max_aspect
        )
        samples_html, sample_notes = render_buckets(
            buckets,
            Path("."),
            max_total_bytes=int(args.samples_max_mb * 1_000_000),
            resolve=indian.resolver(roots),
        )
    notes = [
        "Sources: indian_real_photos and indian_real_crops (public Kaggle sets, see "
        "anpr.data.indian_real), extra (box-only plate photos from Roboflow Universe and "
        "Kaggle, one copy per original photo), hetra (IITM-HeTra CCTV frames, vehicles only).",
        "Splits: indian_real by plate text (test photos are held out), extra is training "
        "only, hetra keeps its official test frames and validates on the latest 10% of "
        "the rest. Crops are counted as one image with one plate each.",
        "Box-only plates have no corners: their aspect ratio is the box's, and plates "
        "without text are marked unreadable rather than flagged.",
        "DCL is not shown: its licence forbids sharing derivatives.",
    ]
    html = render_report(
        stats,
        "EDA report: Indian plates and vehicles",
        notes,
        args.two_row_max_aspect,
        samples_html,
        sample_notes,
    )
    json_path = args.json or args.out.with_suffix(".json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    json_path.write_text(json.dumps(to_json(stats), indent=2, ensure_ascii=False), "utf-8")
    print(
        f"{stats.images:,} images, {stats.plates:,} plates, {len(errors):,} unreadable, "
        f"{len(stats.anomalies):,} anomalies -> {args.out}"
    )
    return 0
