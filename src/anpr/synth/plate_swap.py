"""Paste synthetic Indian plates over the plates in CCPD photos (PIL only).

CCPD shows real cars, light and blur, but only blue one-row Chinese plates. A
detector trained on it alone has never seen a white, yellow or two-row plate.
Here each labelled plate is covered by a rendered Indian one in the same
perspective, which keeps exact corners and text and adds both layouts.

The results are semi-synthetic: the scene is real, the plate is not. Scores on
them are reported separately from scores on real plates.
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import random
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageStat

from anpr.data.bundle import pose_label
from anpr.data.rectify import Point, Quad, edge_aspect
from anpr.synth.indian import PLATE_MM, SCHEMES, find_fonts, random_plate_text, render_plate

TWO_ROW_SHARE = 0.4
COVER = 0.04  # extra size on every side, so no edge of the old plate shows


def homography(source: Sequence[Point], target: Sequence[Point]) -> tuple[float, ...]:
    """Eight coefficients mapping each ``source`` point to its ``target`` point.

    Raises:
        ValueError: if three of the points lie on one line.
    """
    rows = []
    for (x, y), (u, v) in zip(source, target, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y, u])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y, v])
    for col in range(8):
        pivot = max(range(col, 8), key=lambda r, c=col: abs(rows[r][c]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("degenerate points")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [value / rows[col][col] for value in rows[col]]
        for other in range(8):
            if other != col and rows[other][col]:
                factor = rows[other][col]
                rows[other] = [a - factor * b for a, b in zip(rows[other], rows[col], strict=True)]
    return tuple(row[8] for row in rows)


def apply(h: Sequence[float], point: Point) -> Point:
    """Map one point through :func:`homography` coefficients."""
    x, y = point
    w = h[6] * x + h[7] * y + 1
    return ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w)


def grown_quad(corners: Quad, aspect: float) -> Quad:
    """Grow a plate, in its own perspective, to ``aspect`` while still covering it."""
    ratio = edge_aspect(corners)
    ex = max(0.0, aspect / ratio - 1) / 2 + COVER
    ey = max(0.0, ratio / aspect - 1) / 2 + COVER
    h = homography(((0, 0), (1, 0), (1, 1), (0, 1)), corners)
    unit = ((-ex, -ey), (1 + ex, -ey), (1 + ex, 1 + ey), (-ex, 1 + ey))
    return tuple(apply(h, p) for p in unit)  # type: ignore[return-value]


def swap(
    image: Image.Image,
    corners: Quad,
    rng: random.Random,
    fonts: Sequence[Path],
    two_row_share: float = TWO_ROW_SHARE,
) -> tuple[Image.Image, Quad, str, str] | None:
    """Return ``(image, corners, text, layout)``, or ``None`` if the plate will not fit."""
    mark = random_plate_text(rng)
    layout = "two_row" if rng.random() < two_row_share else "one_row"
    scheme = rng.choices(SCHEMES, weights=[s[3] for s in SCHEMES])[0]
    plate, _ = render_plate(mark, layout, scheme, rng.choice(list(fonts)), rng)
    try:
        quad = grown_quad(corners, PLATE_MM[layout][0] / PLATE_MM[layout][1])
    except (ValueError, ZeroDivisionError):
        return None
    xs, ys = [x for x, _ in quad], [y for _, y in quad]
    if min(xs) < 0 or min(ys) < 0 or max(xs) > image.width or max(ys) > image.height:
        return None
    left, top = int(min(xs)), int(min(ys))
    right, bottom = min(image.width, int(max(xs)) + 2), min(image.height, int(max(ys)) + 2)
    patch = image.crop((left, top, right, bottom))
    # Match the light on the old plate, then shrink before warping to avoid aliasing.
    old = image.crop(
        (
            int(min(x for x, _ in corners)),
            int(min(y for _, y in corners)),
            int(max(x for x, _ in corners)) + 1,
            int(max(y for _, y in corners)) + 1,
        )
    )
    light = ImageStat.Stat(old.convert("L")).mean[0] / 110
    plate = ImageEnhance.Brightness(plate).enhance(min(max(light, 0.3), 1.1))
    scale = min(1.0, 1.2 * max(right - left, 1) / plate.width)
    size = (max(8, round(plate.width * scale)), max(4, round(plate.height * scale)))
    plate = plate.resize(size, Image.LANCZOS)
    local = [(x - left, y - top) for x, y in quad]
    w, h = plate.size
    coefficients = homography(local, ((0, 0), (w, 0), (w, h), (0, h)))
    warped = plate.transform(patch.size, Image.PERSPECTIVE, coefficients, Image.BICUBIC)
    mask = Image.new("L", (w, h), 255).transform(
        patch.size, Image.PERSPECTIVE, coefficients, Image.BILINEAR
    )
    blur = rng.uniform(0.2, 1.3)
    patch.paste(
        warped.filter(ImageFilter.GaussianBlur(blur)),
        (0, 0),
        mask.filter(ImageFilter.GaussianBlur(0.7)),
    )
    result = image.copy()
    result.paste(patch, (left, top))
    return result, quad, mark.text, layout


def read_corners(label: Path, width: int, height: int) -> Quad | None:
    """Pixel corners from a YOLO-pose label; ``None`` if it is empty or missing (no plate)."""
    if not label.is_file():
        return None
    values = [float(v) for v in label.read_text(encoding="utf-8").split()]
    if len(values) < 17:
        return None
    return tuple(
        (values[5 + 3 * k] * width, values[6 + 3 * k] * height) for k in range(4)
    )  # type: ignore[return-value]


def _job(
    image_path: Path, label_dir: Path, out_images: Path, out_labels: Path, seed: int, quality: int
) -> str | None:
    rng = random.Random(f"{seed}:{image_path.stem}")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    corners = read_corners(label_dir / f"{image_path.stem}.txt", *image.size)
    made = swap(image, corners, rng, find_fonts()) if corners else None
    if made is None:
        return None
    result, quad, text, layout = made
    name = f"{image_path.stem}_in"
    result.save(out_images / f"{name}.jpg", "JPEG", quality=quality)
    label = pose_label(quad, *image.size, layout) + "\n"
    (out_labels / f"{name}.txt").write_text(label, encoding="utf-8")
    return f"{name}.jpg\t{layout}\t{text}\t{image_path.name}"


def swap_folder(
    images: Path,
    labels: Path,
    out_images: Path,
    out_labels: Path,
    share: float = 1.0,
    seed: int = 0,
    workers: int = 1,
    quality: int = 90,
) -> list[str]:
    """Swap plates in a seeded ``share`` of a folder; return TSV lines (no header)."""
    paths = sorted(p for p in images.glob("*.jpg") if not p.stem.endswith("_in"))
    random.Random(seed).shuffle(paths)
    paths = sorted(paths[: round(len(paths) * share)])
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    job = functools.partial(
        _job,
        label_dir=labels,
        out_images=out_images,
        out_labels=out_labels,
        seed=seed,
        quality=quality,
    )
    with multiprocessing.Pool(workers) as pool:
        lines = pool.map(job, paths, chunksize=16)
    return [line for line in lines if line is not None]


def main(argv: Sequence[str] | None = None) -> int:
    """Add swapped images to a bundle's train and val, and build the ``det_in`` test set."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.synth.plate_swap",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--share", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args(argv)
    det = args.bundle / "det"
    for seed, split in ((1, "train"), (2, "val")):
        images, labels = det / "images" / split, det / "labels" / split
        lines = swap_folder(images, labels, images, labels, args.share, seed, args.workers)
        print(f"{split}: added {len(lines)} images with Indian-style plates")
    # The test set keeps its plate-free originals untouched and at full resolution.
    test = args.bundle / "det_in"
    lines = swap_folder(
        det / "originals",
        det / "labels" / "test",
        test / "images",
        test / "labels",
        1.0,
        3,
        args.workers,
        95,
    )
    (test / "meta.tsv").write_text(
        "\n".join(["file\tlayout\ttext\tsource", *lines]) + "\n", encoding="utf-8"
    )
    print(f"test: {len(lines)} images with Indian-style plates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
