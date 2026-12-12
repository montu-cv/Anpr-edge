"""Synthetic Indian number plates for recognizer training (PIL only).

No large, openly licensed set of labelled Indian plate crops was available, so
the recognizer learns Indian formats from rendered plates and real-world image
degradation from real CCPD crops. Each sample is:

1. a registration mark drawn from the real formats: ``standard`` (state code,
   district, 0-3 series letters, 4 digits) and ``bharat`` (``YY BH #### XX``);
2. rendered as a one-row (500 x 120 mm) or two-row (340 x 200 mm) plate in the
   real colour schemes, with or without the HSRP "IND" strip;
3. placed on a random background and rectified with jittered corners, exactly
   as the deployed pipeline rectifies a detected plate;
4. degraded: low resolution, blur, noise, shadow, colour cast, JPEG artefacts.

The label is the canonical text in reading order (top row, then bottom row).
For two-row plates the row boundary in the output crop is recorded, so the
training loader can unfold rows side by side as inference does.

Run ``python -m anpr.synth.indian --out DIR --count N`` to write PNG/JPEG
crops and a ``labels.tsv``.
"""

from __future__ import annotations

import argparse
import functools
import io
import multiprocessing
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from anpr.data.rectify import jitter_corners, rectify
from anpr.postprocess.indian_format import STATE_CODES

SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # series avoid I and O
OUT_HEIGHT = 64
FONT_DIRS = (
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/liberation",
    "/usr/share/fonts/truetype/freefont",
)
FONT_NAMES = (
    "DejaVuSans-Bold.ttf",
    "DejaVuSansMono-Bold.ttf",
    "LiberationSans-Bold.ttf",
    "LiberationSansNarrow-Bold.ttf",
    "LiberationMono-Bold.ttf",
    "FreeSansBold.ttf",
    "FreeMonoBold.ttf",
)
# (name, background, text, weight): private, commercial, electric, rental.
SCHEMES = (
    ("private", (245, 245, 240), (20, 20, 20), 0.62),
    ("commercial", (250, 205, 30), (20, 20, 20), 0.22),
    ("electric", (30, 140, 70), (245, 245, 245), 0.08),
    ("rental", (20, 20, 20), (250, 205, 30), 0.08),
)
PLATE_MM = {"one_row": (500, 120), "two_row": (340, 200)}
NOISE_SIGMA = 25.0  # of the cached noise tile; weaker noise is blended down from it
CHUNK = 500  # samples per seeded chunk, so output does not depend on the worker count


@dataclass(frozen=True)
class PlateText:
    """A registration mark: canonical text, its display groups and rows."""

    text: str
    groups: tuple[str, ...]
    rows: tuple[str, str]  # top and bottom row, each as display text
    template: str


def random_plate_text(rng: random.Random, bharat_share: float = 0.15) -> PlateText:
    """Draw a mark in the ``standard`` or ``bharat`` format."""
    if rng.random() < bharat_share:
        year = f"{rng.randint(21, 26):02d}"
        number = f"{rng.randint(1, 9999):04d}"
        letters = "".join(rng.choice(SERIES_LETTERS) for _ in range(2))
        groups = (year, "BH", number, letters)
        return PlateText("".join(groups), groups, (f"{year} BH", f"{number} {letters}"), "bharat")
    state = rng.choice(sorted(STATE_CODES))
    district = str(rng.randint(1, 9)) if rng.random() < 0.08 else f"{rng.randint(1, 99):02d}"
    series_len = rng.choices((0, 1, 2, 3), weights=(4, 26, 66, 4))[0]
    series = "".join(rng.choice(SERIES_LETTERS) for _ in range(series_len))
    number = f"{rng.randint(1, 9999):04d}"
    groups = tuple(g for g in (state, district, series, number) if g)
    top = f"{state} {district}"
    bottom = f"{series} {number}".strip()
    return PlateText("".join(groups), groups, (top, bottom), "standard")


def find_fonts(dirs: Sequence[str] = FONT_DIRS, names: Sequence[str] = FONT_NAMES) -> list[Path]:
    """Font files available on this machine, from the preferred list.

    A folder named by ``ANPR_FONT_DIR`` is used alone when it has any of them,
    so a run elsewhere can reproduce the same plates.
    """
    own = os.environ.get("ANPR_FONT_DIR")
    found = [Path(own, n) for n in names if Path(own, n).is_file()] if own else []
    found = found or [Path(d, n) for d in dirs for n in names if Path(d, n).is_file()]
    if not found:
        raise FileNotFoundError(f"none of {list(names)} found under {list(dirs)}")
    return found


def _text_mask(text: str, font: ImageFont.FreeTypeFont) -> Image.Image:
    """A tight 'L' mask of ``text`` (white glyphs on black)."""
    left, top, right, bottom = font.getbbox(text)
    mask = Image.new("L", (right - left + 4, bottom - top + 4), 0)
    ImageDraw.Draw(mask).text((2 - left, 2 - top), text, fill=255, font=font)
    return mask.crop(mask.getbbox() or (0, 0, 1, 1))


def _draw_text(
    plate: Image.Image,
    text: str,
    box: tuple[int, int, int, int],
    colour: tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
    rng: random.Random,
) -> None:
    """Fit ``text`` into ``box`` (squeezing it like the narrow HSRP font) and draw it."""
    x1, y1, x2, y2 = box
    mask = _text_mask(text, font)
    height = round((y2 - y1) * rng.uniform(0.68, 0.8))
    width = round(mask.width * height / mask.height * rng.uniform(0.7, 1.0))
    width = min(width, round((x2 - x1) * 0.96))
    mask = mask.resize((max(1, width), max(1, height)), Image.BILINEAR)
    x = x1 + ((x2 - x1) - width) // 2 + rng.randint(-2, 2)
    y = y1 + ((y2 - y1) - height) // 2 + rng.randint(-2, 2)
    plate.paste(Image.new("RGB", mask.size, colour), (x, y), mask)


def render_plate(
    mark: PlateText,
    layout: str,
    scheme: tuple,
    font_path: Path,
    rng: random.Random,
    scale: float = 1.0,
) -> tuple[Image.Image, int]:
    """Draw a clean plate; return it and the row-boundary y (0 for one row)."""
    _, background, ink, _ = scheme
    width_mm, height_mm = PLATE_MM[layout]
    width, height = round(width_mm * scale), round(height_mm * scale)
    plate = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(plate)
    border = max(2, round(height * 0.03))
    draw.rounded_rectangle(
        (border, border, width - border - 1, height - border - 1),
        radius=border * 3,
        outline=ink,
        width=border,
    )
    left = border * 3
    if rng.random() < 0.7:  # HSRP: blue "IND" strip with the chakra hologram
        strip = round(width * (0.09 if layout == "one_row" else 0.12))
        blue = (30, 60, 160)
        r = strip * 0.28
        cx, cy = left + strip / 2, height * 0.3
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=blue, width=max(1, border // 2))
        small = ImageFont.truetype(str(font_path), max(8, round(strip * 0.42)))
        mask = _text_mask("IND", small)
        mask = mask.resize((min(mask.width, strip - 2), mask.height))
        plate.paste(
            Image.new("RGB", mask.size, blue),
            (round(cx - mask.width / 2), round(height * 0.62)),
            mask,
        )
        left += strip
    font = ImageFont.truetype(str(font_path), 96)
    right = width - border * 3
    if layout == "one_row":
        text = " ".join(mark.groups) if rng.random() < 0.8 else mark.text
        _draw_text(plate, text, (left, border * 2, right, height - border * 2), ink, font, rng)
        return plate, 0
    middle = height // 2
    _draw_text(plate, mark.rows[0], (left, border * 2, right, middle), ink, font, rng)
    _draw_text(plate, mark.rows[1], (left, middle, right, height - border * 2), ink, font, rng)
    return plate, middle


@functools.lru_cache(maxsize=1)
def _noise_tile() -> Image.Image:
    return Image.effect_noise((1024, 512), NOISE_SIGMA).convert("RGB")


def _noise(size: tuple[int, int], sigma: float, rng: random.Random) -> Image.Image:
    """Zero-mean (offset 128) Gaussian-like noise of about ``sigma``, from a cached tile.

    PIL's ``effect_noise`` is slow, so one tile is made per process and a
    random window of it is cropped (or stretched, for larger sizes) and
    blended toward grey to set the strength.
    """
    tile = _noise_tile()
    width, height = size
    if width > tile.width or height > tile.height:
        window = tile.resize(size)
    else:
        x, y = rng.randint(0, tile.width - width), rng.randint(0, tile.height - height)
        window = tile.crop((x, y, x + width, y + height))
    grey = Image.new("RGB", size, (128, 128, 128))
    return Image.blend(grey, window, min(1.0, sigma / NOISE_SIGMA))


def _background(size: tuple[int, int], rng: random.Random) -> Image.Image:
    """A car-body-like backdrop: a flat colour with a soft gradient and noise."""
    base = tuple(rng.randint(10, 240) for _ in range(3))
    image = Image.new("RGB", size, base)
    shade = Image.linear_gradient("L").resize(size).rotate(rng.uniform(0, 360))
    dark = ImageEnhance.Brightness(image).enhance(rng.uniform(0.3, 0.9))
    image = Image.composite(image, dark, shade)
    return ImageChops.add(image, _noise(size, rng.uniform(5, 25), rng), 1.0, -128)


def _degrade(image: Image.Image, rng: random.Random) -> Image.Image:
    """Photometric damage seen at the roadside."""
    if rng.random() < 0.5:  # low resolution: a small, far plate
        small_h = rng.randint(10, 40)
        small_w = max(4, round(image.width * small_h / image.height))
        image = image.resize((small_w, small_h), Image.BILINEAR).resize(image.size, Image.BILINEAR)
    if rng.random() < 0.4:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.6)))
    if rng.random() < 0.2:  # horizontal motion blur
        k = rng.choice((3, 5))
        image = image.filter(
            ImageFilter.Kernel(
                (k, k), [0] * (k * (k // 2)) + [1] * k + [0] * (k * (k // 2)), scale=k
            )
        )
    if rng.random() < 0.35:  # a shadow edge across the plate
        mask = Image.new("L", image.size, 0)
        w, h = image.size
        x = rng.uniform(0, w)
        ImageDraw.Draw(mask).polygon(
            [(x, 0), (x + rng.uniform(-w, w) * 0.5, h), (w * 2, h), (w * 2, 0)], fill=255
        )
        mask = mask.filter(ImageFilter.GaussianBlur(3))
        dark = ImageEnhance.Brightness(image).enhance(rng.uniform(0.35, 0.75))
        image = Image.composite(dark, image, mask)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.55, 1.35))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.5, 1.3))
    if rng.random() < 0.3:  # colour cast: sodium light, IR-ish grey
        cast = Image.new("RGB", image.size, tuple(rng.randint(0, 255) for _ in range(3)))
        image = Image.blend(image, cast, rng.uniform(0.05, 0.25))
    if rng.random() < 0.15:
        image = ImageEnhance.Color(image).enhance(0.0)
    if rng.random() < 0.6:
        image = ImageChops.add(image, _noise(image.size, rng.uniform(3, 16), rng), 1.0, -128)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=rng.randint(20, 90))
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


@dataclass(frozen=True)
class Sample:
    """One synthetic crop and its labels."""

    image: Image.Image
    text: str
    layout: str
    split_row: int  # first row of the bottom text row in the crop; 0 for one row
    template: str
    scheme: str


def make_sample(
    rng: random.Random,
    fonts: Sequence[Path],
    two_row_share: float = 0.35,
    jitter: float = 0.04,
    out_height: int = OUT_HEIGHT,
) -> Sample:
    """Render, place, rectify with jittered corners and degrade one plate."""
    mark = random_plate_text(rng)
    layout = "two_row" if rng.random() < two_row_share else "one_row"
    scheme = rng.choices(SCHEMES, weights=[s[3] for s in SCHEMES])[0]
    plate, middle = render_plate(
        mark, layout, scheme, rng.choice(fonts), rng, scale=rng.uniform(0.8, 1.2)
    )
    margin_x, margin_y = round(plate.width * 0.3), round(plate.height * 0.5)
    canvas = _background((plate.width + 2 * margin_x, plate.height + 2 * margin_y), rng)
    canvas.paste(plate, (margin_x, margin_y))
    corners = (
        (margin_x, margin_y),
        (margin_x + plate.width, margin_y),
        (margin_x + plate.width, margin_y + plate.height),
        (margin_x, margin_y + plate.height),
    )
    noisy = jitter_corners(corners, rng, jitter)
    aspect = plate.width / plate.height
    crop = rectify(canvas, noisy, out_height, aspect=aspect)
    crop = _degrade(crop, rng)
    split_row = round(out_height * middle / plate.height) if middle else 0
    return Sample(crop, mark.text, layout, split_row, mark.template, scheme[0])


def _write_chunk(job: tuple[Path, int, int, int, float, float]) -> list[str]:
    """Write one seeded chunk of samples; return its TSV lines.

    The lines are also saved to a ``.part`` file once the chunk is complete, so
    an interrupted run resumes instead of starting again.
    """
    out, seed, chunk, size, two_row_share, jitter = job
    part = out / f"labels_{seed}_{chunk:04d}_{size}_{two_row_share:g}_{jitter:g}.part"
    if part.is_file():
        return part.read_text(encoding="utf-8").splitlines()
    rng = random.Random(f"{seed}:{chunk}")
    fonts = find_fonts()
    lines = []
    for index in range(chunk * CHUNK, chunk * CHUNK + size):
        sample = make_sample(rng, fonts, two_row_share, jitter)
        name = f"syn_{seed}_{index:06d}.jpg"
        sample.image.save(out / name, "JPEG", quality=92)
        lines.append(
            f"{name}\t{sample.text}\t{sample.layout}\t{sample.split_row}\t"
            f"{sample.template}\t{sample.scheme}"
        )
    temporary = part.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(part)
    return lines


def write_dataset(
    out: Path,
    count: int,
    seed: int = 0,
    two_row_share: float = 0.35,
    jitter: float = 0.04,
    workers: int = 1,
) -> Path:
    """Write ``count`` crops as JPEG plus ``labels.tsv``; return the TSV path.

    Samples are made in seeded chunks of ``CHUNK``, so the files are the same
    for any number of ``workers``.
    """
    find_fonts()  # fail early, before starting workers
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (out, seed, chunk, min(CHUNK, count - chunk * CHUNK), two_row_share, jitter)
        for chunk in range((count + CHUNK - 1) // CHUNK)
    ]
    if workers > 1:
        with multiprocessing.Pool(workers) as pool:
            chunks = pool.map(_write_chunk, jobs, chunksize=1)
    else:
        chunks = [_write_chunk(job) for job in jobs]
    lines = ["file\ttext\tlayout\tsplit_row\ttemplate\tscheme"]
    lines += [line for chunk in chunks for line in chunk]
    tsv = out / "labels.tsv"
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tsv


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: write a synthetic dataset."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.synth.indian",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--two-row-share", type=float, default=0.35)
    parser.add_argument("--jitter", type=float, default=0.04)
    parser.add_argument("--workers", type=int, default=multiprocessing.cpu_count())
    args = parser.parse_args(argv)
    tsv = write_dataset(
        args.out, args.count, args.seed, args.two_row_share, args.jitter, args.workers
    )
    print(f"wrote {args.count} crops and {tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
