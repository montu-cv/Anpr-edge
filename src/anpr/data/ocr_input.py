"""Turn a rectified plate crop into the recognizer's input (PIL only).

Training and inference both call :func:`prepare`, so the recognizer always
sees the same transformation:

1. grey scale;
2. two-row plates are cut at the row boundary and the rows are placed side
   by side (top row first), so one left-to-right CTC decoder reads both;
3. resize to ``height`` x ``width`` (32 x 256 by default).

The row boundary comes from the label when known (synthetic data) and from
:func:`find_split` otherwise. ``find_split`` looks for the row band with the
least contrast near the middle, which works for dark-on-light and
light-on-dark plates alike (an ink profile would assume dark ink).
"""

from __future__ import annotations

from PIL import Image, ImageStat

from anpr.postprocess.two_row import find_row_split

INPUT_HEIGHT, INPUT_WIDTH = 32, 256
TWO_ROW_MAX_ASPECT = 2.5  # rectified width / height at or below this reads as two rows


def guess_layout(crop: Image.Image, two_row_max_aspect: float = TWO_ROW_MAX_ASPECT) -> str:
    """``two_row`` when the rectified crop is squat, else ``one_row``."""
    return "two_row" if crop.width / max(crop.height, 1) <= two_row_max_aspect else "one_row"


def contrast_profile(gray: Image.Image) -> list[float]:
    """Standard deviation of each pixel row: high across text, low in gaps."""
    width = gray.width
    profile = []
    for y in range(gray.height):
        row = gray.crop((0, y, width, y + 1))
        profile.append(ImageStat.Stat(row).stddev[0])
    return profile


def find_split(gray: Image.Image) -> int:
    """Row index where the bottom text row starts, searched around the middle."""
    return find_row_split(contrast_profile(gray), expected=0.5, window=0.2, min_contrast=0.15).index


def unfold(gray: Image.Image, split: int) -> Image.Image:
    """Place rows ``[split:]`` to the right of rows ``[:split]``, same height."""
    split = min(max(split, 1), gray.height - 1)
    top = gray.crop((0, 0, gray.width, split))
    bottom = gray.crop((0, split, gray.width, gray.height))
    height = max(top.height, bottom.height)
    top = top.resize((top.width, height), Image.BILINEAR)
    bottom = bottom.resize((bottom.width, height), Image.BILINEAR)
    joined = Image.new("L", (top.width + bottom.width, height))
    joined.paste(top, (0, 0))
    joined.paste(bottom, (top.width, 0))
    return joined


def prepare(
    crop: Image.Image,
    layout: str | None = None,
    split: int | None = None,
    height: int = INPUT_HEIGHT,
    width: int = INPUT_WIDTH,
) -> Image.Image:
    """The recognizer input for one rectified crop, as an ``L`` image.

    ``layout`` defaults to :func:`guess_layout`; for two-row crops ``split``
    defaults to :func:`find_split`.
    """
    gray = crop.convert("L")
    layout = layout or guess_layout(crop)
    if layout == "two_row":
        gray = unfold(gray, find_split(gray) if split is None or split <= 0 else split)
    return gray.resize((width, height), Image.BILINEAR)
