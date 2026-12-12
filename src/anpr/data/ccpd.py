"""Parser for CCPD (Chinese City Parking Dataset) file-name annotations.

CCPD encodes each image's single plate in its file name: seven '-'-separated
fields (area ratio, tilt, box, four vertices, character indices, brightness,
blurriness). The index lists below are copied from the CCPD README
(https://github.com/detectRecog/CCPD, MIT licence). The README says only that
the vertices "start from the right-bottom vertex"; the labels themselves always
continue bottom-left, top-left, top-right. CCPD-Green plates have
eight characters; the same rule (province, letter, then alphanumerics) is
applied to any length.

CCPD's first character is a Chinese province glyph outside the Indian
alphabet, so this project uses CCPD for plate detection only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from anpr.data.schema import ImageRecord, PlateAnnotation, Point

PROVINCES = (
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙",
    "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵",
    "云", "藏", "陕", "甘", "青", "宁", "新", "警", "学", "O",
)  # fmt: skip
ALPHABETS = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ") + ("O",)
ADS = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789") + ("O",)


@dataclass(frozen=True)
class CcpdLabel:
    """Fields decoded from one CCPD file name (units as encoded by CCPD)."""

    area_code: int
    tilt: tuple[int, int]
    box: tuple[float, float, float, float]
    corners: tuple[Point, Point, Point, Point]
    text: str
    brightness: int
    blurriness: int


def _point(token: str) -> Point:
    x, y = token.split("&")
    return (float(x), float(y))


def order_corners(points: list[Point]) -> tuple[Point, Point, Point, Point]:
    """Turn CCPD's vertex order into top-left, top-right, bottom-right, bottom-left.

    CCPD lists bottom-right, bottom-left, top-left, top-right: checked against
    all 264,279 extracted labels. Guessing the order from coordinate sums
    instead fails on strongly slanted plates, the hard cases worth keeping.

    Raises:
        ValueError: if there are not four points, or they do not run clockwise
            on screen around a non-zero area.
    """
    if len(points) != 4:
        raise ValueError("expected four points")
    bottom_right, bottom_left, top_left, top_right = points
    ordered = (top_left, top_right, bottom_right, bottom_left)
    following = ordered[1:] + ordered[:1]
    doubled_area = sum(
        x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(ordered, following, strict=True)
    )
    if doubled_area <= 0:
        raise ValueError(f"corners are not clockwise: {points}")
    return ordered


def decode_text(indices: list[int]) -> str:
    """Map CCPD character indices to text (province, letter, alphanumerics)."""
    if len(indices) < 3:
        raise ValueError("a CCPD plate has at least 3 characters")
    chars = [PROVINCES[indices[0]], ALPHABETS[indices[1]]]
    chars.extend(ADS[i] for i in indices[2:])
    return "".join(chars)


def parse_ccpd_name(file_name: str) -> CcpdLabel:
    """Decode a CCPD file name such as ``025-95_113-154&383_386&473-...jpg``.

    Raises:
        ValueError: If the name does not have the seven CCPD fields.
    """
    stem = PurePath(file_name).stem
    fields = stem.split("-")
    if len(fields) != 7:
        raise ValueError(f"not a CCPD annotated name: {file_name!r}")
    area, tilt, box, vertices, chars, brightness, blur = fields
    try:
        tilt_h, tilt_v = (int(v) for v in tilt.split("_"))
        top_left, bottom_right = (_point(t) for t in box.split("_"))
        corners = order_corners([_point(t) for t in vertices.split("_")])
        text = decode_text([int(i) for i in chars.split("_")])
        return CcpdLabel(
            area_code=int(area),
            tilt=(tilt_h, tilt_v),
            box=(*top_left, *bottom_right),
            corners=corners,
            text=text,
            brightness=int(brightness),
            blurriness=int(blur),
        )
    except (ValueError, IndexError) as error:
        raise ValueError(f"malformed CCPD name {file_name!r}: {error}") from error


def to_record(
    image_path: str, width: int, height: int, split: str, subset: str = ""
) -> ImageRecord:
    """Build a unified record; plates with the same text share a ``group_id``.

    Grouping by plate text keeps near-duplicate images of one plate in one
    split (Laroca et al., IJCNN 2023, found many such duplicates in CCPD).
    """
    label = parse_ccpd_name(image_path)
    plate = PlateAnnotation(corners=label.corners, text=label.text, layout="one_row")
    return ImageRecord(
        image_path=image_path,
        width=width,
        height=height,
        source="ccpd",
        split=split,
        group_id=f"ccpd:{label.text}",
        plates=(plate,),
        subset=subset,
    )
