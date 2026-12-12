"""Parser for Pascal VOC plate annotations (the DCL Indian number-plate sample).

Each XML file holds one image's size and ``number_plate`` objects with an
axis-aligned box; the plate text, when present, is a ``number_plate_text``
attribute. VOC has no corner points, so the box corners stand in for them and
the layout is guessed from the box shape (a guess, recorded as such).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from anpr.data.schema import ImageRecord, PlateAnnotation
from anpr.postprocess.text import canonicalize

PLATE_NAMES = frozenset({"number_plate", "license_plate", "licence_plate", "plate"})
EMPTY_TEXT = frozenset({"", "0", "0.0", "none", "null"})


def _text(node: ET.Element, path: str) -> str:
    found = node.find(path)
    return (found.text or "").strip() if found is not None else ""


def parse_voc(
    xml_path: Path, split: str = "eval", source: str = "dcl", two_row_max_aspect: float = 2.5
) -> ImageRecord:
    """Read one VOC file into a record; ``image_path`` is the XML's ``filename``.

    Raises:
        ValueError: if the size or a box is missing or not numeric.
    """
    root = ET.parse(xml_path).getroot()
    try:
        width = int(float(_text(root, "size/width")))
        height = int(float(_text(root, "size/height")))
    except ValueError as error:
        raise ValueError(f"{xml_path}: bad image size") from error
    plates = []
    for obj in root.iter("object"):
        if _text(obj, "name").lower() not in PLATE_NAMES:
            continue
        try:
            x1, y1, x2, y2 = (
                float(_text(obj, f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")
            )
        except ValueError as error:
            raise ValueError(f"{xml_path}: bad box") from error
        text = ""
        for attribute in obj.iter("attribute"):
            if _text(attribute, "name") == "number_plate_text":
                value = _text(attribute, "value")
                text = "" if value.lower() in EMPTY_TEXT else canonicalize(value)
        aspect = (x2 - x1) / (y2 - y1) if y2 > y1 else 0.0
        layout = "two_row" if 0 < aspect <= two_row_max_aspect else "one_row"
        corners = ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
        plates.append(PlateAnnotation(corners, text, layout, legible=bool(text)))
    name = _text(root, "filename") or xml_path.with_suffix(".jpg").name
    return ImageRecord(name, width, height, source, split, f"{source}:{name}", tuple(plates))
