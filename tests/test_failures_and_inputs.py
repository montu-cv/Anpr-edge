"""Tests for failure clustering, OCR input preparation, VOC parsing and synthetic plates."""

import random
import re
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from anpr.data.ocr_input import find_split, guess_layout, prepare, unfold
from anpr.data.rectify import edge_aspect, jitter_by_height, misplace_corners, rectify
from anpr.data.voc import parse_voc
from anpr.eval.failures import breakdown, failure_cause, height_bucket, is_lookalike
from anpr.postprocess.indian_format import correct_plate
from anpr.synth.indian import find_fonts, make_sample, random_plate_text


def test_failure_causes():
    assert failure_cause("MH12AB1234", "MH12AB1234") is None
    assert failure_cause("mh 12 ab 1234", "MH12AB1234") is None  # canonical compare
    assert failure_cause("", "MH12AB1234") == "empty"
    assert failure_cause("AB1234MH12", "MH12AB1234") == "row_order"
    assert failure_cause("MH12AB124", "MH12AB1234") == "missing_chars"
    assert failure_cause("MH12AB12344", "MH12AB1234") == "extra_chars"
    assert failure_cause("MHI2A81234", "MH12AB1234") == "lookalike"
    assert failure_cause("MH12AB1734", "MH12AB1234") == "substitution"
    assert failure_cause("MH1AB12734", "MH12AB1234") == "mixed"
    assert is_lookalike("0", "D") and not is_lookalike("0", "0") and not is_lookalike("A", "4")


def test_breakdown_by_group_and_height():
    rows = [
        {"truth": "KA01AB1234", "prediction": "KA01AB1234", "h": "40"},
        {"truth": "KA01AB1234", "prediction": "KA01A81234", "h": "12"},
        {"truth": "KA01AB1234", "prediction": "", "h": "14"},
    ]
    stats = breakdown(rows, key=lambda r: height_bucket(float(r["h"])))
    assert stats["32-47 px"].errors == 0 and stats["32-47 px"].accuracy == 1.0
    assert stats["<16 px"].reads == 2 and stats["<16 px"].causes == {"lookalike": 1, "empty": 1}


def _two_row_plate() -> Image.Image:
    image = Image.new("L", (120, 64), 230)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 6, 110, 26), fill=20)  # top text band
    draw.rectangle((10, 38, 110, 58), fill=20)  # bottom text band
    return image


def test_unfold_and_split_find_the_gap():
    plate = _two_row_plate()
    assert 26 <= find_split(plate) <= 38
    joined = unfold(plate, 32)
    assert joined.size == (240, 32)
    assert prepare(plate, "two_row").size == (256, 32)
    assert guess_layout(plate) == "two_row"
    assert guess_layout(Image.new("L", (300, 64))) == "one_row"


def test_rectify_maps_quad_to_upright_crop():
    image = Image.new("RGB", (200, 100), "black")
    ImageDraw.Draw(image).rectangle((50, 20, 150, 50), fill="white")
    corners = ((50.0, 20.0), (150.0, 20.0), (150.0, 50.0), (50.0, 50.0))
    assert abs(edge_aspect(corners) - 100 / 30) < 1e-9
    crop = rectify(image, corners, 30)
    assert crop.size == (100, 30)
    assert crop.convert("L").getpixel((50, 15)) > 200  # inside the white plate


def test_voc_parser_reads_boxes_text_and_layout():
    xml = """<annotation><filename>a.jpg</filename><size><width>800</width>
    <height>600</height></size>
    <object><name>number_plate</name><bndbox><xmin>10</xmin><ymin>10</ymin>
    <xmax>210</xmax><ymax>60</ymax></bndbox><attributes><attribute>
    <name>number_plate_text</name><value>mh 12 ab 1234</value></attribute></attributes>
    </object>
    <object><name>number_plate</name><bndbox><xmin>300</xmin><ymin>300</ymin>
    <xmax>400</xmax><ymax>360</ymax></bndbox><attributes><attribute>
    <name>number_plate_text</name><value>0.0</value></attribute></attributes></object>
    <object><name>car</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>9</xmax>
    <ymax>9</ymax></bndbox></object></annotation>"""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder, "a.xml")
        path.write_text(xml, encoding="utf-8")
        record = parse_voc(path)
    assert (record.width, record.height, len(record.plates)) == (800, 600, 2)
    first, second = record.plates
    assert first.text == "MH12AB1234" and first.layout == "one_row"
    assert second.text == "" and not second.legible and second.layout == "two_row"


def test_synthetic_marks_fit_indian_templates():
    rng = random.Random(3)
    for _ in range(300):
        mark = random_plate_text(rng)
        assert correct_plate(mark.text).status == "valid", mark.text
        assert re.fullmatch(r"[0-9A-Z]{7,11}", mark.text), mark.text  # 2+1+0+4 to 2+2+3+4
        assert "".join(mark.rows).replace(" ", "") == mark.text  # rows read in order


def test_synthetic_sample_is_repeatable_and_shaped():
    fonts = find_fonts()
    first = make_sample(random.Random(7), fonts)
    again = make_sample(random.Random(7), fonts)
    assert first.text == again.text and first.image.tobytes() == again.image.tobytes()
    assert first.image.height == 64
    if first.layout == "two_row":
        assert 0 < first.split_row < 64


def test_jitter_by_height_moves_corners_by_at_most_the_share_of_height():
    corners = ((0.0, 0.0), (400.0, 0.0), (400.0, 100.0), (0.0, 100.0))
    rng = random.Random(1)
    for _ in range(200):
        moved = jitter_by_height(corners, rng, 0.25)
        for (x, y), (mx, my) in zip(corners, moved, strict=True):
            assert abs(mx - x) <= 25.0 and abs(my - y) <= 25.0  # height-based, not width
    assert jitter_by_height(corners, rng, 0.0) == corners


def test_misplace_corners_keeps_size_and_fills_with_the_crop_colour():
    crop = Image.new("RGB", (200, 50), (200, 180, 20))
    moved = misplace_corners(crop, random.Random(0), 0.3)
    assert moved.size == crop.size and moved.mode == "RGB"
    assert moved.getpixel((0, 0)) == (200, 180, 20)  # outside the old crop: its median colour
    same = misplace_corners(crop, random.Random(0), 0.0)
    assert list(same.getdata()) == list(crop.getdata())
    grey = misplace_corners(crop.convert("L"), random.Random(2), 0.3)
    assert grey.mode == "L" and grey.size == crop.size
