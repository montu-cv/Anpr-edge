"""Tests for the image-size reader, EDA statistics, report and command line."""

import json
import math
import struct
import tempfile
from dataclasses import replace
from pathlib import Path

from _helpers import close, raises
from anpr.data.eda.charts import hbar_chart, label_every, nice_step, nice_ticks
from anpr.data.eda.cli import main
from anpr.data.eda.report import render_report
from anpr.data.eda.samples import (
    Sample,
    SampleBucket,
    crop_box,
    pick_samples,
    render_buckets,
    tilt_degrees,
)
from anpr.data.eda.stats import anomaly_kind, compute_stats, histogram, quantile
from anpr.data.fixture import write_png
from anpr.data.imagesize import image_size
from anpr.data.schema import ImageRecord, PlateAnnotation

ONE_ROW = ((0.0, 0.0), (120.0, 0.0), (120.0, 30.0), (0.0, 30.0))  # aspect 4, height 30
TWO_ROW = ((0.0, 0.0), (60.0, 0.0), (60.0, 30.0), (0.0, 30.0))  # aspect 2, height 30


def jpeg_bytes(width: int, height: int) -> bytes:
    """SOI, an APP0 segment to skip, then a baseline SOF0 header."""
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + bytes(9)
    sof0 = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + bytes(3)
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def test_image_size_png_and_jpeg():
    with tempfile.TemporaryDirectory() as folder:
        png = Path(folder, "a.jpg")  # extension ignored: the signature decides
        write_png(png, 37, 11)
        assert image_size(png) == (37, 11)
        jpg = Path(folder, "b.png")
        jpg.write_bytes(jpeg_bytes(1280, 720))
        assert image_size(jpg) == (1280, 720)
        bad = Path(folder, "c.jpg")
        bad.write_bytes(b"GIF89a")
        raises(ValueError, image_size, bad)
        truncated = Path(folder, "d.jpg")
        truncated.write_bytes(jpeg_bytes(10, 10)[:24])
        raises(ValueError, image_size, truncated)


def test_histogram_and_quantile():
    hist = histogram([0.0, 0.5, 1.0, 2.9, 3.0, -1.0], 0.0, 3.0, 3)
    assert hist.counts == (2, 1, 1)
    assert (hist.below, hist.above) == (1, 1)
    assert hist.edges == [0.0, 1.0, 2.0, 3.0]
    values = [10.0, 20.0, 30.0, 40.0]
    assert quantile(values, 0.5) == 20.0  # nearest rank: ceil(0.5 * 4) = 2nd value
    assert quantile(values, 0.0) == 10.0
    assert quantile(values, 1.0) == 40.0
    raises(ValueError, histogram, [], 1.0, 1.0, 3)


def test_anomaly_kind_groups_messages():
    assert anomaly_kind("plate[3]: corner outside image") == "corner outside image"
    assert anomaly_kind("plate[0]: characters outside alphabet ['-']") == (
        "characters outside alphabet"
    )
    assert anomaly_kind("invalid image size 0x10") == "invalid image size"


def record(path, split, group, plates):
    return ImageRecord(path, 200, 100, "src", split, group, tuple(plates), subset="s1")


def test_compute_stats_hand_counted():
    records = [
        record("a", "train", "g1", [PlateAnnotation(ONE_ROW, "MH12AB1234", "one_row")]),
        record("b", "train", "g1", [PlateAnnotation(TWO_ROW, "KA05", "two_row")]),
        record("c", "val", "g1", [PlateAnnotation(TWO_ROW, "MH-1", "one_row")]),
        record("d", "val", "g2", []),
    ]
    stats = compute_stats(records, parse_errors=[("e", "bad name")])
    assert (stats.images, stats.plates) == (4, 3)
    assert stats.by_source_split[("src", "train")] == 2
    assert stats.layouts[("src", "one_row")] == 2
    assert stats.plates_per_image == {1: 3, 0: 1}
    assert stats.text_lengths == {10: 1, 4: 2}
    assert stats.char_counts["1"] == 3 and stats.other_chars["-"] == 1
    assert close(stats.aspect_by_layout["one_row"][0], 4.0)
    assert stats.plate_heights == [30.0, 30.0, 30.0]
    # record c: off-alphabet '-' and a one-row label with aspect 2 <= 2.5
    assert stats.anomaly_kinds == {
        "characters outside alphabet": 1,
        "one_row label but aspect looks two-row": 1,
    }
    assert stats.leaked == {"g1"}  # g1 spans train and val
    assert len(stats.parse_errors) == 1


def test_ticks_and_labels_are_round():
    assert nice_ticks(7) == [0, 2, 4, 6, 8]
    assert nice_ticks(0) == [0, 1]
    assert nice_step(3.6) == 5 and close(nice_step(0.3), 0.5)
    assert label_every(0.25, 24) == 4  # labels at 0, 1, 2, ... for aspect bins


def test_charts_escape_labels_and_report_renders():
    svg = hbar_chart([("<script>", 3)], "test")
    assert "<script>" not in svg and "&lt;script&gt;" in svg
    plate = PlateAnnotation(ONE_ROW, "AB12", "one_row")
    stats = compute_stats([record("a", "train", "g", [plate])])
    html = render_report(stats, "EDA <test>")
    assert html.startswith("<!DOCTYPE html>")
    assert "EDA &lt;test&gt;" in html
    headings = ("Plate aspect ratio by layout", "Plate height in pixels", "Character frequency")
    for heading in headings:
        assert heading in html


def test_cli_on_fixture_end_to_end():
    with tempfile.TemporaryDirectory() as folder:
        data, out = Path(folder, "data"), Path(folder, "out", "eda.html")
        assert main(["fixture", "--root", str(data), "--count", "12"]) == 0
        assert main(["ccpd", "--root", str(data), "--out", str(out)]) == 0
        summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        assert summary["images"] == 12 and summary["parse_errors"] == 1
        assert summary["anomaly_kinds"] == {"corner outside image": 1}
        assert summary["leaked_groups"] == 0
        assert sum(summary["by_source_split"].values()) == 12
        html = out.read_text(encoding="utf-8")
        assert "Unreadable files" in html
        assert "Samples: unique and challenging" in html and "Smallest plates" in html
        assert html.count("data:image/png;base64,") <= 12  # each image embedded once
        assert (
            main(["ccpd", "--root", str(data), "--out", str(out), "--samples-per-bucket", "0"]) == 0
        )
        assert "data:image" not in out.read_text(encoding="utf-8")
        assert main(["ccpd", "--root", str(data), "--out", str(out), "--limit", "5"]) == 0
        assert json.loads(out.with_suffix(".json").read_text())["images"] <= 5
        assert main(["ccpd", "--root", str(Path(folder, "missing"))]) == 2


def test_official_split_files_and_leak_count():
    with tempfile.TemporaryDirectory() as folder:
        data, splits = Path(folder, "data"), Path(folder, "split")
        out = Path(folder, "eda.html")
        main(["fixture", "--root", str(data), "--count", "6"])
        names = sorted(
            str(p.relative_to(data)) for p in data.rglob("*.png") if "not_a_ccpd" not in p.name
        )
        # Copy one plate into another split under a second file name: a leak.
        first = data / names[0]
        duplicate = first.with_name("999-" + first.name.split("-", 1)[1])
        duplicate.write_bytes(first.read_bytes())
        splits.mkdir()
        Path(splits, "train.txt").write_text("\n".join(names[:4]) + "\n")
        Path(splits, "val.txt").write_text(names[4] + "\n")
        dup_name = str(duplicate.relative_to(data))
        Path(splits, "test.txt").write_text(dup_name + "\n" + names[4] + "\n")
        args = ["ccpd", "--root", str(data), "--out", str(out), "--split-dir", str(splits)]
        assert main(args) == 0
        summary = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        # 6 fixture plates + 1 copy; names[5] is unlisted; names[4] keeps its first split.
        assert summary["by_source_split"] == {
            "ccpd/test": 1,
            "ccpd/train": 4,
            "ccpd/unlisted": 1,
            "ccpd/val": 1,
        }
        assert summary["leaked_groups"] == 1
        assert summary["leaked_images_by_split"] == {
            "test": 1,
            "train": 1,
            "unlisted": 0,
            "val": 0,
        }
        assert main(args[:-1] + [str(Path(folder, "nowhere"))]) == 2


def rect(x, y, w, h, angle=0.0):
    """Corners of a w x h plate at (x, y), turned clockwise by ``angle`` degrees."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    tl, tr = (x, y), (x + w * c, y + w * s)
    return (tl, tr, (tr[0] - h * s, tr[1] + h * c), (x - h * s, y + h * c))


def test_crop_box_keeps_plate_inside_and_fits_image():
    cases = [
        (record("corner", "train", "g", [PlateAnnotation(ONE_ROW, "AB12")]), (0, 0, 120, 30)),
        (
            replace(
                record("mid", "train", "g", [PlateAnnotation(rect(400, 400, 60, 20), "AB12")]),
                width=1000,
                height=1000,
            ),
            (400, 400, 460, 420),
        ),
    ]
    for rec, (x1, y1, x2, y2) in cases:
        x, y, w, h = crop_box(Sample(rec, 0))
        assert close(w / h, 1.5)
        assert x >= 0 and y >= 0 and x + w <= rec.width + 1e-9 and y + h <= rec.height + 1e-9
        assert x <= x1 and y <= y1 and x + w >= x2 and y + h >= y2
    whole = crop_box(Sample(record("none", "train", "g", []), None))
    assert whole == (25.0, 0.0, 150.0, 100.0)  # largest 3:2 box centred in 200 x 100


def test_pick_samples_follow_rules_and_are_repeatable():
    records = [
        record(
            "a", "train", "g1", [PlateAnnotation(rect(10, 10, 90, 30), "MH12AB1234", "one_row")]
        ),
        record("b", "train", "g2", [PlateAnnotation(rect(10, 10, 30, 10), "KA05", "one_row")]),
        record(
            "c", "train", "g3", [PlateAnnotation(rect(50, 20, 60, 20, 20.0), "DL3C", "one_row")]
        ),
        record("d", "train", "g4", [PlateAnnotation(rect(10, 10, 90, 30), "MH-1", "one_row")]),
    ]
    assert close(tilt_degrees(records[2].plates[0]), 20.0)
    sheared = PlateAnnotation(((0.0, 0.0), (100.0, 0.0), (130.0, 30.0), (30.0, 30.0)), "AB12")
    assert close(tilt_degrees(sheared), 45.0)  # level top edge, but the sides lean 45 degrees
    buckets = pick_samples(records, per_bucket=2)
    assert buckets == pick_samples(records, per_bucket=2)
    by_title = {b.title: b for b in buckets}
    # No two-row labels, so that bucket is dropped rather than shown empty.
    assert list(by_title) == [
        "Smallest plates",
        "Squattest one-row plates",
        "Most tilted plates",
        "Flagged by anomaly rules",
        "Subset: s1",
    ]
    assert [s.record.image_path for s in by_title["Smallest plates"].samples] == ["b", "c"]
    (tilted,) = by_title["Most tilted plates"].samples  # level plates are left out
    assert tilted.record.image_path == "c" and tilted.note == "tilt 20\u00b0"
    (flagged,) = by_title["Flagged by anomaly rules"].samples
    assert flagged.record.image_path == "d" and "outside alphabet" in flagged.note
    assert all(len(b.samples) <= 2 for b in buckets)


def test_render_buckets_embeds_each_image_once_and_notes_skips():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        write_png(root / "x.png", 200, 100)
        Path(root, "text.png").write_text("not an image")
        plate = PlateAnnotation(ONE_ROW, "AB12", "one_row")
        x, missing, text = (
            record(n, "train", "g", [plate]) for n in ("x.png", "y.png", "text.png")
        )
        buckets = [
            SampleBucket("First", "rule one", (Sample(x, 0), Sample(missing, 0), Sample(text, 0))),
            SampleBucket("Second", "rule two", (Sample(x, 0, "again"),)),
        ]
        html, notes = render_buckets(buckets, root)
        assert html.count("base64,") == 1 and '<use href="#img-0"/>' in html
        assert html.count('class="tile"') == 2 and "again" in html
        assert notes == ["missing image y.png", "skipped text.png: not a PNG or JPEG file"]
        html, notes = render_buckets(buckets, root, max_total_bytes=10)
        assert html == "" and "report size limit" in notes[0]
