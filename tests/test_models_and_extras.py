"""Inference shapes of the reader, and the extra-plate and vehicle converters."""

from __future__ import annotations

import tempfile
from pathlib import Path

from _helpers import close, need
from anpr.data.extra_plates import (
    Source,
    hash_bands,
    label_boxes,
    layout_for,
    original_of,
    plate_classes,
    unique,
)
from anpr.postprocess.text import ALPHABET
from anpr.train.vehicles import CLASSES, convert, frame_number, read_hetra, score, yolo_line

HETRA_XML = "".join(
    [
        "<annotation><size><width>640</width><height>482</height></size>",
        *(
            f"<object><name>{name}</name><bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin>"
            f"<xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox></object>"
            for name, x1, y1, x2, y2 in (
                ("Car", 10, 20, 110, 80),
                ("Auto", 200, 200, 260, 260),
                ("Tree", 0, 0, 5, 5),
                ("Bus", 50, 50, 50, 90),
            )
        ),
        "</annotation>",
    ]
)


# ------------------------------------------------------------- reader shapes


def test_reader_output_shape_and_size():
    torch = need("torch")
    from anpr.models import STEPS, PlateRecognizer  # pylint: disable=import-outside-toplevel

    model = PlateRecognizer().eval()
    with torch.no_grad():
        out = model(torch.rand(3, 1, 32, 256))
    assert tuple(out.shape) == (3, STEPS, len(ALPHABET) + 1) == (3, 64, 37)
    assert sum(p.numel() for p in model.parameters()) == 1_661_701


def test_reader_is_fully_convolutional_over_batch():
    torch = need("torch")
    from anpr.models import PlateRecognizer  # pylint: disable=import-outside-toplevel

    torch.manual_seed(0)
    model = PlateRecognizer(width=0.5).eval()
    batch = torch.rand(4, 1, 32, 256)
    with torch.no_grad():
        together = model(batch)
        alone = torch.cat([model(batch[k : k + 1]) for k in range(4)])
    assert torch.allclose(together, alone, atol=1e-5)


def test_reader_onnx_has_fixed_steps_and_dynamic_batch():
    torch = need("torch")
    onnx = need("onnx")
    from anpr.models import PlateRecognizer  # pylint: disable=import-outside-toplevel
    from anpr.train.ocr import export_onnx  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ocr.onnx"
        export_onnx(PlateRecognizer(width=0.25).eval(), path)
        graph = onnx.load(str(path)).graph
    dims = [d.dim_param or d.dim_value for d in graph.output[0].type.tensor_type.shape.dim]
    assert dims[1:] == [64, 37] and isinstance(dims[0], str)
    del torch


# --------------------------------------------------------------- extra plates


def test_label_boxes_reads_boxes_and_polygons_of_plate_classes():
    with tempfile.TemporaryDirectory() as tmp:
        label = Path(tmp) / "a.txt"
        label.write_text(
            "0 0.5 0.5 0.2 0.1\n1 0.1 0.1 0.3 0.1 0.3 0.2 0.1 0.2\n"
            "2 0.5 0.5 0.9 0.9\n0 0.5 0.5 0.001 0.001\n",
            encoding="utf-8",
        )
        boxes = label_boxes(label, 100, 200, {0, 1})
    assert len(boxes) == 2  # class 2 is not a plate; the tiny box is dropped
    assert all(close(a, b, 1e-6) for a, b in zip(boxes[0], (40, 90, 60, 110), strict=True))
    assert all(close(a, b, 1e-6) for a, b in zip(boxes[1], (10, 20, 30, 40), strict=True))


def test_plate_classes_and_originals():
    assert plate_classes(["vehicle", "License_Plate", "LP"]) == {1, 2}
    assert plate_classes(["helmet", "car"]) == set()
    assert original_of(Path("img1_jpg.rf.abc123.jpg")) == original_of(Path("img1_jpg.rf.ffff.jpg"))


def test_unique_drops_near_copies_and_banned_photos():
    hashes = {"a": 0b1011, "b": 0b1011 ^ 0b111, "c": 0xFFFF0000FFFF, "d": 0xFFFF << 48}
    sources = [Source(Path(k), ((0, 0, 1, 1),), "s", k, False) for k in hashes]
    kept, dropped = unique(sources, [0xFFFF << 48 | 1], lambda p: hashes[str(p)])
    assert [s.original for s in kept] == ["a", "c"]
    assert dropped == {"near_copy": 2, "banned_reference_photos": 1}
    assert len(hash_bands(123)) == 4


def test_layout_for_prefers_detector_then_shape():
    assert layout_for((0, 0, 30, 20), [((0, 0, 30, 20), "one_row")], True) == "one_row"
    assert layout_for((0, 0, 30, 20), [], False) == "two_row"  # aspect 1.5
    assert layout_for((0, 0, 30, 20), [], True) is None  # stretched: shape lies
    assert layout_for((0, 0, 60, 20), [], False) == "one_row"  # aspect 3


# -------------------------------------------------------------------- vehicles


def test_hetra_conversion_maps_classes_and_splits_by_time():
    assert yolo_line("car", (0, 0, 64, 48), 640, 480).startswith(f"{CLASSES.index('car')} ")
    assert frame_number(Path("frame_0042.xml")) == 42
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "hetra" / "Dataset-2"
        for folder in ("xmls", "xmls_test", "images", "images_test"):
            (base / folder).mkdir(parents=True)
        for k in range(10):
            (base / "xmls" / f"f_{k}.xml").write_text(HETRA_XML, encoding="utf-8")
            (base / "images" / f"f_{k}.jpg").write_bytes(b"jpg")
        (base / "xmls_test" / "f_99.xml").write_text(HETRA_XML, encoding="utf-8")
        (base / "images_test" / "f_99.jpg").write_bytes(b"jpg")
        width, height, objects = read_hetra(base / "xmls" / "f_0.xml")
        assert (width, height) == (640, 482)
        assert [kind for kind, _ in objects] == ["car", "three_wheeler"]  # empty bus dropped
        out = Path(tmp) / "yolo"
        written = convert(Path(tmp) / "hetra", out)
        assert [p.name for p in written["val"]] == ["f_9.jpg"]  # the latest frame
        assert len(written["train"]) == 9 and len(written["test"]) == 1
        assert (out / "labels" / "train" / "f_0.txt").read_text().count("\n") == 2
        assert "names:" in (out / "data.yaml").read_text()


def test_vehicle_score_gives_per_class_ap_and_means_over_labelled_classes():
    need("PIL")
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        image, labels = Path(tmp) / "f_1.png", Path(tmp) / "labels"
        Image.new("RGB", (200, 100)).save(image)
        labels.mkdir()
        (labels / "f_1.txt").write_text("0 0.25 0.5 0.2 0.4\n", encoding="utf-8")  # one car
        perfect = score(lambda _: [("car", 0.9, (30.0, 30.0, 70.0, 70.0))], [image], labels)
        assert perfect["car"] == {"objects": 1, "ap50": 1.0, "ap50_95": 1.0}
        assert perfect["bus"]["ap50"] is None  # no buses labelled: left out of the mean
        assert perfect["mean_ap50"] == 1.0 and perfect["mean_ap50_95"] == 1.0
        assert score(lambda _: [], [image], labels)["mean_ap50"] == 0.0


def test_unique_needs_both_hashes_for_copies_but_one_for_banned_photos():
    coarse = {"a": 5, "b": 5, "c": 5, "d": 99 << 20}
    fine = {"a": 0, "b": (1 << 200) - 1, "c": 1, "d": 0}  # b differs in 200 of 256 bits
    sources = [Source(Path(k), ((0, 0, 1, 1),), "s", k, False) for k in coarse]
    kept, dropped = unique(
        sources, [99 << 20], lambda p: coarse[str(p)], fine_of=lambda p: fine[str(p)]
    )
    assert [s.original for s in kept] == ["a", "b"]  # c copies a; d matches a test photo
    assert dropped["near_copy"] == 2


def test_training_crops_with_misplaced_corners_are_seeded_and_differ():
    torch = need("torch")
    from PIL import Image  # pylint: disable=import-outside-toplevel

    from anpr.train.ocr import encode_rows  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as tmp:
        rows = []
        for k in range(4):
            path = Path(tmp) / f"{k}.png"
            crop = Image.new("L", (160, 40), 230)
            crop.paste(30, (10 + 10 * k, 8, 150, 32))
            crop.save(path)
            rows.append({"path": str(path), "layout": "one_row", "split_row": "0"})
        clean = encode_rows(rows)
        moved = encode_rows(rows, jitter=0.3, seed=5)
        again = encode_rows(rows, jitter=0.3, seed=5)
        assert clean.shape == moved.shape == (4, 1, 32, 256) and clean.dtype == torch.uint8
        assert torch.equal(moved, again)
        assert not torch.equal(clean, moved)
