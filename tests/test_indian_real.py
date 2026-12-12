"""Tests for the real Indian plate sets: parsers, layouts, splits and the DCL guard."""

import csv
import random
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from anpr.data.indian_real import (
    Crop,
    Photo,
    build,
    is_copy,
    layout_of,
    plate_text,
    read_ankitbarai507,
    read_kp00011,
    read_suprabhosaha,
)


def _photo(path: Path, seed: int, size=(400, 300)) -> None:
    rng = random.Random(seed)
    image = Image.new("RGB", size, tuple(rng.randrange(256) for _ in range(3)))
    draw = ImageDraw.Draw(image)
    for _ in range(12):  # distinct content, so no two photos look alike
        x, y = rng.randrange(size[0]), rng.randrange(size[1])
        draw.rectangle((x, y, x + 60, y + 40), fill=tuple(rng.randrange(256) for _ in range(3)))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _sources(root: Path) -> tuple[Path, Path, Path]:
    sup = root / "sup" / "dataset"
    for k in range(12):
        _photo(sup / "input_images" / f"car{k}.jpg", k)
        (sup / "annotations").mkdir(parents=True, exist_ok=True)
        (sup / "annotations" / f"car{k}.jpg.txt").write_text(
            f"MH{k + 10}AB{1000 + k} 0.5 0.5 0.4 0.1\n", encoding="utf-8"
        )
    (sup / "annotations" / "car11.jpg.txt").write_text("KA19/TR01/2010 0.5 0.5 0.4 0.1\n")
    ank = root / "ank" / "images"
    _photo(ank / "1.jpg", 100)
    (ank / "1.txt").write_text("0.2 0.4 0.4 0.6\n", encoding="utf-8")  # squat: two-row
    kp = root / "kp"
    for split in ("train", "test"):
        (kp / "images" / split).mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 50), "white").save(kp / "images" / "train" / "p0.jpg")
    Image.new("RGB", (200, 50), "white").save(kp / "images" / "test" / "p0.jpg")
    (kp / "train_labels.txt").write_text("p0.jpg\tMH10AB1000\r\n", encoding="utf-8")
    (kp / "test_labels.txt").write_text("p0.jpg\tDL3C1234\r\n", encoding="utf-8")
    return root / "sup", root / "ank", kp


def test_plate_text_and_layouts():
    assert plate_text("mh 12-ab 1234") == "MH12AB1234"
    assert plate_text("22 BH 1234 AA") == "22BH1234AA"
    assert plate_text("KA19/TR01/2010-2011") == plate_text("TEMP") == ""
    assert layout_of("MH12AB1234", 300, 60, {}) == "one_row"  # wide: no check needed
    assert layout_of("MH12AB1234", 100, 60, {"MH12AB1234": "two_row"}) == "two_row"
    try:
        layout_of("MH12AB1234", 100, 60, {})
    except KeyError:
        pass
    else:
        raise AssertionError("an unchecked squat plate was accepted")


def test_parsers_read_boxes_and_texts():
    with tempfile.TemporaryDirectory() as tmp:
        sup, ank, kp = _sources(Path(tmp))
        photos = read_suprabhosaha(sup)
        assert len(photos) == 12 and photos[0].texts == ("MH10AB1000",)
        x1, y1, x2, y2 = photos[0].boxes[0]
        assert (round(x1), round(y1), round(x2), round(y2)) == (120, 135, 280, 165)
        temporary = next(p for p in photos if p.path.name == "car11.jpg")
        assert temporary.texts == ("",)  # temporary registration: box kept, text dropped
        (ankit,) = read_ankitbarai507(ank)
        assert ankit.boxes == ((80.0, 120.0, 160.0, 180.0),) and ankit.texts == ("",)
        crops = read_kp00011(kp)
        assert sorted(c.text for c in crops) == ["DL3C1234", "MH10AB1000"]


def test_copies_need_matching_texts():
    hashes = {Path("a"): 0b1011, Path("b"): 0b1010, Path("c"): 0b1010}
    a = Photo(Path("a"), ((0, 0, 1, 1),), ("MH12AB1234",), "x")
    b = Photo(Path("b"), ((0, 0, 1, 1),), ("MH12AB1234",), "x")
    c = Photo(Path("c"), ((0, 0, 1, 1),), ("KA01AB1234",), "x")
    assert is_copy(a, b, hashes) and not is_copy(a, c, hashes)


def test_build_splits_by_text_and_keeps_dcl_unseen():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sup, ank, kp = _sources(root)
        dcl = root / "dcl"
        (dcl / "Annotations").mkdir(parents=True)
        (dcl / "Annotations" / "x.xml").write_text(
            "<annotation><filename>x.jpg</filename><size><width>10</width><height>10</height>"
            "</size><object><name>number_plate</name><bndbox><xmin>1</xmin><ymin>1</ymin>"
            "<xmax>5</xmax><ymax>3</ymax></bndbox><attributes><attribute>"
            "<name>number_plate_text</name><value>MH11AB1001</value></attribute></attributes>"
            "</object></annotation>",
            encoding="utf-8",
        )
        photos = read_suprabhosaha(sup) + read_ankitbarai507(ank)
        crops = read_kp00011(kp) + [Crop(Path(kp / "images/train/p0.jpg"), "", "kp00011")]
        layouts = {"file:ankitbarai507/1.jpg": "two_row"}
        bundle = root / "bundle"
        counts = build(bundle, photos, crops, dcl, repeat=2, layouts=layouts)["counts"]
        texts = {}
        for split in ("train", "val", "test"):
            with (bundle / "ocr" / f"indian_real_{split}" / "labels.tsv").open() as handle:
                texts[split] = {r["text"] for r in csv.DictReader(handle, delimiter="\t")}
        assert not texts["train"] & texts["test"] and not texts["train"] & texts["val"]
        assert "MH11AB1001" not in set().union(*texts.values())  # a DCL plate
        labels = list((bundle / "det" / "labels" / "train").glob("*.txt"))
        assert labels and all(
            line.split()[7] == "0" for p in labels for line in p.read_text().splitlines()
        )  # corners unknown
        copies = [p for p in labels if p.stem.endswith("_r1")]
        assert len(copies) == counts["photos_train"]
        assert counts["dcl_lookalikes_dropped"] == 0
