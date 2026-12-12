"""Tests for the PaddleOCR baseline and the reader comparison (no model needed)."""

from PIL import Image, ImageDraw

from anpr.eval.compare import tally, to_markdown
from anpr.eval.paddle_reader import PaddleReader, batch_width, collapse, text_lines


def _two_row_plate() -> Image.Image:
    image = Image.new("RGB", (120, 64), (230, 230, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 6, 110, 26), fill=(20, 20, 20))
    draw.rectangle((10, 38, 110, 58), fill=(20, 20, 20))
    return image


def test_collapse_merges_repeats_and_keeps_doubles():
    assert collapse([0, 1, 1, 0, 1, 2, 2, 0], "AB") == "AAB"
    assert collapse([0, 0], "AB") == collapse([], "AB") == ""


def test_text_lines_cuts_only_two_row_plates():
    plate = _two_row_plate()
    top, bottom = text_lines(plate, "two_row")
    assert top.width == bottom.width == 120 and top.height + bottom.height == 64
    assert 26 <= top.height <= 38
    assert text_lines(plate, "one_row") == [plate]
    assert len(text_lines(plate, None)) == 2  # squat, so guessed as two rows


def test_batch_width_fits_the_widest_line():
    assert batch_width([Image.new("L", (100, 64))]) == 320
    assert batch_width([Image.new("L", (100, 64)), Image.new("L", (1000, 100))]) == 480


def test_reader_keeps_plate_order_and_joins_rows():
    characters = "皖A·1B "
    shapes = []

    def classify(images):
        shapes.append([i.size for i in images])
        answers = {(300, 64): [1, 2, 0, 3, 4], (200, 64): [2, 6, 4, 4]}  # 皖A·1 and "A 1"
        return [answers.get(i.size, [5, 4]) for i in images]  # each row of the two-row plate: B1

    reader = PaddleReader(classify, characters)
    crops = [Image.new("RGB", (300, 64)), _two_row_plate(), Image.new("RGB", (200, 64))]
    assert reader.read(crops, ["one_row", "two_row", "one_row"]) == ["A1", "B1B1", "A1"]
    ratios = [w / h for w, h in shapes[0]]
    assert len(shapes) == 1 and ratios == sorted(ratios)
    assert reader.read([], []) == []


def _row(file, truth, prediction, group="one_row"):
    return {
        "set": "dcl",
        "group": group,
        "file": file,
        "truth": truth,
        "oracle": prediction,
        "prediction": "",
    }


def test_comparison_counts_each_side():
    ours = [_row("a", "KA01", "KA01"), _row("b", "KA02", "KA02"), _row("c", "KA03", "X")]
    other = [_row("a", "KA01", "ka-01"), _row("b", "KA02", ""), _row("c", "KA03", "KA03")]
    assert tally(ours, other, "oracle") == {("dcl", "one_row"): [3, 2, 2, 1, 1]}
    assert tally(ours, other, "prediction") == {("dcl", "one_row"): [3, 0, 0, 0, 0]}
    assert "| dcl | one_row | 3 | 66.7% | 66.7% | 1 | 1 |" in to_markdown(ours, other, "P")


def test_comparison_rejects_different_plates():
    try:
        tally([_row("a", "KA01", "")], [_row("b", "KA01", "")], "oracle")
    except ValueError:
        return
    raise AssertionError("different plates were accepted")
