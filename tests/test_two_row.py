"""Tests for two-row split detection and unfolding (recognizer input shapes)."""

from _helpers import raises
from anpr.postprocess.two_row import find_row_split, row_ink_profile, unfold_two_row

INK, PAPER = 0, 255


def synthetic_two_row_plate(height: int = 20, width: int = 40, gap: tuple = (9, 11)):
    """Dark text rows above and below a blank gap, on a light background."""
    image = []
    for row in range(height):
        blank = row < 2 or row >= height - 2 or gap[0] <= row < gap[1]
        image.append([PAPER if blank or col % 4 == 0 else INK for col in range(width)])
    return image


def test_split_found_in_gap():
    plate = synthetic_two_row_plate()
    split = find_row_split(row_ink_profile(plate))
    assert split.method == "valley"
    assert 9 <= split.index <= 10
    assert split.contrast == 1.0


def test_off_center_gap_within_window():
    plate = synthetic_two_row_plate(gap=(12, 14))
    assert find_row_split(row_ink_profile(plate)).index in (12, 13)


def test_flat_profile_falls_back_to_expected():
    flat = [10.0] * 20
    split = find_row_split(flat, expected=0.5)
    assert (split.method, split.index) == ("fallback", 10)


def test_unfold_shape_and_order():
    image = [[f"r{r}c{c}" for c in range(3)] for r in range(4)]
    unfolded = unfold_two_row(image, split=2, fill="pad")
    assert len(unfolded) == 2 and len(unfolded[0]) == 6
    assert unfolded[0] == ["r0c0", "r0c1", "r0c2", "r2c0", "r2c1", "r2c2"]


def test_unfold_pads_shorter_half():
    image = [[1, 1] for _ in range(5)]
    unfolded = unfold_two_row(image, split=2, fill=0)
    assert len(unfolded) == 3
    assert unfolded[2] == [0, 0, 1, 1]


def test_two_to_one_plate_becomes_eight_to_one():
    plate = synthetic_two_row_plate(height=20, width=40)
    split = find_row_split(row_ink_profile(plate))
    unfolded = unfold_two_row(plate, split.index, PAPER)
    height, width = len(unfolded), len(unfolded[0])
    assert width / height == 8.0


def test_invalid_inputs():
    raises(ValueError, find_row_split, [1.0, 2.0, 3.0])
    raises(ValueError, unfold_two_row, [[1], [2]], 0, 0)
    raises(ValueError, unfold_two_row, [[1, 2], [3]], 1, 0)
