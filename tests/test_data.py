"""Tests for the CCPD parser, the unified schema checks and group splits."""

from _helpers import raises
from anpr.data.ccpd import ADS, ALPHABETS, PROVINCES, parse_ccpd_name, to_record
from anpr.data.schema import ImageRecord, PlateAnnotation, VehicleAnnotation, find_anomalies
from anpr.data.splits import group_split, leaked_groups

# Example file name from the CCPD README.
CCPD_NAME = (
    "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402" "-0_0_22_27_27_33_16-37-15.jpg"
)

RECT = ((10.0, 10.0), (110.0, 10.0), (110.0, 35.0), (10.0, 35.0))  # aspect 4.0


def test_ccpd_lists_match_readme_lengths():
    assert (len(PROVINCES), len(ALPHABETS), len(ADS)) == (34, 25, 35)
    assert ALPHABETS[-1] == ADS[-1] == "O"


def test_ccpd_name_decodes():
    label = parse_ccpd_name(CCPD_NAME)
    assert label.text == "皖AY339S"
    assert label.box == (154.0, 383.0, 386.0, 473.0)
    assert label.tilt == (95, 113)
    assert (label.brightness, label.blurriness) == (37, 15)
    # Re-ordered to top-left, top-right, bottom-right, bottom-left.
    assert label.corners == ((154.0, 383.0), (363.0, 402.0), (386.0, 473.0), (177.0, 454.0))


def test_ccpd_record_groups_by_plate_and_is_clean():
    record = to_record(CCPD_NAME, width=720, height=1160, split="train")
    assert record.group_id == "ccpd:皖AY339S"
    alphabet = "".join(PROVINCES) + "".join(ADS)
    assert find_anomalies(record, alphabet=alphabet) == []


def test_ccpd_malformed_names_rejected():
    raises(ValueError, parse_ccpd_name, "image_0001.jpg")
    raises(ValueError, parse_ccpd_name, "025-95_113-1&2_3&4-1&1_2&2_3&3_4&4-99_0_0-37-15.jpg")


def make_record(plates=(), vehicles=(), width=200, height=100):
    return ImageRecord("x.jpg", width, height, "test", "train", "g1", plates, vehicles)


def test_clean_record_has_no_anomalies():
    plate = PlateAnnotation(RECT, "MH12AB1234", "one_row")
    vehicle = VehicleAnnotation((0.0, 0.0, 150.0, 60.0), "car")
    assert find_anomalies(make_record((plate,), (vehicle,))) == []


def test_anomalies_detected():
    bow_tie = ((10.0, 10.0), (110.0, 35.0), (110.0, 10.0), (10.0, 35.0))
    plates = (
        PlateAnnotation(((10.0, 10.0), (300.0, 10.0), (300.0, 35.0), (10.0, 35.0)), "MH12"),
        PlateAnnotation(bow_tie, "MH12"),
        PlateAnnotation(RECT, "", legible=True),
        PlateAnnotation(RECT, "MH-12", "one_row"),
        PlateAnnotation(RECT, "MH12AB1234", "two_row"),
        PlateAnnotation(RECT, "MH12AB1234", rows=("MH12", "AB9999")),
    )
    problems = " | ".join(find_anomalies(make_record(plates)))
    for expected in (
        "plate[0]: corner outside image",
        "plate[1]: self-intersecting corners",
        "plate[2]: legible plate without text",
        "plate[3]: characters outside alphabet",
        "plate[4]: two_row label but aspect 4.00 looks one-row",
        "plate[5]: rows do not join to text",
    ):
        assert expected in problems, expected


def test_plate_outside_vehicles_flagged():
    plate = PlateAnnotation(RECT, "MH12AB1234")
    far_vehicle = VehicleAnnotation((150.0, 50.0, 200.0, 100.0))
    assert "plate[0]: not inside any vehicle box" in find_anomalies(
        make_record((plate,), (far_vehicle,))
    )


def test_group_split_is_leak_free_and_deterministic():
    records = [(f"vehicle{v}", frame) for v in range(500) for frame in range(4)]
    ratios = {"train": 0.8, "val": 0.1, "test": 0.1}
    first = group_split(records, lambda r: r[0], ratios, seed=7)
    second = group_split(list(reversed(records)), lambda r: r[0], ratios, seed=7)
    assert leaked_groups(first, lambda r: r[0]) == set()
    assert {k: sorted(v) for k, v in first.items()} == {k: sorted(v) for k, v in second.items()}
    train_share = len(first["train"]) / len(records)
    assert 0.74 < train_share < 0.86


def test_group_split_rejects_bad_ratios():
    raises(ValueError, group_split, [], lambda r: r, {"train": 0.5, "val": 0.4})


def test_tilted_one_row_plate_not_flagged_as_two_row():
    # A 4:1 plate rotated about 27 degrees: its axis-aligned box is about 2:1.
    tilted = ((10.0, 10.0), (90.0, 50.0), (81.0, 68.0), (1.0, 28.0))
    plate = PlateAnnotation(tilted, "MH12AB1234", "one_row")
    x1, y1, x2, y2 = plate.box
    assert (x2 - x1) / (y2 - y1) < 2.5 < plate.aspect_ratio
    assert find_anomalies(make_record((plate,))) == []


def test_strongly_slanted_ccpd_plate_is_not_rejected():
    # A real ccpd_db name: ordering corners by coordinate sums called it degenerate.
    name = (
        "ccpd_db/0352-0_47-142&534_515&613-437&608_142&613_220&539_515&534-"
        "0_0_9_1_26_26_25-38-47.jpg"
    )
    assert parse_ccpd_name(name).corners == (
        (220.0, 539.0),
        (515.0, 534.0),
        (437.0, 608.0),
        (142.0, 613.0),
    )
