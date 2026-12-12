"""Tests for plate-vehicle association, track voting and duplicate suppression."""

from _helpers import raises
from anpr.tracking.association import assign_plates
from anpr.tracking.voting import DuplicateFilter, FrameRead, vote_track


def test_plate_goes_to_containing_vehicle():
    vehicles = [(0.0, 0.0, 100.0, 100.0), (200.0, 0.0, 300.0, 100.0)]
    plates = [(40.0, 80.0, 60.0, 90.0), (240.0, 80.0, 260.0, 90.0), (500.0, 0.0, 510.0, 5.0)]
    assert assign_plates(plates, vehicles) == [0, 1, None]


def test_tie_prefers_smaller_vehicle():
    truck = (0.0, 0.0, 400.0, 300.0)
    car_in_front = (100.0, 150.0, 250.0, 300.0)
    plate = (150.0, 260.0, 200.0, 280.0)
    assert assign_plates([plate], [truck, car_in_front]) == [1]


def test_majority_with_confidence_wins():
    reads = [
        FrameRead("MH12AB1234", 0.9),
        FrameRead("MH12AB1234", 0.8),
        FrameRead("MH12A81234", 0.7, format_valid=True),
        FrameRead("MH12AB1234", 0.85),
    ]
    decision = vote_track(reads)
    assert decision.status == "accepted"
    assert decision.text == "MH12AB1234"
    assert decision.support == 3


def test_too_few_frames_abstains_but_keeps_candidate():
    decision = vote_track([FrameRead("MH12AB1234", 0.99)])
    assert decision.status == "abstained"
    assert decision.text == "MH12AB1234"


def test_disagreement_abstains():
    reads = [FrameRead(t, 0.9) for t in ("MH12AB1234", "MH12AB1284", "MH12A81234")]
    assert vote_track(reads).status == "abstained"


def test_empty_track():
    decision = vote_track([])
    assert (decision.text, decision.status) == (None, "abstained")


def test_duplicate_filter_window():
    dedup = DuplicateFilter(window_seconds=2.0)
    assert dedup.should_emit("lane1", "MH12AB1234", 10.0)
    assert not dedup.should_emit("lane1", "MH12AB1234", 11.0)
    assert dedup.should_emit("lane2", "MH12AB1234", 11.0)
    assert dedup.should_emit("lane1", "MH12AB1234", 13.5)
    raises(ValueError, DuplicateFilter, 0)
