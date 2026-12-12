"""Tests for greedy CTC decoding (output shapes) and end-to-end read scoring."""

import math

from _helpers import close, raises
from anpr.eval.end_to_end import PlateRead, evaluate_end_to_end
from anpr.postprocess.ctc import greedy_decode
from anpr.postprocess.text import ALPHABET


def one_hot(index: int, classes: int = len(ALPHABET) + 1, p: float = 1.0):
    rest = (1.0 - p) / (classes - 1)
    return [p if k == index else rest for k in range(classes)]


def encode(text: str):
    """Class index per character for the default alphabet (blank = 0)."""
    return [ALPHABET.index(c) + 1 for c in text]


def test_greedy_decode_merges_repeats_and_drops_blanks():
    steps = [0, *encode("MM"), 0, *encode("H1"), 0, 0, *encode("1")]
    # M M -> M; blank separates H, 1, 1 -> "H1" then "1" after blanks.
    text, confidence = greedy_decode([one_hot(k) for k in steps])
    assert text == "MH11"
    assert confidence == 1.0


def test_blank_between_repeats_keeps_both():
    steps = [*encode("A"), 0, *encode("A")]
    assert greedy_decode([one_hot(k) for k in steps])[0] == "AA"


def test_confidence_is_product_of_step_maxima():
    steps = [one_hot(k, p=0.9) for k in encode("KA")]
    assert close(greedy_decode(steps)[1], 0.81)


def test_recognizer_output_shape_checked():
    # 64 time steps x 37 classes is the recognizer's contract for 32x256 input.
    output = [one_hot(0) for _ in range(64)]
    assert greedy_decode(output) == ("", 1.0)
    raises(ValueError, greedy_decode, [[0.5, 0.5]])
    raises(ValueError, greedy_decode, [])
    raises(ValueError, greedy_decode, output, ALPHABET, 37)


BOX = (0.0, 0.0, 100.0, 25.0)
OTHER = (300.0, 0.0, 400.0, 25.0)


def test_missed_plate_counts_as_failed_read():
    truths = [PlateRead("a", BOX, "MH12AB1234"), PlateRead("a", OTHER, "KA05MN1234")]
    preds = [PlateRead("a", BOX, "MH 12 AB 1234", 0.9)]
    report = evaluate_end_to_end(preds, truths)
    assert (report.plates, report.detected, report.correct) == (2, 1, 1)
    assert close(report.read_accuracy, 0.5)
    assert close(report.read_precision, 1.0)


def test_false_read_and_abstention():
    truths = [PlateRead("a", BOX, "MH12AB1234"), PlateRead("b", BOX, "KA05MN1234")]
    preds = [
        PlateRead("a", BOX, "MH12A81234", 0.9),  # wrong read: hurts precision
        PlateRead("b", BOX, None, 0.8),  # abstained: detected, not emitted
        PlateRead("b", OTHER, "DL3C1234", 0.7),  # false plate: emitted, unmatched
    ]
    report = evaluate_end_to_end(preds, truths)
    assert (report.detected, report.correct, report.emitted) == (2, 0, 2)
    assert report.read_precision == 0.0
    assert close(report.coverage, 1.0)


def test_duplicate_prediction_does_not_double_count():
    truths = [PlateRead("a", BOX, "MH12AB1234")]
    preds = [PlateRead("a", BOX, "MH12AB1234", 0.9), PlateRead("a", BOX, "MH12AB1234", 0.5)]
    report = evaluate_end_to_end(preds, truths)
    assert (report.correct, report.emitted) == (1, 2)
    assert close(report.read_precision, 0.5)


def test_no_ground_truth_is_nan():
    assert math.isnan(evaluate_end_to_end([], []).read_accuracy)
