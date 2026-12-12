"""Tests for OCR metrics against hand-computed values."""

from _helpers import close, raises
from anpr.eval.text_metrics import (
    align,
    confusion_pairs,
    evaluate_by_group,
    evaluate_ocr,
    levenshtein,
)


def test_levenshtein_known_values():
    assert levenshtein("", "") == 0
    assert levenshtein("ABC", "") == 3
    assert levenshtein("MH12AB1234", "MH12AB1234") == 0
    assert levenshtein("MH12AB1234", "MH12A81234") == 1
    assert levenshtein("KITTEN", "SITTING") == 3
    assert levenshtein("ABCD", "BCDA") == levenshtein("BCDA", "ABCD") == 2


def test_align_reports_substitution_and_deletion():
    steps = align("AB8C", "ABBC")
    assert ("substitute", "8", "B") in steps
    steps = align("ABC", "AC")
    assert [op for op, _, _ in steps].count("delete") == 1


def test_evaluate_ocr_hand_computed():
    pairs = [
        ("MH12AB1234", "MH12AB1234"),  # distance 0, length 10
        ("MH12A81234", "MH12AB1234"),  # distance 1, length 10
        ("KA05M1Z", "KA05MN1234"),  # distance 4, length 10
        (None, "DL3C1234"),  # missed read: distance 8, length 8
    ]
    report = evaluate_ocr(pairs)
    assert report.count == 4
    assert close(report.exact_match, 0.25)
    assert close(report.cer_micro, (0 + 1 + 4 + 8) / 38)
    assert close(report.cer_macro, (0 + 0.1 + 0.4 + 1.0) / 4)
    assert report.distance_buckets == {"0": 0.25, "1": 0.25, "2": 0.0, "3+": 0.5}


def test_canonicalization_ignores_spacing_and_case():
    report = evaluate_ocr([("mh 12-ab 1234", "MH12AB1234")])
    assert report.exact_match == 1.0


def test_two_row_swap_is_a_large_error():
    # Rows read bottom-then-top: a 2-line mapping error, not a near miss.
    report = evaluate_ocr([("AB1234MH12", "MH12AB1234")])
    assert report.distance_buckets["3+"] == 1.0


def test_group_breakdown_by_layout():
    reports = evaluate_by_group(
        [
            ("one_row", "MH12AB1234", "MH12AB1234"),
            ("two_row", "KA05", "KA05MN1234"),
        ]
    )
    assert reports["one_row"].exact_match == 1.0
    assert reports["two_row"].exact_match == 0.0


def test_confusion_pairs_counts_substitutions():
    counts = confusion_pairs([("MH12A81234", "MH12AB1234"), ("0L3C1234", "DL3C1234")])
    assert counts[("B", "8")] == 1
    assert counts[("D", "0")] == 1


def test_empty_inputs_rejected():
    raises(ValueError, evaluate_ocr, [])
    raises(ValueError, evaluate_ocr, [("A", " - ")])
