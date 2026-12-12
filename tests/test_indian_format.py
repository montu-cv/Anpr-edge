"""Tests for position-aware Indian registration-mark correction."""

from anpr.postprocess.indian_format import BHARAT, STANDARD, correct_plate


def test_valid_standard_and_bharat_marks_unchanged():
    for text in ("MH12AB1234", "DL3CAB1234", "KA05M1234", "22BH6517AA"):
        result = correct_plate(text)
        assert result.status == "valid", text
        assert result.text == text


def test_digit_position_letter_is_corrected():
    result = correct_plate("MHI2AB1234")
    assert result.status == "corrected"
    assert result.text == "MH12AB1234"
    assert result.substitutions == 1


def test_number_position_b_becomes_8():
    assert correct_plate("MH12AB12B4").text == "MH12AB1284"


def test_state_code_resolves_zero_to_d():
    result = correct_plate("0L3CAB1234")
    assert (result.status, result.text) == ("corrected", "DL3CAB1234")


def test_bharat_series_correction():
    result = correct_plate("22BH65I7AA")
    assert (result.status, result.text, result.template) == (
        "corrected",
        "22BH6517AA",
        "bharat",
    )


def test_ambiguous_letter_left_unchanged():
    # '0' in a series-letter position could be O, D or Q: do not guess.
    result = correct_plate("MH12A01234")
    assert result.status == "ambiguous"
    assert result.text == "MH12A01234"


def test_unmatched_is_returned_not_rejected():
    result = correct_plate("abc-defg")
    assert result.status == "unmatched"
    assert result.text == "ABCDEFG"


def test_substitution_budget_respected():
    # Three look-alike digits in letter positions exceed a budget of 2.
    assert correct_plate("MH1281234", max_substitutions=0).status == "unmatched"


def test_slot_patterns_cover_variable_lengths():
    assert len(STANDARD.slot_patterns(10)) == 2  # (2,2,2,4) and (2,1,3,4)
    assert BHARAT.slot_patterns(10) == [["D", "D", "=B", "=H", "D", "D", "D", "D", "L", "L"]]
