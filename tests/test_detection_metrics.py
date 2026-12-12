"""Tests for IoU, COCO-style AP and precision/recall."""

import math

from _helpers import close
from anpr.eval.detection_metrics import (
    Detection,
    average_precision,
    average_precision_range,
    iou,
    precision_recall,
)

BOX = (0.0, 0.0, 10.0, 10.0)


def test_iou_cases():
    assert iou(BOX, BOX) == 1.0
    assert iou(BOX, (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert close(iou((0.0, 0.0, 2.0, 2.0), (1.0, 0.0, 3.0, 2.0)), 2 / 6)
    assert iou((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)) == 0.0


def test_perfect_detections_give_ap_one():
    truths = {"a": [BOX, (20.0, 0.0, 30.0, 10.0)]}
    dets = [Detection("a", 0.9, BOX), Detection("a", 0.8, (20.0, 0.0, 30.0, 10.0))]
    assert close(average_precision(dets, truths), 1.0)
    assert close(average_precision_range(dets, truths), 1.0)


def test_score_order_matters():
    truths = {"a": [BOX]}
    false_positive = Detection("a", 0.95, (50.0, 50.0, 60.0, 60.0))
    true_positive = Detection("a", 0.5, BOX)
    assert close(average_precision([false_positive, true_positive], truths), 0.5)
    low_fp = Detection("a", 0.1, (50.0, 50.0, 60.0, 60.0))
    assert close(average_precision([true_positive, low_fp], truths), 1.0)


def test_missed_ground_truth_caps_recall():
    truths = {"a": [BOX], "b": [BOX]}
    dets = [Detection("a", 0.9, BOX)]
    # Recall reaches 0.5 only: recall points 0.00..0.50 (51 of 101) at precision 1.
    assert close(average_precision(dets, truths), 51 / 101)


def test_duplicate_detection_is_false_positive():
    truths = {"a": [BOX]}
    dets = [Detection("a", 0.9, BOX), Detection("a", 0.8, BOX)]
    precision, recall = precision_recall(dets, truths)
    assert close(precision, 0.5)
    assert close(recall, 1.0)


def test_no_ground_truth_is_nan():
    assert math.isnan(average_precision([Detection("a", 0.9, BOX)], {"a": []}))
    precision, _ = precision_recall([], {"a": [BOX]})
    assert math.isnan(precision)
