"""Detection metrics: IoU, COCO-style average precision, precision and recall.

Boxes are ``(x1, y1, x2, y2)`` in pixels with ``x2 > x1`` and ``y2 > y1``.
Average precision uses COCO's 101-point interpolation: precision is replaced by
its running maximum from the right, then sampled at recall 0.00, 0.01, ..., 1.00.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

Box = tuple[float, float, float, float]

COCO_IOU_THRESHOLDS = tuple(round(0.5 + 0.05 * k, 2) for k in range(10))


def box_area(box: Box) -> float:
    """Area of a box; degenerate boxes have area 0."""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a: Box, b: Box) -> float:
    """Area of the overlap of two boxes."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, width) * max(0.0, height)


def iou(a: Box, b: Box) -> float:
    """Intersection over union of two boxes (0 when the union is empty)."""
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


@dataclass(frozen=True)
class Detection:
    """One predicted box of a single class."""

    image_id: Hashable
    score: float
    box: Box


def match_detections(
    detections: Sequence[Detection],
    truths: Mapping[Hashable, Sequence[Box]],
    iou_threshold: float,
) -> list[tuple[Detection, bool]]:
    """Greedy matching in descending score order, as in the COCO evaluator.

    Each detection takes the unmatched ground-truth box with the highest IoU at
    or above the threshold. Returns ``(detection, is_true_positive)`` pairs in
    the order they were matched.
    """
    used = {image_id: [False] * len(boxes) for image_id, boxes in truths.items()}
    ordered = sorted(detections, key=lambda det: -det.score)
    results: list[tuple[Detection, bool]] = []
    for det in ordered:
        candidates = truths.get(det.image_id, ())
        best_index, best_overlap = -1, -1.0
        for index, truth in enumerate(candidates):
            if used[det.image_id][index]:
                continue
            overlap = iou(det.box, truth)
            if overlap >= iou_threshold and overlap > best_overlap:
                best_index, best_overlap = index, overlap
        if best_index >= 0:
            used[det.image_id][best_index] = True
        results.append((det, best_index >= 0))
    return results


def average_precision(
    detections: Sequence[Detection],
    truths: Mapping[Hashable, Sequence[Box]],
    iou_threshold: float = 0.5,
) -> float:
    """COCO-style AP for one class; ``nan`` when there is no ground truth."""
    num_truths = sum(len(boxes) for boxes in truths.values())
    if num_truths == 0:
        return math.nan
    true_positives = false_positives = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for _, is_tp in match_detections(detections, truths, iou_threshold):
        true_positives += is_tp
        false_positives += not is_tp
        recalls.append(true_positives / num_truths)
        precisions.append(true_positives / (true_positives + false_positives))
    for k in range(len(precisions) - 2, -1, -1):
        precisions[k] = max(precisions[k], precisions[k + 1])
    total = 0.0
    for step in range(101):
        index = bisect_left(recalls, step / 100)
        total += precisions[index] if index < len(precisions) else 0.0
    return total / 101


def average_precision_range(
    detections: Sequence[Detection],
    truths: Mapping[Hashable, Sequence[Box]],
    thresholds: Sequence[float] = COCO_IOU_THRESHOLDS,
) -> float:
    """Mean AP over IoU thresholds (AP50:95 with the default thresholds)."""
    values = [average_precision(detections, truths, t) for t in thresholds]
    return sum(values) / len(values)


def precision_recall(
    detections: Sequence[Detection],
    truths: Mapping[Hashable, Sequence[Box]],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.0,
) -> tuple[float, float]:
    """Precision and recall at one operating point.

    Returns ``nan`` for precision when no detection passes the score threshold,
    and for recall when there is no ground truth.
    """
    kept = [det for det in detections if det.score >= score_threshold]
    matches = match_detections(kept, truths, iou_threshold)
    true_positives = sum(is_tp for _, is_tp in matches)
    num_truths = sum(len(boxes) for boxes in truths.values())
    precision = true_positives / len(kept) if kept else math.nan
    recall = true_positives / num_truths if num_truths else math.nan
    return precision, recall
