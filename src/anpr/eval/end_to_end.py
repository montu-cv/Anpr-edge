"""End-to-end read evaluation: detection and OCR scored together.

A ground-truth plate is read correctly only if some predicted plate overlaps it
at ``IoU >= iou_threshold`` and the predicted text equals the ground truth
after canonicalization. Missed plates count as failed reads, so this number is
never higher than OCR accuracy on ground-truth crops.

Matching is greedy per image: predictions in descending score order take the
unmatched ground-truth plate with the highest IoU.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass

from anpr.eval.detection_metrics import Box, iou
from anpr.postprocess.text import canonicalize


@dataclass(frozen=True)
class PlateRead:
    """One plate, ground truth or predicted; ``text=None`` means no read emitted."""

    image_id: Hashable
    box: Box
    text: str | None
    score: float = 1.0


@dataclass(frozen=True)
class EndToEndReport:
    """Read accuracy over ground truth and precision over emitted reads."""

    plates: int
    detected: int
    correct: int
    emitted: int

    @property
    def read_accuracy(self) -> float:
        """Correct reads over ground-truth plates (the headline number)."""
        return self.correct / self.plates if self.plates else math.nan

    @property
    def detection_recall(self) -> float:
        """Ground-truth plates matched by any prediction."""
        return self.detected / self.plates if self.plates else math.nan

    @property
    def read_precision(self) -> float:
        """Correct reads over emitted reads; a wrong read bills the wrong owner."""
        return self.correct / self.emitted if self.emitted else math.nan

    @property
    def coverage(self) -> float:
        """Emitted reads over ground-truth plates (includes false reads)."""
        return self.emitted / self.plates if self.plates else math.nan


def evaluate_end_to_end(
    predictions: Iterable[PlateRead],
    truths: Iterable[PlateRead],
    iou_threshold: float = 0.5,
) -> EndToEndReport:
    """Score predicted plate reads against ground-truth plates."""
    truth_by_image: dict[Hashable, list[PlateRead]] = defaultdict(list)
    for truth in truths:
        truth_by_image[truth.image_id].append(truth)
    preds = sorted(predictions, key=lambda p: p.score, reverse=True)

    taken: dict[Hashable, set[int]] = defaultdict(set)
    detected = correct = emitted = 0
    for pred in preds:
        candidates = truth_by_image.get(pred.image_id, [])
        best_index, best_iou = None, iou_threshold
        for index, truth in enumerate(candidates):
            overlap = iou(pred.box, truth.box)
            if index not in taken[pred.image_id] and overlap >= best_iou:
                best_index, best_iou = index, overlap
        read = canonicalize(pred.text) if pred.text else ""
        emitted += bool(read)
        if best_index is None:
            continue
        taken[pred.image_id].add(best_index)
        detected += 1
        truth_text = canonicalize(candidates[best_index].text or "")
        correct += bool(read) and read == truth_text
    plates = sum(len(v) for v in truth_by_image.values())
    return EndToEndReport(plates, detected, correct, emitted)
