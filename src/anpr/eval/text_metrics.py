"""OCR metrics: exact match, character error rate and edit-distance buckets.

All metrics compare canonical strings (see :func:`anpr.postprocess.text.canonicalize`).
A prediction of ``None`` means the pipeline produced no read for that plate; it
is scored as the empty string, so a missed plate costs its full length in CER.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass

from anpr.postprocess.text import canonicalize

BUCKETS = ("0", "1", "2", "3+")


def levenshtein(a: str, b: str) -> int:
    """Return the edit distance (insert, delete, substitute; unit costs)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (char_a != char_b),
                )
            )
        previous = current
    return previous[-1]


def align(truth: str, pred: str) -> list[tuple[str, str, str]]:
    """Return one minimal edit script turning ``truth`` into ``pred``.

    Each step is ``(operation, truth_char, pred_char)`` where operation is
    ``"equal"``, ``"substitute"``, ``"delete"`` (truth character missing from
    the prediction) or ``"insert"`` (extra predicted character).
    """
    rows, cols = len(truth) + 1, len(pred) + 1
    dist = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dist[i][0] = i
    for j in range(cols):
        dist[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if truth[i - 1] == pred[j - 1] else 1
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1, dist[i - 1][j - 1] + cost)

    steps: list[tuple[str, str, str]] = []
    i, j = len(truth), len(pred)
    while i > 0 or j > 0:
        diagonal = i > 0 and j > 0
        if diagonal and dist[i][j] == dist[i - 1][j - 1] + (truth[i - 1] != pred[j - 1]):
            same = truth[i - 1] == pred[j - 1]
            steps.append(("equal" if same else "substitute", truth[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            steps.append(("delete", truth[i - 1], ""))
            i -= 1
        else:
            steps.append(("insert", "", pred[j - 1]))
            j -= 1
    steps.reverse()
    return steps


@dataclass(frozen=True)
class OcrReport:
    """Aggregate OCR metrics over a set of plates.

    Attributes:
        count: Number of plates scored.
        exact_match: Share of plates whose canonical prediction equals the truth.
        cer_micro: Sum of edit distances divided by the sum of truth lengths.
        cer_macro: Mean of per-plate CER.
        distance_buckets: Share of plates at edit distance 0, 1, 2 and 3 or more.
    """

    count: int
    exact_match: float
    cer_micro: float
    cer_macro: float
    distance_buckets: Mapping[str, float]


def _bucket(distance: int) -> str:
    return BUCKETS[min(distance, 3)]


def evaluate_ocr(pairs: Iterable[tuple[str | None, str]]) -> OcrReport:
    """Score ``(prediction, truth)`` pairs.

    Raises:
        ValueError: If there are no pairs, or a truth is empty after
            canonicalization (illegible plates must be filtered upstream).
    """
    count = exact = total_distance = total_length = 0
    macro_sum = 0.0
    buckets: Counter[str] = Counter()
    for prediction, truth in pairs:
        truth_c = canonicalize(truth)
        if not truth_c:
            raise ValueError(f"empty ground truth after canonicalization: {truth!r}")
        pred_c = canonicalize(prediction) if prediction is not None else ""
        distance = levenshtein(pred_c, truth_c)
        count += 1
        exact += distance == 0
        total_distance += distance
        total_length += len(truth_c)
        macro_sum += distance / len(truth_c)
        buckets[_bucket(distance)] += 1
    if count == 0:
        raise ValueError("no samples to evaluate")
    return OcrReport(
        count=count,
        exact_match=exact / count,
        cer_micro=total_distance / total_length,
        cer_macro=macro_sum / count,
        distance_buckets={name: buckets[name] / count for name in BUCKETS},
    )


def evaluate_by_group(
    samples: Iterable[tuple[Hashable, str | None, str]],
) -> dict[Hashable, OcrReport]:
    """Score ``(group, prediction, truth)`` triples separately per group.

    Use it for the 1-line vs 2-line split, per vehicle class, or day vs night.
    """
    grouped: dict[Hashable, list[tuple[str | None, str]]] = {}
    for group, prediction, truth in samples:
        grouped.setdefault(group, []).append((prediction, truth))
    return {group: evaluate_ocr(pairs) for group, pairs in grouped.items()}


def confusion_pairs(pairs: Iterable[tuple[str | None, str]]) -> Counter[tuple[str, str]]:
    """Count ``(truth_char, predicted_char)`` substitutions across all pairs."""
    counts: Counter[tuple[str, str]] = Counter()
    for prediction, truth in pairs:
        pred_c = canonicalize(prediction) if prediction is not None else ""
        for operation, truth_char, pred_char in align(canonicalize(truth), pred_c):
            if operation == "substitute":
                counts[(truth_char, pred_char)] += 1
    return counts
