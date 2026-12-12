"""Group recognition failures into causes (Task 3: failure clustering).

Each wrong read gets exactly one cause, checked in this order:

``empty``           nothing was read;
``row_order``       a two-row plate read with its rows swapped (a cyclic shift
                    of the truth): the unfolding or row split went wrong;
``missing_chars``   only deletions (characters lost: blur, small plate, crop
                    cut too tight);
``extra_chars``     only insertions (repeated character, border or screw
                    read as a character);
``lookalike``       only substitutions, all between look-alike characters
                    (0/O/D/Q, 8/B, 1/I, 5/S, 2/Z, 6/G): the case format
                    correction targets;
``substitution``    other substitutions only;
``mixed``           a mix of edit types.

:func:`breakdown` then counts reads and errors per any key (condition,
height bucket, layout), so causes can be tied to conditions.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass

from anpr.eval.text_metrics import align
from anpr.postprocess.text import canonicalize

LOOKALIKE_GROUPS = ("0OQD", "8B", "1I", "5S", "2Z", "6G")
_GROUP_OF = {char: group for group in LOOKALIKE_GROUPS for char in group}
CAUSES = (
    "empty",
    "row_order",
    "missing_chars",
    "extra_chars",
    "lookalike",
    "substitution",
    "mixed",
)
HEIGHT_BUCKETS = (
    (0, 16, "<16 px"),
    (16, 24, "16-23 px"),
    (24, 32, "24-31 px"),
    (32, 48, "32-47 px"),
    (48, 10**9, "48+ px"),
)


def is_lookalike(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` are different members of one look-alike group."""
    return a != b and a in _GROUP_OF and _GROUP_OF.get(a) == _GROUP_OF.get(b)


def is_rotation(prediction: str, truth: str) -> bool:
    """True when ``prediction`` is ``truth`` cyclically shifted (rows swapped)."""
    return len(prediction) == len(truth) and prediction != truth and prediction in truth + truth


def failure_cause(prediction: str | None, truth: str) -> str | None:
    """The cause of a wrong read, or ``None`` when the read is correct."""
    pred, true = canonicalize(prediction or ""), canonicalize(truth)
    if pred == true:
        return None
    if not pred:
        return "empty"
    if is_rotation(pred, true):
        return "row_order"
    operations = [(op, t, p) for op, t, p in align(true, pred) if op != "equal"]
    kinds = {op for op, _, _ in operations}
    if kinds == {"delete"}:
        return "missing_chars"
    if kinds == {"insert"}:
        return "extra_chars"
    if kinds == {"substitute"}:
        return "lookalike" if all(is_lookalike(t, p) for _, t, p in operations) else "substitution"
    return "mixed"


def height_bucket(height: float) -> str:
    """Label of the plate-height bucket ``height`` falls in."""
    for low, high, label in HEIGHT_BUCKETS:
        if low <= height < high:
            return label
    return HEIGHT_BUCKETS[-1][2]


@dataclass(frozen=True)
class GroupStats:
    """Reads, errors and error causes for one group."""

    reads: int
    errors: int
    causes: Mapping[str, int]

    @property
    def accuracy(self) -> float:
        """Share of correct reads."""
        return 1 - self.errors / self.reads if self.reads else 0.0


def breakdown(
    rows: Iterable[Mapping[str, str]],
    key: Callable[[Mapping[str, str]], Hashable],
    prediction_field: str = "prediction",
    truth_field: str = "truth",
) -> dict[Hashable, GroupStats]:
    """Count reads, errors and causes per ``key(row)``."""
    reads: Counter[Hashable] = Counter()
    errors: Counter[Hashable] = Counter()
    causes: dict[Hashable, Counter[str]] = defaultdict(Counter)
    for row in rows:
        group = key(row)
        reads[group] += 1
        cause = failure_cause(row.get(prediction_field), row[truth_field])
        if cause is not None:
            errors[group] += 1
            causes[group][cause] += 1
    return {group: GroupStats(reads[group], errors[group], dict(causes[group])) for group in reads}
