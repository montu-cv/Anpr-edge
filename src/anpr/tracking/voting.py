"""Turn the per-frame reads of one tracked vehicle into one decision.

Voting is over whole strings, each weighted by its calibrated sequence
confidence and the frame's quality score. Whole-string voting copes with CTC
reads of different lengths, and it avoids the per-position confidence voting
table recited in US12682663B2.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FrameRead:
    """One frame's read of a tracked plate.

    Attributes:
        text: Canonical plate text after format correction.
        confidence: Calibrated sequence confidence in [0, 1].
        quality: Non-negative frame quality, e.g. sharpness x plate area.
        format_valid: Whether the text fits a known plate format.
    """

    text: str
    confidence: float
    quality: float = 1.0
    format_valid: bool = True


@dataclass(frozen=True)
class TrackDecision:
    """Result for one track.

    Attributes:
        text: Winning candidate (kept even when abstaining, for review).
        status: ``accepted`` or ``abstained``.
        share: Winner's weight divided by the total weight (agreement).
        support: Number of frames that read exactly the winning text.
        frames: Number of frames in the track.
    """

    text: str | None
    status: Literal["accepted", "abstained"]
    share: float
    support: int
    frames: int


def vote_track(
    reads: Sequence[FrameRead],
    min_frames: int = 3,
    min_share: float = 0.6,
    format_bonus: float = 1.2,
) -> TrackDecision:
    """Pick the best whole-string candidate and decide whether to emit it."""
    weights: dict[str, float] = {}
    support: dict[str, int] = {}
    for read in reads:
        if not read.text:
            continue
        weight = max(0.0, read.confidence) * max(0.0, read.quality)
        if read.format_valid:
            weight *= format_bonus
        weights[read.text] = weights.get(read.text, 0.0) + weight
        support[read.text] = support.get(read.text, 0) + 1
    total = sum(weights.values())
    if not weights or total <= 0:
        return TrackDecision(None, "abstained", 0.0, 0, len(reads))
    winner = max(weights, key=lambda text: (weights[text], support[text], text))
    share = weights[winner] / total
    accepted = len(reads) >= min_frames and share >= min_share
    return TrackDecision(
        winner, "accepted" if accepted else "abstained", share, support[winner], len(reads)
    )


class DuplicateFilter:
    """Suppress a second event for the same text in the same lane within a window.

    This absorbs tracker ID switches, which would otherwise bill one vehicle
    twice. Not thread-safe: call it from the single inference thread.
    """

    def __init__(self, window_seconds: float = 2.0) -> None:
        """Start with no events seen; ``window_seconds`` must be positive."""
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._window = window_seconds
        self._last_seen: dict[tuple[Hashable, str], float] = {}

    def should_emit(self, lane: Hashable, text: str, timestamp: float) -> bool:
        """Return ``True`` if this read is not a duplicate; record it either way."""
        self._last_seen = {
            key: seen for key, seen in self._last_seen.items() if timestamp - seen <= self._window
        }
        key = (lane, text)
        duplicate = key in self._last_seen
        self._last_seen[key] = timestamp
        return not duplicate
