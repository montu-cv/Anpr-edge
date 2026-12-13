"""Decide what to report about a vehicle once it has left the picture.

Four kinds of event, for a person to act on:

``plate_read``       the frames agree on one text that fits an Indian plate format;
``watchlist_match``  the text is on the list the operator gave;
``needs_review``     a plate was seen, but the read is unsure (the reason says why);
``no_plate_read``    a vehicle passed close enough to read, and no plate was found: a
                     missed detection, a hidden plate or no plate at all.

``no_plate_read`` is a prompt to look at the picture, not proof of evasion.

A still photo is one frame, so it has no vote: :func:`photo_outcome` accepts a read
only when it fits an Indian plate format.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anpr.eval.detection_metrics import Box
from anpr.postprocess.indian_format import correct_plate
from anpr.tracking.voting import vote_track
from anpr.video.tracker import UNKNOWN, Track, around_plate

PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
UNREADABLE = "cannot open: an incomplete file or a format that cannot be read"


@dataclass(frozen=True)
class Rules:
    """Thresholds behind the events. Chosen by reasoning, not tuned on a test set.

    Attributes:
        min_reads: Frames with a plate needed before a read is accepted.
        min_share: Share of the (weighted) votes the winning text needs.
        min_sightings: Processed frames a vehicle must be seen in to report "no plate".
        min_height: Vehicle height needed for that, as a share of the frame height.
        watchlist: Plates to alert on.
    """

    min_reads: int = 3
    min_share: float = 0.6
    min_sightings: int = 10
    min_height: float = 0.25
    watchlist: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Event:
    """One vehicle's outcome. Times are seconds from the start of the video."""

    camera: str
    track_id: int
    kind: str
    plate: str
    vehicle: str
    start: float
    end: float
    plate_frames: int
    agreement: float
    reason: str


def outcome(track: Track, frame_height: int, rules: Rules) -> tuple[str, str, float, str] | None:
    """``(kind, plate, agreement, reason)`` for a finished track, or ``None`` to stay silent."""
    if not track.reads:
        close = track.tallest >= rules.min_height * frame_height
        if close and track.sightings >= rules.min_sightings:
            return ("no_plate_read", "", 0.0, "no plate found on a vehicle close enough to read")
        return None
    if track.kind == UNKNOWN and len(track.reads) < rules.min_reads:
        return None  # a plate-like shape that flickered, with no vehicle around it
    vote = vote_track(track.reads, rules.min_reads, rules.min_share)
    if not vote.text:
        return ("needs_review", "", 0.0, "plate found but not readable")
    if len(track.reads) < rules.min_reads:
        reason = f"plate seen in {len(track.reads)} frame(s) only"
    elif vote.status != "accepted":
        reason = "frames disagree"
    elif correct_plate(vote.text).status not in ("valid", "corrected"):
        reason = "does not fit an Indian plate format"
    else:
        reason = ""
    share = round(vote.share, 3)
    if vote.text in rules.watchlist:
        return ("watchlist_match", vote.text, share, reason)
    return ("needs_review" if reason else "plate_read", vote.text, share, reason)


def make_event(
    track: Track, camera: str, fps: float, frame_height: int, rules: Rules
) -> Event | None:
    """The event for a finished track, or ``None`` when there is nothing to report."""
    result = outcome(track, frame_height, rules)
    if result is None:
        return None
    kind, plate, agreement, reason = result
    return Event(
        camera=camera,
        track_id=track.track_id,
        kind=kind,
        plate=plate,
        vehicle=track.kind,
        start=round(track.first_frame / fps, 2),
        end=round(track.last_frame / fps, 2),
        plate_frames=len(track.reads),
        agreement=agreement,
        reason=reason,
    )


def is_photo(path: str | Path) -> bool:
    """Whether ``path`` is a still photo, by its extension.

    >>> is_photo("gate/IMG_1.JPG"), is_photo("gate.mp4")
    (True, False)
    """
    return Path(path).suffix.lower() in PHOTO_TYPES


def unreadable(name: str) -> Event:
    """The event for a video or photo that cannot be opened, so that the run goes on."""
    return Event(name, 1, "needs_review", "", "unknown", 0.0, 0.0, 0, 0.0, UNREADABLE)


def photo_outcome(text: str, watchlist: frozenset[str] = frozenset()) -> tuple[str, str, str]:
    """``(kind, plate, reason)`` for a plate read once, in a still photo.

    >>> photo_outcome("MH12AB1234")
    ('plate_read', 'MH12AB1234', '')
    >>> photo_outcome("MH12AB1234", frozenset({"MH12AB1234"}))
    ('watchlist_match', 'MH12AB1234', '')
    >>> photo_outcome("12AB")
    ('needs_review', '12AB', 'does not fit an Indian plate format')
    >>> photo_outcome("")
    ('needs_review', '', 'plate found but not readable')
    """
    fixed = correct_plate(text)
    if not fixed.text:
        return ("needs_review", "", "plate found but not readable")
    fits = fixed.status in ("valid", "corrected")
    reason = "" if fits else "does not fit an Indian plate format"
    if fixed.text in watchlist:  # alert even on an unsure read, as for video
        return ("watchlist_match", fixed.text, reason)
    return ("plate_read" if fits else "needs_review", fixed.text, reason)


def vehicle_around(plate: Box, vehicles: Sequence[tuple[Box, str]]) -> tuple[Box, str]:
    """The smallest vehicle box holding the plate's centre, and its class.

    Without one, a stand-in box around the plate and ``unknown``.

    >>> vehicle_around((40, 40, 60, 50), [((0, 0, 200, 200), "bus"), ((20, 20, 90, 90), "car")])
    ((20, 20, 90, 90), 'car')
    >>> vehicle_around((100.0, 100.0, 120.0, 110.0), [])
    ((80.0, 75.0, 140.0, 135.0), 'unknown')
    """
    cx, cy = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
    holding = [
        (box, kind) for box, kind in vehicles if box[0] <= cx <= box[2] and box[1] <= cy <= box[3]
    ]
    if not holding:
        return around_plate(plate), UNKNOWN
    return min(holding, key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]))
