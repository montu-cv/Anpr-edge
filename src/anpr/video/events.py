"""Decide what to report about a vehicle once it has left the picture.

Four kinds of event, for a person to act on:

``plate_read``       the frames agree on one text that fits an Indian plate format;
``watchlist_match``  the text is on the list the operator gave;
``needs_review``     a plate was seen, but the read is unsure (the reason says why);
``no_plate_read``    a vehicle passed close enough to read, and no plate was found: a
                     missed detection, a hidden plate or no plate at all.

``no_plate_read`` is a prompt to look at the picture, not proof of evasion.
"""

from __future__ import annotations

from dataclasses import dataclass

from anpr.postprocess.indian_format import correct_plate
from anpr.tracking.voting import vote_track
from anpr.video.tracker import UNKNOWN, Track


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
