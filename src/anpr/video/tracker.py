"""Follow vehicles from frame to frame in one camera (standard library only).

Vehicles are matched to the boxes of the last processed frame by overlap (IoU),
best overlap first. A plate belongs to the tracked vehicle that contains it. A
plate outside every vehicle box starts a track of its own (kind ``unknown``), so
a vehicle the vehicle detector misses, such as a truck, still gets its plate read.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from anpr.eval.detection_metrics import Box, iou
from anpr.tracking.association import assign_plates, containment
from anpr.tracking.voting import FrameRead

UNKNOWN = "unknown"


def around_plate(plate: Box) -> Box:
    """A stand-in vehicle box: three plate widths wide, six plate heights tall.

    >>> around_plate((100.0, 100.0, 120.0, 110.0))
    (80.0, 75.0, 140.0, 135.0)
    """
    x1, y1, x2, y2 = plate
    width, height = x2 - x1, y2 - y1
    return (x1 - width, y1 - 2.5 * height, x2 + width, y2 + 2.5 * height)


@dataclass
class Track:
    """One vehicle seen over several frames.

    Attributes:
        track_id: Number of the track within its camera, from 1.
        box: Latest box, in full-resolution pixels.
        first_frame: Frame where the track started.
        last_frame: Latest frame where the vehicle or its plate was seen.
        kinds: How often each vehicle class was detected.
        reads: One read per frame in which the plate was found.
        tallest: Largest box height seen, in pixels.
        evidence: Best picture so far (set by the engine).
        evidence_score: How good it is; a picture with a plate beats any without.
    """

    track_id: int
    box: Box
    first_frame: int
    last_frame: int
    kinds: Counter = field(default_factory=Counter)
    reads: list[FrameRead] = field(default_factory=list)
    tallest: float = 0.0
    evidence: object | None = None
    evidence_score: tuple[int, float] = (0, 0.0)

    @property
    def kind(self) -> str:
        """The class detected most often, or ``unknown`` for a plate without a vehicle."""
        return self.kinds.most_common(1)[0][0] if self.kinds else UNKNOWN

    @property
    def sightings(self) -> int:
        """Number of frames in which the vehicle itself was detected."""
        return sum(self.kinds.values())

    def see(self, box: Box, frame: int, kind: str | None = None) -> None:
        """Move the track to ``box`` at ``frame``."""
        self.box, self.last_frame = box, frame
        if kind is not None:
            self.kinds[kind] += 1
            self.tallest = max(self.tallest, box[3] - box[1])


class Tracker:
    """The live tracks of one camera. Not thread-safe: one tracker, one thread."""

    def __init__(self, min_iou: float = 0.3, max_gap: int = 12) -> None:
        """A track ends once it has not been seen for more than ``max_gap`` frames."""
        self.min_iou = min_iou
        self.max_gap = max_gap
        self.live: list[Track] = []
        self._count = 0

    def _start(self, box: Box, frame: int) -> Track:
        self._count += 1
        track = Track(self._count, box, frame, frame)
        self.live.append(track)
        return track

    def update(self, vehicles: Sequence[tuple[Box, str]], frame: int) -> None:
        """Match this frame's vehicle boxes to the live tracks; start tracks for the rest."""
        pairs = sorted(
            (
                (iou(track.box, box), -t, -v)
                for t, track in enumerate(self.live)
                for v, (box, _) in enumerate(vehicles)
            ),
            reverse=True,
        )
        used_tracks, used_boxes = set(), set()
        for overlap, t, v in pairs:
            if overlap < self.min_iou:
                break
            if -t in used_tracks or -v in used_boxes:
                continue
            used_tracks.add(-t)
            used_boxes.add(-v)
            self.live[-t].see(vehicles[-v][0], frame, vehicles[-v][1])
        plate_only = [t for t in self.live if t.kind == UNKNOWN]
        for v, (box, kind) in enumerate(vehicles):
            if v in used_boxes:
                continue
            # A plate seen before its vehicle: the vehicle takes over that track.
            owner = next((t for t in plate_only if containment(t.box, box) >= 0.6), None)
            if owner is not None:
                plate_only.remove(owner)
            (owner or self._start(box, frame)).see(box, frame, kind)

    def attach(self, plates: Sequence[Box], frame: int) -> list[Track]:
        """The track that owns each plate; a plate outside every track starts one."""
        owners = assign_plates(plates, [track.box for track in self.live])
        known = list(self.live)
        result = []
        for plate, owner in zip(plates, owners, strict=True):
            track = self._start(around_plate(plate), frame) if owner is None else known[owner]
            if track.kind == UNKNOWN:
                track.see(around_plate(plate), frame)
            track.last_frame = frame
            result.append(track)
        return result

    def finished(self, frame: int) -> list[Track]:
        """Remove and return the tracks that left the picture by ``frame``."""
        done = [t for t in self.live if frame - t.last_frame > self.max_gap]
        self.live = [t for t in self.live if frame - t.last_frame <= self.max_gap]
        return done

    def flush(self) -> list[Track]:
        """Remove and return every track, at the end of the video."""
        done, self.live = self.live, []
        return done
