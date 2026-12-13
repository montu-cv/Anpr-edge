"""Run the pipeline on several videos at once, one video per camera.

Each camera has a thread that decodes its video. The main thread takes one frame
from every camera, runs both detectors on all of them as one batch, reads all
plates as one batch, and updates each camera's tracks::

    decode threads ─► vehicles + plates (one batch) ─► crops ─► reader (one batch)
                                                                      │
              event per vehicle ◄─ vote, format rules ◄─ tracker ◄────┘

The detectors see each frame shrunk to 640 px. Plates are cropped from the full
frame ("detect low, read high"), as in ``anpr.train.evaluate``.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from anpr.data.rectify import rectify
from anpr.eval.detection_metrics import Box
from anpr.postprocess.indian_format import correct_plate
from anpr.tracking.voting import DuplicateFilter, FrameRead
from anpr.train.evaluate import COCO_VEHICLES, CROP_HEIGHT, LAYOUTS, Reader, usable_corners
from anpr.video.events import Event, Rules, make_event
from anpr.video.tracker import Track, Tracker

DETECT_SIZE = 640
COLOURS = {True: (60, 180, 60), False: (0, 165, 255)}  # BGR: plate read so far, or not


@dataclass(frozen=True)
class Frame:
    """One decoded frame: the full picture and the small copy the detectors see (both BGR)."""

    index: int
    full: np.ndarray
    small: np.ndarray


@dataclass(frozen=True)
class Plate:
    """One detected plate, in full-resolution pixels."""

    box: Box
    corners: list[tuple[float, float]]
    layout: str
    score: float


def shrink(image: np.ndarray) -> np.ndarray:
    """A copy whose longer side is at most ``DETECT_SIZE``."""
    scale = min(1.0, DETECT_SIZE / max(image.shape[:2]))
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)


def plate_crop(frame: np.ndarray, corners: Sequence[tuple[float, float]]) -> Image.Image:
    """The upright plate, cut from a BGR frame.

    Only the part of the frame around the plate is converted for the warp, which
    is much cheaper than converting a whole 1080p frame for every plate.
    """
    height, width = frame.shape[:2]
    xs, ys = [x for x, _ in corners], [y for _, y in corners]
    left, top = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2)
    right, bottom = min(width, int(max(xs)) + 3), min(height, int(max(ys)) + 3)
    if right <= left or bottom <= top:
        return Image.new("RGB", (CROP_HEIGHT, CROP_HEIGHT))
    part = Image.fromarray(np.ascontiguousarray(frame[top:bottom, left:right, ::-1]))
    return rectify(part, tuple((x - left, y - top) for x, y in corners), CROP_HEIGHT)


class VideoSource:
    """Decodes one video in its own thread and keeps a few frames ready."""

    def __init__(self, path: Path | str, every: int = 1, max_frames: int | None = None) -> None:
        """Process every ``every``-th frame, up to ``max_frames`` processed frames."""
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise ValueError(f"cannot open the video {path}")
        rate = self._capture.get(cv2.CAP_PROP_FPS)
        self.fps = rate if 1 <= rate <= 240 else 25.0  # some files do not say
        self.height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._every, self._max = every, max_frames
        self._ready: queue.Queue[Frame | None] = queue.Queue(maxsize=8)
        self._stopped = threading.Event()
        threading.Thread(target=self._decode, daemon=True).start()

    def _frames(self) -> Iterator[Frame]:
        index = taken = 0
        while not self._stopped.is_set() and self._capture.grab():
            if index % self._every == 0:
                ok, image = self._capture.retrieve()
                if not ok:
                    return
                yield Frame(index, image, shrink(image))
                taken += 1
                if self._max is not None and taken >= self._max:
                    return
            index += 1

    def _put(self, item: Frame | None) -> None:
        while not self._stopped.is_set():
            try:
                self._ready.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _decode(self) -> None:
        try:
            for frame in self._frames():
                self._put(frame)
        finally:
            self._capture.release()
            self._put(None)  # always sent, so the reader of the queue never waits forever

    def next(self) -> Frame | None:
        """The next frame, or ``None`` at the end of the video."""
        return self._ready.get()

    def stop(self) -> None:
        """Stop decoding early."""
        self._stopped.set()


class Models:
    """The three networks. Detectors may be ``.pt``, ``.onnx`` or TensorRT ``.engine`` files."""

    def __init__(
        self,
        vehicles: Path,
        plates: Path,
        reader: Path,
        vehicle_conf: float = 0.35,
        plate_conf: float = 0.25,
    ) -> None:
        """Load the models on the GPU when there is one, else on the CPU."""
        cuda = torch.cuda.is_available()
        self.device = (  # shown on the web page
            f"GPU: {torch.cuda.get_device_name(0)}, FP16"
            if cuda
            else f"CPU, {torch.get_num_threads()} threads"
        )
        self.vehicles = YOLO(str(vehicles), task="detect")
        names = self.vehicles.names
        self.kinds = COCO_VEHICLES if len(names) == 80 else names  # 80 classes: a COCO model
        self.plates = YOLO(str(plates), task="pose")
        self.reader = Reader(reader, "cuda" if cuda else "cpu")
        self.vehicle_conf, self.plate_conf = vehicle_conf, plate_conf
        self._options = {
            "imgsz": DETECT_SIZE,
            "verbose": False,
            "agnostic_nms": True,  # one box per object, whatever its class
            "device": 0 if cuda else "cpu",
            "half": cuda,
        }

    def find_vehicles(self, frames: Sequence[Frame]) -> list[list[tuple[Box, str]]]:
        """Boxes and class names per frame, in full-resolution pixels."""
        results = self.vehicles.predict(
            [f.small for f in frames],
            conf=self.vehicle_conf,
            classes=list(self.kinds),
            **self._options,
        )
        found = []
        for frame, result in zip(frames, results, strict=True):
            scale = frame.full.shape[1] / frame.small.shape[1]
            boxes = [tuple(v * scale for v in box) for box in result.boxes.xyxy.tolist()]
            kinds = [self.kinds[int(k)] for k in result.boxes.cls.tolist()]
            found.append(list(zip(boxes, kinds, strict=True)))
        return found

    def find_plates(self, frames: Sequence[Frame]) -> list[list[Plate]]:
        """Plates per frame, in full-resolution pixels."""
        results = self.plates.predict(
            [f.small for f in frames], conf=self.plate_conf, **self._options
        )
        found = []
        for frame, result in zip(frames, results, strict=True):
            scale = frame.full.shape[1] / frame.small.shape[1]
            plates = []
            if len(result.boxes):
                for box, score, kind, points in zip(
                    result.boxes.xyxy.tolist(),
                    result.boxes.conf.tolist(),
                    result.boxes.cls.tolist(),
                    result.keypoints.xy.tolist(),
                    strict=True,
                ):
                    corners = [(x * scale, y * scale) for x, y in usable_corners(points, box)]
                    full_box = tuple(v * scale for v in box)
                    plates.append(Plate(full_box, corners, LAYOUTS[int(kind)], score))
            found.append(plates)
        return found


class Camera:
    """One camera's state: its tracks and the plates it reported recently."""

    def __init__(self, name: str, fps: float, height: int, every: int = 1) -> None:
        """``every`` is the step between processed frames; the tracker allows 0.5 s gaps."""
        self.name, self.fps, self.height = name, fps, height
        self.tracker = Tracker(max_gap=max(round(fps / 2), 3 * every))
        self.recent = DuplicateFilter(window_seconds=5.0)

    def events(self, tracks: Sequence[Track], rules: Rules) -> Iterator[tuple[Event, Track]]:
        """Events for finished tracks, without a second event for the same plate."""
        for track in tracks:
            event = make_event(track, self.name, self.fps, self.height, rules)
            if event is None:
                continue
            if event.plate and not self.recent.should_emit(self.name, event.plate, event.end):
                continue
            yield event, track


class Engine:
    """Runs the models on one frame per camera and keeps every camera's tracks up to date."""

    def __init__(self, models: Models, rules: Rules) -> None:
        """``seconds`` collects the time spent per stage, over all cameras."""
        self.models, self.rules = models, rules
        self.seconds: dict[str, float] = defaultdict(float)

    def step(self, batch: Sequence[tuple[Camera, Frame]]) -> list[tuple[Event, Track]]:
        """Process one frame of each camera; return the events of vehicles that left."""
        frames = [frame for _, frame in batch]
        started = time.perf_counter()
        vehicles = self.models.find_vehicles(frames)
        started = self._clock("find_vehicles", started)
        plates = self.models.find_plates(frames)
        started = self._clock("find_plates", started)
        found = [(f, p) for f, ps in zip(frames, plates, strict=True) for p in ps]
        crops = [plate_crop(f.full, p.corners) for f, p in found]
        layouts = [p.layout for _, p in found]
        reads = iter(self.models.reader.read_scored(crops, layouts))
        started = self._clock("crop_and_read", started)
        events = []
        for (camera, frame), boxes, mine in zip(batch, vehicles, plates, strict=True):
            texts = [next(reads) for _ in mine]
            camera.tracker.update(boxes, frame.index)
            self._attach(camera.tracker, frame, mine, texts)
            events += camera.events(camera.tracker.finished(frame.index), self.rules)
        self._clock("track", started)
        return events

    def _clock(self, stage: str, started: float) -> float:
        now = time.perf_counter()
        self.seconds[stage] += now - started
        return now

    def _attach(
        self,
        tracker: Tracker,
        frame: Frame,
        plates: Sequence[Plate],
        texts: Sequence[tuple[str, float]],
    ) -> None:
        """Add this frame's reads to their tracks, one per track, and keep the best picture."""
        owners = tracker.attach([p.box for p in plates], frame.index)
        taken = set()
        # A track's surest plate counts; a second one is usually a neighbour's.
        for k in sorted(range(len(plates)), key=lambda k: -plates[k].score):
            track, plate, (text, confidence) = owners[k], plates[k], texts[k]
            if track.track_id in taken:
                continue
            taken.add(track.track_id)
            fixed = correct_plate(text)
            height = plate.box[3] - plate.box[1]
            valid = fixed.status in ("valid", "corrected")
            track.reads.append(FrameRead(fixed.text, confidence, height, valid))
            self._keep_picture(track, frame, (1, confidence * height))
        for track in tracker.live:
            height = track.box[3] - track.box[1]
            if not track.reads and height >= self.rules.min_height * frame.full.shape[0]:
                self._keep_picture(track, frame, (0, height))

    @staticmethod
    def _keep_picture(track: Track, frame: Frame, score: tuple[int, float]) -> None:
        if score <= track.evidence_score or track.last_frame != frame.index:
            return
        x1, y1, x2, y2 = (max(0, int(v)) for v in track.box)
        picture = frame.full[y1:y2, x1:x2]
        if picture.size:
            track.evidence, track.evidence_score = picture.copy(), score


def draw(frame: Frame, tracks: Sequence[Track], width: int = 1280) -> np.ndarray:
    """The frame, at most ``width`` wide, with each visible vehicle's box and latest read."""
    scale = min(1.0, width / frame.full.shape[1])
    # Video encoders need even sizes.
    size = tuple(2 * round(v * scale / 2) for v in (frame.full.shape[1], frame.full.shape[0]))
    picture = cv2.resize(frame.full, size)
    for track in tracks:
        if track.last_frame != frame.index:
            continue
        x1, y1, x2, y2 = (round(v * scale) for v in track.box)
        text = next((r.text for r in reversed(track.reads) if r.text), "")
        colour = COLOURS[bool(text)]
        cv2.rectangle(picture, (x1, y1), (x2, y2), colour, 2)
        label = f"{track.kind} {text}".strip()
        cv2.putText(picture, label, (x1, max(14, y1 - 6)), 0, 0.6, (0, 0, 0), 4)
        cv2.putText(picture, label, (x1, max(14, y1 - 6)), 0, 0.6, colour, 2)
    return picture


def run(
    videos: Sequence[tuple[str, Path | str]],
    models: Models,
    rules: Rules | None = None,
    on_event: Callable[[Event, Track], None] = lambda event, track: None,
    on_frame: Callable[[Camera, Frame], None] | None = None,
    every: int = 1,
    max_frames: int | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> dict:
    """Process ``(camera name, video)`` pairs together; return the measured speed.

    ``on_frame`` is called after each processed frame (for drawing); ``stopped`` is
    polled once per step, so a caller can end the run early.
    """
    sources = [VideoSource(path, every, max_frames) for _, path in videos]
    cameras = [
        Camera(name, source.fps, source.height, every)
        for (name, _), source in zip(videos, sources, strict=True)
    ]
    engine = Engine(models, rules or Rules())
    active = list(zip(cameras, sources, strict=True))
    processed, started = 0, time.perf_counter()
    try:
        while active and not stopped():
            waiting = time.perf_counter()
            taken = [(camera, source, source.next()) for camera, source in active]
            engine.seconds["wait_for_video"] += time.perf_counter() - waiting
            for camera, _, frame in taken:
                if frame is None:
                    for event, track in camera.events(camera.tracker.flush(), engine.rules):
                        on_event(event, track)
            active = [(camera, source) for camera, source, frame in taken if frame is not None]
            batch = [(camera, frame) for camera, _, frame in taken if frame is not None]
            if not batch:
                break
            for event, track in engine.step(batch):
                on_event(event, track)
            processed += len(batch)
            if on_frame is not None:
                drawing = time.perf_counter()
                for camera, frame in batch:
                    on_frame(camera, frame)
                engine.seconds["draw_and_save"] += time.perf_counter() - drawing
    finally:
        for source in sources:
            source.stop()
    elapsed = time.perf_counter() - started
    return {
        "cameras": len(videos),
        "frames": processed,
        "seconds": round(elapsed, 2),
        "fps_total": round(processed / elapsed, 1) if elapsed else 0.0,
        "ms_per_frame": {
            stage: round(1000 * spent / max(processed, 1), 2)
            for stage, spent in engine.seconds.items()
        },
    }
