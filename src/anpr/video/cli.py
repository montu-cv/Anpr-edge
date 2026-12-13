r"""Run the ANPR pipeline on videos (one camera each) and on still photos.

    python -m anpr.video --input gate1.mp4 gate2.mp4 car.jpg --out out/video \
        --watchlist MH12AB1234

Writes ``events.csv`` (one row per vehicle in a video, one per plate in a photo),
``evidence/`` (one picture per event), ``speed.json`` and, unless ``--no-video`` is
given, one annotated video per camera and one annotated copy of each photo.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, fields
from pathlib import Path

import cv2

from anpr.postprocess.text import canonicalize
from anpr.video.engine import Camera, Frame, Models, draw, read_photo, run
from anpr.video.events import Event, Rules, is_photo, unreadable
from anpr.video.tracker import Track

MODELS = Path(__file__).resolve().parents[3] / "models"


def add_model_options(parser: argparse.ArgumentParser) -> None:
    """The three model files.

    The vehicle detector is the general COCO one. Ours (``models/vehicle_detector.pt``)
    learned from a single camera and fails on other views, see the report, §6.6.
    """
    parser.add_argument("--vehicles", type=Path, default=Path("yolov8n.pt"))
    parser.add_argument("--plates", type=Path, default=MODELS / "plate_detector.pt")
    parser.add_argument("--reader", type=Path, default=MODELS / "reader.pt")


def camera_names(paths: list[Path]) -> list[str]:
    """One distinct name per video: the file name, numbered when it repeats.

    >>> camera_names([Path("a/gate.mp4"), Path("b/gate.mp4"), Path("toll.mp4")])
    ['gate_1', 'gate_2', 'toll']
    """
    counts = Counter(p.stem for p in paths)
    seen: Counter = Counter()
    names = []
    for path in paths:
        seen[path.stem] += 1
        repeated = counts[path.stem] > 1
        names.append(f"{path.stem}_{seen[path.stem]}" if repeated else path.stem)
    return names


class Saver:
    """Writes events, evidence pictures and annotated videos into one folder."""

    def __init__(self, out: Path, every: int) -> None:
        """``every`` keeps the annotated video at the original speed."""
        (out / "evidence").mkdir(parents=True, exist_ok=True)
        self.out, self.every = out, every
        self.counts: Counter = Counter()
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._file = (out / "events.csv").open("w", newline="", encoding="utf-8")
        self._rows = csv.DictWriter(self._file, [f.name for f in fields(Event)] + ["picture"])
        self._rows.writeheader()

    def event(self, event: Event, track: Track) -> str:
        """Save one video event; return its picture's path inside the folder, or ``""``."""
        return self.save(event, track.evidence)

    def save(self, event: Event, picture: object) -> str:
        """Save one event and its picture (a BGR array, or ``None``); return the picture's path."""
        self.counts[event.kind] += 1
        name = f"evidence/{event.camera}_{event.track_id:04d}_{event.kind}.jpg"
        if picture is None or not cv2.imwrite(str(self.out / name), picture):
            name = ""
        self._rows.writerow({**asdict(event), "picture": name})
        self._file.flush()
        print(f"{event.camera} {event.end:7.1f}s {event.kind:15} {event.plate} {event.reason}")
        return name

    def frame(self, camera: Camera, frame: Frame) -> None:
        """Add one annotated frame to the camera's video."""
        picture = draw(frame, camera.tracker.live)
        if camera.name not in self._writers:
            self._writers[camera.name] = cv2.VideoWriter(
                str(self.out / f"{camera.name}.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                camera.fps / self.every,
                (picture.shape[1], picture.shape[0]),
            )
        self._writers[camera.name].write(picture)

    def close(self) -> None:
        """Finish every file."""
        self._file.close()
        for writer in self._writers.values():
            writer.release()


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m anpr.video",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input", type=Path, nargs="+", required=True, help="videos (one per camera) and photos"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--watchlist", nargs="*", default=[], help="plates to alert on")
    parser.add_argument("--every", type=int, default=1, help="process every N-th frame")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-video", action="store_true", help="events only, no annotated video")
    add_model_options(parser)
    args = parser.parse_args(argv)
    if args.every < 1:
        parser.error("--every must be at least 1")
    models = Models(args.vehicles, args.plates, args.reader)
    saver = Saver(args.out, args.every)
    rules = Rules(watchlist=frozenset(canonicalize(p) for p in args.watchlist))
    named = list(zip(camera_names(args.input), args.input, strict=True))

    def skip(name: str, reason: str) -> None:
        """A file that cannot be opened: say so in events.csv and go on."""
        print(reason)
        saver.save(unreadable(name), None)

    try:
        for name, path in (item for item in named if is_photo(item[1])):
            try:
                found, picture = read_photo(models, path, name, rules.watchlist)
            except ValueError as error:
                skip(name, str(error))
                continue
            for event, evidence in found:
                saver.save(event, evidence)
            if not args.no_video:
                cv2.imwrite(str(args.out / f"{name}.jpg"), picture)
        speed = run(
            [item for item in named if not is_photo(item[1])],
            models,
            rules,
            saver.event,
            None if args.no_video else saver.frame,
            args.every,
            args.max_frames,
            on_unreadable=skip,
        )
    finally:
        saver.close()
    speed["photos"] = sum(is_photo(path) for path in args.input)
    speed["events"] = dict(saver.counts)
    (args.out / "speed.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    print(json.dumps(speed, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
