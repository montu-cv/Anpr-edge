"""A video with known answers, made from held-out photos, and its score.

No public video of Indian traffic comes with its plate numbers. So each labelled
test photo becomes a short clip: a camera that approaches the plate, shakes a
little and blurs some frames, then video compression. Grey frames separate the
clips, so each photo is one vehicle event.

The motion is simulated: every frame shows the same photo, with the same light and
angle. The score tests the video engine and what voting adds over single frames. It
does not replace a test on real gantry video.

    python -m anpr.video.known_clip --bundle B --out out/known_clip
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from anpr.postprocess.text import canonicalize
from anpr.train.evaluate import load_rgb, wilson
from anpr.video.cli import add_model_options
from anpr.video.engine import Models, run
from anpr.video.events import Event
from anpr.video.tracker import Track

WIDTH, HEIGHT, FPS = 1280, 720, 25
CLIP, GAP = 40, 25  # frames per photo, and grey frames between photos
# Between two photos of the same car: longer than the engine's 5 s duplicate filter, which
# would otherwise (rightly) report that car once.
SAME_PLATE_GAP = 150
GREY = (110, 110, 110)


@dataclass(frozen=True)
class Passage:
    """One photo's place in the video."""

    file: str
    text: str
    layout: str
    start: float
    end: float


def labelled_photos(bundle: Path) -> list[dict]:
    """Held-out real photos with exactly one labelled plate, whose text is known."""
    with (bundle / "indian_real" / "meta.tsv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    plates = Counter(row["file"] for row in rows)
    single = [row for row in rows if plates[row["file"]] == 1 and row["text"]]
    return sorted(single, key=lambda row: (row["text"], row["file"]))


def approach(
    photo: np.ndarray, centre: tuple[float, float], rng: random.Random
) -> list[np.ndarray]:
    """``CLIP`` frames of a shaky camera moving towards the plate at ``centre``."""
    fit = min(WIDTH / photo.shape[1], HEIGHT / photo.shape[0])
    frames = []
    for k in range(CLIP):
        progress = k / (CLIP - 1)
        scale = fit * (0.7 + 0.5 * progress)
        x = WIDTH * 0.5 + rng.uniform(-2, 2)
        y = HEIGHT * (0.45 + 0.15 * progress) + rng.uniform(-2, 2)
        matrix = np.float32([[scale, 0, x - scale * centre[0]], [0, scale, y - scale * centre[1]]])
        frame = cv2.warpAffine(photo, matrix, (WIDTH, HEIGHT), borderValue=GREY)
        blur = rng.choice((1, 1, 1, 3, 5))  # pixels of sideways motion blur
        frames.append(cv2.blur(frame, (blur, 1)) if blur > 1 else frame)
    return frames


def make_clip(photos: Sequence[dict], folder: Path, target: Path) -> list[Passage]:
    """Write the video; return what passes in it and when."""
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    grey = np.full((HEIGHT, WIDTH, 3), GREY, dtype=np.uint8)
    rng, passages, index = random.Random(0), [], 0
    following = [row["text"] for row in photos[1:]] + [""]
    for row, next_text in zip(photos, following, strict=True):
        photo = np.asarray(load_rgb(str(folder / row["file"])))
        centre = (
            (float(row["x1"]) + float(row["x2"])) / 2,
            (float(row["y1"]) + float(row["y2"])) / 2,
        )
        for frame in approach(photo[:, :, ::-1].copy(), centre, rng):
            writer.write(frame)
        gap = SAME_PLATE_GAP if next_text == row["text"] else GAP
        for _ in range(gap):
            writer.write(grey)
        passages.append(
            Passage(row["file"], row["text"], row["layout"], index / FPS, (index + CLIP - 1) / FPS)
        )
        index += CLIP + gap
    writer.release()
    return passages


def score(
    passages: Sequence[Passage], reported: Sequence[tuple[Event, Sequence[str]]]
) -> tuple[dict, list[dict]]:
    """Compare events with the truth; return (summary, one row per photo).

    ``reported`` pairs each event with the texts of its single frames. A photo's
    event is the one with the most plate frames among those that start inside it.
    """
    rows = []
    frames_right = frames_read = 0
    for passage in passages:
        inside = [r for r in reported if passage.start <= r[0].start <= passage.end]
        truth = canonicalize(passage.text)
        event, texts = max(inside, key=lambda r: r[0].plate_frames, default=(None, ()))
        frames_read += len(texts)
        frames_right += sum(text == truth for text in texts)
        rows.append(
            {
                "file": passage.file,
                "layout": passage.layout,
                "truth": truth,
                "kind": event.kind if event else "missed",
                "plate": event.plate if event else "",
                "right": bool(event) and event.plate == truth,
                "agreement": event.agreement if event else 0.0,
                "reason": event.reason if event else "",
            }
        )
    right = sum(r["right"] for r in rows)
    sure = [r for r in rows if r["kind"] == "plate_read"]
    sure_right = sum(r["right"] for r in sure)
    summary = {
        "vehicles": len(rows),
        "single_frames_right": round(frames_right / max(frames_read, 1), 4),
        "vehicles_right": round(right / max(len(rows), 1), 4),
        "vehicles_right_95": wilson(right, len(rows)),
        "accepted": len(sure),
        "accepted_right": round(sure_right / max(len(sure), 1), 4),
        "accepted_right_95": wilson(sure_right, len(sure)),
        "events": dict(Counter(r["kind"] for r in rows)),
        "extra_events": len(reported) - sum(r["kind"] != "missed" for r in rows),
    }
    return summary, rows


def bundle_args(description: str, argv: list[str] | None) -> argparse.Namespace:
    """Options of the checks on held-out photos: bundle, output folder, step and models."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bundle", type=Path, required=True, help="from anpr.data.indian_real")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int, default=1, help="use every N-th photo only")
    add_model_options(parser)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    return args


def save(out: Path, table: str, summary: dict, rows: list[dict]) -> None:
    """Write ``rows`` to ``out/table`` and ``summary`` to ``out/summary.json``; print it."""
    with (out / table).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text, encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    args = bundle_args(__doc__, argv)
    video = args.out / "known_clip.mp4"
    photos = labelled_photos(args.bundle)[:: args.step]
    passages = make_clip(photos, args.bundle / "indian_real" / "images", video)
    reported: list[tuple[Event, list[str]]] = []

    def keep(event: Event, track: Track) -> None:
        reported.append((event, [read.text for read in track.reads]))

    speed = run([("known", video)], Models(args.vehicles, args.plates, args.reader), on_event=keep)
    summary, rows = score(passages, reported)
    save(args.out, "vehicles.csv", {**summary, "speed": speed}, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
