"""Measure how many cameras one machine can serve at their full frame rate.

The same clip plays in N cameras at once, each starting at a different point, for
growing N. A row passes when the total frame rate reaches N times the camera rate.

``in_memory``   frames are decoded beforehand: the pipeline itself (both detectors,
                plate crops, reader, tracking). Use this where the board has a
                hardware video decoder, as the Orin NX does.
``from_file``   the same plus decoding every video on the CPU.

    python -m anpr.video.speed --video clip.mp4 --streams 1 2 4 8 --out speed.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Iterable, Mapping
from pathlib import Path


def streams_supported(rows: Iterable[Mapping[str, float]], camera_fps: float) -> int:
    """The largest measured number of cameras that all ran at ``camera_fps`` or faster."""
    return max(
        (int(r["streams"]) for r in rows if r["fps_total"] >= r["streams"] * camera_fps), default=0
    )


def measure_in_memory(models, frames: list, streams: int, camera_fps: float, steps: int) -> dict:
    """Frame rate and step time of ``streams`` cameras fed from decoded frames."""
    from anpr.video.engine import (  # pylint: disable=import-outside-toplevel
        Camera,
        Engine,
        Frame,
        Rules,
    )

    height = frames[0].full.shape[0]
    cameras = [Camera(f"camera {k + 1}", camera_fps, height) for k in range(streams)]
    engine = Engine(models, Rules())
    times, warmup = [], 10
    for step in range(steps + warmup):
        if step == warmup:
            engine.seconds.clear()
        batch = []
        for k, camera in enumerate(cameras):
            source = frames[(step + k * len(frames) // streams) % len(frames)]
            batch.append((camera, Frame(step, source.full, source.small)))
        started = time.perf_counter()
        engine.step(batch)
        times.append(time.perf_counter() - started)
    times = times[warmup:]
    total = streams * steps
    return {
        "streams": streams,
        "fps_total": round(total / sum(times), 1),
        "fps_per_camera": round(steps / sum(times), 1),
        "step_ms_median": round(1000 * statistics.median(times), 1),
        "step_ms_p95": round(1000 * sorted(times)[int(0.95 * (len(times) - 1))], 1),
        "ms_per_frame": {k: round(1000 * v / total, 2) for k, v in engine.seconds.items()},
    }


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    import cv2  # pylint: disable=import-outside-toplevel
    import torch  # pylint: disable=import-outside-toplevel

    from anpr.video.cli import add_model_options  # pylint: disable=import-outside-toplevel
    from anpr.video.engine import (  # pylint: disable=import-outside-toplevel
        Models,
        VideoSource,
        run,
    )

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--camera-fps", type=float, default=25.0)
    parser.add_argument("--steps", type=int, default=150, help="frames per camera to time")
    parser.add_argument("--out", type=Path, required=True)
    add_model_options(parser)
    args = parser.parse_args(argv)
    models = Models(args.vehicles, args.plates, args.reader)
    source = VideoSource(args.video, max_frames=100)
    frames = []
    while (frame := source.next()) is not None:
        frames.append(frame)
    if not frames:
        raise SystemExit(f"{args.video} has no frames")
    in_memory = [
        measure_in_memory(models, frames, n, args.camera_fps, args.steps) for n in args.streams
    ]
    from_file = []
    for n in args.streams:
        videos = [(f"camera {k + 1}", args.video) for k in range(n)]
        result = run(videos, models, max_frames=args.steps)
        from_file.append({"streams": n, **result})
    result = {
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cpu_threads": cv2.getNumberOfCPUs(),
        "detectors": [args.vehicles.name, args.plates.name],
        "frame_size": [frames[0].full.shape[1], frames[0].full.shape[0]],
        "camera_fps": args.camera_fps,
        "cameras_in_memory": streams_supported(in_memory, args.camera_fps),
        "cameras_from_file": streams_supported(from_file, args.camera_fps),
        "in_memory": in_memory,
        "from_file": from_file,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
