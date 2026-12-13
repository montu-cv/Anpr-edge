"""A local web page for the video engine: add videos, press Start, watch the events.

    python -m anpr.video.ui            # then open http://127.0.0.1:8000

Standard library only: the page asks ``/state`` for new events twice a second and
shows the latest annotated picture of every camera. One run at a time, for one user
on their own machine; there is no login, so do not expose the port to a network.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from anpr.postprocess.text import canonicalize
from anpr.video.events import Event, Rules

PAGE = Path(__file__).with_name("ui.html")
SAMPLE = Path(__file__).resolve().parents[3] / "samples" / "known_plates.mp4"
MAX_VIDEOS = 4
MAX_BYTES = 2 * 1024**3
VIDEO_TYPES = (".mp4", ".avi", ".mkv", ".mov", ".webm")
BUSY = ("loading", "running")


class Refused(Exception):  # noqa: N818 (an answer to the user, not a fault)
    """A request that cannot be done now; its text is shown on the page."""


class Session:
    """The videos, the current run and its results. Shared by the server's threads."""

    def __init__(self, folder: Path, job: Callable[[Session, int, frozenset[str]], None]) -> None:
        """``job(session, every, watchlist)`` runs the engine and reports back here."""
        self.folder, self.job = folder, job
        self.lock = threading.Lock()
        self.videos: list[Path] = []
        self.models: object | None = None  # kept between runs, as loading takes seconds
        self.stop = threading.Event()
        self.runs = 0
        self.device = ""  # where the models run, once they are loaded
        self._reset("idle")

    def _reset(self, status: str) -> None:
        self.status, self.error = status, ""
        self.events: list[dict] = []
        self.pictures: dict[str, bytes] = {}
        self.frames: dict[str, int] = {}
        self.started = self.ended = 0.0

    @property
    def out(self) -> Path:
        """Folder of the current run's files."""
        return self.folder / f"run_{self.runs}"

    def new_video(self, name: str) -> Path:
        """Where to store an uploaded video; refuses wrong types and too many videos."""
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name).lstrip(".")
        if Path(safe).suffix.lower() not in VIDEO_TYPES:
            raise Refused(f"not a video file: {name}")
        with self.lock:
            if self.status in BUSY:
                raise Refused("stop the run before adding videos")
            if len(self.videos) >= MAX_VIDEOS:
                raise Refused(f"at most {MAX_VIDEOS} videos")
        place = self.folder / "videos" / str(time.time_ns())
        place.mkdir(parents=True)
        return place / safe

    def add_video(self, path: Path) -> None:
        """Add a complete video as the next camera."""
        with self.lock:
            if len(self.videos) >= MAX_VIDEOS:
                raise Refused(f"at most {MAX_VIDEOS} videos")
            self.videos.append(path)

    def clear(self) -> None:
        """Forget the videos and the last results."""
        with self.lock:
            if self.status in BUSY:
                raise Refused("stop the run first")
            self.videos = []
            self._reset("idle")

    def start(self, every: int, watchlist: frozenset[str]) -> None:
        """Start a run over all videos in the background."""
        with self.lock:
            if self.status in BUSY:
                raise Refused("already running")
            if not self.videos:
                raise Refused("add a video first")
            self._reset("loading")
            self.runs += 1
            self.stop.clear()
        threading.Thread(target=self._run, args=(every, watchlist), daemon=True).start()

    def _run(self, every: int, watchlist: frozenset[str]) -> None:
        status, error = "done", ""
        try:
            self.job(self, every, watchlist)
        except Exception as problem:  # pylint: disable=broad-except
            status, error = "failed", f"{type(problem).__name__}: {problem}"
        with self.lock:
            self.status, self.error, self.ended = status, error, time.time()

    def running(self, device: str = "") -> None:
        """Called by the job once the models are loaded on ``device``: the clock starts."""
        with self.lock:
            self.status, self.started = "running", time.time()
            self.device = device or self.device

    def add_event(self, event: Event, picture: str) -> None:
        """Called by the job for every event."""
        with self.lock:
            self.events.append({**asdict(event), "picture": picture})

    def add_frame(self, camera: str, picture: bytes | None) -> None:
        """Called by the job after every frame; ``picture`` is a JPEG, or ``None`` to skip it."""
        with self.lock:
            self.frames[camera] = self.frames.get(camera, 0) + 1
            if picture is not None:
                self.pictures[camera] = picture

    def state(self, after: int) -> dict:
        """What the page needs; ``after`` is the number of events it already has."""
        with self.lock:
            seconds = (self.ended or time.time()) - self.started if self.started else 0.0
            return {
                "status": self.status,
                "error": self.error,
                "run": self.runs,
                "videos": [path.name for path in self.videos],
                "sample": SAMPLE.is_file(),
                "seconds": round(seconds, 1),
                "device": self.device,
                "cameras": {
                    name: {"frames": count, "fps": round(count / max(seconds, 0.001), 1)}
                    for name, count in self.frames.items()
                },
                "events": self.events[after:],
            }


def engine_job(session: Session, every: int, watchlist: frozenset[str]) -> None:
    """Run the video engine for the page."""
    # pylint: disable=import-outside-toplevel
    import cv2

    from anpr.video.cli import Saver, add_model_options, camera_names
    from anpr.video.engine import Camera, Frame, Models, draw, run
    from anpr.video.tracker import Track

    if session.models is None:
        parser = argparse.ArgumentParser()
        add_model_options(parser)
        files = parser.parse_args([])
        session.models = Models(files.vehicles, files.plates, files.reader)
    saver = Saver(session.out, every)
    shown: dict[str, float] = {}

    def on_event(event: Event, track: Track) -> None:
        session.add_event(event, saver.event(event, track))

    def on_frame(camera: Camera, frame: Frame) -> None:
        picture = None
        if time.time() - shown.get(camera.name, 0.0) > 0.15:  # the page shows about 5 a second
            shown[camera.name] = time.time()
            drawn = draw(frame, camera.tracker.live, width=960)
            picture = cv2.imencode(".jpg", drawn)[1].tobytes()
        session.add_frame(camera.name, picture)

    session.running(session.models.device)
    try:
        run(
            list(zip(camera_names(session.videos), session.videos, strict=True)),
            session.models,
            Rules(watchlist=watchlist),
            on_event,
            on_frame,
            every,
            stopped=session.stop.is_set,
        )
    finally:
        saver.close()


class Handler(BaseHTTPRequestHandler):
    """Routes: the page, ``/state``, ``/frame``, ``/evidence/…``, ``/events.csv`` and actions."""

    @property
    def session(self) -> Session:
        """The server's only session."""
        return self.server.session  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: object) -> None:  # pylint: disable=redefined-builtin
        """Stay quiet: the page asks for its state twice a second."""

    def _send(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: object, status: int = 200) -> None:
        self._send(json.dumps(value).encode(), "application/json", status)

    def _file(self, path: Path, kind: str) -> None:
        if path.is_file():
            self._send(path.read_bytes(), kind)
        else:
            self._json({"error": "not found"}, 404)

    def do_GET(self) -> None:  # pylint: disable=invalid-name
        """Serve the page, the state, pictures and the CSV."""
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self._file(PAGE, "text/html; charset=utf-8")
        elif url.path == "/state":
            after = query.get("after", "0")
            self._json(self.session.state(int(after) if after.isdigit() else 0))
        elif url.path == "/frame":
            with self.session.lock:
                picture = self.session.pictures.get(query.get("camera", ""))
            if picture is None:
                self._json({"error": "no picture yet"}, 404)
            else:
                self._send(picture, "image/jpeg")
        elif url.path == "/events.csv":
            self._file(self.session.out / "events.csv", "text/csv; charset=utf-8")
        elif url.path.startswith("/evidence/"):
            name = Path(unquote(url.path)).name  # the last part only: no way out of the folder
            self._file(self.session.out / "evidence" / name, "image/jpeg")
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # pylint: disable=invalid-name
        """Handle the buttons."""
        # Browsers only let the page itself send this header, so other sites cannot press Start.
        if self.headers.get("X-ANPR") != "1":
            self._json({"error": "not allowed"}, 403)
            return
        url = urlparse(self.path)
        try:
            if url.path == "/videos":
                self._receive(parse_qs(url.query).get("name", [""])[0])
            elif url.path == "/sample":
                target = self.session.new_video(SAMPLE.name)
                shutil.copy(SAMPLE, target)
                self.session.add_video(target)
            elif url.path == "/start":
                self._start()
            elif url.path == "/stop":
                self.session.stop.set()
            elif url.path == "/clear":
                self.session.clear()
            else:
                self._json({"error": "not found"}, 404)
                return
        except Refused as reason:
            self.close_connection = True  # an upload may be unread
            self._json({"error": str(reason)}, 409)
            return
        self._json(self.session.state(0))

    def _length(self, limit: int) -> int:
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > limit:
            raise Refused(f"the upload must be at most {limit // 1024**2} MB")
        return int(length)

    def _receive(self, name: str) -> None:
        left = self._length(MAX_BYTES)
        target = self.session.new_video(name)
        with target.open("wb") as handle:
            while left > 0:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                handle.write(chunk)
                left -= len(chunk)
        if left or not target.stat().st_size:
            target.unlink()
            raise Refused("the upload was cut short")
        self.session.add_video(target)

    def _start(self) -> None:
        try:
            settings = json.loads(self.rfile.read(self._length(1024**2)) or b"{}")
            every = int(settings.get("every", 1))
            plates = re.split(r"[,;\n]+", str(settings.get("watchlist", "")))
        except (ValueError, AttributeError) as error:
            raise Refused("the settings are not valid") from error
        if not 1 <= every <= 10:
            raise Refused("process every 1st to 10th frame")
        self.session.start(every, frozenset(filter(None, map(canonicalize, plates))))


def serve(host: str, port: int, session: Session) -> ThreadingHTTPServer:
    """A server for ``session``; the caller runs ``serve_forever``."""
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.session = session  # type: ignore[attr-defined]
    return server


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="anpr_ui_") as folder:  # uploads are removed at exit
        server = serve(args.host, args.port, Session(Path(folder), engine_job))
        print(f"Open http://127.0.0.1:{args.port} (Ctrl+C to quit)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
