"""Use the video page as a person would, through its web address, and check the result.

Adds a video and/or photos, presses Start, waits for the end and expects at least one
plate read::

    python3 tools/check_ui.py --video samples/known_plates.mp4 --every 5
    python3 tools/check_ui.py --photos photos/*.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote


def call(url: str, body: bytes | None = None) -> bytes:
    """GET, or POST when there is a body."""
    request = urllib.request.Request(url, body, {"X-ANPR": "1"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read()


def wait_for_server(url: str, seconds: float) -> None:
    """Return once the page answers."""
    deadline = time.time() + seconds
    while True:
        try:
            call(url)
            return
        except (urllib.error.URLError, ConnectionError):
            if time.time() > deadline:
                raise
            time.sleep(1)


def main() -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--photos", type=Path, nargs="*", default=[])
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--cameras", type=int, default=1, help="add the video this many times")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.video is None and not args.photos:
        parser.error("give --video, --photos or both")
    wait_for_server(args.url, 120)
    call(f"{args.url}/clear", b"")
    for _ in range(args.cameras if args.video else 0):
        call(f"{args.url}/videos?name={args.video.name}", args.video.read_bytes())
    for photo in args.photos:
        call(f"{args.url}/videos?name={photo.name}", photo.read_bytes())
    call(f"{args.url}/start", json.dumps({"every": args.every}).encode())
    deadline = time.time() + args.timeout
    while True:
        state = json.loads(call(f"{args.url}/state"))
        if state["status"] in ("done", "failed"):
            break
        if time.time() > deadline:
            call(f"{args.url}/stop", b"")
            print("not finished in time", file=sys.stderr)
            return 1
        time.sleep(1)
    reads = [e["plate"] for e in state["events"] if e["kind"] == "plate_read"]
    photos = [e for e in state["events"] if e["photo"]]
    if args.photos and len({e["camera"] for e in photos}) != len(args.photos):
        print("not every photo gave an event", file=sys.stderr)
        return 1
    print(json.dumps({k: state[k] for k in ("status", "error", "seconds", "cameras")}, indent=2))
    print(f"{len(state['events'])} events, plates read: {', '.join(reads) or 'none'}")
    if state["status"] == "failed" or not reads:
        return 1
    call(f"{args.url}/frame?camera={quote(next(iter(state['cameras'])))}")  # raises if missing
    for event in state["events"]:
        if event["picture"]:
            call(f"{args.url}/{event['picture']}")
    return 0 if call(f"{args.url}/events.csv").count(b"\n") == len(state["events"]) + 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
