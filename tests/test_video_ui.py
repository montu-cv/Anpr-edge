"""Tests for the web page's server, with a stand-in for the video engine."""

import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from anpr.video.events import Event
from anpr.video.ui import Session, serve


def event(number):
    return Event("gate", number, "plate_read", "MH12AB1234", "car", 0.0, 1.0, 20, 0.9, "")


def fake_job(session, every, watchlist):
    """Two events and a frame, then wait until the page presses Stop."""
    session.running("CPU, 4 threads")
    (session.out / "evidence").mkdir(parents=True)
    (session.out / "evidence" / "one.jpg").write_bytes(b"picture")
    session.add_event(event(1), "evidence/one.jpg")
    session.add_event(event(2), "")
    session.add_frame(f"every {every} {sorted(watchlist)}", b"jpeg")
    session.stop.wait(5)


@contextmanager
def page(job=fake_job):
    """A running server; yields ``call(path, body=None, headers=...)`` -> (status, bytes)."""
    with tempfile.TemporaryDirectory() as folder:
        server = serve("127.0.0.1", 0, Session(Path(folder), job))
        threading.Thread(target=server.serve_forever, daemon=True).start()

        def call(path, body=None, headers=(("X-ANPR", "1"),)):
            url = f"http://127.0.0.1:{server.server_port}{path}"
            request = urllib.request.Request(url, body, dict(headers))
            try:
                with urllib.request.urlopen(request, timeout=5) as reply:
                    return reply.status, reply.read()
            except urllib.error.HTTPError as error:
                return error.code, error.read()

        try:
            yield call
        finally:
            server.shutdown()
            server.server_close()


def wait_for(call, status):
    for _ in range(100):
        state = json.loads(call("/state")[1])
        if state["status"] == status:
            return state
        time.sleep(0.02)
    raise AssertionError(f"still {state['status']}, expected {status}")


def test_upload_start_watch_and_stop():
    with page() as call:
        assert b"ANPR video check" in call("/")[1]
        assert call("/start", b"{}")[0] == 409  # nothing to run yet
        assert call("/videos?name=gate%201.mp4", b"video")[0] == 200
        assert call("/start", b'{"every": "2", "watchlist": "mh 12 ab 1234, "}')[0] == 200
        for _ in range(100):
            state = json.loads(call("/state?after=1")[1])
            if state["cameras"]:
                break
            time.sleep(0.02)
        assert (state["status"], state["videos"]) == ("running", ["gate_1.mp4"])
        assert state["device"] == "CPU, 4 threads"
        assert [e["track_id"] for e in state["events"]] == [2]  # only what the page lacks
        assert list(state["cameras"]) == ["every 2 ['MH12AB1234']"]
        assert call("/evidence/one.jpg") == (200, b"picture")
        assert call("/start", b"{}")[0] == 409  # one run at a time
        assert call("/videos?name=b.mp4", b"video")[0] == 409
        call("/stop", b"")
        wait_for(call, "done")


def test_a_failed_run_is_reported():
    def broken(session, every, watchlist):
        raise ValueError("cannot open the video")

    with page(broken) as call:
        call("/videos?name=a.mp4", b"video")
        call("/start", b"{}")
        assert wait_for(call, "failed")["error"] == "ValueError: cannot open the video"


def test_server_refuses_what_it_should():
    with page() as call:
        assert call("/videos?name=a.mp4", b"video", headers=())[0] == 403  # another site's page
        assert call("/videos?name=notes.txt", b"text")[0] == 409
        assert call("/videos?name=a.mp4", b"")[0] == 409
        assert call("/start", b"not json")[0] == 409
        assert call("/evidence/..%2f..%2fsecret")[0] == 404
        assert call("/nothing")[0] == 404
        for _ in range(4):
            assert call("/videos?name=..%2F..%2Fa.mp4", b"video")[0] == 200
        assert call("/videos?name=a.mp4", b"video")[0] == 409  # four cameras at most
        assert json.loads(call("/state")[1])["videos"] == ["a.mp4"] * 4
        call("/clear", b"")
        assert json.loads(call("/state")[1])["videos"] == []
