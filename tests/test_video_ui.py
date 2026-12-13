"""Tests for the web page's server, with a stand-in for the video engine."""

import json
import tempfile
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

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


def photo_job(session, every, watchlist):
    """One photo event, as the engine gives for a still photo."""
    session.running("CPU, 4 threads")
    event = Event("car", 1, "plate_read", "MH12AB1234", "car", 0.0, 0.0, 1, 0.97, "")
    session.add_event(event, "", photo=True)


def test_a_refused_upload_still_gets_its_reason():
    """The server reads a refused file to its end, so the browser sees the answer."""
    with page() as call:
        for k in range(4):
            assert call(f"/videos?name=gate{k}.mp4", b"video")[0] == 200
        status, body = call("/videos?name=gate5.mp4", b"x" * (8 << 20))
        assert status == 409
        assert json.loads(body)["error"] == "at most 4 videos"


def test_uploads_are_limited_by_free_disk_space_only():
    import anpr.video.ui as ui  # pylint: disable=import-outside-toplevel

    spare = ui.SPARE_BYTES
    try:
        with page() as call:
            ui.SPARE_BYTES = 1 << 62  # more than any disk
            status, body = call("/videos?name=long.mp4", b"video")
            assert status == 409
            assert json.loads(body)["error"].startswith("not enough disk space for long.mp4")
    finally:
        ui.SPARE_BYTES = spare


def test_any_format_is_taken_as_a_video():
    """FFmpeg decides what it can read; the run reports a file it cannot open."""
    with page() as call:
        for name in ("CH_38 Speed.AVI", "nvr_export.dav", "no_extension"):
            assert call(f"/videos?name={quote(name)}", b"video")[0] == 200
        state = json.loads(call("/state")[1])
        assert state["videos"] == ["CH_38_Speed.AVI", "nvr_export.dav", "no_extension"]


def test_photos_are_accepted_marked_and_limited_apart_from_videos():
    with page(photo_job) as call:
        for k in range(4):
            assert call(f"/videos?name=gate{k}.mp4", b"video")[0] == 200
        assert call("/videos?name=gate5.mp4", b"video")[0] == 409  # four cameras at most
        assert call("/videos?name=car.JPG", b"photo")[0] == 200  # photos count apart
        assert call("/start", b"{}")[0] == 200
        state = wait_for(call, "done")
        assert state["events"][0]["photo"] is True
        assert "car.JPG" in state["videos"]


def test_photo_limit():
    from anpr.video.ui import MAX_PHOTOS, Refused  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as folder:
        session = Session(Path(folder), photo_job)
        for k in range(MAX_PHOTOS):
            session.add_video(Path(f"p{k}.jpg"))
        try:
            session.new_video("one_more.png")
        except Refused as reason:
            assert "photos" in str(reason)
        else:
            raise AssertionError("the 101st photo was accepted")


def test_the_page_is_told_how_far_each_video_is():
    with tempfile.TemporaryDirectory() as folder:
        session = Session(Path(folder), fake_job)
        session.add_frame("gate", b"jpeg", 75.4, 1200.0)
        session.add_frame("all photos", b"jpeg")
        cameras = session.state(0)["cameras"]
        assert (cameras["gate"]["at"], cameras["gate"]["length"]) == (75, 1200)
        assert cameras["all photos"]["length"] == 0  # no progress shown
