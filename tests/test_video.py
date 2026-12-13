"""Tests for the video tracker, the event rules and the stream arithmetic."""

from _helpers import need
from anpr.tracking.voting import FrameRead
from anpr.video.events import Rules, make_event
from anpr.video.tracker import Tracker

CAR = (100.0, 100.0, 300.0, 300.0)
PLATE = (180.0, 260.0, 220.0, 275.0)


def shifted(box, dx, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def drive(tracker, frames, reads=(), plate=True, vehicle=True, kind="car"):
    """Move one car 10 px per frame through ``frames`` frames."""
    for frame in range(frames):
        tracker.update([(shifted(CAR, 10 * frame), kind)] if vehicle else [], frame)
        if plate:
            (track,) = tracker.attach([shifted(PLATE, 10 * frame)], frame)
            track.reads.append(FrameRead(reads[frame % len(reads)] if reads else "", 0.9))


def test_one_moving_vehicle_is_one_track():
    tracker = Tracker()
    drive(tracker, 20, ["MH12AB1234"])
    assert len(tracker.live) == 1
    assert len(tracker.live[0].reads) == 20
    assert tracker.live[0].kind == "car"


def test_two_vehicles_keep_their_identity():
    tracker = Tracker()
    far = shifted(CAR, 1000)
    for frame in range(10):
        left, right = shifted(CAR, 5 * frame), shifted(far, -5 * frame)
        # The detector lists them in a different order every other frame.
        boxes = [(left, "car"), (right, "bus")]
        tracker.update(boxes if frame % 2 else boxes[::-1], frame)
    assert sorted(t.kind for t in tracker.live) == ["bus", "car"]
    assert all(t.sightings == 10 for t in tracker.live)


def test_track_survives_a_short_gap_and_ends_after_a_long_one():
    tracker = Tracker(max_gap=5)
    tracker.update([(CAR, "car")], 0)
    tracker.update([], 5)
    assert tracker.finished(5) == []
    tracker.update([(CAR, "car")], 5)
    assert len(tracker.live) == 1
    assert [t.track_id for t in tracker.finished(11)] == [1]
    assert tracker.live == []


def test_plate_without_a_vehicle_gets_its_own_track():
    tracker = Tracker()
    drive(tracker, 10, ["MH12AB1234"], vehicle=False)
    assert len(tracker.live) == 1
    assert tracker.live[0].kind == "unknown"
    assert len(tracker.live[0].reads) == 10


def test_late_vehicle_takes_over_the_plates_track():
    tracker = Tracker()
    tracker.attach([PLATE], 0)[0].reads.append(FrameRead("MH12AB1234", 0.9))
    tracker.update([((50.0, 50.0, 400.0, 400.0), "bus")], 1)
    assert len(tracker.live) == 1
    assert (tracker.live[0].kind, len(tracker.live[0].reads)) == ("bus", 1)


def event_for(frames, reads=(), rules=None, frame_height=720, **how):
    tracker = Tracker()
    drive(tracker, frames, reads, **how)
    (track,) = tracker.flush()
    return make_event(track, "gate 1", 25.0, frame_height, rules or Rules())


def test_agreeing_frames_give_a_plate_read():
    event = event_for(26, ["MH12AB1234", "MH12AB1234", "MH12A81234"])
    assert (event.kind, event.plate, event.vehicle) == ("plate_read", "MH12AB1234", "car")
    assert (event.start, event.end, event.plate_frames) == (0.0, 1.0, 26)
    assert 0.6 < event.agreement < 0.8


def test_unsure_reads_need_review():
    cases = {
        "frames disagree": event_for(12, ["MH12AB1234", "MH12AB1284", "MH12AB7234"]),
        "does not fit an Indian plate format": event_for(12, ["12AB12"]),
        "plate found but not readable": event_for(12, [""]),
        "plate seen in 2 frame(s) only": event_for(2, ["MH12AB1234"]),
    }
    for reason, event in cases.items():
        assert (event.kind, event.reason) == ("needs_review", reason)


def test_no_plate_is_reported_only_for_vehicles_close_enough():
    assert event_for(12, plate=False).kind == "no_plate_read"
    assert event_for(12, plate=False, frame_height=2160) is None  # 200 px of 2160: far away
    assert event_for(5, plate=False) is None  # in view too briefly


def test_flickering_plate_without_a_vehicle_is_ignored():
    assert event_for(2, ["MH12AB1234"], vehicle=False) is None


def test_watchlist_wins_over_review_and_keeps_the_reason():
    rules = Rules(watchlist=frozenset({"MH12AB1234"}))
    assert event_for(12, ["MH12AB1234"], rules).kind == "watchlist_match"
    short = event_for(2, ["MH12AB1234"], rules)
    assert (short.kind, short.reason) == ("watchlist_match", "plate seen in 2 frame(s) only")


def test_streams_supported_needs_every_camera_at_full_rate():
    from anpr.video.speed import streams_supported

    rows = [
        {"streams": 1, "fps_total": 90.0},
        {"streams": 4, "fps_total": 130.0},
        {"streams": 8, "fps_total": 150.0},
    ]
    assert streams_supported(rows, 25.0) == 4  # 8 cameras would need 200
    assert streams_supported(rows, 200.0) == 0


def test_plate_crop_matches_cropping_the_whole_frame():
    np = need("numpy")
    from PIL import Image

    from anpr.data.rectify import rectify
    from anpr.video.engine import plate_crop

    rng = np.random.default_rng(0)
    small = Image.fromarray(rng.integers(0, 255, (30, 40, 3), dtype=np.uint8))
    rgb = np.asarray(small.resize((400, 300), Image.BICUBIC))
    for corners in (
        ((120.3, 80.2), (200.9, 90.4), (198.0, 118.7), (118.0, 109.1)),
        ((-6.0, 5.0), (60.0, 5.0), (60.0, 30.0), (-6.0, 30.0)),  # sticks out of the frame
    ):
        whole = np.asarray(rectify(Image.fromarray(rgb), corners), dtype=int)
        part = np.asarray(plate_crop(rgb[:, :, ::-1], corners), dtype=int)
        assert whole.shape == part.shape
        assert np.abs(whole - part).max() <= 2


def test_known_clip_score_counts_vehicles_not_frames():
    for module in ("cv2", "torch", "ultralytics"):
        need(module)
    from anpr.video.events import Event
    from anpr.video.known_clip import Passage, score

    def event(kind, plate, start, frames):
        return Event("known", 1, kind, plate, "car", start, start + 1, frames, 1.0, "")

    passages = [
        Passage("a.jpg", "MH12AB1234", "one_row", 0.0, 1.56),
        Passage("b.jpg", "DL3CAB1234", "one_row", 2.6, 4.16),
        Passage("c.jpg", "KA01AA0001", "two_row", 5.2, 6.76),
    ]
    reported = [
        (event("plate_read", "MH12AB1234", 0.1, 3), ["MH12AB1234", "MH12AB1234", "MH12A81234"]),
        (event("needs_review", "", 0.2, 1), [""]),  # a second, weaker event in the same clip
        (event("needs_review", "DL3CAB1284", 2.7, 1), ["DL3CAB1284"]),
    ]
    summary, rows = score(passages, reported)
    assert [r["right"] for r in rows] == [True, False, False]
    assert [r["kind"] for r in rows] == ["plate_read", "needs_review", "missed"]
    assert summary["single_frames_right"] == 0.5
    assert (summary["accepted"], summary["accepted_right"]) == (1, 1.0)
    assert summary["extra_events"] == 1


def test_engine_reports_one_event_for_a_filmed_vehicle():
    """The whole engine on a short generated video, with stand-ins for the networks."""
    for module in ("cv2", "torch", "ultralytics"):
        need(module)
    import tempfile
    from pathlib import Path
    from types import SimpleNamespace

    import cv2
    import numpy as np

    from anpr.video.engine import Plate, run

    def plates(frames):
        corners = [(90.0, 90.0), (130.0, 90.0), (130.0, 100.0), (90.0, 100.0)]
        return [[Plate((90.0, 90.0, 130.0, 100.0), corners, "one_row", 0.9)] for _ in frames]

    models = SimpleNamespace(
        find_vehicles=lambda frames: [[((50.0, 20.0, 200.0, 120.0), "car")] for _ in frames],
        find_plates=plates,
        reader=SimpleNamespace(
            read_scored=lambda crops, layouts: [("MHI2AB1234", 0.9) for _ in crops]
        ),
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
        for k in range(20):
            writer.write(np.full((240, 320, 3), 10 * k, dtype=np.uint8))
        writer.release()
        events = []
        speed = run([("a", path), ("b", path)], models, on_event=lambda e, t: events.append((e, t)))
    assert speed["frames"] == 40
    assert sorted((e.camera, e.kind, e.plate) for e, _ in events) == [
        ("a", "plate_read", "MH12AB1234"),
        ("b", "plate_read", "MH12AB1234"),
    ]
    assert all(track.evidence is not None for _, track in events)


def test_a_video_that_cannot_be_opened_is_left_out_when_asked():
    for module in ("cv2", "torch", "ultralytics"):
        need(module)
    from anpr.video.engine import run  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as folder:
        broken = Path(folder) / "broken.mp4"
        broken.write_bytes(b"not a video")
        skipped = []
        speed = run([("gate", broken)], None, on_unreadable=lambda *item: skipped.append(item))
        assert speed["cameras"] == 0 and skipped[0][0] == "gate"
        assert "broken.mp4" in skipped[0][1]
        try:
            run([("gate", broken)], None)
        except ValueError:
            pass
        else:
            raise AssertionError("an unreadable video was accepted without on_unreadable")


def _small_video(folder, frames=30):
    """A short MP4 written with OpenCV."""
    import cv2  # pylint: disable=import-outside-toplevel
    import numpy as np  # pylint: disable=import-outside-toplevel

    path = Path(folder) / "small.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (160, 120))
    for k in range(frames):
        writer.write(np.full((120, 160, 3), k * 8, dtype=np.uint8))
    writer.release()
    return path


def _read_all(source):
    frames = []
    while (frame := source.next()) is not None:
        frames.append(frame.index)
    return frames


def test_videos_are_read_by_opencv_and_by_pyav_when_opencv_fails():
    for module in ("cv2", "torch", "ultralytics", "av"):
        need(module)
    from anpr.video import engine  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as folder:
        path = _small_video(folder)
        source = engine.VideoSource(path, every=2)
        assert source.reader == "OpenCV" and source.height == 120
        assert _read_all(source) == list(range(0, 30, 2))
        opencv = engine.open_opencv
        try:
            engine.open_opencv = lambda path: None  # as for a recorder's AVI it cannot open
            source = engine.VideoSource(path, every=2)
            assert source.reader == "PyAV" and source.height == 120
            assert _read_all(source) == list(range(0, 30, 2))
        finally:
            engine.open_opencv = opencv


def test_damaged_frames_are_skipped_and_a_silent_decoder_is_replaced():
    for module in ("cv2", "torch", "ultralytics", "av"):
        need(module)
    from anpr.video import engine  # pylint: disable=import-outside-toplevel

    with tempfile.TemporaryDirectory() as folder:
        path = _small_video(folder)
        opencv = engine.open_opencv

        def damaged(path):  # frames 0-4 and every 7th cannot be decoded
            decoder = opencv(path)
            frames = decoder.frames

            def broken(every):
                for index, image in frames(every):
                    yield index, None if index < 5 or index % 7 == 0 else image

            decoder.frames = broken
            return decoder

        def silent(path):  # opens, but no frame decodes
            decoder = opencv(path)
            decoder.frames = lambda every: ((k, None) for k in range(10_000))
            return decoder

        try:
            engine.open_opencv = damaged
            source = engine.VideoSource(path)
            assert source.reader == "OpenCV"
            assert _read_all(source) == [k for k in range(5, 30) if k % 7]
            engine.open_opencv = silent
            assert engine.VideoSource(path).reader == "PyAV"
        finally:
            engine.open_opencv = opencv


def test_photo_rules_accept_only_reads_that_fit_a_plate_format():
    from anpr.video.events import is_photo, photo_outcome  # pylint: disable=import-outside-toplevel

    assert photo_outcome("MH12AB1234")[0] == "plate_read"
    assert photo_outcome("MHI2ABI234") == ("plate_read", "MH12AB1234", "")  # corrected
    assert photo_outcome("12AB")[0] == "needs_review"
    assert photo_outcome("12AB", frozenset({"12AB"}))[0] == "watchlist_match"
    assert is_photo("a.webp") and is_photo("A.JPEG") and not is_photo("a.mkv")


def test_photo_plate_belongs_to_the_smallest_vehicle_around_it():
    from anpr.video.events import vehicle_around  # pylint: disable=import-outside-toplevel

    vehicles = [((0, 0, 1000, 800), "bus"), ((100, 100, 400, 400), "car")]
    assert vehicle_around((200, 300, 260, 320), vehicles)[1] == "car"
    assert vehicle_around((600, 600, 660, 620), vehicles)[1] == "bus"
    assert vehicle_around((2000, 2000, 2060, 2020), vehicles)[1] == "unknown"
