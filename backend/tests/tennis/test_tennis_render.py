"""The video with the HUD, drawn while the next frames are read, and the size the far zooms are read at."""

import cv2
import numpy as np
import pytest

from nitobad.detect import PoseDetector
from nitomatch.sports.tennis import detect, hud
from nitomatch.sports.tennis.court import Court

SIZE = (320, 180)
FRAMES = 70


class Marks:
    """In place of the HUD: the number of the frame it was asked to draw, as a grey level in a corner."""

    def __init__(self, *_):
        pass

    def draw(self, frame, n):
        frame[:60, :60] = 3 * n
        return frame


class Kept:
    """In place of ffmpeg, which the machine of the tests may not have: the frames written, in `frames`."""

    frames: list = []
    ended = ""

    def __init__(self, path, *_, **__):
        path.write_bytes(b"half a video")
        Kept.frames, Kept.ended = [], ""

    def write(self, frame):
        self.frames.append(frame.copy())

    def close(self):
        Kept.ended = "closed"

    def abort(self):
        Kept.ended = "aborted"


@pytest.fixture
def clip(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE)
    for n in range(FRAMES):
        out.write(np.full((SIZE[1], SIZE[0], 3), 3 * n, np.uint8))
    out.release()
    monkeypatch.setattr("nitobad.video.VideoWriter", Kept)
    monkeypatch.setattr(hud, "Hud", Marks)
    monkeypatch.setattr(hud, "_tracks", lambda folder: {})
    monkeypatch.setattr(hud, "_shake", lambda folder: None)
    return path


def test_every_frame_is_drawn_in_its_place(clip, tmp_path):
    said = []
    hud.render(clip, tmp_path, {"video": {"fps": 30}}, None, tmp_path / "out.mp4", lambda *p: said.append(p))
    assert len(Kept.frames) == FRAMES and Kept.ended == "closed"
    for n, frame in enumerate(Kept.frames):  # the picture and what is drawn on it are those of the same moment
        assert abs(float(frame[10:50, 10:50].mean()) - 3 * n) < 8 and abs(float(frame[90:, 90:].mean()) - 3 * n) < 8
    assert said[-1] == ("render", 1.0)


def test_a_drawing_that_fails_leaves_no_half_video(clip, tmp_path, monkeypatch):
    def broken(self, frame, n):
        raise RuntimeError("cannot draw")

    monkeypatch.setattr(Marks, "draw", broken)
    with pytest.raises(RuntimeError, match="cannot draw"):
        hud.render(clip, tmp_path, {"video": {"fps": 30}}, None, tmp_path / "out.mp4")
    assert Kept.ended == "aborted" and [p.name for p in tmp_path.glob("*.mp4")] == ["clip.mp4"]
    clip.unlink()  # nothing keeps the video open


@pytest.mark.parametrize(("model", "read"), [("rfdetr-keypoint", detect.TILE_RFDETR), ("yolo26m-pose.pt", 640)])
def test_the_zooms_are_part_of_what_the_people_were_found_with(model, read, tmp_path, monkeypatch):
    """Another size, another detector: the people kept from an earlier analysis are not those of this one."""
    sizes = []

    def find(self, frames, imgsz=None, small=None):
        sizes.append((frames[0].shape[:2], imgsz, small))
        return [[] for _ in frames]

    monkeypatch.setattr(detect.settings, "pose_model", model)
    monkeypatch.setattr(PoseDetector, "shared", classmethod(lambda cls: object.__new__(cls)))
    monkeypatch.setattr(PoseDetector, "detect", find)
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1920, 1080))
    for _ in range(3):
        out.write(np.zeros((1080, 1920, 3), np.uint8))
    out.release()
    court = Court([[393.1, 796.7], [1505.0, 808.4], [1229.6, 280.4], [671.7, 276.1]])
    detect.detect_video(video, court, tmp_path, ball=False)
    whole = [s for s in sizes if s[0] == (1080, 1920)]
    zooms = [s for s in sizes if s[0] != (1080, 1920)]
    assert whole and all(s[1:] == (None, None) for s in whole)
    assert zooms and all(s[1:] == (640, detect.TILE_RFDETR) for s in zooms)
    assert detect._tile_read() == read


def test_padel_reads_its_zooms_as_before(monkeypatch):
    """A smaller size cut a long rally in three there; and the people kept from an earlier analysis stay good."""
    from nitomatch.sports.padel import detect as padel

    monkeypatch.setattr(padel.settings, "pose_model", "rfdetr-keypoint")
    assert padel.TILE_RFDETR is None and padel._tile_read() == padel.TILE_IMGSZ
