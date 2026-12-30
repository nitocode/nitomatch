"""What makes the analysis wait less: OpenCV on every core, the frames of the video read ahead."""

import cv2
import numpy as np
import pytest

import nitobad.video
from nitomatch.sports.table_tennis import hud
from nitomatch.sports.table_tennis.cores import every_core


@pytest.fixture
def one_core():
    before = cv2.getNumThreads()
    cv2.setNumThreads(0)  # as Ultralytics leaves it
    yield
    cv2.setNumThreads(before)


def test_opencv_has_its_cores_for_the_time_of_the_block(one_core):
    im = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), np.uint8)
    alone = cv2.resize(im, (1440, 1080), interpolation=cv2.INTER_AREA)
    left = cv2.getNumThreads()
    with pytest.raises(RuntimeError), every_core():
        assert cv2.getNumThreads() >= left
        assert np.array_equal(cv2.resize(im, (1440, 1080), interpolation=cv2.INTER_AREA), alone)
        raise RuntimeError
    assert cv2.getNumThreads() == left


def test_every_frame_is_drawn_once_and_in_order(tmp_path, monkeypatch, one_core):
    video, written, told = tmp_path / "match.mp4", [], []
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
    for _ in range(130):
        out.write(np.zeros((240, 320, 3), np.uint8))
    out.release()

    class Writer:
        def __init__(self, path, *size, **_):
            path.touch()
            assert size[:2] == (320, 240)

        def write(self, frame):
            written.append(int(frame[0, 0, 0]))

        def close(self):
            pass

    class Drawer:
        def __init__(self, *_):
            pass

        def draw(self, img, n):
            img[:] = n
            return img

    monkeypatch.setattr(nitobad.video, "VideoWriter", Writer)
    monkeypatch.setattr(hud, "Hud", Drawer)
    monkeypatch.setattr(hud, "_tracks", lambda folder: {})
    hud.render(video, tmp_path, {"video": {"fps": 30}}, {}, tmp_path / "output.mp4", lambda *p: told.append(p))
    assert written == list(range(130))
    assert (tmp_path / "output.mp4").exists() and told[-1] == ("render", 1.0) and len(told) == 3
