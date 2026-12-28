"""The size a video is analysed at: the one that gives the ball the width its network learnt from."""

import cv2
import numpy as np
import pytest
from table_tennis_rally import BEHIND

from nitomatch.sports.table_tennis import analyse, detect


@pytest.mark.parametrize("ball_px", [6.0, 9.0, 20.0])
def test_a_ball_large_enough_keeps_the_usual_size(ball_px):
    assert detect.work_scale(1080, ball_px) == pytest.approx(720 / 1080)
    assert detect.work_scale(2160, ball_px) == pytest.approx(720 / 2160)


def test_a_small_ball_is_brought_to_the_size_learnt():
    larger = detect.work_scale(2160, 5.0) / detect.work_scale(2160)
    assert 5.0 * larger == pytest.approx(detect.BALL_PX)


@pytest.mark.parametrize(("height", "lines"), [(480, 480), (720, 720), (900, 900), (1080, 1080), (2160, 1080)])
def test_a_tiny_ball_never_enlarges_the_video_nor_passes_the_most_lines(height, lines):
    assert height * detect.work_scale(height, 1.0) == pytest.approx(lines)


def filmed(monkeypatch, shrink):
    """The size of the analysis of a 1080-line video whose table is `shrink` times the usual one."""
    corners = (np.array(BEHIND) - (640, 430)) * shrink * 1.5 + (960, 640)
    im = np.full((1080, 1920, 3), 60, np.uint8)
    cv2.fillConvexPoly(im, np.round(corners).astype(np.int32), (130, 70, 30))
    monkeypatch.setattr(analyse, "read_frame", lambda *_: im)
    job = analyse.TableTennisSettings.from_dict({"corners": corners.tolist(), "corners_t": 0.0, "focal": 2250.0})
    ref, at, table, cam = analyse.at_work_size("video.mp4", job)
    k = ref.shape[0] / 1080
    assert abs(ref.shape[1] - 1920 * k) < 1
    assert abs(np.sort(at, axis=0) - np.sort(corners * k, axis=0)).max() < 1e-3
    return ref.shape[0], analyse.smallest_ball(cam)


def test_the_size_follows_the_table(monkeypatch):
    lines, ball = filmed(monkeypatch, 1.5)
    assert lines == 720 and ball >= detect.BALL_PX
    lines, ball = filmed(monkeypatch, 0.65)
    assert 720 < lines < 1080 and ball == pytest.approx(detect.BALL_PX, rel=0.02)
    lines, ball = filmed(monkeypatch, 0.4)
    assert lines == 1080 and ball < detect.BALL_PX
