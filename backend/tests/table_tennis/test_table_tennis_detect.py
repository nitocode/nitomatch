"""The reading of the video, with a stand-in for the networks: the ball followed in small windows, the memory given
back, the other views left alone."""

import cv2
import numpy as np
import pytest
from table_tennis_rally import BEHIND, camera

from nitomatch.sports.table_tennis import ball, detect

FPS, N = 25.0, 260


def scene():
    rng = np.random.default_rng(1)
    im = np.full((720, 1280, 3), 60, np.uint8)
    for x, y, r in zip(rng.integers(300, 950, 160), rng.integers(200, 640, 160), rng.integers(4, 14, 160)):
        cv2.rectangle(im, (int(x), int(y)), (int(x + r), int(y + r)), [int(v) for v in rng.integers(0, 200, 3)], -1)
    return im


def where(f):
    """The ball: still in nobody's hand but from frame 60 to 200, where it goes from one side to the other."""
    return (620 + 460 * np.sin((f - 60) / 9), 380 + 60 * np.cos((f - 60) / 5)) if 60 <= f < 200 else None


class Network:
    """Finds the white ball drawn on the frames; keeps count of the pixels it is given."""

    def __init__(self):
        self.asked = []

    def find(self, crops, triples, corners):
        out = []
        for (_, k, _), at in zip(triples, corners):
            self.asked.append(crops[k].shape[:2])
            ys, xs = np.nonzero((crops[k] > 245).all(axis=2))
            c = [[xs.mean() + at[0], ys.mean() + at[1], 0.9]] if len(xs) > 8 else np.zeros((0, 3))
            out.append(np.asarray(c, np.float32))
        return out


class Nobody:
    def detect(self, images, size=None):
        return [[] for _ in images]


@pytest.fixture
def reading(monkeypatch):
    base = scene()
    kept = []

    def frames(_video):
        for f in range(N):
            im = np.random.default_rng(f).integers(0, 255, base.shape, np.uint8) if 215 <= f < 235 else base.copy()
            if where(f):
                cv2.circle(im, tuple(int(round(v)) for v in where(f)), 4, (255, 255, 255), -1)
            yield im

    net = Network()
    monkeypatch.setattr(ball, "BallDetector", lambda: net)
    monkeypatch.setattr(detect.PoseDetector, "shared", staticmethod(Nobody))
    monkeypatch.setattr(detect, "iter_frames", frames)
    monkeypatch.setattr(detect, "probe", lambda v: {"height": 720, "fps": FPS, "n_frames": N})
    r = detect._Reading(camera(), np.array(BEHIND), base, FPS, N)
    settle = r._settle
    monkeypatch.setattr(r, "_settle", lambda a, b: (settle(a, b), kept.append(len(r.frames)))[0])
    r.go("video.mp4", None)
    return r, net, kept


def test_the_ball_is_followed_in_small_windows(reading):
    r, net, _ = reading
    seen = r.result()
    for f in range(62, 198):
        assert seen.read[f] and len(seen.ball[f]), f
        assert np.hypot(*(seen.ball[f][0, :2] - where(f))) < 1.5
    near = [s for s in net.asked if s == (r.near.h, r.near.w)]
    assert len(near) < 0.4 * len(net.asked)


def test_a_ball_not_seen_yet_is_looked_for_close_over_the_table(reading):
    r, net, _ = reading
    room = detect.ball_window(camera(), 1280, 720)
    assert r.near.w * r.near.h < 0.6 * room.w * room.h
    assert net.asked[:5] == [(r.near.h, r.near.w)] * 5  # nothing moves yet


def test_the_ball_is_followed_away_from_the_table(reading):
    r, seen = reading[0], reading[0].result()
    z = r.near
    away = [f for f in range(62, 198) if not (z.x0 < where(f)[0] < z.x0 + z.w and z.y0 < where(f)[1] < z.y0 + z.h)]
    assert len(away) > 5
    for f in away:
        assert len(seen.ball[f]) and np.hypot(*(seen.ball[f][0, :2] - where(f))) < 1.5, f


def test_a_lost_ball_is_looked_for_once_further_then_close(reading):
    r = reading[0]
    r.at, r.turn = {0: np.zeros(2), 100: np.zeros(2)}, {f: np.eye(3) for f in range(101)}
    tried, left, asked = set(), np.arange(1, 100), []
    while more := r._plan(left, tried):
        asked += [size for size, part in more.items() for _ in part if size not in r.sizes]
    assert asked[0] == (r.around.w, r.around.h) and set(asked[1:]) == {(r.near.w, r.near.h)}


def test_a_wait_costs_a_few_looks_and_no_reading(reading):
    seen = reading[0].result()
    assert not seen.read[:20].any() and not seen.read[-20:].any()


def test_the_frames_are_given_back(reading):
    # one frame left waiting used to hold all those after it: 4 GB in ten minutes
    _, _, kept = reading
    assert max(kept) < (detect.BEFORE_S + detect.BLOCK_S + 1.2) * FPS


def test_another_view_is_not_read(reading):
    seen = reading[0].result()
    assert not seen.read[216:234].any()
    assert not seen.shake.ok(225) and seen.shake.ok(100)


@pytest.mark.parametrize("size", [(1440, 1080), (1280, 720), (1918, 1078), (640, 360), (200, 120)])
def test_the_tiny_picture_is_the_one_opencv_gives(size):
    im = cv2.GaussianBlur(np.random.default_rng(3).integers(0, 255, (size[1], size[0], 3), np.uint8), (31, 31), 0)
    im = cv2.convertScaleAbs(im, alpha=8.0, beta=-900)
    at_once = cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA).astype(int)
    assert np.abs(detect.tiny(im) - at_once).mean() < 1.0
