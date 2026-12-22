"""A camera that turns, the outfits that tell a change of ends, and the spin of a flight."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from nitobad.detect import Detection
from nitomatch.sports.tennis import who
from nitomatch.sports.tennis.camera import Camera
from nitomatch.sports.tennis.court import Court
from nitomatch.sports.tennis.flight import simulate
from nitomatch.sports.tennis.hud import Hud
from nitomatch.sports.tennis.players import LOOK_EVERY, whole_legs
from nitomatch.sports.tennis.steady import Shake, Steady

CORNERS = [[219.9, 597.7], [1783.6, 624.6], [1149.3, 369.1], [810.1, 364.5]]


def _scene(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((540, 960, 3), 90, np.uint8)
    for _ in range(260):
        x, y = rng.integers(0, 940), rng.integers(0, 520)
        cv2.rectangle(img, (int(x), int(y)), (int(x + rng.integers(6, 30)), int(y + rng.integers(6, 30))),
                      tuple(int(c) for c in rng.integers(0, 255, 3)), -1)  # fmt: skip
    return cv2.GaussianBlur(img, (3, 3), 0)


def test_a_turned_camera_is_followed():
    ref = _scene()
    st = Steady(ref)
    M = np.array([[1.0, 0.004, 14.0], [-0.004, 1.0, -9.0], [0, 0, 1]])
    H = st.find(cv2.warpPerspective(ref, M, (960, 540), borderMode=cv2.BORDER_REPLICATE))
    p = np.array([[200.0, 300.0], [700.0, 100.0]])
    want = (np.c_[p, np.ones(2)] @ M.T)[:, :2]
    assert Shake(np.array([H])).to_frame(0, p) == pytest.approx(want, abs=0.7)


def test_another_view_is_not_the_court():
    assert Steady(_scene(0)).find(_scene(5)) is None
    shake = Shake(np.array([np.eye(3), np.full((3, 3), np.nan), np.eye(3)]))
    assert [shake.ok(i) for i in range(3)] == [True, False, True]
    assert shake.cuts() == [2]


def test_the_video_is_drawn_where_the_camera_shows_it():
    n = 10
    match = {
        "court": {"corners": CORNERS}, "video": {"step": 1}, "points": [], "names": ["A", "B"], "mode": "singles",
    }  # fmt: skip
    tracks = {
        "ball_xy": np.full((n, 2), 400.0), "ball_seen": np.ones(n, bool), "bbox": np.full((2, n, 4), np.nan),
    }  # fmt: skip
    move = np.array([[1.0, 0, 120], [0, 1, 0], [0, 0, 1]])
    img = Hud(match, tracks, {}, 1920, 1080, 30.0, Shake(np.repeat(move[None], n, axis=0))).draw(
        np.zeros((1080, 1920, 3), np.uint8), 5
    )
    assert img[380:420, 500:540].any() and not img[380:420, 380:420].any()


def _players(shirts_near, shirts_far, per=6):
    n = len(shirts_near) * per
    looks = np.full((2, n, 12), 0.01)
    rng = np.random.default_rng(0)
    for i, (a, b) in enumerate(zip(shirts_near, shirts_far)):
        looks[0, i * per : (i + 1) * per, a] = 1.0
        looks[1, i * per : (i + 1) * per, b] = 1.0
    looks += rng.uniform(0, 0.02, looks.shape)
    spans = [(i * per * LOOK_EVERY, ((i + 1) * per - 1) * LOOK_EVERY) for i in range(len(shirts_near))]
    return SimpleNamespace(looks=looks, side=np.array([0, 1])), spans


def test_the_outfits_tell_when_the_players_changed_ends():
    pl, spans = _players([1, 1, 1, 7, 7, 7, 1], [7, 7, 7, 1, 1, 1, 7])
    got = who.swapped(pl, spans)
    assert [g[0] for g in got] == [False, False, False, True, True, True, False]
    assert min(g[1] for g in got) > 0.8


def test_the_same_ends_all_along_say_nothing():
    pl, spans = _players([1] * 6, [7] * 6)
    assert who.swapped(pl, spans) == [None] * 6


def test_topspin_dives():
    p0, v0 = np.array([5.0, 0.0, 1.0]), np.array([0.0, 28.0, 4.5])
    flat = simulate(p0, v0, 60, 30.0)[1][0]
    top = simulate(p0, v0, 60, 30.0, lift=-0.006)[1][0]
    slice_ = simulate(p0, v0, 60, 30.0, lift=0.006)[1][0]
    assert top < flat < slice_


def test_the_camera_stands_behind_the_near_end():
    cam = Camera.from_focal(Court(np.array(CORNERS)), 1920, 1080, 1000.0)
    assert cam.center[1] < 0 and cam.center[2] > 0


def _behind_the_net(knees_y: float) -> Detection:
    """A player volleying, the box stopped at the net's tape (y = 366), as RF-DETR gives it."""
    k = np.zeros((17, 3), np.float32)
    k[13:15] = [[968, knees_y, 0.8], [957, knees_y, 0.9]]
    k[15:17] = [[967, knees_y + 6, 0.1], [957, knees_y + 6.5, 0.1]]
    return Detection(np.array([954.0, 321.0, 978.0, 366.0]), 0.5, k, np.array([966.0, 366.0]))


def test_legs_behind_the_net_are_part_of_the_player():
    court = Court(np.array([[196.0, 678.0], [1756.0, 700.0], [1225.0, 366.0], [660.0, 366.0]]))
    d = _behind_the_net(377.0)
    whole_legs(d, court)
    assert d.bbox[3] == pytest.approx(385.75) and d.foot_img == pytest.approx([962.0, 384.4])
    seen = _behind_the_net(350.0)  # the knees well inside the box: it is whole
    whole_legs(seen, court)
    assert seen.bbox[3] == 366.0 and seen.foot_img[1] == 366.0
    beside = _behind_the_net(377.0)  # somebody sitting by the net post
    beside.kpts[13:17, 0] -= 700
    whole_legs(beside, court)
    assert beside.bbox[3] == 366.0
