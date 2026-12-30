"""The racket hand and the side of a shot: which is a forehand and which is a backhand, at both ends and for both
hands."""

from types import SimpleNamespace

import numpy as np
import pytest

from nitomatch.sports.tennis import racket, shots
from nitomatch.sports.tennis.racket import Seen
from nitomatch.sports.tennis.shots import Gesture


def swing(side: float, hand: str = "right", both: bool = False, rackets: bool = True, hold: float | None = None):
    """A ball met `side` body heights to the player's right, with the racket in `hand` (or in both)."""
    dt = np.arange(-10, 4) / 30.0
    wrist = np.c_[np.full(len(dt), side * 0.7), np.full(len(dt), 0.1)]
    other = wrist + [0.05, 0.0] if both else np.c_[np.full(len(dt), -0.1 if side > 0 else 0.1), np.zeros(len(dt))]
    right, left = (wrist, other) if hand == "right" else (other, wrist)
    if hold is None:
        hold = 0.0 if both else (0.3 if hand == "right" else -0.3)
    seen = [Seen(d, side, hold, 0.7) for d in racket.AT_S] if rackets else []
    return Gesture(side, left, right, dt, np.linalg.norm(left - right, axis=1), seen)


def hit(g, side=0, serve=False, slot=0):
    return SimpleNamespace(
        gesture=g, side=side, serve=serve, slot=slot, kind="", detail={}, flight=None, bounced=True,
        p=np.array([5.0, 0.0, 1.0]), pos=np.array([5.0, -1.0]), end=0,
    )  # fmt: skip


@pytest.mark.parametrize("rackets", [True, False])
@pytest.mark.parametrize(
    "side, hand, stroke",
    [(0.4, "right", "forehand"), (-0.4, "right", "backhand"), (0.4, "left", "backhand"), (-0.4, "left", "forehand")],
)
def test_the_stroke_depends_on_the_hand(side, hand, stroke, rackets):
    h = hit(swing(side, hand, rackets=rackets))
    shots.classify(SimpleNamespace(hits=[h]), None, {0: hand}, 30.0)
    assert h.kind == stroke


def test_a_side_not_seen_is_not_guessed():
    h = hit(None)
    shots.classify(SimpleNamespace(hits=[h]), None, {0: "right"}, 30.0)
    assert h.kind == "groundstroke"


def test_each_player_s_hand_is_read_from_their_shots():
    hits = [hit(swing(s, "right"), side=0) for s in (0.4, -0.4, 0.3)] + [
        hit(swing(s, "left"), side=1) for s in (0.4, -0.4, -0.3)
    ]
    got = shots.racket_hands(hits)
    assert got[0][0] == "right" and got[1][0] == "left"


def test_a_two_handed_shot_is_met_opposite_the_racket_hand():
    # both hands on the racket: no hand holds it alone, but a shot met on the right that way is a left-hander's
    assert shots.racket_hands([hit(swing(0.4, both=True)) for _ in range(4)])[0][0] == "left"
    assert shots.racket_hands([hit(swing(-0.4, both=True)) for _ in range(4)])[0][0] == "right"


def test_shots_that_say_nothing_give_no_hand():
    assert shots.racket_hands([hit(None), hit(swing(0.4, rackets=False))]) == {}


def test_a_gesture_is_read_from_the_player_s_own_side():
    n = 21
    kpts = np.full((2, n, 17, 3), 0.9, np.float32)
    kpts[:, :, :, 0], kpts[:, :, :, 1] = 500, 500
    kpts[:, :, 10, 0] = 560  # the right wrist, towards the picture's right
    players = SimpleNamespace(kpts=kpts, bbox=np.tile(np.array([450.0, 400, 550, 600]), (2, n, 1)))
    near = shots.gesture(players, 0, 10, np.array([570.0, 500.0]), 0, 30.0)
    far = shots.gesture(players, 1, 10, np.array([570.0, 500.0]), 1, 30.0)
    assert near.ball > 0 and near.right[0, 0] > 0  # back to the camera: the picture's right is theirs
    assert far.ball < 0 and far.right[0, 0] < 0  # facing it: the other way round


def test_a_chair_is_not_a_racket():
    chair = (np.array([100.0, 100, 140, 180]), 200.0)
    moving = [(np.array([300.0 + 40 * i, 200, 340 + 40 * i, 260]), 200.0) for i in range(3)]
    assert racket._still([chair] * 6 + moving) == [True] * 6 + [False] * 3


def test_the_racket_held_is_the_one_a_wrist_touches():
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[:, :2] = (500, 400)
    k[9, :2], k[10, :2] = (470, 420), (560, 420)
    boxes = np.array([[565.0, 380, 610, 430], [900, 380, 950, 430]])
    got = racket.held(boxes, np.array([0.5, 0.9]), k, 200.0, 1.0)
    assert got.conf == 0.5 and got.out > 0 and got.hold > 0
    assert racket.held(boxes, np.array([0.5, 0.9]), k, 200.0, -1.0).out < 0
