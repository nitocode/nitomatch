"""Who the players are, among the people of the picture."""

import numpy as np
import pytest
from table_tennis_rally import camera

from nitobad.detect import Detection
from nitomatch.sports.table_tennis import players
from nitomatch.sports.table_tennis.table import FLOOR_Z, LENGTH

SPS = 10.0


def somebody(cam, x, y, conf):
    """A person of 1.75 m standing there, as the detector gives them."""
    foot, head = cam.project(np.array([[x, y, FLOOR_Z], [x, y, FLOOR_Z + 1.75]]))
    half = 0.2 * (foot[1] - head[1])
    kpts = np.zeros((17, 3), np.float32)
    kpts[:, :2], kpts[:, 2] = foot, 0.9
    return Detection(np.array([foot[0] - half, head[1], foot[0] + half, foot[1]]), conf, kpts, foot)


@pytest.fixture(scope="module")
def cam():
    return camera()


def followed(cam, places, seconds=40):
    """`places`: per person, (t → (x, y) or None, confidence)."""
    t = np.arange(int(seconds * SPS)) / SPS
    people = [[somebody(cam, *at(s), conf) for at, conf in places if at(s) is not None] for s in t]
    return players.follow(people, np.arange(len(t)), len(t), cam, SPS)


def far_player(s):
    return 0.7 + 0.8 * np.sin(s), LENGTH + 0.8


def test_a_player_who_hardly_moves_at_first_is_not_taken_for_the_public(cam):
    """The first exchanges are short pushes: somebody who passes at the side of the picture is not the player."""

    def player(s):
        return (0.7, -0.9) if s < 13 else (0.7 + 0.9 * np.sin(s), -0.9)

    def passer_by(s):
        return (2.9 + 0.3 * np.sin(2 * s), -0.8) if s < 4 else None

    got = followed(cam, [(player, 0.9), (passer_by, 0.85), (far_player, 0.9)])
    assert np.nanmax(got.pos[got.slots(0)[0], :, 0]) < 2.0
    assert got.pos[got.slots(0)[0], 5] == pytest.approx([0.7, -0.9], abs=0.1)
    assert got.pos[got.slots(1)[0], 5, 1] == pytest.approx(LENGTH + 0.8, abs=0.1)


def test_somebody_who_sits_there_all_along_is_not_a_player(cam):
    def player(s):
        return 0.7 + 0.9 * np.sin(s), -1.0

    def public(s):
        return 2.6, -0.6

    got = followed(cam, [(player, 0.6), (public, 0.95), (far_player, 0.9)])
    assert np.nanmax(got.pos[got.slots(0)[0], :, 0]) < 2.0
