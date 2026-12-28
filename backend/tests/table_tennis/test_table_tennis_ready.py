"""Short rallies during which both players stand straight are left out: the ball was only given back to the server."""

from types import SimpleNamespace

import numpy as np
import pytest
from table_tennis_rally import FPS, camera

from nitomatch.sports.table_tennis import ready
from nitomatch.sports.table_tennis.players import Players
from nitomatch.sports.table_tennis.table import FLOOR_Z, LENGTH, WIDTH

LONG = [(4.0 * k + 2, 4) for k in range(ready.MANY)]  # (seconds, strokes)
SHORT = 86.0
SECONDS = 90


@pytest.fixture(scope="module")
def cam():
    return camera()


def _rally(t, strokes, score=9.0):
    return SimpleNamespace(f0=int(t * FPS), strokes=[None] * strokes, score=score)


def _players(cam, bent, hidden=()):
    """Two players of different heights, bent (0.8 of their height) at the moments `bent[end]`, straight otherwise."""
    n = int(SECONDS * FPS)
    pos = np.zeros((2, n, 2), np.float32)
    kpts = np.zeros((2, n, 17, 3), np.float32)
    for end, (y, tall) in enumerate([(-0.8, 1.5), (LENGTH + 0.8, 1.2)]):
        pos[end] = (WIDTH / 2, y)
        high = np.full(n, tall)
        for t in bent[end]:
            high[int((t - 1) * FPS) : int((t + 2) * FPS)] *= 0.8
        feet, up = np.tile([WIDTH / 2, y, FLOOR_Z], (n, 1)), np.zeros((n, 3))
        up[:, 2] = high
        kpts[end, :, ready.ANKLES, :2] = cam.project(feet)
        kpts[end, :, ready.SHOULDERS, :2] = cam.project(feet + up)
        kpts[end, :, :, 2] = 0.0 if end in hidden else 0.9
    return Players(pos, np.zeros((2, n, 4), np.float32), kpts, np.ones((2, n), bool), np.array([0, 1]))


def _kept(cam, bent, short=1, long=LONG, hidden=(), score=9.0):
    rallies = [_rally(t, k) for t, k in long] + [_rally(SHORT, short, score)]
    return rallies[-1] in ready.played(rallies, _players(cam, bent, hidden), cam, FPS)


PLAY = [t for t, _ in LONG]


def test_the_ball_given_back_between_two_points_is_no_rally(cam):
    assert not _kept(cam, (PLAY, PLAY))


def test_a_short_rally_that_is_played_is_kept(cam):
    assert _kept(cam, ([*PLAY, SHORT], [*PLAY, SHORT]))


@pytest.mark.parametrize("bent", [([], [*PLAY, SHORT]), ([*PLAY, SHORT], [])])
def test_a_player_who_never_bends_is_compared_with_their_own_play(cam, bent):
    assert _kept(cam, bent)


def test_a_long_rally_is_never_left_out(cam):
    assert _kept(cam, (PLAY, PLAY), short=ready.LONG)


def test_players_who_never_bend_lose_nothing(cam):
    assert _kept(cam, ([], []))


def test_too_few_long_rallies_say_nothing(cam):
    assert _kept(cam, (PLAY, PLAY), long=LONG[: ready.ENOUGH - 1])
    assert not _kept(cam, (PLAY, PLAY), long=LONG[: ready.ENOUGH])


@pytest.mark.parametrize("hidden", [(0, 1), (0,)])
def test_players_not_seen_say_nothing(cam, hidden):
    assert _kept(cam, (PLAY, PLAY), hidden=hidden)


def test_a_rally_hardly_seen_counts_when_its_players_are_ready(cam):
    ready_to_play = ([*PLAY, SHORT], [*PLAY, SHORT])
    doubt = ready.SURE_SCORE - 0.1
    assert _kept(cam, ready_to_play, score=doubt)
    assert not _kept(cam, (PLAY, PLAY), score=doubt)
    assert not _kept(cam, ready_to_play, score=doubt, hidden=(0,))
    assert not _kept(cam, ready_to_play, score=doubt, long=LONG[: ready.MANY - 1])


def test_a_single_stroke_hardly_seen_may_be_the_server_bouncing_the_ball(cam):
    ready_to_play = ([*PLAY, SHORT], [*PLAY, SHORT])
    doubt = ready.ALONE_SCORE - 0.1
    assert not _kept(cam, ready_to_play, short=1, score=doubt)
    assert _kept(cam, ready_to_play, short=2, score=doubt)


def test_no_rally_at_all(cam):
    assert ready.played([], _players(cam, ([], [])), cam, FPS) == []
