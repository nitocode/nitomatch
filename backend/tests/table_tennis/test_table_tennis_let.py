"""A serve that touched the net, or a ball nobody wanted to play, may be played again: the rally is said to be a let,
maybe."""

import numpy as np
import pytest
from table_tennis_rally import FPS, camera

from nitomatch.sports.table_tennis import let
from nitomatch.sports.table_tennis.ball import Track
from nitomatch.sports.table_tennis.reading import BOUNCE, HIT, SERVE, SERVED, Event, Eye
from nitomatch.sports.table_tennis.table import LENGTH, NET_Y

ACE = [(0.0, SERVE, 0), (0.1, SERVED, 0), (0.5, BOUNCE, 1)]
RETURNED = [*ACE, (0.7, HIT, 1), (1.1, BOUNCE, 0)]
Y = {(SERVE, 0): -0.2, (SERVED, 0): 0.5, (BOUNCE, 1): 2.1, (HIT, 1): LENGTH + 0.2, (BOUNCE, 0): 0.6, (HIT, 0): -0.3}


class Players:
    """Those of going.py: how much each player moves and how high they stand."""

    def __init__(self, moved=(1.0, 1.0), stature=(1.0, 1.0)):
        self.moved, self.stature = moved, stature

    def during(self, end, a, b):
        return self.moved[end], self.stature[end]


@pytest.fixture(scope="module")
def eye():
    return Eye(camera())


def events(what):
    return [Event(t * FPS, k, end, np.array([0.7, Y[k, end], 0.02]), np.zeros(2)) for t, k, end in what]


def nothing(n=200):
    return Track(np.full((n, 2), np.nan), np.zeros(n, bool), np.zeros(n))


def suspected(what, eye, **how):
    return let.suspected(events(what), nothing(), 0, Players(**how), eye, FPS)


def test_a_point_played_by_both_is_not_doubted(eye):
    assert not suspected(ACE, eye) and not suspected(RETURNED, eye)
    nan = float("nan")
    assert not suspected(RETURNED, eye, moved=(nan, nan), stature=(nan, nan))


def test_a_server_who_leaves_a_good_return_heard_a_let(eye):
    assert suspected(RETURNED, eye, moved=(0.4, 1.0))
    assert not suspected(ACE, eye, moved=(0.4, 1.0))  # nothing came back: the point is over
    longer = [*RETURNED, (1.3, HIT, 0), (1.7, BOUNCE, 1), (1.9, HIT, 1), (2.3, BOUNCE, 0), (2.5, HIT, 0)]
    assert not suspected(longer, eye, moved=(0.4, 1.0))  # nobody plays that long after a let


def test_a_receiver_who_stands_straight_was_not_ready(eye):
    assert suspected(ACE, eye, stature=(1.0, 1.2))
    assert not suspected(ACE, eye, stature=(1.2, 1.0))  # a server may
    assert not suspected(RETURNED, eye, stature=(1.0, 1.2))  # they played it


def test_a_serve_that_failed_is_a_point(eye):
    assert not suspected(ACE[:2], eye, moved=(0.1, 0.1), stature=(1.3, 1.3))


def serve(eye, slowed: float, noise: float = 0.0, up: float = 1.2):
    """The two bounces of a serve and the ball's track between them; the net takes `slowed` m/s from it,
    and lifts it `up` times as fast."""
    a, b = events(ACE)[1:]
    a.p, b.p = np.array([0.6, 0.5, 0.02]), np.array([0.9, 2.1, 0.02])
    f = np.arange(200)
    T = (b.f - a.f) / FPS
    t = np.clip((f - a.f) / FPS, 0, T)
    p = a.p + (b.p - a.p) * (t / T)[:, None]
    p[:, 2] += 0.5 * 9.8 * t * (T - t)
    late = np.maximum(t - (NET_Y - a.p[1]) / (b.p[1] - a.p[1]) * T, 0)
    p[:, 1] -= slowed * late
    p[:, 2] += up * slowed * late
    xy = eye.project(p) + np.random.default_rng(1).normal(0, noise, (200, 2))
    return a, b, Track(xy, (f > a.f) & (f < b.f), np.ones(200))


def test_a_touch_of_the_net_breaks_the_path(eye):
    assert not let.touched(*serve(eye, 0.0), 0, eye, FPS)
    assert not any(let.touched(*serve(eye, 0.0, noise), 0, eye, FPS) for noise in (0.5, 1.0, 1.5))
    assert let.touched(*serve(eye, 2.0, 0.5), 0, eye, FPS)
    assert not let.touched(*serve(eye, 9.0), 0, eye, FPS)  # no ball does that: the track took something else for it
    # from behind the table, a ball that is only slowed hardly leaves its path in the picture
    assert not let.touched(*serve(eye, 1.0, 0.5, up=0.0), 0, eye, FPS)
    a, b, tr = serve(eye, 2.0)
    tr.seen[int(a.f) + 6 :] = False
    assert not let.touched(a, b, tr, 0, eye, FPS)
