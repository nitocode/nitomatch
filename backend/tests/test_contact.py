"""What a contact is (EventAnalyzer._contact_strength): free flight scores about 0 g, however
sharp the top of a lob looks on the image; a racket or the floor score several g."""

from types import SimpleNamespace

import numpy as np

from nitobad.events import CONTACT_G, EventAnalyzer
from nitobad.trajectory import simulate

FPS = 60.0
PX_PER_M = 60.0  # the scale assumed when no player is near (1080p)


def side_view(path: np.ndarray) -> np.ndarray:
    """A flight seen from the side: x to the right, height up."""
    return np.stack([400 + PX_PER_M * path[:, 0], 900 - PX_PER_M * path[:, 2]], axis=1)


def analyzer(xy: np.ndarray) -> EventAnalyzer:
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.a = SimpleNamespace(players=[], height=1080)
    ev.fps, ev.n, ev.k = FPS, len(xy), 6
    ev.xy, ev.vis = xy, np.ones(len(xy), bool)
    return ev


def strengths(ev: EventAnalyzer) -> np.ndarray:
    return np.array([ev._contact_strength(f) or 0.0 for f in range(ev.n)])


def test_top_of_a_steep_lob_is_free_flight():
    lob = simulate(np.array([0.0, 0.0, 0.5]), np.array([1.5, 0.0, 14.0]), 110, FPS)[0]
    xy = side_view(lob)
    top = int(np.argmin(xy[:, 1]))
    assert 10 < top < 100  # the lob does turn around on the image
    assert strengths(analyzer(xy)).max() < 0.5 * CONTACT_G


def test_fast_shot_slowing_down_in_the_air_is_free_flight():
    smash = simulate(np.array([0.0, 0.0, 2.7]), np.array([60.0, 0.0, -9.0]), 20, FPS)[0]
    assert strengths(analyzer(side_view(smash))).max() < CONTACT_G


def test_racket_and_floor_are_contacts():
    lob = simulate(np.array([0.0, 0.0, 0.5]), np.array([3.0, 0.0, 12.0]), 60, FPS)[0]
    # hit back down from where the lob is after one second
    smash = simulate(lob[-1], np.array([-40.0, 0.0, -8.0]), 12, FPS)[0]
    # then the floor: it keeps a third of its speed and slides on
    slide = lob[-1] * 0 + smash[-1] + np.outer(np.arange(1, 25), np.array([-0.05, 0.0, 0.0]))
    xy = side_view(np.vstack([lob, smash[1:], slide]))
    st = strengths(analyzer(xy))
    hit, floor = len(lob) - 1, len(lob) + len(smash) - 2
    assert st[hit - 2 : hit + 3].max() >= CONTACT_G
    assert st[floor - 2 : floor + 3].max() >= CONTACT_G
    assert st[10:40].max() < 0.5 * CONTACT_G  # the lob in between
