"""The ball's path cut into arcs: a flight seen imprecisely stays in few pieces, and a bounce is still found."""

import numpy as np
import pytest

from nitomatch.sports.table_tennis import arcs
from nitomatch.sports.table_tennis.ball import Track

FPS = 30.0
LEAP = 200.0  # pixels a frame
N = 18
BOUNCE = 9


def _inside(noise, seed, bounce):
    """The breaks inside a path of N frames seen `noise` pixels from where it is."""
    t = np.arange(float(N))
    y = 300 - 9 * t + 0.45 * t * t
    if bounce:
        fallen = 0.3 * (BOUNCE + 4) ** 2
        y = 300 + np.where(t < BOUNCE, 0.3 * (t + 4) ** 2, fallen - 8 * (t - BOUNCE) + 0.3 * (t - BOUNCE) ** 2)
    xy = np.c_[400 + 11 * t, y] + np.random.default_rng(seed).normal(0, noise, (N, 2))
    track = Track(xy=xy, seen=np.ones(N, bool), score=np.full(N, 0.9))
    return arcs.breaks(track, FPS, LEAP)[0][1:-1]


def test_a_flight_seen_imprecisely_is_not_cut_to_pieces():
    assert np.mean([len(_inside(2.0, seed, bounce=False)) for seed in range(40)]) < 1.5


@pytest.mark.parametrize("noise", [0.5, 1.0, 2.0])
def test_a_bounce_is_found(noise):
    found = [any(abs(b.f - BOUNCE) <= 1.5 for b in _inside(noise, seed, bounce=True)) for seed in range(40)]
    assert np.mean(found) >= 0.95
