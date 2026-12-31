from types import SimpleNamespace

import numpy as np
import pytest

from nitomatch.sports.table_tennis import footwork, stats


def tracks(fps):
    t = np.arange(fps + 1) / fps
    pos = np.zeros((2, len(t), 2))
    pos[1] = np.column_stack((t, t / 2))
    kpts = np.ones((2, len(t), 17, 3))
    kpts[1, :, 15, 0] = 100 * t
    bbox = np.zeros((2, len(t), 4))
    bbox[:, :, 3] = 150
    return SimpleNamespace(pos=pos, kpts=kpts, bbox=bbox)


@pytest.mark.parametrize("fps", [24, 48])
def test_one_ankle_and_swapped_ends(fps):
    point = dict(score_before={"points": [0, 0]}, t0=0, t1=1, strokes=4, server=0, winner=1, slots={"0": 1, "1": 0})
    result = stats.compute([point, dict(point, ignored=True), dict(point, strokes=2)], tracks(fps), fps)
    assert result["0"]["footwork"] == dict(n=1, moving=100, lateral_cm=90, depth_cm=45, review_s=0)
    assert result["1"]["footwork"]["moving"] == 0


def test_hidden_or_jumping():
    players = tracks(24)
    players.kpts[0, :15, 16, 2] = 0.1
    players.pos[1, 12] = 10
    for slot in (0, 1):
        assert footwork.measure(players, slot, 0, 25, 24) is None
    assert footwork.summary([]) is None


def test_time_weighting_and_review():
    samples = [([40, 30], 2, 4, 12), ([10, 50], 0, 1, 22)]
    assert footwork.summary(samples) == dict(n=2, moving=40, lateral_cm=25, depth_cm=40, review_s=22)
