"""How a point ends, and the ball the network does not see: the net, the balls that land beside the table, the next
table's ball, the streak of a smash."""

import cv2
import numpy as np
import pytest
from table_tennis_rally import FPS, SIZE, STROKES, camera, film, fly, read

from nitomatch.sports.table_tennis import ball, events, streaks
from nitomatch.sports.table_tennis.table import BALL_R, LENGTH, NET_Y, WIDTH


@pytest.fixture(scope="module")
def cam():
    return camera()


def add(cands, cam, path, t):
    """The ball also seen along `path`, one place a frame, from `t` seconds on; what was seen after is forgotten."""
    f = int(round(t * FPS))
    out = [*cands[:f]]
    for q in path:
        out.append(np.array([[*cam.project(np.asarray(q, float)[None])[0], 0.9]], np.float32))
    return out + [np.zeros((0, 3), np.float32)] * 40


def longer(players, n):
    """The same players, standing where they are for `n` frames."""
    for name in ("pos", "bbox", "kpts", "seen"):
        x = getattr(players, name)
        if x.shape[1] < n:
            setattr(players, name, np.concatenate([x, np.repeat(x[:, -1:], n - x.shape[1], axis=1)], axis=1))
    return players


HIT = (0.95, LENGTH + 1.0, 0.3)  # where end 1 gives the last ball back


def end_with(cam, legs):
    """The usual rally, the ball given back by end 1 and then flying through `legs`: (place, seconds)."""
    cands, players, times = film(cam, after=HIT)
    p, t, path = np.array(HIT), times[-1][0] + 0.3, []
    start = t
    for q, T in legs:
        path += list(fly(p, q, T, max(2, int(round(T * FPS)) + 1))[1:])
        p, t = np.array(q), t + T
    cands = add(cands, cam, path, start + 1 / FPS)
    return read(cam, cands, longer(players, len(cands)))[-1]


def test_a_ball_given_back_into_the_net_is_lost(cam):
    rolls = [((0.68, NET_Y + 0.12 + 0.02 * k, BALL_R), 0.04) for k in range(1, 11)]
    r = end_with(cam, [((0.7, NET_Y + 0.02, 0.07), 0.2), ((0.68, NET_Y + 0.12, BALL_R), 0.12), *rolls])
    assert (r.winner, r.how) == (0, "net")


def test_a_ball_given_back_past_the_table_is_lost(cam):
    r = end_with(cam, [((0.5, -1.6, 0.1), 0.5)])
    assert (r.winner, r.how) == (0, "out")


def test_a_ball_given_back_on_the_table_and_left_alone_wins(cam):
    r = end_with(cam, [((0.5, 0.5, BALL_R), 0.32), ((0.3, -1.4, 0.0), 0.4)])
    assert (r.winner, r.how) == (1, "winner")


def test_two_points_in_a_row_are_two_rallies(cam):
    cands, players, _ = film(cam, after=(0.95, LENGTH + 1.6, 0.25))
    n = len(cands) + 100
    pause = [np.zeros((0, 3), np.float32)] * 100
    players = longer(players, n)
    for name in ("pos", "bbox", "kpts", "seen"):
        setattr(players, name, np.concatenate([getattr(players, name)] * 2, axis=1))
    got = read(cam, [*cands, *pause, *cands, *pause], players)
    assert [(r.server, len(r.strokes)) for r in got] == [(0, len(STROKES))] * 2
    assert got[1].f0 - got[0].f0 == pytest.approx(n, abs=2)


def test_the_next_tables_ball_is_learnt_and_left_out(cam):
    """A ball on the left, as seen from here, goes back and forth all the time, brighter than ours."""
    cands, players, _ = film(cam, after=(0.95, LENGTH + 1.6, 0.25))
    n, x = 3 * len(cands), -1.1
    around = [(x, -0.2, 0.3), (x, 2.0, BALL_R), (x, 3.0, 0.3), (x, 0.8, BALL_R)]  # struck, bounce, struck, bounce
    other = []
    while len(other) < n:
        for k, T in enumerate((0.4, 0.2, 0.4, 0.2)):
            other += list(fly(around[k], around[(k + 1) % 4], T, int(T * FPS) + 1)[:-1])
    both = [np.zeros((0, 3), np.float32)] * len(cands) + [*cands] + [np.zeros((0, 3), np.float32)] * len(cands)
    for f in range(n):
        xy = cam.project(other[f][None])[0]
        if 0 < xy[0] < SIZE[0] and 0 < xy[1] < SIZE[1]:
            both[f] = np.concatenate([both[f], np.array([[*xy, 0.98]], np.float32)])
    assert sum(len(c) for c in both) > n
    reach = events.reach_px(cam, FPS)
    near = events.ours(both, cam)
    stretches = [events.Stretch(0, n, ball.link(both, FPS, reach, near, events.limits(cam, FPS)))]
    zone = events.elsewhere(stretches, cam, SIZE, FPS, reach)

    def at(p):
        x, y = cam.project(np.array([p]))[0] // events.CELL
        return zone[int(y), int(x)]

    assert at((WIDTH / 2, NET_Y, 0.1)) > 0.8
    assert min(at(other[f]) for f in range(5, 20)) < 0.6


def test_a_streak_over_the_table_is_a_ball_an_arm_is_not(cam):
    look = streaks.Streaks(cam, *SIZE)
    x0, y0, w, h = look.window
    table = np.full((h, w, 3), (120, 60, 30), np.uint8)
    a, b = (cam.project(np.array([q]))[0] - (x0, y0) for q in ((0.6, 1.2, 0.1), (0.62, 0.95, 0.1)))
    now, arm = table.copy(), table.copy()
    cv2.line(now, tuple(a.astype(int)), tuple(b.astype(int)), (150, 190, 235), 4)
    got = look.find(table, now, table)
    assert len(got) == 1 and got[0, 2] > 0.4
    assert np.hypot(*(got[0, :2] - (x0, y0) - (a + b) / 2)) < 4
    cv2.line(arm, tuple(a.astype(int)), (int(a[0]) + 5, h - 1), (150, 190, 235), 40)
    assert len(look.find(table, arm, table)) == 0
    # the same ball seen by both is one candidate, worth the better of the two
    seen = np.array([[got[0, 0] + 2, got[0, 1], 0.15], [5.0, 5.0, 0.9]], np.float32)
    both = streaks.merge(seen, got, 5)
    assert len(both) == 2 and both[1, 2] == got[0, 2]
