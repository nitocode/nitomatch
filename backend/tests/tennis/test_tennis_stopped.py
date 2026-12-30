"""A ball that dies at the foot of the net ends the point, whatever the players do next."""

import numpy as np
import pytest

from nitomatch.sports.tennis import events
from nitomatch.sports.tennis.camera import Camera
from nitomatch.sports.tennis.court import LENGTH, NET_Y, Court
from nitomatch.sports.tennis.events import Hit, Rally
from nitomatch.sports.tennis.flight import FlightFitter
from nitomatch.sports.tennis.players import Players
from nitomatch.sports.tennis.stopped import NetFoot
from nitomatch.sports.tennis.touch import Signs, Touch

SPS = 30.0
N = 300
LOW = [[219.9, 797.7], [1783.6, 797.7], [1215.0, 469.1], [780.0, 469.1]]
HIGH = [[393.1, 796.7], [1505.0, 808.4], [1229.6, 280.4], [671.7, 276.1]]  # television


def _camera(corners):
    court = Court(np.array(corners))
    return court, Camera.from_focal(court, 1920, 1080, 1000.0 if corners is LOW else 2263.0)


def _ball(cam, t0: float, start, meets, after) -> list[np.ndarray]:
    """A ball hit at t0 from `start`, at `meets` 0.5 s later, then `after(seconds)`; one sight in three is missed."""
    cands = [np.zeros((0, 3)) for _ in range(N)]
    start, meets = np.array(start, float), np.array(meets, float)
    for f in range(int(t0 * SPS), N):
        t = f / SPS - t0
        if f % 3 == 0 or t > 3.5:
            continue
        p = start + (meets - start) * t / 0.5 if t < 0.5 else np.array(after(t - 0.5), float)
        cands[f] = np.r_[cam.project(p[None])[0], 0.9][None]
    return cands


def _bounces(t: float, first: float) -> float:
    """Height of a ball let fall from `first` metres, each bounce at half the height."""
    top, falling = first, True
    while top > 0.02:
        half = (2 * top / 9.81) ** 0.5
        if falling:
            if t < half:
                return top - 4.905 * t * t
            t, top, falling = t - half, top / 2, False
            continue
        if t < 2 * half:
            return top - 4.905 * (t - half) ** 2
        t, top = t - 2 * half, top / 2
    return 0.03


def _in_the_net(cam, end: int, t0: float = 3.0) -> list[np.ndarray]:
    away = -1.0 if end == 0 else 1.0
    start = (5.5, 0.0, 1.0) if end == 0 else (5.5, LENGTH, 1.0)
    net = (4.5, NET_Y + 0.1 * away, 0.7)
    return _ball(cam, t0, start, net, lambda t: (4.5 - 0.1 * t, net[1] + away * min(0.6 * t, 2.0), _bounces(t, 0.7)))


@pytest.mark.parametrize("corners", [LOW, HIGH])
@pytest.mark.parametrize("end", [0, 1])
def test_a_ball_in_the_net_stays_at_its_foot(corners, end):
    _, cam = _camera(corners)
    got = NetFoot(_in_the_net(cam, end), cam, SPS).after(int(3.0 * SPS), end)
    assert got is not None and 3.2 < got / SPS < 4.0


@pytest.mark.parametrize("corners", [LOW, HIGH])
def test_a_ball_over_the_net_or_a_drop_shot_does_not(corners):
    _, cam = _camera(corners)
    deep = _ball(cam, 3.0, (5.5, 0, 1), (4.5, NET_Y, 1.5), lambda t: (4.5, NET_Y + 16 * t, max(0.1, 1.5 - 1.5 * t)))
    assert NetFoot(deep, cam, SPS).after(90, 0) is None
    # just over the net: it bounces up and goes on, away from the hitter
    drop = _ball(cam, 3.0, (5.5, 6, 1), (4.5, NET_Y, 1.3), lambda t: (4.5, NET_Y + 2.5 * t, _bounces(t, 1.6)))
    assert NetFoot(drop, cam, SPS).after(90, 0) is None


def test_a_ball_lying_there_before_the_shot_says_nothing():
    _, cam = _camera(LOW)
    lying = np.r_[cam.project(np.array([[4.5, NET_Y - 0.3, 0.03]]))[0], 0.9][None]
    assert NetFoot([lying] * N, cam, SPS).after(200, 0) is None
    assert NetFoot([], cam, SPS).after(10, 0) is None  # no ball seen at all


def _rally(*hits: tuple[float, int]) -> Rally:
    at = {0: np.array([5.5, -0.6]), 1: np.array([5.5, LENGTH + 0.6])}
    got = [Hit(int(t * SPS), e, e, at[e], np.zeros(2), 2.0, p=np.r_[at[e], 1.0]) for t, e in hits]
    return Rally(got, got[-1].f + 20)


def test_arms_up_after_a_ball_in_the_net_are_not_a_shot():
    court, cam = _camera(HIGH)
    cands = _in_the_net(cam, 1)
    signs = Signs(None, None, None, cands, cam, SPS, net=NetFoot(cands, cam, SPS))
    r = _rally((2.0, 0), (3.0, 1), (3.9, 0))  # the winner's arms go up 0.9 s after the last shot
    events.stop_at_net([r], signs)
    events.judge(r, court, cam, signs)
    assert [h.end for h in r.hits] == [0, 1] and r.stopped
    assert r.outcome == "net" and r.end_won == 0 and r.sure > 0.9


def test_only_the_shot_the_ball_stopped_after_is_the_last():
    _, cam = _camera(LOW)
    cands = _in_the_net(cam, 1)
    signs = Signs(None, None, None, cands, cam, SPS, net=NetFoot(cands, cam, SPS))
    r = _rally((1.0, 1), (2.0, 0), (3.0, 1))
    events.stop_at_net([r], signs)
    assert len(r.hits) == 3 and r.stopped
    # the film cut between the shot and the ball at the net: another point's
    r, signs.cuts = _rally((1.0, 1), (2.0, 0), (3.0, 1)), np.array([int(3.1 * SPS)])
    events.stop_at_net([r], signs)
    assert not r.stopped


def test_a_ball_at_the_net_tells_the_missed_shot_nobody_read(monkeypatch):
    court, cam = _camera(HIGH)
    cands = _in_the_net(cam, 1)
    pos = np.full((2, N, 2), np.nan)
    pos[0], pos[1] = (5.5, -0.6), (5.5, LENGTH + 0.6)
    players = Players(
        pos, pos, np.zeros((2, N, 4)), np.zeros((2, N, 17, 3)), np.ones((2, N), bool), np.array([0, 1]), 0
    )
    signs = Signs(players, None, None, cands, cam, SPS, net=NetFoot(cands, cam, SPS))
    monkeypatch.setattr(Signs, "_peaks", lambda s, end, a, b: [Touch(90, end, end, -0.3, None)] if a <= 90 <= b else [])
    r = _rally((0.8, 1), (1.7, 0))  # the far player's shot at 3.0 s, too unsure to be read alone
    events.stop_at_net([r], signs)
    events.judge(r, court, cam, signs)
    assert [h.end for h in r.hits] == [1, 0, 1] and r.stopped and r.end_won == 0
    # the same after a ball already out: it was sent back out of politeness
    r = _rally((0.8, 1), (1.7, 0))
    r.hits[-1].landed = (2.5 * SPS, 5.5, LENGTH + 2.0)
    events.stop_at_net([r], signs)
    assert len(r.hits) == 2 and not r.stopped


def test_the_flight_ends_at_the_net():
    court, cam = _camera(HIGH)
    cands = _in_the_net(cam, 1)
    signs = Signs(None, None, None, cands, cam, SPS, net=NetFoot(cands, cam, SPS))
    r = _rally((2.0, 0), (3.0, 1))
    r.hits[-1].p = np.array([5.5, LENGTH, 1.0])
    events.stop_at_net([r], signs)
    seen = np.array([len(c) > 0 for c in cands])
    xy = np.array([c[0][:2] if len(c) else (np.nan, np.nan) for c in cands])
    events.fit_flights([r], FlightFitter(cam, SPS), court, xy, seen)
    fl = r.hits[-1].flight
    assert fl.ok and fl.bounce is None and fl.net_clearance is None
    assert abs(fl.path[-1][1] - NET_Y) < 1.5 and 70 < fl.speed_kmh < 130  # 12 m in half a second
