"""A rally made of known shots, filmed by a known camera: the hits, the bounces and their times read back from the
ball's candidates, with and without the sound."""

import numpy as np
import pytest

from nitomatch.sports.tennis import events, sound
from nitomatch.sports.tennis.camera import Camera
from nitomatch.sports.tennis.court import LENGTH, Court
from nitomatch.sports.tennis.flight import FlightFitter, simulate
from nitomatch.sports.tennis.players import Players
from nitomatch.sports.tennis.reading import BOUNCE, HIT, Chain, Event, read_ball

FPS = 30.0
CORNERS = [[219.9, 797.7], [1783.6, 797.7], [1215.0, 469.1], [780.0, 469.1]]
SERVE = (6.0, -0.3, 2.75)  # where the first ball is met; the next ones where the ball passes the baseline
# who hits (end), where it bounces, how many seconds after the hit
# the last one passes far from the player: a ball that disappears at their feet may have been hit
SHOTS = [
    (0, (3.9, 17.2), 0.6), (1, (7.5, 5.0), 0.9), (0, (2.4, 19.5), 0.9), (1, (3.0, 5.0), 0.9), (0, (8.3, 21.0), 0.8),
    (1, (6.0, 4.0), 1.0), (0, (2.5, 20.5), 0.9), (1, (8.0, 5.0), 0.9), (0, (8.6, 19.0), 1.0),
]  # fmt: skip
T0 = 1.0


@pytest.fixture(scope="module")
def filmed():
    court = Court(np.array(CORNERS))
    cam = Camera.from_focal(court, 1920, 1080, 1000.0)
    n = int(FPS * 15)
    cands = [np.zeros((0, 3)) for _ in range(n)]
    hits, t, p0 = [], T0, np.array(SERVE)
    for end, target, fly in SHOTS:
        goal = np.array([*target, 0.0])
        v = np.r_[(goal[:2] - p0[:2]) / fly * 1.3, 3.0]

        def miss(v):  # how far from the bounce wanted the ball is when it should land
            return simulate(p0, v, int(round(fly * 100)), 100.0, bounces=0)[0][0, -1] - goal

        for _ in range(20):  # Newton
            e = miss(v)
            v = v - np.linalg.solve(np.stack([(miss(v + d) - e) / 1e-3 for d in np.eye(3) * 1e-3], axis=1), e)
        path = simulate(p0, v, int(2 * FPS), FPS)[0][0]
        gone = path[:, 1] > LENGTH + 0.8 if end == 0 else path[:, 1] < -0.8
        m = int(np.argmax(gone)) if gone.any() else len(path) - 1
        hits.append((t, end, p0, t + fly))
        f0 = int(round(t * FPS))
        last = len(hits) == len(SHOTS)
        for i, q in enumerate(path[: int((fly + 0.4) * FPS)] if last else path[:m]):
            if f0 + i < n:
                xy = cam.project(q[None])[0]
                cands[f0 + i] = np.array([[xy[0], xy[1], 0.9]])
        t, p0 = t + m / FPS, path[m]
    for i in range(1, 16):  # the toss, met on its way down
        dt = i / FPS
        z = SERVE[2] + 1.5 * dt - 4.9 * dt * dt
        xy = cam.project(np.array([[*SERVE[:2], z]]))[0]
        cands[int(round(T0 * FPS)) - i] = np.array([[xy[0], xy[1], 0.9]])
    pos = np.full((2, n, 2), np.nan)
    pos[0], pos[1] = (5.5, -0.6), (4.0, LENGTH + 1.0)
    f = np.arange(n) / FPS
    for end in (0, 1):  # each player goes from one contact to the next, a step to the side of the ball
        mine = [(h[0], h[2]) for h in hits if h[1] == end]
        for a in (0, 1):
            pos[end, :, a] = np.interp(f, [h[0] for h in mine], [h[1][a] - (0.6 if a == 0 else 0.0) for h in mine])
    bbox = np.full((2, n, 4), np.nan)
    kpts = np.full((2, n, 17, 3), np.nan, np.float32)
    for s in (0, 1):
        feet = cam.project(np.c_[pos[s], np.zeros(n)])
        head = cam.project(np.c_[pos[s], np.full(n, 1.8)])
        tall = feet[:, 1] - head[:, 1]
        bbox[s] = np.c_[feet[:, 0] - 0.25 * tall, head[:, 1], feet[:, 0] + 0.25 * tall, feet[:, 1]]
        kpts[s] = np.stack([feet[:, 0], feet[:, 1] - 0.55 * tall, np.full(n, 0.9)], axis=1)[:, None]
        kpts[s, :, 0, 1] = head[:, 1] + 0.1 * tall
        if s == 0:  # both arms up for the serve
            up = np.abs(f - T0) < 0.4
            kpts[s, up, 9, 1] = kpts[s, up, 10, 1] = (head[:, 1] - 0.2 * tall)[up]
    players = Players(
        pos=pos, foot=pos.copy(), bbox=bbox, kpts=kpts, observed=np.ones((2, n), bool), side=np.array([0, 1]), init=0
    )
    return court, cam, players, cands, hits


def _hits(chains):
    return [e for c in chains for e in c.events if e.kind == HIT]


def test_the_shots_of_a_rally_are_read_in_order(filmed):
    court, cam, players, cands, hits = filmed
    chains, _track, _ = read_ball(cands, players, court, cam, FPS)
    got = _hits(chains)
    assert [e.end for e in got] == [h[1] for h in hits]
    for e, h in zip(got, hits):
        assert e.f / FPS == pytest.approx(h[0], abs=0.25)  # the picture alone
    bounces = [e.f / FPS for c in chains for e in c.events if e.kind == BOUNCE]
    for h in hits:
        assert min(abs(b - h[3]) for b in bounces) < 0.1


def test_the_neighbours_ball_does_not_break_the_rally(filmed):
    court, cam, players, cands, hits = filmed
    more = [
        np.r_[c, [[1850.0 - 3 * (i % 200), 500 + 40 * np.sin(i / 9), 0.8]]] if i % 3 else c for i, c in enumerate(cands)
    ]
    chains, _track, _ = read_ball(more, players, court, cam, FPS)
    assert [e.end for e in _hits(chains)] == [h[1] for h in hits]


def test_a_mark_on_the_court_is_not_a_ball(filmed):
    court, cam, players, cands, hits = filmed
    rng = np.random.default_rng(1)
    more = [np.r_[c, [[*(np.array([1300, 900]) + rng.normal(0, 7, 2)), 0.7]]] for c in cands]
    chains, track, _ = read_ball(more, players, court, cam, FPS)
    assert [e.end for e in _hits(chains)] == [h[1] for h in hits]
    assert not (np.hypot(*(track.xy[track.seen] - [1300, 900]).T) < 25).any()


def test_a_rally_becomes_a_point_with_its_serve(filmed):
    court, cam, players, cands, hits = filmed
    _track, _rallies, points = events.read(players, court, FlightFitter(cam, FPS), cands, FPS)
    assert len(points) == 1
    r = points[0].last
    assert r.hits[0].serve and r.server_end == 0
    assert len(r.hits) == len(hits)


def test_the_sound_times_the_shots(filmed):
    court, cam, players, cands, hits = filmed
    late = 0.18
    rise = np.random.default_rng(3).uniform(0, 0.15, int(15 / sound.STEP_S))
    for t, _end, p, _b in hits:
        rise[int(round((t + late + np.linalg.norm(p - cam.center) / sound.WAVE_MPS) / sound.STEP_S))] = 1.0
    chains, _track, _ = read_ball(cands, players, court, cam, FPS, rise)
    got = _hits(chains)
    assert [e.end for e in got] == [h[1] for h in hits]
    assert np.median([abs(e.f / FPS - h[0]) for e, h in zip(got, hits)]) < 0.03


def test_the_sound_of_the_hits_gives_its_own_delay():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(1, 58, 24))
    rise = rng.uniform(0, 0.15, int(60 / sound.STEP_S))
    rise[np.round((t + 0.2 + 10 / sound.WAVE_MPS) / sound.STEP_S).astype(int)] = 1.0
    seen = [(x + e, 10.0) for x, e in zip(t, rng.normal(0, 0.008, len(t)))]
    got = sound.delay_of(rise, seen)
    assert got is not None
    assert got.delay_at(30.0) == pytest.approx(0.2, abs=0.03)
    assert got.says(float(t[5]), 10.0) > 0 > got.says(float(t[5]) + 0.3, 10.0)


def test_the_delay_is_found_though_half_the_hits_are_read_wrong():
    rng = np.random.default_rng(5)
    rise = rng.uniform(0, 0.15, int(130 / sound.STEP_S))
    true = np.sort(rng.uniform(2, 120, 60))
    for t in true:
        rise[int(round((t + 0.14 + 20 / sound.WAVE_MPS) / sound.STEP_S))] = 1.0
    read = np.r_[true[::2], rng.uniform(2, 120, 30)]
    got = sound.delay_of(rise, [(float(t), 20.0) for t in read])
    assert got is not None and abs(np.median(got.delay) - 0.14) < 0.03
    assert sound.delay_of(rise, [(float(t), 20.0) for t in rng.uniform(2, 120, 60)]) is None


def test_a_sound_that_does_not_follow_the_hits_is_left_aside():
    rng = np.random.default_rng(0)
    rise = np.where(rng.uniform(size=12000) < 0.01, 1.0, 0.1)  # music: beats everywhere
    assert sound.delay_of(rise, [(x, 10.0) for x in np.sort(rng.uniform(1, 58, 24))]) is None
    assert sound.delay_of(np.zeros(12000), [(float(x), 10.0) for x in range(1, 20)]) is None


def test_a_sound_rise():
    x = np.random.default_rng(0).normal(0, 0.002, sound.RATE * 2).astype(np.float32)
    x[sound.RATE : sound.RATE + 400] += np.random.default_rng(1).normal(0, 0.4, 400).astype(np.float32)
    r = sound.rises(x)
    assert abs(int(r.argmax()) * sound.STEP_S - 1.0) < 0.03 and r.max() > 0.9


def _chain(first: float, sps: float, serve: float, ends: tuple[int, ...]) -> Chain:
    """Shots a second apart from `first` (seconds), by turns, each landing in the other half but the last."""
    out = []
    for k, end in enumerate(ends):
        feet = np.array([6.5, -0.4]) if end == 0 else np.array([4.5, LENGTH + 0.4])
        f = (first + k) * sps
        out.append(Event(f, HIT, np.zeros(2), np.array([*feet, 1.0]), 2.0, None, slot=end, end=end, feet=feet,
                         serve=serve if k == 0 else 0.0))  # fmt: skip
        if k < len(ends) - 1:
            down = np.array([5.0, LENGTH - 6 if end == 0 else 6.0, 0.0])
            out.append(Event(f + 0.6 * sps, BOUNCE, np.zeros(2), down, 1.0, None, end=1 - end))
    return Chain(out, score=6.0)


@pytest.mark.parametrize(("lost", "rallies"), [(3.5, 1), (6.0, 2)])
def test_a_ball_lost_for_a_moment_does_not_cut_the_rally(filmed, lost, rallies):
    # a lob out of the picture, a player running to the net: the rally goes on, no new point without a serve
    court, sps = filmed[1], 25.0
    chains = [_chain(1.0, sps, 0.9, (0, 1)), _chain(2.0 + lost, sps, 0.0, (0, 1, 0))]
    got = events.rallies_from(chains, court, 600, sps)
    assert len(got) == rallies and got[0].hits[0].serve
