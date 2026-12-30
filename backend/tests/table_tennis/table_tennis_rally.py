"""A rally made of known strokes, filmed by a known camera: what the tests of the engine read back."""

import numpy as np

from nitomatch.sports.table_tennis import ball, events
from nitomatch.sports.table_tennis.camera import Camera
from nitomatch.sports.table_tennis.players import Players
from nitomatch.sports.table_tennis.reading import DRAG_K
from nitomatch.sports.table_tennis.table import BALL_R, LENGTH, Table

FPS = 50.0
SIZE = (1280, 720)
T0 = 0.8
# behind an end, slightly to one side, as a club would film
BEHIND = [[430.0, 520.0], [820.0, 530.0], [760.0, 330.0], [505.0, 326.0]]
# each stroke: from where, to which places on the table (a serve bounces twice), and how long each flight lasts
STROKES = [
    ((0.45, -0.2, 0.22), [(0.6, 0.55), (0.95, 1.9)], [0.2, 0.42]),
    ((1.05, LENGTH + 0.35, 0.25), [(0.4, 0.6)], [0.38]),
    ((0.3, -0.75, 0.3), [(1.2, 2.3)], [0.34]),
    ((1.35, LENGTH + 0.9, 0.35), [(0.5, 0.35)], [0.40]),
    ((0.5, -0.8, 0.25), [(0.9, 2.45)], [0.36]),
]


def camera():
    return Camera.from_focal(Table(np.array(BEHIND)), *SIZE, 1500.0)


def fly(a, b, T, n, pull=-9.81):
    """n places on the way from a to b in T seconds, slowed by the air, under gravity and what its spin adds to it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    dt = T / 200

    def go(v):
        p, out = a.copy(), [a.copy()]
        for _ in range(200):
            v = v + dt * (np.array([0, 0, pull]) - DRAG_K * np.linalg.norm(v) * v)
            p = p + dt * v
            out.append(p.copy())
        return np.array(out)

    v = (b - a) / T + [0, 0, 4.9 * T]
    for _ in range(8):
        v = v + (b - go(v)[-1]) / T
    path = go(v)
    return path[np.linspace(0, 200, n).astype(int)]


def film(cam, strokes=STROKES, after=None, pulls=None):
    """(candidates per frame, the players, the times of the events). `after`: the ball's places once the last stroke's
    bounce is over. `pulls`: how hard each stroke makes the ball fall, m/s2 (without: no spin)."""
    path, times, t = {}, [], T0
    toss = np.array(strokes[0][0])
    for i in range(1, 12):
        dt = i / FPS
        path[int(round(T0 * FPS)) - i] = toss + [0, 0, 1.1 * dt - 4.9 * dt * dt + 0.35 * min(1, i / 8)]
    for k, (start, targets, last) in enumerate(strokes):
        p = np.array(start)
        times.append((t, "hit"))
        nxt = strokes[k + 1][0] if k + 1 < len(strokes) else after
        legs = [(np.array([*q, BALL_R]), T) for q, T in zip(targets, last)] + ([(np.array(nxt), 0.3)] if nxt else [])
        for j, (q, T) in enumerate(legs):
            f0, f1 = t * FPS, (t + T) * FPS
            fs = np.arange(int(np.ceil(f0)), int(np.floor(f1)) + 1)
            whole = fly(p, q, T, 401, pulls[k] if pulls and j == 0 else -9.81)
            for f in fs:
                path[int(f)] = whole[int(round((f - f0) / (f1 - f0) * 400))]
            p, t = q, t + T
            if j < len(targets):
                times.append((t, "bounce"))
    n = max(path) + 30
    rng = np.random.default_rng(3)
    cands = [np.zeros((0, 3), np.float32) for _ in range(n)]
    for f, q in path.items():
        xy = cam.project(np.asarray(q)[None])[0] + rng.normal(0, 0.4, 2)
        cands[f] = np.array([[xy[0], xy[1], 0.9]], np.float32)
    pos = np.full((2, n, 2), np.nan, np.float32)
    f = np.arange(n) / FPS
    for end in (0, 1):
        mine = [(times[0][0] if k == 0 else None, s[0]) for k, s in enumerate(strokes) if k % 2 == end]
        x = [m[1][0] - (0.35 if end == 0 else -0.35) for m in mine]
        y = [m[1][1] - (0.25 if end == 0 else -0.25) for m in mine]
        at = np.linspace(T0, t, len(mine))
        pos[end, :, 0], pos[end, :, 1] = np.interp(f, at, x), np.interp(f, at, y)
    nowhere = np.full((2, n, 17, 3), np.nan, np.float32)
    players = Players(pos, nowhere[:, :, :4, 0], nowhere, np.ones((2, n), bool), np.array([0, 1]))
    return cands, players, times


def read(cam, cands, players):
    reach = events.reach_px(cam, FPS)
    track = ball.link(ball.drop_static(cands, FPS), FPS, reach)
    stretches = [events.Stretch(0, len(cands), track)]
    zone = events.elsewhere(stretches, cam, SIZE, FPS, reach)
    return events.rallies(stretches, zone, cands, players, cam, FPS, reach)
