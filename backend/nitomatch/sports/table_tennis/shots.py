"""What each stroke was: forehand or backhand, and its kind (push, flick, topspin, block...).

One camera at 30 or 60 pictures a second does not show the racket's angle nor the ball turning. What it shows is enough
for the words coaches use: how fast the ball leaves, how hard it is pulled down (a topspin dives, a cut ball floats),
where it was hit (over the table or metres behind it, low or high), how fast it had come and how soon after its bounce
it was hit. The kinds are read from these, and a stroke whose flight was not seen well keeps the plain name `stroke`.
"""

from __future__ import annotations

import numpy as np

from .reading import BOUNCE, HIT, SERVE, Event
from .table import LENGTH

KINDS = ("serve", "push", "flick", "topspin", "drive", "block", "smash", "chop", "lob", "stroke")
SEEN = 0.35  # a flight that fits less well than this tells nothing
MOST_KMH = 116.0  # the fastest stroke ever measured; beyond, the flight was misread
MOST_SERVE_KMH = 70.0  # it bounces on the server's half first: hit harder, it would clear the table
# Lifted or cut, from how hard the ball is pulled down (m/s2; 9.8 without any spin): settled on 95 strokes labelled by
# eye, then checked on 53 others: of 46 lifted or cut, 42 right and 4 left untold; but 6 of the 7 that looked hit flat
# are told lifted (docs/table-tennis.md)
DIVES, FLOATS = -11.0, -9.5
CUT_KMH = 30.0  # a ball that floats faster than this was hit flat, or its flight was misread
SHOULDERS, ELBOWS, WRISTS, HIPS = (5, 6), (7, 8), (9, 10), (11, 12)


def speed_kmh(e: Event, serve: bool = False) -> float | None:
    """How fast the ball leaves the racket, None when its flight was not seen well."""
    v = e.speed * 3.6
    most = MOST_SERVE_KMH if serve or e.kind == SERVE else MOST_KMH
    return round(v, 1) if e.fit >= SEEN and not e.hidden and 5.0 < v <= most else None


def spin(events: list[Event], i: int) -> str | None:
    """Whether the stroke `events[i]` lifted the ball ("topspin") or cut it ("backspin"), None when its flight does not
    tell. Never how much: neither the pictures nor the bounce that follows bear out a figure. Nor a serve's: its first
    flight, down to the server's own half, is too short."""
    e, nxt = events[i], events[i + 1] if i + 1 < len(events) else None
    if e.kind != HIT or nxt is None or nxt.kind != BOUNCE or e.hidden or nxt.hidden or e.fit < SEEN or e.speed < 2.0:
        return None
    if e.fall <= DIVES:
        return "topspin"
    return "backspin" if e.fall >= FLOATS and e.speed * 3.6 < CUT_KMH else None


def height(a: Event, b: Event | None, fps: float) -> float | None:
    """The highest the ball flies between two events, over the table's surface."""
    if b is None or a.fit < SEEN:
        return None
    T = (b.f - a.f) / fps
    if T <= 0:
        return None
    vz = (b.p[2] - a.p[2]) / T - 0.5 * a.fall * T
    top = np.clip(-vz / a.fall if a.fall < -0.5 else 0.0, 0.0, T)
    return float(max(a.p[2], b.p[2], a.p[2] + vz * top + 0.5 * a.fall * top**2))


def kind(events: list[Event], i: int, fps: float) -> str:
    """The kind of the stroke `events[i]`."""
    e = events[i]
    if e.kind == SERVE:
        return "serve"
    v = speed_kmh(e)
    if v is None:
        return "stroke"
    nxt = events[i + 1] if i + 1 < len(events) else None
    prev = events[i - 1] if i else None
    came = events[i - 2] if i > 1 else None
    behind = -e.p[1] if e.end == 0 else e.p[1] - LENGTH
    T = (nxt.f - e.f) / fps if nxt is not None else 0.0
    top = height(e, nxt, fps)
    wait = (e.f - prev.f) / fps if prev is not None and not prev.hidden else None
    fast_in = speed_kmh(came) if came is not None else None
    if top is not None and top > 1.15 and behind > 0.8:
        return "lob"
    if v >= 72 and e.p[2] > 0.38 and e.fall > -16:
        return "smash"
    if behind > 1.3 and v < 55 and e.fall > -8.5:
        return "chop"
    if behind < 0.12 and v >= 26 and e.fall > -26:
        return "flick"
    if wait is not None and wait < 0.16 and behind < 1.0 and v < 55 and (fast_in or 0) > 38:
        return "block"
    if v < 30 and e.fall > DIVES and T > 0.2:  # a push cuts the ball: one that dives is something else
        return "push"
    if e.fall <= -13.5 and v >= 30:
        return "topspin"
    return "drive" if v >= 34 else "push" if e.fall > DIVES else "stroke"


# ------------------------------------------------------------- forehand / backhand
def _reach(kp: np.ndarray, ball: np.ndarray) -> tuple[float, float] | None:
    """How far each wrist (left, right) is from the ball, in torso lengths."""
    ok = kp[:, 2] > 0.3
    if not (ok[5] or ok[6]) or not (ok[11] or ok[12]) or not (ok[9] or ok[10]):
        return None
    top = kp[[j for j in SHOULDERS if ok[j]], :2].mean(axis=0)
    low = kp[[j for j in HIPS if ok[j]], :2].mean(axis=0)
    size = max(float(np.hypot(*(top - low))), 6.0)
    d = [float(np.hypot(*(kp[j, :2] - ball))) / size if ok[j] else 9.0 for j in WRISTS]
    return d[0], d[1]


def racket_hand(strokes: list[tuple[Event, np.ndarray]]) -> tuple[str, float] | None:
    """The hand nearest to the ball over all of a player's strokes: ("right" | "left", 0.5..1)."""
    votes = [0.0, 0.0]
    for e, kp in strokes:
        got = _reach(kp, e.xy) if np.isfinite(kp).any() else None
        if got is None or min(got) > 1.6:
            continue
        gap = min(1.0, abs(got[0] - got[1]))
        votes[int(got[1] < got[0])] += gap
    n = sum(votes)
    if n < 2.0:
        return None
    k = int(votes[1] > votes[0])
    return ("left", "right")[k], round(votes[k] / n, 2)


# from one shoulder to the other, and from the elbow to the wrist: how long that may be towards the player's right,
# forward and up, in metres, before the picture says more
SHOULDER_SPAN = (0.35, 0.25, 0.08)
FOREARM, FOREARM_AHEAD = (0.15, 0.15, 0.15), 0.15
WIND_UP_S = (-0.25, -0.15, -0.08)
# a racket shoulder drawn back by the first, a forearm that points outwards by the second: as good a sign of a forehand
DRAWN_BACK, OUTWARDS, LEAN = 0.25, 0.13, 0.5


def side_of(e: Event, poses: np.ndarray, pos: np.ndarray, hand: str, eye, fps: float) -> str | None:
    """Forehand or backhand, from the hitter's postures (n frames, 17 joints).

    Where the ball is beside the body does not tell: struck in front of it, it is seen to its right or to its left
    according to where the camera stands. Two things do, as a coach would say. Before a forehand the racket's shoulder
    is drawn back, and before a backhand it is ahead of the other one; at the contact, the forearm points outwards on a
    forehand, and across the body on a backhand."""
    right = 1.0 if e.end == 0 else -1.0  # the player's right is +x at end 0, -x at end 1
    at = np.array([pos[0], pos[1], 0.45])
    ways = np.array([[right, 0, 0], [0, right, 0], [0, 0, 1.0]])
    q = eye.project(np.vstack([at, at + 0.2 * ways]))
    seen_as = ((q[1:] - q[0]) / 0.2).T  # pixels per metre to the right, forward and up
    noise = 0.05 * eye.scale(at)
    r, o = (1, 0) if hand == "right" else (0, 1)

    def pose(dt: float) -> np.ndarray | None:
        f = int(round(e.f + dt * fps))
        kp = poses[f] if 0 <= f < len(poses) else None
        return kp if kp is not None and np.isfinite(kp).any() else None

    def vector(kp: np.ndarray | None, a: int, b: int, mean, sd) -> np.ndarray | None:
        """From joint `a` to joint `b` in space: the likeliest one the picture allows."""
        if kp is None or kp[a, 2] < 0.25 or kp[b, 2] < 0.25:
            return None
        spread = np.diag(np.square(sd))
        gain = spread @ seen_as.T @ np.linalg.inv(seen_as @ spread @ seen_as.T + np.eye(2) * noise**2)
        return mean + gain @ (kp[b, :2] - kp[a, :2] - seen_as @ mean)

    level = [vector(pose(dt), SHOULDERS[o], SHOULDERS[r], np.zeros(3), SHOULDER_SPAN) for dt in WIND_UP_S]
    level = [v[1] for v in level if v is not None]
    arm = vector(pose(0.0), ELBOWS[r], WRISTS[r], np.array([0.0, FOREARM_AHEAD, 0.0]), FOREARM)
    if not level and arm is None:
        return None
    ahead = float(np.mean(level)) if level else 0.0
    out = OUTWARDS * LEAN if arm is None else float(arm[0]) * (1.0 if hand == "right" else -1.0)
    return "forehand" if out / OUTWARDS - ahead / DRAWN_BACK > LEAN else "backhand"
