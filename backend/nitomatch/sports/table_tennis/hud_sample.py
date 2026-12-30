"""The overlay on a video that is not analysed yet, to choose it while looking.

The real drawer (hud.py) draws on a real picture of the video, so that what is seen while choosing is what the video
will look like. The rally is made up: its strokes, bounces and score are invented, and the ball flies in space above
the table placed by the user (camera.py), which puts it where a ball could be in this very picture. Two moments: the
rally being played (a topspin just hit), and the end of the point.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, orient
from .hud import AFTER_S, Hud
from .table import BALL_R, LENGTH, Table

SCENES = ("rally", "point")
MAX_W = 1280  # the picture drawn on: enough to judge, quick to send
FPS = 100.0  # of the made-up rally
KEPT = 6
NOW_S = 0.085  # after the last stroke: the ball is above the net
_pictures: OrderedDict = OrderedDict()  # (video, moment, corners) -> (picture, table, camera)
_lock = threading.Lock()

# the strokes before the last two, side 0 at end 0: (seconds, side, where its ball lands)
BEFORE = (
    (0.0, 0, (0.55, 2.02)),
    (0.9, 1, (1.02, 0.86)),
    (1.7, 0, (1.20, 2.45)),
    (2.5, 1, (0.30, 0.40)),
    (3.3, 0, (0.42, 2.38)),
)
# the last two: the ball from the racket to its bounce, then up to the racket that answers (metres, seconds)
HIT_B, BOUNCE_A = (0.30, LENGTH + 0.45, 0.24), (1.12, 0.52, BALL_R)
HIT_A, BOUNCE_B = (1.20, -0.35, 0.42), (0.36, 2.34, BALL_R)
T_B, T_BOUNCE_A, T_A, T_BOUNCE_B = 4.1, 4.42, 4.62, 4.80
PULL = -9.81


def _flight(a, b, seconds: float) -> np.ndarray:
    """The ball from `a` to `b` in that time, one place per picture of the rally."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(2, int(round(seconds * FPS)))
    t = np.arange(n) / FPS
    p = a + (b - a) * (t / seconds)[:, None]
    p[:, 2] += 0.5 * PULL * t * (t - seconds)
    return p


def _picture(video: Path | str, t: float, corners) -> tuple[np.ndarray, Table, Camera]:
    """The picture at `t`, its table and its camera: worked out once for all the changes of the overlay. A video lent
    through a link keeps its place among them though its link is signed again."""
    from nitobad.video import read_frame

    given = np.asarray(corners, float)
    key = (str(video).split("?")[0], round(float(t), 2), given.round(1).tobytes())
    with _lock:
        if key in _pictures:
            _pictures.move_to_end(key)
            return _pictures[key]
    frame = read_frame(video, t)
    k = min(1.0, MAX_W / frame.shape[1])
    if k < 1:
        frame = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    table = Table(orient(given * k, w, h, frame))
    got = frame, table, Camera.calibrate(table, w, h, frame)
    with _lock:
        _pictures[key] = got
        while len(_pictures) > KEPT:
            _pictures.popitem(last=False)
    return got


def _match(table: Table, size, names, games_to_win: int, points: int) -> dict:
    """match.json of the made-up rally: what hud.py reads of it."""

    def hit(n, t, side, land, land_t, kind="drive", speed=None, spin=None):
        return {"n": n, "t": t, "side": side, "kind": kind, "speed_kmh": speed, "spin": spin,
                "landing": {"x": land[0], "y": land[1], "t": land_t}}  # fmt: skip

    hits = [
        hit(i + 1, t, side, land, t + 0.4, "serve" if not i else "drive", (31, 42, 55, 58, 64)[i])
        for i, (t, side, land) in enumerate(BEFORE)
    ]
    hits.append(hit(6, T_B, 1, BOUNCE_A, T_BOUNCE_A, "push", 38, "backspin"))
    hits.append(hit(7, T_A, 0, BOUNCE_B, T_BOUNCE_B, "topspin", 82, "topspin"))
    played = [[points, points - 3]] if games_to_win > 1 else []

    def score(a, b):
        return {"games": [len(played), 0], "points": [a, b], "server": 0, "done": False, "history": played}

    point = {
        "id": 2 * points + 10, "t0": 0.0, "t1": T_BOUNCE_B + 0.35, "winner": 0, "how": "winner", "strokes": 7,
        "score_before": score(7, 6), "score_after": score(8, 6), "hits": hits,
    }  # fmt: skip
    given = [str(n or "").strip() for n in [*(names or []), "", ""]]
    return {
        "names": [given[0] or "A", given[1] or "B"],
        "points": [point],
        "score": point["score_after"],
        "table": {"corners": (table.image_corners / size).tolist()},
    }


def sample(
    video: Path | str, corners, t: float, hud: dict | None, names=None, scene: str = "rally", games_to_win: int = 3,
    points: int = 11,
) -> bytes:  # fmt: skip
    """One JPEG of the video at `t`, its table's corners placed there, with the drawings these options would give."""
    frame, table, cam = _picture(video, t, corners)
    h, w = frame.shape[:2]
    match = _match(table, [w, h], names, games_to_win, points)
    end = match["points"][0]["t1"]
    now = end + 0.8 * AFTER_S if scene == "point" else T_A + NOW_S
    path = np.concatenate([
        _flight(HIT_B, BOUNCE_A, T_BOUNCE_A - T_B),
        _flight(BOUNCE_A, HIT_A, T_A - T_BOUNCE_A),
        _flight(HIT_A, BOUNCE_B, T_BOUNCE_B - T_A),
    ])  # fmt: skip
    first, last = int(round(T_B * FPS)), int(round(now * FPS))
    ball, seen = np.full((last + 1, 2), np.nan), np.zeros(last + 1, bool)
    n = min(len(path), last + 1 - first)
    ball[first : first + n], seen[first : first + n] = cam.project(path[:n]), True
    tracks = {"ball_xy": ball, "ball_seen": seen, "to_cur": np.zeros((0, 3, 3)), "size": np.array([w, h])}
    drawer = Hud(match, tracks, hud, w, h, FPS)
    ok, buf = cv2.imencode(".jpg", drawer.draw(frame.copy(), last), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
