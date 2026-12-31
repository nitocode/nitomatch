"""The overlay on a padel video that is not analysed yet, to choose it while looking (table tennis's hud_sample.py, on a
padel court): the real drawer on a real picture, and a made-up rally in space above the court the user confirmed. The
halos and the names are under the players of the picture when the four are seen, else at made-up places.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .anchors import outer
from .camera import Camera
from .court import Court
from .hud import Hud, options
from .names import pair_names
from .people import said_names

SCENES = ("rally", "point")
MAX_W = 1280
FPS = 50.0
KEPT = 6
_stands: OrderedDict = OrderedDict()  # (video, moment, corners) -> where its players stand, or None
_pictures: OrderedDict = OrderedDict()  # (video, moment) -> (picture, how much smaller it is than the video)
_lock = threading.Lock()

# seconds, side, who hits (its place in `STAND`), the stroke, km/h, where the ball lands
RALLY = (
    (0.0, 0, 1, "serve", 96, (2.6, 14.6)),
    (1.2, 1, 2, "return", 71, (7.1, 4.6)),
    (2.5, 0, 0, "lob", 48, (6.2, 17.2)),
    (4.3, 1, 3, "bandeja", 88, (3.4, 5.2)),
    (5.4, 0, 0, "volley", 64, (7.6, 13.9)),
)
STAND = ((3.0, 6.8), (7.0, 6.0), (3.1, 14.6), (6.4, 13.4))  # the players' places, metres
ENERGY = (86.0, 71.0, 93.0, 38.0)  # of each player
HIT_Z = 1.3
SOME = [["Léa", "Tom"], ["Ana", "Max"]]  # when nobody is named yet: the names are part of what is chosen
NOW_S = 0.42  # after the last stroke: the ball is over the net
T_END = 6.2


def _picture(video: Path | str, t: float) -> tuple[np.ndarray, float]:
    """The picture at `t`, read once for all the changes of the overlay (a lent link is signed again: its address does
    not change)."""
    from nitobad.video import read_frame

    key = str(video).split("?")[0], round(float(t), 2)
    with _lock:
        if key in _pictures:
            _pictures.move_to_end(key)
            return _pictures[key]
    frame = read_frame(video, t)
    k = MAX_W / frame.shape[1]
    got = frame, 1.0
    if k < 1:
        got = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), k
    with _lock:
        _pictures[key] = got
        while len(_pictures) > KEPT:
            _pictures.popitem(last=False)
    return got


def _find(pictures, size):
    from nitobad.detect import PoseDetector

    detector = PoseDetector.shared()
    return detector.detect(pictures, imgsz=size) if size else detector.detect(pictures)


def _standing(key: tuple, frame: np.ndarray, court: Court) -> tuple[np.ndarray, np.ndarray] | None:
    """The places (metres) and the boxes of the four in the picture, those of the camera's end first, each end from left
    to right. Looked for once a picture; None when they are not all seen."""
    from .portraits import people_of, seen_in

    with _lock:
        if key in _stands:
            _stands.move_to_end(key)
            return _stands[key]
    try:
        seen = seen_in(people_of(frame, court, _find, 2), court, 2)
    except Exception:  # no model on this computer: the overlay is shown all the same
        seen = None
    got = None
    if seen is not None:
        got = np.array([d.court for d in seen.people], float), np.array([d.bbox for d in seen.people], float)
    with _lock:
        _stands[key] = got
        while len(_stands) > KEPT:
            _stands.popitem(last=False)
    return got


def _match(court: Court, names, players, who: list[int]) -> dict:
    """match.json of the made-up rally: what hud.py reads of it."""

    def score(a, b):
        return {"sets": [1, 0], "games": [3, 2], "points": [0, 0], "labels": [a, b], "server": 0, "done": False,
                "history": [[6, 4]]}  # fmt: skip

    hits = [
        {"t": t, "side": who[slot] // 2, "slot": slot, "player": who[slot], "kind": kind,
         "flight": {"ok": True, "speed_kmh": speed, "bounce": land, "bounce_t": t + 0.75, "bounce_seen": True}}
        for t, _, slot, kind, speed, land in RALLY
    ]  # fmt: skip
    hits[-1]["flight"]["bounce_t"] = T_END - 0.05
    point = {"t0": 0.0, "t1": T_END, "winner": 0, "how": "winner", "outcome": "in", "score_before": score("30", "15"),
             "score_after": score("40", "15"), "rallies": [{"hits": hits}]}  # fmt: skip
    return {"names": names, "points": [point], "score": point["score_after"], "court": {"corners": court.to_json()},
            "players": players, "who": [[0, who]], "video": {"fps": FPS, "step": 1}}  # fmt: skip


def _track(cam: Camera, last: int, four=None) -> dict:
    """The ball in the picture, from each stroke to its bounce and up to the next one, and the players' boxes."""
    n = last + 1
    stand = four[0] if four else np.array(STAND)
    path = np.full((n, 3), np.nan)
    ends = [*[r[0] for r in RALLY[1:]], T_END + 0.6]
    for (t0, _, slot, _, _, land), t2, after in zip(RALLY, ends, [*[r[2] for r in RALLY[1:]], None]):
        t1 = min(t0 + 0.75, t2 - 0.2) if after is not None else T_END - 0.05
        up = (*stand[after], HIT_Z) if after is not None else (land[0] + 0.6, land[1] + 2.0, 0.7)
        for a, b, start, stop in (((*stand[slot], HIT_Z), (*land, 0.03), t0, t1), ((*land, 0.03), up, t1, t2)):
            for f in range(int(round(start * FPS)), min(n, int(round(stop * FPS)))):
                s = f / FPS - start
                path[f] = np.add(a, np.subtract(b, a) * s / (stop - start))
                path[f, 2] += 4.9 * s * (stop - start - s)
    seen = np.isfinite(path).all(axis=1)
    ball = np.where(seen[:, None], cam.project(np.nan_to_num(path)), np.nan)
    feet = np.c_[stand, np.zeros(4)]
    low, high = cam.project(feet), cam.project(feet + [0, 0, 1.85])
    half = np.abs(low[:, 1] - high[:, 1]) * 0.2
    box = np.c_[high[:, 0] - half, high[:, 1], low[:, 0] + half, low[:, 1]]
    still = {"bbox": four[1] if four else box, "pos": stand, "energy": np.array(ENERGY)}
    return {"ball_xy": ball, "ball_seen": seen, "observed": np.ones((4, n), bool),
            **{k: np.repeat(v[:, None], n, axis=1) for k, v in still.items()}}  # fmt: skip


def sample(
    video: Path | str,
    corners,
    t: float,
    hud: dict | None,
    names=None,
    players=None,
    scene: str = "rally",
    near: str = "",
) -> bytes:
    """One JPEG of the video at `t` (its service lines' ends placed there) with the drawings these options would give."""
    frame, k = _picture(video, t)
    h, w = frame.shape[:2]
    court = Court(outer(np.asarray(corners, float) * k))
    if not np.isfinite(court.image_corners).all():
        raise ValueError("corners: these four points make no court")
    try:
        cam = Camera.calibrate(court, w, h, frame, None)
    except cv2.error as exc:
        raise ValueError("corners: these four points make no court") from exc
    look = options(hud)
    key = str(video).split("?")[0], round(float(t), 2), np.round(court.image_corners).tobytes()
    seen = _standing(key, frame, court) if look["halo"] or look["tags"] else None
    who = [2, 3, 0, 1] if near == "B" else [0, 1, 2, 3]
    match = _match(court, pair_names(names, players), players if any(said_names(players)) else SOME, who)
    now = T_END + 1.0 if scene == "point" else RALLY[-1][0] + NOW_S
    last = int(round(now * FPS))
    drawer = Hud(match, _track(cam, last, seen), hud, w, h, FPS)
    ok, buf = cv2.imencode(".jpg", drawer.draw(frame.copy(), last), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
