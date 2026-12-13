"""A moment of a goalkeeper's video in 3D, in metres in front of the goal, for the interface to replay and annotate.

It needs the goal marked on the view (camera.py): the fitted camera turns the pixels into lines of sight in the
goal's frame (x along the goal line, to the right of someone behind the goal; y out on the pitch; z up). Then,
as for badminton's replay:

- the goalkeeper: where their feet are on the ground places them (measure.View.ground, or their size when the
  camera sees the ground too low); each point of their body is put where its line of sight crosses the upright
  plane through their feet that faces the camera. Faithful seen from the camera, flat seen from the side. While
  they dive, their feet leave the ground: the plane stays where they last stood (the dive goes along the goal
  line, across the camera's sight), and a point that would be under the ground is put on it;
- the ball: on its line of sight, as far from the camera as its width says (a ball is 22 cm wide);
- the shooter's place and the goalkeeper's place when the ball was struck, when the analysis measured them.

Rows are the frames analysed, with their time from the start of the moment; NaN where nothing is known.
"""

from __future__ import annotations

import numpy as np

from . import camera
from .keeper import ANKLES
from .measure import BALL_PX, View

MAX_SPAN_S = 20.0  # the longest moment served at once
HOLD_S = 3.0  # the goalkeeper's place is held this long once the feet are not on the ground
SMOOTH_S = 0.3  # the place is the median over this long (one foot lifted, a blurred frame)
BALL_FAR_M = 40.0  # a ball placed further than this is a mistake of the detector
ANKLE = 0.039  # the ankles above the ground, as a share of someone's height (Drillis & Contini)


def lines_of_sight(model, pixels) -> tuple[np.ndarray, np.ndarray]:
    """The camera's place and the unit line of sight of each pixel (N, 3), NaN rows kept as NaN."""
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    known = np.isfinite(pixels).all(axis=1)
    rays = np.full((len(pixels), 3), np.nan)
    eye = model.position()
    if known.any():
        _, rays[known] = camera.sights(model, pixels[known])
    return eye, rays


def keeper_place(
    view: View, points: np.ndarray, centre: np.ndarray, px_per_m: np.ndarray, t: np.ndarray, height_m: float
):
    """Where the goalkeeper's feet are on the ground on each row, (F, 2), held while they are not: from the ankles
    (ANKLE of their height above the ground) when the camera sees the ground well, else from their size. NaN
    before the first place known."""
    n = len(t)
    ankles = points[:, list(ANKLES)]
    both = np.isfinite(ankles).all(axis=(1, 2))
    feet = np.where(both[:, None], np.nanmean(np.where(both[:, None, None], ankles, 0.0), axis=1), np.nan)
    found = np.full((n, 2), np.nan)
    if both.any():
        trusted = np.isfinite(view.ground(feet[both])).all(axis=1)
        lifted = camera.at_height(view.model, feet[both], ANKLE * height_m)[:, :2]
        found[np.flatnonzero(both)[trusted]] = lifted[trusted]
    apparent = view.by_size(centre, px_per_m, upright=True)
    missing = ~np.isfinite(found).all(axis=1) & np.isfinite(apparent).all(axis=1)
    found[missing] = apparent[missing]
    # the median over a moment, then held while unknown (a dive, a blur), at most HOLD_S
    out = np.full((n, 2), np.nan)
    lo = np.searchsorted(t, t - SMOOTH_S / 2, "left")
    hi = np.searchsorted(t, t + SMOOTH_S / 2, "right")
    for i in range(n):
        near = found[lo[i] : hi[i]]
        near = near[np.isfinite(near).all(axis=1)]
        if len(near):
            out[i] = np.median(near, axis=0)
    last, when = None, -np.inf
    for i in range(n):
        if np.isfinite(out[i]).all():
            last, when = out[i].copy(), t[i]
        elif last is not None and t[i] - when <= HOLD_S:
            out[i] = last
    # before the first place known: the first one (the goalkeeper was there, unseen by the ground)
    known = np.flatnonzero(np.isfinite(out).all(axis=1))
    if len(known):
        out[: known[0]] = out[known[0]]
    return out


def lift(view: View, points: np.ndarray, place: np.ndarray) -> np.ndarray:
    """The goalkeeper's points in 3D: (F, 17, 3), where each one's line of sight crosses the upright plane through
    `place` (F, 2) that faces the camera; on the ground when that is under it. NaN for a point not seen."""
    n = len(points)
    out = np.full((n, 17, 3), np.nan)
    eye, rays = lines_of_sight(view.model, points.reshape(-1, 2))
    rays = rays.reshape(n, 17, 3)
    for i in range(n):
        if not np.isfinite(place[i]).all():
            continue
        foot = np.array([place[i][0], place[i][1], 0.0])
        facing = eye - foot
        facing[2] = 0.0
        norm = np.linalg.norm(facing)
        if norm < 1e-6:
            continue
        facing /= norm
        r = rays[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = ((foot - eye) @ facing) / (r @ facing)
            down = -eye[2] / r[:, 2]
        hit = eye + r * along[:, None]
        under = hit[:, 2] < 0.0
        ground = eye + r * down[:, None]
        use_ground = under & (down > 0)
        hit[use_ground] = ground[use_ground]
        hit[~(along > 0) & ~use_ground] = np.nan
        out[i] = hit
    out[..., 2] = np.maximum(out[..., 2], 0.0)
    return out


def ball_3d(view: View, ball: np.ndarray) -> np.ndarray:
    """The ball in 3D, (F, 3), from its middle and width in pixels (F, 3): on its line of sight, as far as its
    width says. NaN when unseen, too small to be placed, or placed out of the pitch."""
    ball = np.asarray(ball, float).reshape(-1, 3)
    out = np.full((len(ball), 3), np.nan)
    ok = np.isfinite(ball).all(axis=1) & (ball[:, 2] >= BALL_PX)
    if not ok.any():
        return out
    middle, half = ball[ok, :2], np.c_[ball[ok, 2] / 2, np.zeros(ok.sum())]
    eye, rays = camera.sights(view.model, middle)
    _, left = camera.sights(view.model, middle - half)
    _, right = camera.sights(view.model, middle + half)
    angle = np.arccos(np.clip((left * right).sum(axis=1), -1.0, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        far = view.goal.ball_m / 2 / np.tan(angle / 2)
    found = eye + rays * far[:, None]
    bad = ~np.isfinite(far) | (far <= 0) | (far > BALL_FAR_M) | (found[:, 2] < -0.3) | (found[:, 2] > 15.0)
    found[bad] = np.nan
    found[:, 2] = np.maximum(found[:, 2], view.goal.ball_m / 2)
    out[ok] = found
    return out


def camera_json(view: View) -> dict:
    """The camera as a 3D scene takes it: its place, a point it looks at, its up, its vertical field of view
    (degrees, read on the lens: an action camera sees more than its focal length says) and its picture's shape."""
    model = view.model
    eye = model.position()
    forward = model.rotation.T @ np.array([0.0, 0.0, 1.0])
    up = model.rotation.T @ np.array([0.0, -1.0, 0.0])
    w, h = model.width, model.height
    _, top = camera.sights(model, [[w / 2, 0.0]])
    _, bottom = camera.sights(model, [[w / 2, float(h)]])
    fov = float(np.degrees(np.arccos(np.clip(float(top[0] @ bottom[0]), -1.0, 1.0))))
    return {
        "position": [round(float(v), 3) for v in eye],
        "target": [round(float(v), 3) for v in eye + forward * 5.0],
        "up": [round(float(v), 4) for v in up],
        "fov": round(min(max(fov, 10.0), 150.0), 2),
        "aspect": round(w / h, 4),
    }


def _numbers(values, digits: int = 3) -> list:
    """Rows of numbers for JSON: None for a row with a NaN."""
    out = []
    for row in np.asarray(values, float):
        flat = np.atleast_1d(row)
        out.append(None if not np.isfinite(flat).all() else [round(float(v), digits) for v in flat])
    return out


def scene(
    view: View,
    rows: dict,
    fps: float,
    t0: float,
    t1: float,
    events: list[dict],
    height_m: float,
) -> dict:
    """The moment t0..t1 (seconds of the video) of one sequence. `rows`: what tracks.npz holds for its frames
    (`frame`, `box`, `points`, `state`, `ball`), in frame order; `events`: the actions of match.json."""
    frames = np.asarray(rows["frame"])
    t = frames / fps - t0
    points = np.asarray(rows["points"], float)
    boxes = np.asarray(rows["box"], float)
    centre = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    standing = np.asarray(rows["state"]) >= 0
    # pixels a metre takes where the goalkeeper stands: the box of someone standing is about their height, unless
    # the picture cuts it (a goalkeeper close to a camera in the net)
    whole = (boxes[:, 1] > 2) & (boxes[:, 3] < view.model.height - 2)
    px_per_m = np.where(standing & whole, (boxes[:, 3] - boxes[:, 1]) / (0.95 * height_m), np.nan)
    place = keeper_place(view, points, centre, px_per_m, t, height_m)
    joints = lift(view, points, place)
    ball = ball_3d(view, rows["ball"])
    moments = []
    for e in events:
        if not (t0 - 0.5 <= e["t"] <= t1 + 0.5):
            continue
        position = e.get("position") or {}
        shot = e.get("shot") or {}
        moments.append(
            {
                "id": e["id"],
                "t": round(e["t"] - t0, 3),
                "strike_t": round(shot["t"] - t0, 3) if shot.get("t") is not None else None,
                "end_t": round(e.get("end_s", e["t"]) - t0, 3),
                "kind": e["kind"],
                "side": e.get("side"),
                "outcome": e.get("outcome"),
                "keeper": [position["x_m"], position["depth_m"]] if "x_m" in position else None,
                "shooter": [position["from"]["x_m"], position["from"]["y_m"]] if position.get("from") else None,
            }
        )
    seen = np.isfinite(joints).all(axis=2).any(axis=1)
    return {
        "version": 1,
        "sport": "goalkeeper",
        "t0": round(t0, 3),
        "duration": round(t1 - t0, 3),
        "fps": fps,
        "goal": view.goal.to_json(),
        "side": view.side,
        "camera": camera_json(view),
        "t": [round(float(v), 3) for v in t],
        "place": _numbers(place, 2),
        "joints": [
            None if not s else [None if not np.isfinite(p).all() else [round(float(v), 3) for v in p] for p in j]
            for j, s in zip(joints, seen)
        ],
        "down": (~standing).tolist(),
        "ball": _numbers(ball, 3),
        "actions": moments,
        "quality": {
            "keeper_pct": round(100.0 * float(seen.mean()) if len(seen) else 0.0, 1),
            "ball_pct": round(100.0 * float(np.isfinite(ball).all(axis=1).mean()) if len(ball) else 0.0, 1),
        },
    }
