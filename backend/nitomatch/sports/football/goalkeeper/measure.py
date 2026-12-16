"""What a marked goal adds: the goalkeeper and the ball placed in metres, in front of the real goal.

Without it, every length is read at the goalkeeper's own scale and every side is a side of the image. With the
camera fitted on the posts and the bar (camera.py), a `View` places:

- the goalkeeper's feet on the ground while they stand (`place`): how far off the line, how far from the
  middle of the goal. Trusted as far as the camera sees the ground well enough (camera.ground_trust);
- the body and the hands during a move, in the upright plane that runs across the pitch at the goalkeeper's
  distance (`across`): how far the dive really went along the goal line, how high the hand was, and so which
  part of the goal was covered;
- the ball on the ground when it is struck (`origin`), hence the angle the shooter had and where the bisector
  of that angle met the goalkeeper's line (goal.cover);
- the ball behind the goalkeeper, from how large it looks (`in_goal`): between the posts, under the bar and past
  the line, or gone wide or over.

A camera laid on the ground in the net sees the feet and the ball at a grazing angle: the ground cannot place
them. They are then placed by how large they look (`View.by_size`): the goalkeeper's body gives the pixels a
metre takes where they stand, and a ball is 22 cm wide. Less precise (a tenth of the distance, more for a far
ball), and said so in what is measured (`source`: "feet" or "size").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..lens import CameraModel
from . import camera
from .goal import Goal, cover, goal_of, zone
from .keeper import ANKLES, Body

TRUST = 0.35  # the ground is used from this much trust (see camera.ground_trust)
FAR_M = 45.0  # nobody is placed further than this from the goal
PLACE_S = 0.3  # the goalkeeper's place is the median over this long
UP_AT_M = 3.0  # "up" in the image is read on a point this far from the camera
SIZED_M = 0.5  # a thing is placed by its size from the angle this long takes where it is
BEHIND_M = 1.2  # a goalkeeper measured further than this behind their line is somebody else, or mismeasured
BALL_PX = 6.0  # a ball is placed by its size when it is at least this wide: smaller, a pixel is metres
NET_DEPTH_M = 3.0  # a ball further than this behind the goal line is not in the net
WIDE_M = 0.3  # a ball this far past a post or above the bar (its middle) is surely not in the goal
IN_ROWS = 2  # the ball is in the goal, or surely out of it, when it is seen so on this many frames


@dataclass
class View:
    """One view of the video with its goal marked: the fitted camera and the goal it was fitted on."""

    model: CameraModel
    goal: Goal

    @staticmethod
    def load(saved: dict | None) -> "View | None":
        """The view of a saved calibration (camera.to_json), None when there is none."""
        if not saved or not saved.get("model"):
            return None
        return View(CameraModel.from_dict(saved["model"]), goal_of(saved.get("goal")))

    @property
    def side(self) -> str:
        """Where the camera is against the goal line: "behind" it (in or behind the goal) or in "front"."""
        return "behind" if float(self.model.position()[1]) <= 0 else "front"

    def up(self, pixels) -> np.ndarray:
        """The direction of "up" in the image at each pixel (N, 2), unit."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        there = camera.at_distance(self.model, pixels, np.full(len(pixels), UP_AT_M))
        higher = self.model.to_image(there + [0.0, 0.0, 0.3])
        way = higher - pixels
        norm = np.linalg.norm(way, axis=1)
        way[~(norm > 1e-6)] = [0.0, -1.0]
        return way / np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]

    def ground(self, pixels) -> np.ndarray:
        """Where each pixel is on the ground: (N, 2) as (x along the goal line, y out on the pitch), NaN when it
        is not on the ground in front of the camera, too far, or seen at too grazing an angle."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        found = np.asarray(self.model.to_ground(pixels), float).reshape(-1, 2)
        eye = self.model.position()
        with np.errstate(invalid="ignore"):
            far = np.linalg.norm(found - eye[:2], axis=1)
            trusted = np.array([camera.ground_trust(self.model, f) if np.isfinite(f) else 0.0 for f in far])
            found[~(np.isfinite(far) & (far <= FAR_M) & (trusted >= TRUST))] = np.nan
        return found

    def by_size(self, pixels, px_per_m, upright: bool = False) -> np.ndarray:
        """Where on the ground each thing is, from how large it looks: (N, 2) as (x, y). `pixels`: its middle;
        `px_per_m`: how many pixels a metre takes where it is. The lens is taken into account: the angle a
        length takes is read on the camera's lines of sight. `upright`: the length was read on something that
        stands up (a body), which a camera above or below sees shortened."""
        found = self._sized(pixels, px_per_m, upright)
        return found[:, :2]

    def _sized(self, pixels, px_per_m, upright: bool = False) -> np.ndarray:
        """`by_size`, in three dimensions: (N, 3) as (x, y, z), z being the height of the line of sight there
        (the middle of the thing, for a ball in the air)."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        px_per_m = np.asarray(px_per_m, float).reshape(-1)
        out = np.full((len(pixels), 3), np.nan)
        ok = np.isfinite(pixels).all(axis=1) & np.isfinite(px_per_m) & (px_per_m > 0)
        if not ok.any():
            return out
        middle, half = pixels[ok], np.c_[np.zeros(ok.sum()), px_per_m[ok] * SIZED_M / 2]
        eye, rays = camera.sights(self.model, middle)
        _, above = camera.sights(self.model, middle - half)
        _, below = camera.sights(self.model, middle + half)
        angle = np.arccos(np.clip((above * below).sum(axis=1), -1.0, 1.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            far = SIZED_M / 2 / np.tan(angle / 2)
        if upright:
            far = far * np.hypot(rays[:, 0], rays[:, 1])
        found = eye + far[:, None] * rays
        found[~(np.isfinite(far) & (far > 0) & (far <= FAR_M))] = np.nan
        out[ok] = found
        return out

    def across(self, pixels, y) -> np.ndarray:
        """Where each pixel's line of sight crosses the upright plane `y` metres out from the goal line: (N, 2)
        as (x along the goal line, z up). NaN when it does not."""
        eye, rays = camera.sights(self.model, pixels)
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (np.asarray(y, float) - eye[1]) / rays[:, 1]
        out = np.c_[eye[0] + along * rays[:, 0], eye[2] + along * rays[:, 2]]
        out[~(along > 0)] = np.nan
        return out


def place(view: View, body: Body, standing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the goalkeeper stands on each frame: (F, 2) metres (x, y), NaN while they are not standing, and
    (F,) whether that place was read from their size rather than their feet (a camera too low to see where
    the feet are on the ground). `standing`: the frames where they are up (moves.posture == 1)."""
    n = len(body.t)
    feet = np.full((n, 2), np.nan)
    ankles = body.points[:, list(ANKLES)]
    both = np.isfinite(ankles).all(axis=(1, 2))
    feet[both] = ankles[both].mean(axis=1)
    feet[~standing] = np.nan
    found = view.ground(np.where(np.isfinite(feet), feet, 0.0))
    found[~np.isfinite(feet).all(axis=1)] = np.nan
    apparent = view.by_size(np.where(standing[:, None], body.centre, np.nan), body.scale, upright=True)
    by_size = ~np.isfinite(found).all(axis=1) & np.isfinite(apparent).all(axis=1)
    found[by_size] = apparent[by_size]
    # the median over a moment: one foot lifted, a blurred frame
    out, sized = np.full((n, 2), np.nan), np.zeros(n, bool)
    lo = np.searchsorted(body.t, body.t - PLACE_S / 2, "left")
    hi = np.searchsorted(body.t, body.t + PLACE_S / 2, "right")
    for i in range(n):
        near = found[lo[i] : hi[i]]
        near = near[np.isfinite(near).all(axis=1)]
        if len(near) >= 2:
            out[i] = np.median(near, axis=0)
            sized[i] = by_size[lo[i] : hi[i]].mean() > 0.5
    return out, sized


def last_place(places: np.ndarray, at: int, times: np.ndarray, within: float = 2.0) -> int | None:
    """The row of the goalkeeper's place on row `at`, or of the last one known at most `within` seconds
    before."""
    for i in range(at, -1, -1):
        if times[at] - times[i] > within:
            break
        if np.isfinite(places[i]).all():
            return i if places[i][1] >= -BEHIND_M else None
    return None


def origin(
    view: View, pixel, width_px: float | None, ball_m: float, on_ground: bool = False
) -> tuple[np.ndarray | None, str | None]:
    """Where the ball is on the ground, (x, y), and how it was read: "ground" from the place of its foot in the
    picture, else "size" from its width (a ball `ball_m` wide), None when neither can be. `pixel`: the middle
    of the ball, or with `on_ground` the point of the ground under it (a click of the owner)."""
    pixel = np.asarray(pixel, float)
    below = pixel if on_ground else pixel + [0.0, (width_px or 0.0) / 2]
    found = view.ground([below])[0]
    if np.isfinite(found).all():
        return found, "ground"
    if width_px and width_px >= BALL_PX:
        found = view.by_size([pixel], [width_px / ball_m])[0]
        if np.isfinite(found).all():
            return found, "size"
    return None, None


def in_goal(view: View, centres, widths, ball_m: float) -> str | None:
    """Whether a ball seen behind the goalkeeper went into the goal: "in" when it is seen between the posts,
    under the bar and past the line on IN_ROWS frames; "out" when it is seen surely wide of a post, over the
    bar or still in front of the line on as many, and never in; None when its size does not place it (a ball
    too small, a goal not marked). `centres` (N, 2) and `widths` (N,): the ball on those frames, in pixels."""
    centres = np.asarray(centres, float).reshape(-1, 2)
    widths = np.asarray(widths, float).reshape(-1)
    big = np.isfinite(widths) & (widths >= BALL_PX)
    if not big.any():
        return None
    places = view._sized(centres[big], widths[big] / ball_m)
    places = places[np.isfinite(places).all(axis=1)]
    if not len(places):
        return None
    x, y, z = np.abs(places[:, 0]), places[:, 1], places[:, 2]
    goal, r = view.goal, ball_m / 2
    inside = (x <= goal.half + r) & (z <= goal.height + r) & (y <= r) & (y >= -NET_DEPTH_M)
    wide = (x >= goal.half + WIDE_M) | (z >= goal.height + WIDE_M) | (y >= WIDE_M)
    if inside.sum() >= IN_ROWS:
        return "in"
    if wide.sum() >= IN_ROWS and not inside.any():
        return "out"
    return None


def move_in_goal(view: View, body: Body, start: int, landed: int, reach_row: int | None, stood: np.ndarray) -> dict:
    """A move measured in front of the goal: how far the body went along the goal line (metres, to the
    goalkeeper's right), where the furthest hand was (x, z) and the part of the goal it covered. `stood`: where
    the goalkeeper stood when the move started (x, y)."""
    y = float(stood[1])
    centres = view.across(body.centre[[start, landed]], y)
    out = {}
    if np.isfinite(centres).all():
        out["sideways_m"] = round(float(centres[1, 0] - centres[0, 0]), 2)
    if reach_row is not None:
        wrists = body.points[reach_row, [9, 10]]
        seen = np.isfinite(wrists).all(axis=1)
        if seen.any():
            hands = view.across(wrists[seen], y)
            hands = hands[np.isfinite(hands).all(axis=1)]
            if len(hands) and np.isfinite(centres[0]).all():
                far = hands[np.argmax(np.abs(hands[:, 0] - centres[0, 0]))]
                out["hand"] = {"x_m": round(float(far[0]), 2), "z_m": round(max(0.0, float(far[1])), 2)}
                out["reach_m"] = round(float(far[0] - centres[0, 0]), 2)
                out["reach_height_m"] = out["hand"]["z_m"]
                out["zone"] = zone(view.goal, float(far[0]), max(0.0, float(far[1])))
    return out


def position(view: View, stood: np.ndarray, origin: np.ndarray | None, reach_m: float) -> dict:
    """The goalkeeper's position when the ball is struck: `depth_m` off the line, `x_m` from the middle of the
    goal (to their right), and, when where the ball was struck from is known (`origin`, (x, y)), the shooter's
    distance and angle and how the goalkeeper covers it (goal.cover)."""
    # nobody stands behind their line: a little behind is the measure's own doubt (BEHIND_M), more is not them
    x, y = float(stood[0]), max(0.0, float(stood[1]))
    out = {"x_m": round(x, 2), "depth_m": round(y, 2)}
    if origin is not None and np.isfinite(origin).all() and origin[1] > 0.5:
        covered = cover(view.goal, (float(origin[0]), float(origin[1])), (x, y), reach_m)
        out.update({k: None if v is None else round(v, 2 if k.endswith("_m") else 1) for k, v in covered.items()})
        out["from"] = {"x_m": round(float(origin[0]), 2), "y_m": round(float(origin[1]), 2)}
    return out
