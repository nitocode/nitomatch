"""Whether the net moved where the ball went: what tells a goal from a ball gone just past the post.

A ball that goes behind the goalkeeper is not a goal by itself: parried past the post, it passes nearer the camera
than the goalkeeper as well (on our futsal reel, every "goal" the analysis found was one). A ball in the net
makes it move, there, on the frames after it arrives; a ball rolling past the post leaves the net still.

The detection pass keeps, for every frame, how much each square of the picture changed since the frame before
once the camera's own jolt is taken out (detect.py, `stir`). The net moved when, in the squares around the ball
on the frames it is behind the goalkeeper, that change is on NET_FRAMES frames at least:

- NET_LOCAL times what changed in the usual square of the picture, its median (a camera jolt, a cut stir all of
  it; the median is not raised by a large net filling part of the picture), and
- NET_USUAL times what those squares usually do in the moment before the strike (players seen through the net).

Measured on the six balls parried past the post of the futsal reel: around the ball, the picture changed at most
1.2 to 1.9 times as much as its median square. Not yet measured on real goals: a ball behind the goalkeeper whose
net did not move is left for the owner to confirm, never counted as a save.
"""

from __future__ import annotations

import numpy as np

NET_S = 1.0  # the net is watched this long after the ball is first seen behind the goalkeeper
BEFORE_S = 1.0  # what the squares usually do is read over this long before the strike
NEAR = 1.5  # the squares within this many ball widths of the ball (and one square more)
OWN = 0.75  # the squares this near the ball's edge are its own (in squares)
NET_LOCAL = 2.5  # see above
NET_USUAL = 3.0
FLOOR = 0.5  # grey levels: what a still picture changes anyway
NET_FRAMES = 3


def moved(
    stir: np.ndarray | None,
    unit: float,
    size: tuple[int, int],
    t: np.ndarray,
    centres: np.ndarray,
    widths: np.ndarray,
    behind: np.ndarray,
    strike: int,
) -> bool | None:
    """Whether the net moved around the ball. `stir`: the sequence's grids (F, rows, columns), in `unit` per grey
    level, None when the detections have none (written before it was kept); `size`: the video's (width, height);
    `t`, `centres` (F, 2), `widths` (F,): the ball on every frame of the sequence; `behind`: the frames it is
    behind the goalkeeper; `strike`: the frame it was struck. None when it cannot be told."""
    if stir is None or not len(stir) or not len(behind):
        return None
    rows, columns = stir.shape[1:]
    width, height = size
    ys, xs = np.mgrid[0:rows, 0:columns] + 0.5
    around = np.zeros((rows, columns), bool)
    for r in behind:
        if np.isfinite(centres[r]).all() and np.isfinite(widths[r]):
            x, y = centres[r, 0] / width * columns, centres[r, 1] / height * rows
            reach = NEAR * widths[r] / width * columns + 1.0
            around |= np.hypot(xs - x, ys - y) <= reach
    if not around.any():
        return None
    first = int(behind[0])
    last = int(np.searchsorted(t, t[first] + NET_S))
    after = stir[first:last].astype(float) / unit
    there = np.zeros(len(after))
    for k, r in enumerate(range(first, last)):
        # the ball's own squares, where it is and where it was, are left out: a ball flying past a plain wall or
        # the sky changes them on its own
        mine = around.copy()
        for q in (r - 1, r):
            if q >= 0 and np.isfinite(centres[q]).all() and np.isfinite(widths[q]):
                x, y = centres[q, 0] / width * columns, centres[q, 1] / height * rows
                mine &= np.hypot(xs - x, ys - y) > widths[q] / 2 / width * columns + OWN
        there[k] = after[k, mine].mean() if mine.any() else 0.0
    whole = np.median(after.reshape(len(after), -1), axis=1)
    lo = int(np.searchsorted(t, t[strike] - BEFORE_S))
    before = stir[lo:strike].astype(float) / unit
    usual = (float(np.median(before[:, around].mean(axis=1))) if len(before) else 0.0) + FLOOR
    strong = (there >= NET_LOCAL * (whole + FLOOR)) & (there >= NET_USUAL * usual)
    return bool(strong.sum() >= NET_FRAMES)
