"""The ball over a table washed out by the light.

Daylight that comes in low is mirrored by the table: its surface gets as pale as the ball, which can no longer be told
from it, just where it bounces. The network then finds the ball everywhere but over the table, and `streaks.py`, which
looks for something brighter than the surface, finds nothing either: no bounce, so no rally.

What is left of the ball is a slight difference with the bare table, brighter or darker. The camera is still, so the
bare table is known: the median of the last looks. The surface is painted again as a dark table, where what differs
from the bare one shows bright: a ball looks again as it does in the matches the network learnt from. Only the surface
is touched, and only when it is that pale; any other video is read as it was filmed.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from .streaks import warm

PALE = 140.0  # level (0..255, `warm`) of a surface a white ball hardly stands out from
KEPT_LOOKS = 41  # the bare table is the median of these: ten seconds, longer than a player leans over it
FEWEST = 5  # looks before the bare table is known
NOISE = 5.0  # levels a still picture changes by: compression, flicker
GAIN = 8.0  # how much what differs is brought out
DARK = (110.0, 60.0, 30.0)  # the table painted: a usual blue one (BGR)


class Surface:
    """The table's playing surface in the reference picture, painted dark while it is washed out.

    `corners`: of the table, in the reference picture, going round it. `window`: the part of that picture the surface
    takes (x0, y0, w, h), whole pixels."""

    def __init__(self, corners, width: int, height: int):
        quad = np.asarray(corners, np.float64)
        x0, y0 = np.floor(np.clip(quad.min(axis=0), 0, (width - 8, height - 8))).astype(int)
        x1, y1 = np.ceil(np.clip(quad.max(axis=0), (x0 + 8, y0 + 8), (width, height))).astype(int)
        self.window = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))
        inside = np.zeros((self.window[3], self.window[2]), np.uint8)
        cv2.fillConvexPoly(inside, np.round(quad - (x0, y0)).astype(np.int32), 1)
        # the white line around the table is left out: it moves with the least shake of the camera
        self.inside = cv2.erode(inside, np.ones((3, 3), np.uint8), borderValue=0) > 0
        self.share = cv2.GaussianBlur(self.inside.astype(np.float32), (5, 5), 0)[..., None]
        self.looks: deque[np.ndarray] = deque(maxlen=KEPT_LOOKS)
        self.bare: np.ndarray | None = None  # the table with nobody over it, None while it needs no painting

    def look(self, piece: np.ndarray) -> None:
        """Another picture of the surface, cut at `window`."""
        self.looks.append(piece.copy())
        self.bare = None
        if len(self.looks) < FEWEST or not self.inside.any():
            return
        bare = np.median(np.stack(self.looks), axis=0).astype(np.float32)
        if np.median(warm(bare)[self.inside]) > PALE:
            self.bare = bare

    def paint(self, piece: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """`piece`, cut from the reference picture at (x0, y0), with its part of the surface painted."""
        if self.bare is None:
            return piece
        sx, sy, sw, sh = self.window
        left, top = max(x0, sx), max(y0, sy)
        right, bottom = min(x0 + piece.shape[1], sx + sw), min(y0 + piece.shape[0], sy + sh)
        if left >= right or top >= bottom:
            return piece
        mine = np.s_[top - sy : bottom - sy, left - sx : right - sx]
        theirs = np.s_[top - y0 : bottom - y0, left - x0 : right - x0]
        now = piece[theirs].astype(np.float32)
        differs = np.abs(now - self.bare[mine]).max(axis=2, keepdims=True)
        dark = np.minimum(np.array(DARK, np.float32) + GAIN * np.maximum(differs - NOISE, 0.0), 255.0)
        share = self.share[mine]
        out = piece.copy()
        out[theirs] = (now * (1.0 - share) + dark * share).astype(np.uint8)
        return out
