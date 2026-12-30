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
        self.looks = Middle(KEPT_LOOKS)
        self.painted: dict[int, np.ndarray] = {}  # frame -> its surface painted, with the bare table known now
        self.bare: np.ndarray | None = None  # the table with nobody over it, None while it needs no painting

    def look(self, piece: np.ndarray) -> None:
        """Another picture of the surface, cut at `window`."""
        self.looks.add(piece)
        self.bare = None
        self.painted.clear()
        if len(self.looks) < FEWEST or not self.inside.any():
            return
        bare = self.looks.value()
        if np.median(warm(bare)[self.inside]) > PALE:
            self.bare = bare

    def paint(self, piece: np.ndarray, x0: int, y0: int, of: tuple[int, np.ndarray] | None = None) -> np.ndarray:
        """`piece`, cut from the reference picture at (x0, y0), with its part of the surface painted. `of`: the number
        and the picture of the frame it comes from, when the frame is the reference picture as it is. A frame is cut
        many times around the ball: its surface is then painted once."""
        if self.bare is None:
            return piece
        sx, sy, sw, sh = self.window
        left, top = max(x0, sx), max(y0, sy)
        right, bottom = min(x0 + piece.shape[1], sx + sw), min(y0 + piece.shape[0], sy + sh)
        if left >= right or top >= bottom:
            return piece
        mine = np.s_[top - sy : bottom - sy, left - sx : right - sx]
        theirs = np.s_[top - y0 : bottom - y0, left - x0 : right - x0]
        out = piece.copy()
        if of is None:
            out[theirs] = self._dark(piece[theirs], mine)
            return out
        f, frame = of
        if f not in self.painted:
            self.painted[f] = self._dark(frame[sy : sy + sh, sx : sx + sw], np.s_[:, :])
        out[theirs] = self.painted[f][mine]
        return out

    def _dark(self, now: np.ndarray, part) -> np.ndarray:
        """This `part` of the surface, as `now` shows it, painted."""
        now = now.astype(np.float32)
        differs = np.abs(now - self.bare[part]).max(axis=2, keepdims=True)
        dark = np.minimum(np.array(DARK, np.float32) + GAIN * np.maximum(differs - NOISE, 0.0), 255.0)
        share = self.share[part]
        return (now * (1.0 - share) + dark * share).astype(np.uint8)


class Middle:
    """The median of the last `most` pictures, pixel by pixel. They are kept sorted: a new one takes its place among
    them, five times quicker than sorting them all again."""

    def __init__(self, most: int):
        self.most = most
        self.last: deque[np.ndarray] = deque()
        self.sorted: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.last)

    def add(self, picture: np.ndarray) -> None:
        if len(self.last) == self.most:
            old = self.last.popleft()
            past = np.zeros(old.shape, bool)  # where the old one is among those before: the next ones move down
            for k in range(len(self.sorted) - 1):
                past |= self.sorted[k] == old
                np.copyto(self.sorted[k], self.sorted[k + 1], where=past)
            self.sorted.pop()
        self.last.append(picture.copy())
        up = self.last[-1].copy()
        for k, low in enumerate(self.sorted):
            self.sorted[k], up = np.minimum(low, up), np.maximum(low, up)
        self.sorted.append(up)

    def value(self) -> np.ndarray:
        n = len(self.sorted)
        return (self.sorted[(n - 1) // 2].astype(np.float32) + self.sorted[n // 2]) / 2
