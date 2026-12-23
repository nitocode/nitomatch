"""The ball over the table, seen by what moved: a second look where the network misses it.

A smash is a pale streak ten times longer than a ball, and the network, trained on balls, often leaves it out just where
the point is decided. But over the table nothing else is small and quick, and its surface has one colour: what is there
in this picture and in neither of its neighbours, brighter than the table, small and thin, is the ball. An arm or a
racket makes a larger patch; the ball's shadow is darker than the table.
"""

from __future__ import annotations

import cv2
import numpy as np

from .table import BALL_R, LENGTH, WIDTH

BESIDE_M, ABOVE_M = 0.10, 0.30  # around the table's surface
RISE = 16.0  # levels brighter than the pictures before and after
SMALLEST, THICKEST, LONGEST = 0.3, 2.0, 14.0  # of the ball's disc (area), and of its width (sides)
PEAK, FAINT = 0.7, 0.2  # what such a ball is worth, beside the network's peaks, and what is left out
SAME_PX = 7.0


class Streaks:
    """`window`: the part of the reference picture to give (x0, y0, w, h), whole pixels."""

    def __init__(self, cam, width: int, height: int):
        xs, ys = (-BESIDE_M, WIDTH + BESIDE_M), (-BESIDE_M, LENGTH + BESIDE_M)
        p = cam.project(np.array([[x, y, z] for x in xs for y in ys for z in (0.0, ABOVE_M)]))
        hull = cv2.convexHull(p.astype(np.float32))[:, 0]
        x0, y0 = np.floor(np.maximum(hull.min(axis=0), 0)).astype(int)
        x1, y1 = np.ceil(np.minimum(hull.max(axis=0), (width, height))).astype(int)
        self.window = (int(x0), int(y0), max(8, int(x1 - x0)), max(8, int(y1 - y0)))
        self.mask = np.zeros((self.window[3], self.window[2]), np.uint8)
        cv2.fillConvexPoly(self.mask, np.round(hull - (x0, y0)).astype(np.int32), 1)
        # the ball's width in the picture, line by line: the table's far end is smaller
        ends = [np.linalg.norm(np.diff(cam.project(np.array([[0, y, 0], [WIDTH, y, 0]])), axis=0)) for y in (0, LENGTH)]
        side = [np.linalg.norm(np.diff(cam.project(np.array([[x, 0, 0], [x, LENGTH, 0]])), axis=0)) for x in (0, WIDTH)]
        self.ball = 2 * BALL_R * max(max(ends) / WIDTH, max(side) / LENGTH)

    def find(self, before: np.ndarray, now: np.ndarray, after: np.ndarray) -> np.ndarray:
        """The balls in `now`, three pieces of the reference picture cut at `window`: (k, 3) x, y, peak."""
        a, b, c = (cv2.GaussianBlur(_warm(im), (3, 3), 0) for im in (before, now, after))
        rise = np.minimum(b - a, b - c)
        moves = np.maximum(rise, np.minimum(a - b, c - b)) > 0.6 * RISE  # something came, bright or dark, and left
        rise *= self.mask
        behind = np.abs(a - c)  # nothing, where the table is seen before and after
        n, lab, stats, _ = cv2.connectedComponentsWithStats((rise > RISE).astype(np.uint8), connectivity=8)
        disc = np.pi * self.ball**2 / 4
        out = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < max(5.0, SMALLEST * disc) or max(w, h) > LONGEST * self.ball:
                continue
            part = lab[y : y + h, x : x + w] == k
            v, u = np.nonzero(part)
            thick, long = _sides(u, v)
            if thick > THICKEST * self.ball + 1.5:
                continue
            level = float(rise[y : y + h, x : x + w][part].mean())
            still = float(np.median(behind[y : y + h, x : x + w][part]))
            alone = self._alone(moves, x, y, w, h, part)
            peak = PEAK * min(1.0, level / (2.0 * RISE)) * alone * float(np.clip(1.6 - still / 10.0, 0.0, 1.0))
            if peak < FAINT:
                continue
            out.append((self.window[0] + x + u.mean(), self.window[1] + y + v.mean(), peak))
        out.sort(key=lambda c: -c[2])
        return np.array(out[:3], np.float32).reshape(-1, 3)

    def _alone(self, moves, x, y, w, h, part) -> float:
        """0..1: a ball has nothing else moving against it, unlike the edge of an arm."""
        r = int(np.ceil(1.5 * self.ball)) + 1
        y0, x0 = max(0, y - r), max(0, x - r)
        around = float(moves[y0 : y + h + r, x0 : x + w + r].sum()) / max(1, part.sum())
        return float(np.clip(2.2 - 0.6 * around, 0.0, 1.0))


def _warm(im: np.ndarray) -> np.ndarray:
    """Red and green together: tables are blue or green, balls white or orange."""
    return im[..., 2].astype(np.float32) * 0.65 + im[..., 1].astype(np.float32) * 0.35


def _sides(u: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """The thickness and the length of a patch, from its spread."""
    c = np.cov(np.stack([u, v]).astype(float)) if len(u) > 2 else np.eye(2)
    small, large = np.sqrt(np.maximum(np.linalg.eigvalsh(c), 0.0)) * 3.6
    return float(small) + 0.5, float(large) + 0.5


def merge(cands: np.ndarray, more: np.ndarray, most: int) -> np.ndarray:
    """The network's candidates and these, the same ball once."""
    if not len(more):
        return cands
    if len(cands):
        d = np.hypot(*(more[:, None, :2] - cands[None, :, :2]).transpose(2, 0, 1))
        sure = np.where(d < SAME_PX, cands[None, :, 2], 0.0).max(axis=1)
        new = more[sure < more[:, 2]]
        if len(new):  # a faint one found by both is worth the better of the two
            d = np.hypot(*(cands[:, None, :2] - new[None, :, :2]).transpose(2, 0, 1)).min(axis=1)
            cands = cands[d >= SAME_PX]
        more = new
    out = np.concatenate([cands, more]).astype(np.float32)
    return out[np.argsort(-out[:, 2])][:most]
