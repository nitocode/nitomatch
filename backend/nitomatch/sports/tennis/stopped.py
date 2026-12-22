"""A ball that dies at the net: the surest end of a point.

A ball stopped by the net falls at its foot, on the side it was hit from, bounces low and rolls there for a second or
more. No ball in play stays there. So the shot before it was the last, whatever the players do afterwards (arms up in
joy look like a swing), and who hit it lost the point.

Everything is measured where the ball would be if it were in the net's own plane: metres across the court and
height. A ball a little behind the net then looks a little higher than it is, all the more so as the camera is high,
which the limits below take into account (`_limits`). A drop shot also stays close to the net, on the other side: it
rises higher after its bounce, or is seen lower than the net's foot.
"""

from __future__ import annotations

import numpy as np

from .court import NET_Y, WIDTH

STAY_S = 1.0  # the ball is followed at the net's foot this long
SEEN = 0.4  # share of that time it is seen: a ball that hardly moves is often missed
ACROSS_M = 0.35  # it stays there within this
SOONEST_S, LATEST_S = 0.05, 1.7  # from the shot to the net's foot
BEFORE_S, WAS_THERE = 4.0, 0.15  # a ball already lying there before the shot (share of the time) says nothing
ROLLS_M = 2.5  # how far from the net it bounces back
USUAL_M, TOP_M = 0.45, 0.8  # its height at the ground's side: half of the time under the first, never above the second


class NetFoot:
    """The balls seen around the net."""

    def __init__(self, cands: list[np.ndarray], cam, sps: float):
        self.sps, self.cam = sps, cam
        rows = [(f, c[0], c[1]) for f, k in enumerate(cands) for c in k]
        seen = np.array(rows, np.float64).reshape(-1, 3)
        # each pixel's ray, where it crosses the net's plane
        ray = np.c_[seen[:, 1:], np.ones(len(seen))] @ np.linalg.inv(cam.K).T @ cam.R
        c = np.asarray(cam.center, np.float64)
        s = np.divide(NET_Y - c[1], ray[:, 1], out=np.full(len(ray), -1.0), where=np.abs(ray[:, 1]) > 1e-6)
        x, z = c[0] + s * ray[:, 0], c[2] + s * ray[:, 2]
        ok = (s > 0) & (x > -1.0) & (x < WIDTH + 1.0) & (z > -1.0) & (z < 3.0)
        self.f, self.x, self.z = seen[ok, 0], x[ok], z[ok]
        self.limits = {end: self._limits(end) for end in (0, 1)}

    def _height(self, y: float, z: float) -> float:
        """Where a ball at depth y and height z is seen in the net's plane."""
        c = self.cam.center
        return float(c[2] + (z - c[2]) * (NET_Y - c[1]) / (y - c[1]))

    def _limits(self, end: int) -> tuple[float, float, float]:
        """(lowest, usual, highest) a ball hit by `end` and stopped by the net is seen."""
        if end == 0:  # on the camera's side, seen lower the farther from the net
            return self._height(NET_Y - ROLLS_M, 0.0), self._height(NET_Y, USUAL_M), self._height(NET_Y, TOP_M)
        far = NET_Y + ROLLS_M
        return self._height(NET_Y - 0.7, 0.0), self._height(far, USUAL_M), self._height(far, TOP_M)

    def after(self, f: int, end: int, latest: float = LATEST_S) -> int | None:
        """The sample at which a ball hit by `end`, at sample f or a little later, comes to its end at the net's foot
        within `latest` seconds; None when it does not."""
        low, usual, top = self.limits[end]
        stay = STAY_S * self.sps
        a, b = np.searchsorted(self.f, [f + SOONEST_S * self.sps, f + latest * self.sps])
        for i in range(a, b):
            if not low <= self.z[i] <= top:
                continue
            j = int(np.searchsorted(self.f, self.f[i] + stay))
            t, z = self.f[i:j], self.z[i:j]
            near = np.abs(self.x[i:j] - self.x[i]) < ACROSS_M
            here = near & (z >= low) & (z <= top)
            when = np.unique(t[here])
            if len(when) < SEEN * stay or when[-1] - when[0] < 0.6 * stay:
                continue
            level = float(np.median(z[here]))
            if level > usual or (near & (z > top) & (t > t[here][np.argmin(z[here])])).sum() >= 3:
                continue
            k = slice(int(np.searchsorted(self.f, f - BEFORE_S * self.sps)), int(np.searchsorted(self.f, f)))
            there = (np.abs(self.x[k] - self.x[i]) < ACROSS_M) & (np.abs(self.z[k] - level) < 0.25)
            if len(np.unique(self.f[k][there])) < WAS_THERE * BEFORE_S * self.sps:
                return int(self.f[i])
        return None
