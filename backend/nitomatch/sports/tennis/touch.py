"""Did the opponent touch the ball after the last shot read?

Most points end on a ball played and missed. That last shot is the one the ball's path tells least: the ball goes in
the net, or leaves the picture, a moment later, and close to a player at the far end their racket's contact looks like
a bounce far behind the baseline. The path alone then says "the shot before was out", and gives the point to the
wrong player. Three other signs tell a touch: the hands of the opponent swing (swing.py), the strings are heard
(sound.py), and the ball is next to their body. They are weighed together, moment by moment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sound import Sound
from .stopped import NetFoot
from .swing import Swings

SOONEST_S, LATEST_S = 0.35, 3.0  # seconds from a shot to the opponent's
GAPS_S, GAP_COST = (0.35, 0.6, 1.8, 2.3, 3.0), (3.0, 0.0, 0.0, 1.0, 4.0)
TOUCH_COST = 2.0  # what a touch must be worth: there are many moments to choose from
LONGEST_S = 40.0  # a rally is not followed longer without the ball's path
RUN_S = (0.3, 1.2)  # seconds after a shot when the other player runs for it, or lets it go
PEAK_S = 0.12
LEAST = -1.0
CLOSE, AWAY = 0.35, 1.2  # body heights from the ball to the player: next to them, out of reach


@dataclass
class Touch:
    f: int  # sample
    slot: int
    end: int
    score: float  # log-likelihood ratio: above 0, more likely than not a touch
    ball: np.ndarray | None  # picture point of the ball next to the player


def _gap(xy: np.ndarray, box: np.ndarray) -> float:
    dx = max(box[0] - xy[0], 0.0, xy[0] - box[2])
    dy = max(box[1] - xy[1], 0.0, xy[1] - box[3])
    return float(np.hypot(dx, dy)) / max(float(box[3] - box[1]), 8.0)


@dataclass
class Signs:
    """What tells a touch, besides the ball's path."""

    players: object
    swings: Swings
    sound: Sound | None
    cands: list[np.ndarray]  # the ball's candidates, the marks and the leaves left out
    cam: object
    sps: float
    cuts: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # samples where the film was cut (players.cuts)
    net: NetFoot | None = None  # the balls that stay at the foot of the net

    def _near(self, slot: int, f: int) -> tuple[float, np.ndarray | None]:
        best: tuple[float, np.ndarray | None] = (9.0, None)
        for g in (f, f - 1, f + 1, f - 2, f + 2):
            if 0 <= g < len(self.cands):
                for c in self.cands[g]:
                    d = _gap(c, self.players.bbox[slot, f])
                    if d < best[0]:
                        best = d, c[:2]
        return best

    def says(self, slot: int, f: int) -> tuple[float, np.ndarray | None]:
        """How much sample f looks like a touch by the player."""
        pos = self.players.pos[slot, f]
        if not np.isfinite(pos[0]) or not np.isfinite(self.players.bbox[slot, f, 0]):
            return -9.0, None
        v = self.swings.says(slot, f)
        if self.sound is not None:
            v += self.sound.says(f / self.sps, float(np.linalg.norm(np.r_[pos[:2], 1.0] - self.cam.center)))
        gap, at = self._near(slot, f)
        v += float(np.interp(gap, [0.0, CLOSE, AWAY], [1.0, 0.7, -1.5]))
        return v, at if gap < CLOSE else None

    def ran(self, f: int, end: int) -> float | None:
        """How fast the player of the other end runs across the court after a shot by `end` at sample f, in body
        heights per second. None in doubles, when they are not seen, or when the film is cut."""
        slots = [s for s in range(len(self.players.side)) if int(self.players.side[s]) != end]
        a, b = f + int(RUN_S[0] * self.sps), f + int(RUN_S[1] * self.sps)
        if len(slots) != 1 or b >= len(self.cands) or any(f < c <= b for c in self.cuts):
            return None
        box = self.players.bbox[slots[0]].astype(np.float64)
        d = max(1, int(round(0.12 * self.sps)))
        t = np.arange(max(a, d), min(b, len(box) - d))
        x = (box[:, 0] + box[:, 2]) / 2
        v = np.abs(x[t + d] - x[t - d]) * self.sps / (2 * d) / np.maximum(box[t, 3] - box[t, 1], 8.0)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) >= 0.4 * (b - a) else None

    def _peaks(self, end: int, a: int, b: int) -> list[Touch]:
        """The moments of a..b that look most like a touch by the player(s) of an end."""
        out: list[Touch] = []
        w = max(1, int(PEAK_S * self.sps))
        for slot in range(len(self.players.side)):
            if int(self.players.side[slot]) != end:
                continue
            got = [self.says(slot, f) for f in range(a, b + 1)]
            v = np.array([g[0] for g in got])
            last = -w - 1
            for i in range(len(v)):
                if v[i] > LEAST and i - last > w and v[i] >= v[max(0, i - w) : i + w + 1].max():
                    j = i  # the middle of the moments that look the same
                    while j + 1 < len(v) and v[j + 1] >= v[i] - 0.05:
                        j += 1
                    m = (i + j) // 2
                    out.append(Touch(a + m, slot, end, float(v[i]), got[m][1]))
                    last = j
        return out

    def last_before(self, f: int, end: int, until: int) -> Touch | None:
        """The likeliest touch by `end` between a shot at sample f and `until`, when there was one for sure."""
        a = f + int(SOONEST_S * self.sps)
        return max(self._peaks(end, a, until), key=lambda t: t.score, default=None) if until > a else None

    def follow(self, f: int, end: int, until: int) -> list[Touch]:
        """The touches after a shot by `end` at sample f, the two ends in turn: the likeliest series, empty when the
        shot was the last."""
        until = min(until, len(self.cands) - 1, f + int(LONGEST_S * self.sps))
        a = f + int(SOONEST_S * self.sps)
        if until <= a:
            return []
        node = [Touch(f, -1, end, 0.0, None)]
        node += sorted(self._peaks(0, a, until) + self._peaks(1, a, until), key=lambda t: t.f)
        best, back = [0.0] + [-np.inf] * (len(node) - 1), [-1] * len(node)
        for j in range(1, len(node)):
            for i in range(j):
                gap = (node[j].f - node[i].f) / self.sps
                if node[i].end == node[j].end or not SOONEST_S <= gap <= LATEST_S:
                    continue
                v = best[i] + node[j].score - TOUCH_COST - float(np.interp(gap, GAPS_S, GAP_COST))
                if v > best[j]:
                    best[j], back[j] = v, i
        j = int(np.argmax(best))
        out = []
        while j > 0:
            out.append(node[j])
            j = back[j]
        return out[::-1]
