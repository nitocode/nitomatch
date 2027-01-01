"""Whether the game goes on while nobody sees the ball: a player in front of the camera may hide it for a second or two.

The ball alone does not tell a point that is over from a ball that is hidden. The players do: while a point is played,
neither of them stops. Once it is over one of them soon stands still, or both straighten up and slow down. How much
one moves is their own (age, level, how far they play from the table), so each is compared with what they do during the
long rallies of the same video.

Moving is not playing, though: a player who fetches the ball walks and bends as much as one who plays. So the ball
must have been hidden: somebody stood between the camera and the table. And that no serve came next has to be known
too (events.py).
"""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from . import ready
from .reading import Eye
from .table import FLOOR_Z, LENGTH, WIDTH

HIPS = (11, 12)
LIMBS = (7, 8, 9, 10, 13, 14, 15, 16)  # elbows, wrists, knees, ankles
HZ = 10.0  # the players are looked at this many times a second
AROUND = 2  # looks before and after one that are read with it: half a second
STILL = 0.35  # of the usual movement in a rally: under it, a player stands still
LIVELY = 0.40  # ... and over it, nobody is getting ready to serve or to receive
STRAIGHT, SLOW = 1.09, 0.65  # of the usual stature and movement: straighter and slower, nobody plays
LEARNT_S = 3.0  # seconds of long rallies needed to know how a player moves
UNKNOWN_S = 0.6  # neither player seen for longer: nothing can be said
# where the ball may be over the table, to tell how much of it a player hides
OVER = np.array([(x, y, 0.15) for x in np.linspace(0.05, WIDTH - 0.05, 7) for y in np.linspace(0.1, LENGTH - 0.1, 11)])
JOINTS = 6  # seen, at least, to know the outline of a player
FLESH = 0.06  # of a player's height: how far the body goes around the joints


class Going:
    """How the players move, all along the video. `rallies`: the (first, last) frames of its long rallies."""

    def __init__(self, players, cam, fps: float, rallies: list[tuple[float, float]]):
        n = players.kpts.shape[1]
        self.fps, self.players, self.eye = fps, players, Eye(cam)
        self.slots = [players.slots(end)[0] for end in (0, 1)]
        self.at = np.unique(np.arange(0, n, fps / HZ).round().astype(int).clip(0, max(0, n - 1)))
        playing = np.zeros(len(self.at), bool)
        for a, b in rallies:
            playing |= (self.at >= a) & (self.at <= b)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a player not seen: NaN
            self.high = _usual(_calm(ready.stature(players, cam)[:, self.at]), playing)
            self.fast = _usual(_calm(self._limbs(players, cam)), playing)

    def _limbs(self, players, cam) -> np.ndarray:
        """(slots, looks): how fast the arms and legs go around the body, in metres a second."""
        k = players.kpts[:, self.at]
        xy = np.where(k[..., 2:] > ready.SEEN, k[..., :2], np.nan)
        limbs = xy[:, :, LIMBS] - np.nanmean(xy[:, :, ready.SHOULDERS + HIPS], axis=2)[:, :, None]
        eye = Eye(cam)
        feet = np.concatenate([players.pos[:, self.at], np.full((*k.shape[:2], 1), FLOOR_Z)], axis=2)
        metre = np.linalg.norm(eye.P[0, :3]) / np.maximum(np.linalg.norm(feet - eye.c, axis=2), 0.5)
        out = np.full(k.shape[:2], np.nan)
        step = np.nanmean(np.linalg.norm(np.diff(limbs, axis=1), axis=3), axis=2)
        out[:, :-1] = step / metre[:, 1:] / (np.diff(self.at) / self.fps)
        return out

    def through(self, a: float, b: float, still: float = STILL) -> bool:
        """Whether the players were seen playing all the way from frame `a` to frame `b`, neither moving less than
        `still`."""
        i = (self.at >= a) & (self.at <= b)
        fast, high = self.fast[:, i], self.high[:, i]
        known = np.isfinite(fast).any(axis=0)
        if not known.any() or _longest(~known) > UNKNOWN_S * HZ:
            return False
        fast, high = fast[:, known], np.where(np.isfinite(high[:, known]), high[:, known], 1.0)
        calmest = np.nanmin(fast, axis=0)
        seen = np.isfinite(fast)
        stature = (high * seen).sum(axis=0) / seen.sum(axis=0)
        return not ((calmest < still) | ((stature > STRAIGHT) & (calmest < SLOW))).any()

    def hiding(self, a: float, b: float) -> float:
        """How much of the table a player stood in front of, 0 to 1, on average over the second when it was most, from
        frame `a` to frame `b`. The whole time would say less: the ball may be back in sight long before a stroke is
        read."""
        over, away = self.eye.project(OVER), np.linalg.norm(OVER[:, :2] - self.eye.c[:2], axis=1)
        shares = []
        for f in self.at[(self.at >= a) & (self.at <= b)]:
            hidden = np.zeros(len(OVER), bool)
            for k, feet in zip(self.players.kpts[:, f], self.players.pos[:, f]):
                k = k[k[:, 2] > ready.SEEN, :2]
                nearer = np.linalg.norm(feet - self.eye.c[:2]) < away  # the table hides whoever stands behind it
                if len(k) < JOINTS or not nearer.any():
                    continue
                body = cv2.convexHull(k.astype(np.float32))
                room = -FLESH * float(np.ptp(k[:, 1]))
                hidden |= nearer & [cv2.pointPolygonTest(body, (float(x), float(y)), True) > room for x, y in over]
            shares.append(hidden.mean())
        if not shares:
            return 0.0
        wide = min(len(shares), int(HZ))
        return float(np.convolve(shares, np.ones(wide) / wide, "valid").max())

    def during(self, end: int, a: float, b: float) -> tuple[float, float]:
        """How much the player at `end` moved and how high they stood from frame `a` to frame `b`, on average, against the long
        rallies. NaN: unknown."""
        i = (self.at >= a) & (self.at <= b)
        slot = self.slots[end]
        return tuple(float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan
                     for x in (self.fast[slot, i], self.high[slot, i]))  # fmt: skip


def _calm(x: np.ndarray) -> np.ndarray:
    """The median of each look and those around it, over the known ones."""
    wide = np.pad(x, ((0, 0), (AROUND, AROUND)), constant_values=np.nan)
    return np.nanmedian(np.lib.stride_tricks.sliding_window_view(wide, 2 * AROUND + 1, axis=1), axis=2)


def _usual(x: np.ndarray, playing: np.ndarray) -> np.ndarray:
    """Each player's values over what they are in the long rallies, NaN when too little is known of these."""
    learnt = np.where(playing, x, np.nan)
    enough = np.isfinite(learnt).sum(axis=1) >= LEARNT_S * HZ
    return x / np.where(enough, np.nanmedian(learnt, axis=1), np.nan)[:, None]


def _longest(x: np.ndarray) -> int:
    """The most True in a row."""
    edge = np.flatnonzero(np.diff(np.r_[0, x.astype(int), 0]))
    return int((edge[1::2] - edge[::2]).max(initial=0))
