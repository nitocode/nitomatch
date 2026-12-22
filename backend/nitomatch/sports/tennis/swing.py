"""How fast the players' hands move: whoever hits the ball swings.

The far player of a low camera is seen well when the ball in front of them is not. Their hands, against their own
body, are three times as fast at a shot as at any other moment, and the other player's are quiet just then. How fast
depends on the player and on how large they are in the picture, so it is learnt from the surest shots of the video
(`Swings.learn`), and says how likely a shot is at a given moment (a log-likelihood ratio, like the sound's).
"""

from __future__ import annotations

import numpy as np

L_SHO, R_SHO, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12
OVER_S = 0.066  # the speed is measured over two pictures of a 30 fps video
NEAR_S = 0.12  # the hands are at their fastest within this of the contact
AROUND_S = 0.35  # a shot's own movement, before and after
MIN_HITS = 6
AT_HITS, SPREAD = 4.3, 0.42  # body heights per second at a shot, and the spread of its logarithm: until learnt
LEAST, MOST = -2.0, 1.6


def _rolling_median(x: np.ndarray, half: int) -> np.ndarray:
    """NaN-aware running median, every `half` samples and joined by lines: a body's height changes slowly."""
    at = np.arange(0, len(x) + half, half)
    v = np.full(len(at), np.nan)
    for i, c in enumerate(at):
        w = x[max(0, c - half) : c + half + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 3:
            v[i] = np.median(w)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full(len(x), np.nan)
    return np.interp(np.arange(len(x)), at[ok], v[ok])


def hand_speed(kpts: np.ndarray, bbox: np.ndarray, sps: float) -> np.ndarray:
    """(n,) speed of the faster wrist against the middle of the body, in body heights per second (NaN: not seen)."""
    n = len(kpts)
    k = kpts.astype(np.float64)
    tall = _rolling_median(bbox[:, 3].astype(np.float64) - bbox[:, 1], max(3, int(round(0.5 * sps))))
    trunk = k[:, [L_SHO, R_SHO, L_HIP, R_HIP]]
    seen = (trunk[..., 2] > 0.3) & np.isfinite(trunk[..., 0])
    count = seen.sum(axis=1)
    middle = np.where(seen[..., None], np.nan_to_num(trunk[..., :2]), 0.0).sum(axis=1) / np.maximum(count, 1)[:, None]
    d = max(1, int(round(OVER_S * sps / 2)))
    best = np.full(n, np.nan)
    if n <= 2 * d:
        return best
    for w in (L_WR, R_WR):
        q = (k[:, w, :2] - middle) / np.maximum(tall, 1.0)[:, None]
        q[(count < 2) | ~(k[:, w, 2] > 0.2) | ~np.isfinite(tall)] = np.nan
        v = np.full(n, np.nan)
        v[d:-d] = np.hypot(*(q[2 * d :] - q[: -2 * d]).T) * sps / (2 * d)
        best = np.fmax(best, v)
    return best


def _widest(x: np.ndarray, half: int) -> np.ndarray:
    """The largest value within `half` samples (NaN only where nothing is seen)."""
    p = np.pad(np.where(np.isfinite(x), x, -1.0), half, constant_values=-1.0)
    m = np.lib.stride_tricks.sliding_window_view(p, 2 * half + 1).max(axis=1)
    return np.where(m >= 0, m, np.nan)


class Swings:
    def __init__(self, players, sps: float):
        k = players.pos.shape[0]
        half = max(1, int(round(NEAR_S * sps)))
        # the logarithm of the fastest the hands of each player are around each sample
        self.fast = np.stack(
            [
                np.log(np.maximum(_widest(hand_speed(players.kpts[s], players.bbox[s], sps), half), 0.05))
                for s in range(k)
            ]
        )
        self.sps = sps
        self.usual = [self._usual(v) for v in self.fast]
        self.hits = [(float(np.log(AT_HITS)), SPREAD)] * k

    @staticmethod
    def _usual(v: np.ndarray) -> tuple[float, float] | None:
        v = v[np.isfinite(v)]
        return (float(np.median(v)), max(0.4, float(np.std(v)))) if len(v) else None

    def learn(self, hits: list[tuple[int, float]]) -> None:
        """`hits`: (slot, sample) of the surest shots of the video."""
        for s in range(len(self.fast)):
            f = [int(np.clip(round(f), 0, self.fast.shape[1] - 1)) for slot, f in hits if slot == s]
            v = self.fast[s, f] if f else np.zeros(0)
            v = v[np.isfinite(v)]
            if len(v) >= MIN_HITS:
                self.hits[s] = (float(np.median(v)), SPREAD)
                # in a long rally the player is always about to hit: away from their shots only
                away = np.ones(self.fast.shape[1], bool)
                for i in f:
                    away[max(0, i - int(AROUND_S * self.sps)) : i + int(AROUND_S * self.sps) + 1] = False
                if away.sum() >= self.sps:
                    self.usual[s] = self._usual(self.fast[s, away]) or self.usual[s]

    def says(self, slot: int, f: float) -> float:
        """What the hands of a player say of a shot of theirs at sample f (log-likelihood ratio, 0: nothing)."""
        i = int(round(f))
        if not 0 <= i < self.fast.shape[1] or self.usual[slot] is None or not np.isfinite(self.fast[slot, i]):
            return 0.0
        (m1, s1), (m0, s0) = self.hits[slot], self.usual[slot]
        if m1 < m0 + 0.3:  # hands no faster at the shots read than at any other time: they tell nothing
            return 0.0
        fast = float(self.fast[slot, i])
        v = float(np.clip(fast, m0, m1))  # faster than a shot is still a shot
        got = 0.5 * ((v - m0) / s0) ** 2 - 0.5 * ((v - m1) / s1) ** 2 + float(np.log(s0 / s1))
        return float(np.clip(got - 2.0 * max(0.0, m0 - fast), LEAST, MOST))
