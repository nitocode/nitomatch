"""Who stands at which end, from the outfits.

The score says when the players change ends, but it is read from the points and may be wrong; the colours of a shirt
and shorts are not. For every point, the outfit seen at end A and the one seen at end B make one description; over
the video these descriptions fall in two groups when the players changed ends, in one when they did not. The groups
do not say who is who (that comes from the score, or from the owner), only that the player at the camera's end is the
same as during the first point, or the other one.
"""

from __future__ import annotations

import numpy as np

from .players import LOOK_EVERY

MIN_APART = 1.6  # distance between the two groups, in spreads of a group


def _look(players, end: int, f0: int, f1: int) -> np.ndarray | None:
    """The outfit(s) of an end during a point: square root of the mean histogram (Hellinger's space)."""
    if players.looks is None or not players.looks.shape[2]:
        return None
    a, b = f0 // LOOK_EVERY, f1 // LOOK_EVERY + 1
    rows = [players.looks[s, a:b].astype(np.float64) for s in range(len(players.side)) if int(players.side[s]) == end]
    x = np.concatenate(rows) if rows else np.zeros((0, 1))
    x = x[np.isfinite(x[:, 0])]
    if len(x) < 2:
        return None
    m = np.median(x, axis=0)
    return np.sqrt(np.clip(m, 0, None) / max(m.sum(), 1e-9))


def _two_groups(X: np.ndarray) -> np.ndarray | None:
    """The best split of the points in two groups of at least two (two means, started from every pair of points: a
    point seen badly must not make a group of its own)."""
    best = None
    gap = np.linalg.norm(X[:, None] - X[None], axis=2)
    for i in range(len(X)):
        for j in range(i + 1, len(X)):
            lab = gap[j] < gap[i]
            for _ in range(10):
                if min(lab.sum(), (~lab).sum()) < 2:
                    break
                d = np.stack([np.linalg.norm(X - X[lab == g].mean(axis=0), axis=1) for g in (False, True)])
                new = d[1] < d[0]
                if (new == lab).all():
                    break
                lab = new
            if min(lab.sum(), (~lab).sum()) < 2:
                continue
            within = sum(np.linalg.norm(X[lab == g] - X[lab == g].mean(axis=0), axis=1).sum() for g in (False, True))
            if best is None or within < best[0]:
                best = (within, lab)
    return None if best is None else best[1]


def swapped(players, spans: list[tuple[int, int]]) -> list[tuple[bool, float] | None]:
    """For each point (first and last sample): whether the ends are swapped against the first point seen, and how
    sure that is. None where the outfits do not tell."""
    out: list[tuple[bool, float] | None] = [None] * len(spans)
    looks = [(_look(players, 0, a, b), _look(players, 1, a, b)) for a, b in spans]
    idx = [i for i, (p, q) in enumerate(looks) if p is not None and q is not None]
    if len(idx) < 4:
        return out
    X = np.array([np.r_[looks[i][0], looks[i][1]] for i in idx])
    lab = _two_groups(X)
    if lab is None:
        return out
    m0, m1 = X[~lab].mean(axis=0), X[lab].mean(axis=0)
    spread = float(np.sqrt(np.mean([np.sum((x - (m1 if g else m0)) ** 2) for x, g in zip(X, lab)])))
    apart = float(np.linalg.norm(m1 - m0)) / max(spread, 1e-6)
    # the player leaving one end arrives at the other: the two groups must look like each other, ends exchanged
    k = X.shape[1] // 2
    crossed = np.linalg.norm(m0[:k] - m1[k:]) + np.linalg.norm(m1[:k] - m0[k:])
    straight = np.linalg.norm(m0[:k] - m0[k:]) + np.linalg.norm(m1[:k] - m1[k:])
    if apart < MIN_APART or crossed > straight:
        return out
    first = bool(lab[0])
    for j, i in enumerate(idx):
        d0, d1 = np.linalg.norm(X[j] - m0), np.linalg.norm(X[j] - m1)
        sure = 0.5 + 0.49 * min(1.0, 2.0 * abs(d0 - d1) / max(d0 + d1, 1e-9))
        out[i] = (bool(lab[j]) != first, float(sure))
    return out
