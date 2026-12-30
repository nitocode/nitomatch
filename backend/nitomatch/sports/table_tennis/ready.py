"""Whether anybody is playing: the ball knocked back to the server between two points is not a rally.

It goes over the net and bounces once on each side, as a serve does, so the ball alone does not tell. The players do:
nobody waits for a serve, or serves, standing straight. How far one bends is their own (age, level, a bad knee), so
nothing is asked of a pose by itself: a short rally is left out when the two players together stand straighter than
they do in the long rallies of the same video, which cannot be anything else.

It also works the other way: a rally of which little was seen counts when its players are ready to play.
"""

from __future__ import annotations

import numpy as np

from .reading import Eye

SHOULDERS, ANKLES = (5, 6), (15, 16)
SEEN = 0.3  # confidence of a joint
TALL = 0.9  # quantile of a player's height over the video: standing straight
LONG = 3  # strokes: such a rally is one
ENOUGH = 5  # long rallies needed to know how the players stand, and leave out those who stand straight
MANY = 20  # ... and to know it so well that a rally hardly seen counts: most of a match
USUAL = 0.95  # quantile of the long rallies' stances
MARGIN = 0.035  # of a stature: that much straighter than it, nobody is playing
SURE_SCORE = 2.2  # what a rally must be worth to count when its players say nothing
ALONE_SCORE = 1.6  # ... and one of a single stroke when they are ready: a server bounces the ball before serving
BEFORE_S, AFTER_S = 0.2, 0.8  # around a rally's first stroke, the moment its players are looked at


def stature(players, cam) -> np.ndarray:
    """(slots, frames): how high the shoulders are over the feet, 1 when the player stands straight, NaN unknown."""
    eye = Eye(cam)
    k = players.kpts
    size = np.linalg.norm(k[:, :, SHOULDERS, :2].mean(axis=2) - k[:, :, ANKLES, :2].mean(axis=2), axis=2)
    size[~(k[:, :, SHOULDERS + ANKLES, 2] > SEEN).all(axis=2)] = np.nan
    feet = np.concatenate([players.pos, np.zeros((*players.pos.shape[:2], 1))], axis=2)
    size *= np.linalg.norm(feet - eye.c, axis=2)  # the same person is smaller further away
    for s in size:
        if np.isfinite(s).any():
            s /= np.nanquantile(s, TALL)
    return size


def stance(size: np.ndarray, f: float, fps: float) -> float:
    """The mean stature of the two players around frame `f`, NaN unless both are seen."""
    a, b = max(0, int(f - BEFORE_S * fps)), int(f + AFTER_S * fps) + 1
    if not np.isfinite(size[:, a:b]).any(axis=1).all():
        return np.nan
    return float(np.nanmedian(size[:, a:b], axis=1).mean())


def played(rallies: list, players, cam, fps: float) -> list:
    """`rallies` without the short ones during which the players stand straight, nor the doubtful ones during which
    they are not known to be ready."""
    if not rallies:
        return []
    size = stature(players, cam)
    at = np.array([stance(size, r.f0, fps) for r in rallies])
    long = np.array([len(r.strokes) >= LONG for r in rallies], bool)
    sure = np.array([r.score >= SURE_SCORE for r in rallies], bool)
    fair = np.array([len(r.strokes) > 1 or r.score >= ALONE_SCORE for r in rallies], bool)
    known = at[long & sure & np.isfinite(at)]
    if len(known) < ENOUGH:
        return [r for r, ok in zip(rallies, sure) if ok]
    limit = np.quantile(known, USUAL) + MARGIN
    keep = np.where(sure, long | ~(at > limit), fair & (at <= limit) & (len(known) >= MANY))
    return [r for r, ok in zip(rallies, keep) if ok]
