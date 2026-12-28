"""The ball's picture path cut into arcs.

Between two contacts a ball flies along a smooth curve, in the picture as in space; a bounce, a stroke or the net
breaks it. The path is cut where a chain of short parabolas explains it best: exact dynamic programming over all the
ways of cutting it, each arc costing its misfit and each cut a fixed price (`CUT`). Nothing depends on a threshold on
the angle, so a fast flat bounce, which hardly bends the path, is found as well as a drop shot's.

A stroke that follows a bounce at once leaves an arc of two samples at 30 frames a second, and no price suits every
ball. So the reader also asks for a fine cut: the breaks found only that way are offered as `MAYBE`, it may use them and
owes nothing for those it leaves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ball import Track

CUT = 14.0  # in variances of the ball's place
FINE_CUT, FINE_SHORT = 5.0, 2  # the same as CUT and SHORT, to find the breaks that may be
LONGEST_S = 0.75  # an arc longer than this is cut in two: perspective bends it
SHORT = 3  # samples
MAYBE = -1  # the piece of a break that may be none
APART = 0.7  # frames: closer than this to a sure break, it is the same one


@dataclass
class Arc:
    f0: float  # where it starts and ends (frames): where it meets its neighbours, or its first and last samples
    f1: float
    at: float  # the time its polynomials are written around
    cx: np.ndarray  # x(t) = cx[0] + cx[1] (t - at) + cx[2] (t - at)^2, pixels and frames
    cy: np.ndarray
    n: int
    rms: float

    def xy(self, f: float) -> np.ndarray:
        u = f - self.at
        return np.array([c[0] + c[1] * u + c[2] * u * u for c in (self.cx, self.cy)])

    def v(self, f: float) -> np.ndarray:
        u = f - self.at
        return np.array([c[1] + 2 * c[2] * u for c in (self.cx, self.cy)])


@dataclass
class Break:
    """Where two arcs meet, or where one starts or ends."""

    f: float
    xy: np.ndarray
    vb: np.ndarray  # picture velocity before and after, pixels a frame (NaN: no arc on that side)
    va: np.ndarray
    piece: int  # stretch of path it belongs to, or MAYBE
    slack: float = 0.5  # frames it may be off


def noise(tr: Track, fs: np.ndarray) -> np.ndarray:
    """How far (pixels) the ball may be from where it was seen: more when faint, and when it is a long smear."""
    xy = tr.xy[fs]
    speed = np.zeros(len(fs))
    if len(fs) > 1:
        d = np.hypot(*np.diff(xy, axis=0).T) / np.maximum(np.diff(fs), 1)
        speed = np.minimum(np.r_[d[0], d], np.r_[d, d[-1]])
    return 1.4 + 1.6 * (1.0 - np.clip(tr.score[fs], 0, 1)) + 0.09 * speed


def stretches(tr: Track, max_gap: int, leap: float) -> list[np.ndarray]:
    """The frames seen, by stretch without a long hole nor a leap."""
    fs = np.flatnonzero(tr.seen)
    if not len(fs):
        return []
    gap = np.diff(fs)
    far = np.hypot(*np.diff(tr.xy[fs], axis=0).T) / np.maximum(gap, 1) > leap
    return [s for s in np.split(fs, np.flatnonzero((gap > max_gap) | far) + 1) if len(s) >= SHORT]


def cut(tr: Track, fs: np.ndarray, fps: float, price: float = CUT, short: int = SHORT) -> list[Arc]:
    """The arcs of one stretch of path, of `short` samples or more, each cut costing `price`."""
    n = len(fs)
    t = fs.astype(float)
    xy, w = tr.xy[fs], 1.0 / noise(tr, fs) ** 2
    longest = max(8, int(round(LONGEST_S * fps)))
    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    back = np.zeros(n + 1, int)
    for i in range(n - short + 1):  # the arc starts at sample i
        if not np.isfinite(best[i]):
            continue
        m = min(n, i + 2 * longest) - i
        u = t[i : i + m] - t[i]
        keep = u <= longest
        m = int(keep.sum())
        if m < short:
            continue
        costs = _growing(u[:m], xy[i : i + m], w[i : i + m])
        ends = np.arange(i + short, i + m + 1)
        val = best[i] + costs[short - 1 :] + price
        up = val < best[ends]
        best[ends[up]], back[ends[up]] = val[up], i
    if not np.isfinite(best[n]):
        return []
    cuts, j = [n], n
    while j > 0:
        j = int(back[j])
        cuts.append(j)
    cuts = cuts[::-1]
    arcs = [_arc(t[a:b], xy[a:b], w[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    for a, b in zip(arcs[:-1], arcs[1:]):
        a.f1 = b.f0 = _meet(a, b)
    return arcs


def _growing(u: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The misfit (in variances) of the parabola through the first k samples, for every k."""
    s = max(float(u[-1]), 1.0)
    A = np.stack([np.ones_like(u), u / s, (u / s) ** 2], axis=1)
    N = np.cumsum(w[:, None, None] * A[:, :, None] * A[:, None, :], axis=0)
    B = np.cumsum(w[:, None, None] * A[:, :, None] * p[:, None, :], axis=0)
    C = np.cumsum((w[:, None] * p * p).sum(axis=1))
    N = N + np.diag([1e-9, 1e-9, 2e-3])  # three samples: the curvature stays small
    X = np.linalg.solve(N, B)
    return np.maximum(C - (B * X).sum(axis=(1, 2)), 0.0)


def _arc(t: np.ndarray, p: np.ndarray, w: np.ndarray) -> Arc:
    at = float(t.mean())
    u = t - at
    A = np.stack([np.ones_like(u), u, u * u], axis=1)
    if len(t) < 4:
        A = A[:, :2]
    c, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], p * np.sqrt(w)[:, None], rcond=None)
    c = np.vstack([c, np.zeros((3 - len(c), 2))])
    r = p - np.stack([np.ones_like(u), u, u * u], axis=1) @ c
    return Arc(float(t[0]), float(t[-1]), at, c[:, 0], c[:, 1], len(t), float(np.sqrt((r**2).sum(1).mean())))


def _meet(a: Arc, b: Arc) -> float:
    """When two arcs in a row are closest, between a frame before the end of the first and one after the start of the
    second."""
    ts = np.linspace(a.f1 - 1.0, b.f0 + 1.0, 41)
    d = [np.hypot(*(a.xy(t) - b.xy(t))) + 0.15 * abs(t - (a.f1 + b.f0) / 2) for t in ts]
    return float(ts[int(np.argmin(d))])


def _between(a: Arc, b: Arc, piece: int) -> Break:
    f = a.f1
    return Break(f, (a.xy(f) + b.xy(f)) / 2, a.v(f), b.v(f), piece)


def breaks(tr: Track, fps: float, reach: float, fine: bool = False) -> tuple[list[Break], list[np.ndarray]]:
    """Every break of the path, in time order, and the stretches they belong to. `fine`: with those that may be none."""
    nan = np.full(2, np.nan)
    out: list[Break] = []
    kept = []
    for fs in stretches(tr, max(2, int(round(0.12 * fps))), reach):
        arcs = cut(tr, fs, fps)
        if not arcs:
            continue
        k = len(kept)
        kept.append(fs)
        a = arcs[0]
        out.append(Break(a.f0, a.xy(a.f0), nan, a.v(a.f0), k, 2.0))
        sure = [_between(a, b, k) for a, b in zip(arcs[:-1], arcs[1:])]
        out += sure
        if fine:
            short = cut(tr, fs, fps, FINE_CUT, FINE_SHORT)
            known = np.array([arcs[0].f0, *(b.f for b in sure), arcs[-1].f1])
            maybe = [_between(a, b, MAYBE) for a, b in zip(short[:-1], short[1:])]
            out += [b for b in maybe if np.abs(known - b.f).min() > APART]
        a = arcs[-1]
        out.append(Break(a.f1, a.xy(a.f1), a.v(a.f1), nan, k, 2.0))
    out.sort(key=lambda b: b.f)
    return out, kept
