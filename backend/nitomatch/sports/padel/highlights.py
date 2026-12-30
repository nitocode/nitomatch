"""On-court evidence for edited rallies without a readable scoreboard."""

import numpy as np

from .contacts import approach, speed
from .court import NET_Y


def opener(hits, signs, lo, hi, serving):
    """Recover a cropped serve from the forward run or a missing first return."""
    from .events import Rally, _add
    from .touch import Touch

    pl, s = signs.players, signs.sps
    if serving is None or not hits:
        return hits
    # Ignore displacement at the edit itself.
    hits = [h for h in hits if not lo or h.f - lo > 0.15 * s] or hits
    first = hits[0]
    if first.end == serving and abs(first.pos[1] - NET_Y) > 6.5:
        # Preparatory taps at the service line before the actual serve.
        while (
            len(hits) > 1
            and hits[1].end == serving
            and abs(hits[1].pos[1] - NET_Y) > 6.5
            and hits[1].f - lo < 5 * s
            and (hits[1].score > 1.5 or (hits[0].touch and not hits[1].touch and hits[1].f - hits[0].f < s))
        ):
            hits.pop(0)
        return hits
    candidates = []
    for k in np.flatnonzero(pl.side == serving):
        for f in range(lo + round(0.2 * s), min(lo + round(5 * s), first.f - round(0.65 * s))):
            depth = abs(pl.pos[k, f, 1] - NET_Y)
            if not 6.8 < depth < 9 or not np.all(abs(pl.pos[pl.side != serving, f, 1] - NET_Y) > 6):
                continue
            v = speed(signs.swings, k, f)
            if v > 3 and approach(pl, k, f, s) > 1.5:
                candidates.append((v, f, int(k)))
    if candidates:
        _, f, k = max(candidates)
        start = Rally([], f)
        _add(start, [Touch(f, k, serving, 1.0, None)], signs)
        hits[:0] = start.hits
    return hits


def verdict(r, signs):
    """A clipped net failure, a deep unreturned ball, or weaker positional evidence."""
    if r.incomplete:
        r.end_won, r.sure, r.outcome = None, 0.5, "unknown"
        return
    s, cam, pl = signs.sps, signs.cam, signs.players
    hi = r.visual_cut
    lo = max(r.f0, hi - round(2 * s))
    last = r.hits[-1]
    r.fault = False

    def decide(end, confidence, how="unknown"):
        r.end_won, r.sure, r.outcome = int(end), confidence, how

    net = signs.net
    if net is not None:
        mask = (net.f >= lo) & (net.f < hi) & (abs(net.z) < 0.43)
        frames = net.f[mask]
        if len(frames) >= 0.3 * s and frames[-1] > hi - 0.6 * s and np.ptp(net.x[mask]) < 2.5:
            # The last contact needs to be close enough to explain the drop.
            if 0 < frames[0] - last.f < 1.55 * s:
                decide(1 - last.end, 0.83, "net")
                return
    # A low ball continuing through the near half, without another swing.
    trail = [(f, a[0] / cam.width, a[1] / cam.height) for f in range(max(lo, last.f + 1), hi) for a in signs.cands[f]]
    if len(trail) >= 4:
        deep = [f for f, x, y in trail if y > 0.58 and 0 < x < 1]
        if deep and sum(y > 0.47 for _, x, y in trail) >= 3 and last.end == 1:
            decide(1, 0.74, "in")
            return
        # A low passing shot escaping past the near defenders.
        if (
            len(deep) >= 2
            and any(min(x, 1 - x) < 0.06 and y > 0.55 for _, x, y in trail)
            and any(0.38 < y < 0.5 for _, x, y in trail)
        ):
            decide(1, 0.72)
            return
    if r.twice or r.stopped:
        return
    # An attack from a team established at net against two deep defenders.
    depth = abs(pl.pos[:, lo : hi - round(0.4 * s), 1] - NET_Y)
    if depth.size and all(np.any(pl.side == e) for e in (0, 1)):
        diff = np.mean(depth[pl.side == 0], axis=0) - np.mean(depth[pl.side == 1], axis=0)
        finite = diff[np.isfinite(diff)]
        if len(finite) > 0.5 * s and abs(np.median(finite)) > 2 and (last.f < hi - 1.6 * s or r.outcome == "unknown"):
            margin = np.median(finite)
            if last.end != int(margin > 0) and last.f > hi - 2.5 * s and len(trail) < 0.5 * s and len(trail) > 1:
                return
            decide(margin > 0, float(min(0.76, 0.52 + 0.05 * abs(margin))))
