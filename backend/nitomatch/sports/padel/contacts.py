"""Padel contact evidence independent of the ball fit.

A serve usually leaves the player moving forward, unlike an overhead taken
on the retreat. At rest the players also tap balls between the two ends.
Use both wrists relative to the trunk to test for a real swing.
"""

import numpy as np

from .court import NET_Y


def speed(swings, slot, f):
    return float(np.exp(swings.fast[slot, int(round(f))]))


def approach(players, slot, f, sps):
    """Metres towards the net in the next second, positive on either side."""
    y = players.pos[slot, :, 1]
    i = int(round(f))
    j = min(len(y) - 1, i + round(0.95 * sps))
    if not np.isfinite(y[i] + y[j]):
        return 0.0
    return float(abs(y[i] - NET_Y) - abs(y[j] - NET_Y))


def weigh(events, players, swings, sps):
    for e in events:
        if e.slot < 0:
            continue
        v = speed(swings, e.slot, e.f)
        if np.isfinite(v):
            e.score += float(np.interp(v, [0.7, 2.2, 4.5], [-1.25, 0, 0.48]))
        if e.serve:
            advance = approach(players, e.slot, e.f, sps)
            opponents = players.pos[players.side != e.end, int(round(e.f)), 1]
            # Both opponents already at the net: this is a defence, not a serve.
            both_up = len(opponents) >= 2 and np.all(abs(opponents - NET_Y) < 5.5)
            if both_up or advance < -0.75 or v < 1.5:
                e.serve = 0.0
            elif advance > 1 and v > 2.5:
                e.serve = min(1.0, e.serve + 0.3)
                e.score += 0.5


def active(rally, swings):
    """Reject short tracks of a loose ball when reliable poses show no swing."""
    if len(rally.hits) > 5:
        return True
    v = np.array([speed(swings, h.slot, h.f) for h in rally.hits])
    observed = v[np.isfinite(v)]
    return len(observed) < 2 or observed.max() >= 2.6 or np.median(observed) > 1.9


def deduplicate(rally, swings, sps):
    """When the ball passes a stationary player, two apparent hits can
    interrupt one lob. Require a short round trip, a quiet wrist and a high
    projected contact. Retain the better supported hit of the other side.
    """
    hits = rally.hits
    i = 1
    while i + 1 < len(hits):
        a, b, c = hits[i - 1 : i + 2]
        if (
            a.end == c.end != b.end
            and not a.serve
            and not c.serve
            and (c.f - a.f) < 0.85 * sps
            and b.p is not None
            and b.p[2] > 2
            and speed(swings, b.slot, b.f) < 1.4
            and speed(swings, c.slot, c.f) > speed(swings, a.slot, a.f)
        ):
            c.bounced = a.bounced
            del hits[i - 1 : i + 1]
            continue
        i += 1


def hand_height(players, slot, f, sps):
    """Highest reliable wrist above shoulder level, in body heights.
    The off-hand is frequently occluded by the torso at impact.
    """
    part = slice(max(0, f - round(0.24 * sps)), f + round(0.10 * sps) + 1)
    pose = players.kpts[slot, part]
    boxes = players.bbox[slot, part]
    scale = boxes[:, 3] - boxes[:, 1]
    shoulders, wrists = pose[:, 5:7], pose[:, 9:11]
    valid = (scale > 12) & (shoulders[:, :, 2].min(axis=1) > 0.3)
    y = (shoulders[:, :, 1].mean(axis=1)[:, None] - wrists[:, :, 1]) / np.maximum(scale[:, None], 1.0)
    good = valid[:, None] & (wrists[:, :, 2] > 0.3) & np.isfinite(y)
    return float(y[good].max()) if good.any() else None


def technique(h, prev, players, sps):
    """Coarse shot family for aerial contacts. A floor hypothesis from a
    single camera is weak evidence when the ball is intercepted at net.
    """
    if h.p is None or h.detail.get("wall"):
        return None
    high = hand_height(players, h.slot, h.f, sps)
    if high is None:
        return None
    z = h.p[2]
    depth = abs(h.pos[1] - NET_Y)
    if prev is not None and h.touch and h.p[2] == 1 and high > 0.2 and h.f - prev.f > 1.3 * sps:
        return "smash"
    if high > 0.16 and (z >= 2.0 or (z >= 1.75 and depth < 3.2)) and (not h.bounced or z > 2.45):
        return "smash"
    # A lob taken overhead can be smashed even from the back glass.
    if high > 0.2 and not h.bounced and z > 1.7 and prev is not None and prev.kind == "lob":
        return "smash"
    if prev is not None and h.touch and high > 0.23 and prev.end != h.end and (h.f - prev.f) > 0.6 * sps:
        return "smash"
    if high > 0.23 and depth < 3 and not h.bounced and z > 1:
        return "smash"
    if prev is not None and h.touch and depth < 3.8 and not h.bounced and high < 0.16:
        return "volley"
    if (
        prev is not None
        and prev.end != h.end
        and depth < 4
        and 0.35 * sps < h.f - prev.f <= 0.7 * sps
        and 0.85 < z < 1.6
    ):
        return "volley"
    # A shoulder-high interception on a fast exchange is unlikely to have
    # bounced when the fitted incoming flight would run into the net.
    if (
        prev is not None
        and depth < 4.5
        and z >= 1.4
        and (h.f - prev.f) <= 1.05 * sps
        and prev.flight is not None
        and prev.flight.ok
        and prev.flight.net_clearance is not None
        and prev.flight.net_clearance < 0
    ):
        return "volley"
    if prev is not None and depth <= 4.5 and h.bounced and z > 0.8 and high > 0.04:
        if (h.f - prev.f) / sps < 1 and prev.landed and (h.f - prev.landed[0]) / sps > 0.18:
            return "volley"
    return None


def reconnect(rallies, players, swings, cuts, sps):
    """Repair fragmented play after fitting, without fitting fictitious long flights."""
    out = []
    for r in rallies:
        h = r.hits[0]
        prev = out[-1] if out else None
        if (
            prev
            and not (prev.visual_cut or r.visual_cut or prev.net or prev.stopped or prev.twice)
            and not any(prev.hits[-1].f < c <= h.f for c in cuts)
        ):
            last = prev.hits[-1]
            gap = (h.f - last.f) / sps
            # A quick apparent serve from the opposite end is a return.
            reply = last.end != h.end and 0.35 <= gap <= 1.8
            # An isolated defensive shot after a lob, with no run up to net.
            late = (
                last.end != h.end
                and 1.8 < gap <= 3.4
                and len(prev.hits) >= 3
                and len(r.hits) == 1
                and approach(players, h.slot, h.f, sps) < 0.4
                and speed(swings, h.slot, h.f) > 2.5
            )
            # After the ball disappears, both receivers have rushed the net.
            front = players.pos[players.side != h.end, h.f, 1]
            rush = (
                h.serve is False
                and len(r.hits) >= 3
                and len(prev.hits) >= 2
                and 0 < gap <= 8
                and len(front) >= 2
                and np.all(abs(front - NET_Y) < 4)
                and r.trust >= 4
            )
            if reply or late or rush:
                h.serve = False
                r.hits = prev.hits + r.hits
                r.server_end, r.deuce = prev.server_end, prev.deuce
                r.fault = False
                r.trust += prev.trust
                out.pop()
        out.append(r)
    return out


def credible(r, players, swings, sps):
    if len(r.hits) >= 3 or r.stopped or r.fault:
        return True
    h = r.hits[0]
    if len(r.hits) == 1:
        return r.trust >= 1.5 and r.f_end - h.f >= 0.35 * sps
    if (
        not np.isfinite(speed(swings, h.slot, h.f))
        and approach(players, h.slot, h.f, sps) < 0.3
        and r.hits[-1].flight is not None
        and r.hits[-1].flight.ok
        and r.hits[-1].flight.speed_kmh < 20
    ):
        return False
    return r.trust >= 1.5 or r.f_end - r.f0 >= 0.8 * sps


def opener(r, signs):
    """Recover the serve of a short edited sequence from the server's run.
    Only search immediately before an alternating chain with a recent cut.
    """
    from .touch import Touch

    h = r.hits[0]
    sps, pl = signs.sps, signs.players
    cuts = [c for c in signs.cuts if c <= h.f]
    if not cuts or h.f - cuts[-1] > 5 * sps or len(r.hits) < 3 or r.trust < 1.2:
        return None
    best = None
    for slot, end in enumerate(pl.side):
        if end == h.end:
            lo, hi = h.f - round(0.3 * sps), h.f
        else:
            lo, hi = h.f - round(1.75 * sps), h.f - round(0.8 * sps)
        for f in range(max(int(cuts[-1]), lo), hi + 1):
            if not 6.8 < abs(pl.pos[slot, f, 1] - NET_Y) < 9.7:
                continue
            receivers = pl.pos[pl.side != end, f, 1]
            if len(receivers) < 2 or not np.all(abs(receivers - NET_Y) > 6):
                continue
            v = speed(signs.swings, slot, f)
            run = approach(pl, slot, f, sps)
            if not (v > 2.2 and run > 1.5):
                continue
            if end == h.end:
                if slot == h.slot:
                    h.serve = True
                    return None
                continue
            high = hand_height(pl, slot, f, sps)
            if high is None or high > 0.15:
                continue
            score = min(v, 6) + run
            if best is None or score > best.score:
                best = Touch(f, slot, int(end), score, None)
    return best


def continuation(r, signs, until):
    """Two strong alternating swings after a lost ball, ending in an overhead.
    Restrict to edited footage with a visible serve and an imminent cut.
    """
    from .touch import Touch

    h, sps = r.hits[-1], signs.sps
    if len(r.hits) < 3 or not r.hits[0].serve or not r.twice or not any(h.f < c <= h.f + 9 * sps for c in signs.cuts):
        return []
    a = max(r.f_end, h.f + round(0.6 * sps))
    b = min(until, h.f + round(3.3 * sps))
    if b <= a:
        return []
    for t in signs._peaks(1 - h.end, a, b):
        if t.score < 2 or not speed(signs.swings, t.slot, t.f) >= 3:
            continue
        candidates = []
        for slot in np.flatnonzero(signs.players.side == h.end):
            for f in range(t.f + round(0.6 * sps), min(until, t.f + round(2 * sps))):
                v = speed(signs.swings, slot, f)
                if v > 5 and (hand_height(signs.players, slot, f, sps) or 0) > 0.23:
                    candidates.append((v, f, int(slot)))
        if candidates:
            _, f, k = max(candidates)
            return [t, Touch(f, k, h.end, 1.0, None)]
    return []


def finish(r, signs, limit):
    """Leave room for the last ball in play if tracking ends at the racket.
    Bound by the next cut or point, and never extend a confirmed stoppage.
    """
    h = r.hits[-1]
    if len(r.hits) < 2 or r.stopped or r.net or r.twice or r.f_end - h.f > 0.15 * signs.sps:
        return
    cut = next((c for c in signs.cuts if c > h.f), None)
    if cut is None or cut - h.f > 4 * signs.sps:
        return
    if h.touch or (h.flight is not None and h.flight.ok):
        r.f_end = max(r.f_end, min(int(cut) - 1, limit, h.f + round(0.6 * signs.sps)))


def high_arc(h, nxt, signs):
    """High outgoing arc from the back court with both ascent and descent.
    Use the net plane as a conservative reference near the apex.
    """
    if h.end or h.serve or h.pos[1] > 4 or nxt.f - h.f < 1.15 * signs.sps:
        return False
    s = signs.sps
    pts = [(i, a[0, 1]) for i, a in enumerate(signs.cands[h.f : min(nxt.f, h.f + round(1.6 * s))]) if len(a) == 1]
    if len(pts) < 0.65 * s:
        return False
    t, y = np.asarray(pts).T
    j = int(np.argmin(y))
    if not 0.3 * s < t[j] < 1.3 * s or j < 4 or len(y) - j < 5:
        return False
    ceiling = signs.cam.project(np.array([[5.0, NET_Y, 3.8]]))[0, 1]
    return bool(
        y[j] < ceiling
        and y[0] - y[j] > 0.14 * signs.cam.height
        and y[-1] - y[j] > 0.05 * signs.cam.height
        and np.mean(np.diff(y[: j + 1]) <= 1) > 0.8
        and np.mean(np.diff(y[j:]) >= -1) > 0.8
    )
