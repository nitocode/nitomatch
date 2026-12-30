"""Extra evidence for fixed elevated cameras with the near players partly cropped."""

import numpy as np

from .court import NET_Y
from .contacts import approach, speed


def motion(cands, cam, sps):
    active = []
    for f, (a, b) in enumerate(zip(cands, cands[1:])):
        if not len(a) or not len(b):
            continue
        speed = np.linalg.norm(a[:, None, :2] - b[None, :, :2], axis=2) * sps / cam.width
        if np.any((speed > 0.08) & (speed < 3.4) & (a[:, None, 1] > cam.height * 0.14)):
            active.append(f)
    return [
        x
        for x in np.split(np.asarray(active, dtype=int), np.where(np.diff(active) > 1.65 * sps)[0] + 1)
        if len(x) > 0.5 * sps
    ]


def extend(rallies, signs, cands):
    """Reconnect sustained ball movement when the receiver went out of frame.
    A camera looking down behind the glass often misses the first return.
    """
    s, cam, pl = signs.sps, signs.cam, signs.players
    if cam.center[2] < 4 or abs(cam.center[1]) > 5:
        return rallies
    spans = motion(cands, cam, s)
    from .events import Rally, _add, _serve_of
    from .touch import Touch

    # A distant server can be too small for a useful wrist estimate.
    # Require the ball to travel from the service line across most of
    # the picture, with a forward run, after a quiet interval.
    for seq in spans:
        f = int(seq[0])
        if f < 0.5 * s or any(r.f0 - 3 * s <= f <= r.f_end + 2 * s for r in rallies):
            continue
        if not any(0.14 * cam.height < q[1] < 0.3 * cam.height for q in cands[f]):
            continue
        path = [a for a in cands[f : f + round(s)] if len(a)]
        if len(path) < 0.65 * s or not any(np.any(a[:, 1] > 0.8 * cam.height) for a in path):
            continue
        for k in np.flatnonzero(pl.side == 1):
            if 16.8 < pl.pos[k, f, 1] < 20.2 and approach(pl, k, f, s) > 0.55:
                h = Rally([], f, trust=1.6)
                _add(h, [Touch(f, int(k), 1, 1.0, None)], signs)
                h.hits[0].serve = True
                _serve_of(h)
                rallies.append(h)
                break
    # A short first attempt may have no receiver contact. Recover it only
    # if the same service position is used again a few seconds later.
    for r in list(rallies):
        if r.server_end != 1 or len(r.hits) < 2:
            continue
        for seq in spans:
            if not 3 * s < r.f0 - seq[0] < 8 * s or any(abs(q.f0 - seq[0]) < 2 * s for q in rallies):
                continue
            if any(q.f0 < seq[0] < q.f_end for q in rallies):
                continue
            candidates = []
            for j in seq[seq < seq[0] + s]:
                for k in np.flatnonzero(pl.side == 1):
                    if (
                        np.linalg.norm(pl.pos[k, j, :2] - r.hits[0].pos[:2]) < 1.2
                        and approach(pl, k, j, s) > 0.8
                        and speed(signs.swings, k, j) > 2.6
                        and any(0.14 * cam.height < q[1] < 0.3 * cam.height for q in cands[j])
                    ):
                        candidates.append((speed(signs.swings, k, j), int(j), int(k)))
            if not candidates:
                continue
            _, j, k = candidates[len(candidates) // 2]
            if any(j < c < r.f0 for c in signs.cuts):
                continue
            attempt = Rally([], j, trust=1.6)
            _add(attempt, [Touch(j, k, 1, 1.0, None)], signs)
            attempt.hits[0].serve = True
            _serve_of(attempt)
            if attempt.deuce == r.deuce:
                attempt.f_end = min(j + round(1.3 * s), int(seq[-1]))
                attempt.fault = True
                rallies.append(attempt)
                break
    out = []
    for r in sorted(rallies, key=lambda r: r.f0):
        h = r.hits[0]
        if h.serve and len(r.hits) >= 2 and abs(approach(pl, h.slot, h.f, s)) < 0.25:
            # Ball collection: no run and no visible outbound flight.
            if not any(len(a) for a in cands[h.f + 1 : h.f + round(0.6 * s)]):
                continue
        if out and h.serve and approach(pl, h.slot, h.f, s) < 0.3:
            prev = out[-1]
            if prev.server_end != h.end and prev.f_end >= h.f and prev.server_end is not None:
                h.serve = False
                prev.hits.extend(r.hits)
                prev.trust += r.trust
                prev.f_end = max(prev.f_end, r.f_end)
                prev.twice, prev.net, prev.stopped = r.twice, r.net, r.stopped
                continue
        out.append(r)
        if (
            r.twice
            and len(r.hits) == 1
            and any(
                0 < other.f0 - h.f < 10 * s
                and other.server_end == r.server_end
                and np.linalg.norm(other.hits[0].pos - h.pos) < 1.0
                for other in rallies
            )
        ):
            continue
        if r.fault or not h.serve or approach(pl, h.slot, h.f, s) < 0.5:
            continue
        for seq in spans:
            if not seq[0] - 0.5 * s <= h.f <= seq[-1] or seq[-1] - r.f_end < 0.5 * s:
                continue
            # A pause before the next point is often filled by a loose ball.
            tail = seq[seq > r.f_end]
            gaps = np.where(np.diff(tail) > 0.9 * s)[0]
            end = int(seq[-1])
            for i in gaps:
                if tail[i] - h.f > 5 * s and len(tail[i + 1 :]) >= 3 and tail[i + 1] - tail[i] < 1.4 * s:
                    end = int(tail[i])
                    break
            if end - h.f > 30 * s or end <= r.f_end:
                continue
            # Exclude isolated tracking noise after the players have stopped.
            while end > r.f_end and np.count_nonzero((seq <= end) & (seq > end - s)) < 0.32 * s:
                end -= 1
            # A high lob may leave the top of the usable region.
            nxt = next((x for x in spans if end < x[0] <= end + 3 * s and x[-1] - end < 5 * s), None)
            if (
                nxt is not None
                and sum(any(q[1] < cam.height * 0.14 for q in a) for a in cands[end : nxt[0]]) > 0.55 * s
            ):
                end = int(nxt[-1])
            r.f_end = end
            r.trust = max(1.6, r.trust)
            r.twice = r.net = r.stopped = False
    for r in out:
        h = r.hits[0]
        if h.serve and len(r.hits) > 1 and speed(signs.swings, h.slot, h.f) < 2.2:
            # Exclude the preparatory bounce from the swing time.
            limit = min(h.f + round(0.6 * s), r.hits[1].f - round(0.6 * s))
            strikes = [j for j in range(h.f, limit) if speed(signs.swings, h.slot, j) > 3.5 and len(cands[j])]
            if strikes:
                h.f = strikes[-1]
                if h.landed and h.landed[0] < h.f + 0.3 * s:
                    h.landed = None
                h.pos = pl.pos[h.slot, h.f, :2].copy()
                h.img = min(cands[h.f], key=lambda q: np.linalg.norm(q[:2] - h.img))[:2].copy()
        if len(r.hits) != 1 or r.f_end - r.f0 < 1.6 * s or r.server_end != 1:
            continue
        # A cropped return is visible as a sharp reversal well below
        # the service line. Use the closest receiver on that side.
        a, b = r.f0, min(r.f_end, r.f0 + round(1.7 * s))
        near = [(q[1], j, q[:2]) for j in range(a, b) for q in cands[j] if q[1] > 0.78 * cam.height]
        if not near:
            continue
        _, j, xy = max(near, key=lambda x: x[0])
        if not any(
            any(0.3 * cam.height < q[1] < 0.65 * cam.height for q in row) for row in cands[j + 1 : j + round(0.55 * s)]
        ):
            continue
        slots = np.flatnonzero(pl.side == 0)
        if not len(slots):
            continue
        k = min(slots, key=lambda k: abs(pl.pos[k, j, 0] - xy[0] * 10 / cam.width))
        end = r.f_end
        _add(r, [Touch(j, int(k), 0, 1.0, xy)], signs)
        r.f_end = end
        r.fault = False
    for a, b in zip(out, out[1:]):
        a.f_end = max(a.hits[-1].f, min(a.f_end, b.f0 - 1))
    return out


def edge_return(r, signs, cands):
    """A ball exits at the side of the picture and re-enters on the same
    side before the player reaches it. The exact pane can be out of view.
    """
    cam, s = signs.cam, signs.sps
    if cam.center[2] < 4 or abs(cam.center[1]) > 5:
        return
    for prev, h in zip(r.hits, r.hits[1:]):
        if h.end != 0 or prev.end != 1 or h.f - prev.f < 1.1 * s:
            continue
        side = 1 if h.pos[0] > 5 else -1
        seq = []
        for i in range(max(prev.f + 1, h.f - round(1.4 * s)), h.f):
            for x, y, _ in cands[i]:
                u = (x / cam.width - 0.5) * side
                if u > 0.22 and y > 0.43 * cam.height:
                    seq.append((i, u, y / cam.height))
        for i, u, y in seq:
            if u < 0.45 or y < 0.7:
                continue
            before = [v for j, v, _ in seq if 0.1 * s < i - j < 0.6 * s and v < u - 0.07]
            after = [v for j, v, w in seq if 0.2 * s < j - i < 0.65 * s and v > 0.43 and w < y - 0.12]
            if len(before) >= 2 and len(after) >= 2 and h.f - i > 0.5 * s:
                h.detail.update(wall="unknown")
                h.bounced = True
                break


def terminal(r, cam, court, cands, sps):
    """Two diminishing bounces on one half without another racket contact.
    Require actual observations on the ascent and descent of each bounce.
    """
    if cam.center[2] < 4 or abs(cam.center[1]) > 5 or len(r.hits) < 2:
        return
    lo = max(r.hits[-1].f + 1, r.f_end - round(1.7 * sps))
    hi = min(len(cands), r.f_end + round(0.2 * sps))
    if hi - lo < 0.65 * sps:
        return
    peaks = []
    for f in range(lo + 1, hi - 1):
        for p in cands[f]:
            if p[1] < 0.2 * cam.height:
                continue

            def lower(j):
                return any(
                    0 < p[1] - q[1] < 0.06 * cam.height and abs(q[0] - p[0]) < 0.04 * cam.width for q in cands[j]
                )

            if not (lower(f - 1) and lower(f + 1)):
                continue
            x, y = court.to_court(p[None, :2])[0]
            if 0 < x < 10 and 0 < y < 20 and abs(y - NET_Y) > 0.5:
                peaks.append((f, p[:2], int(y > NET_Y)))
    for (a, p, end), (b, q, other) in zip(peaks, peaks[1:]):
        if end != other or not 0.4 * sps < b - a < 1.2 * sps or b < r.f_end - 0.45 * sps:
            continue
        if abs(p[0] - q[0]) > 0.15 * cam.width:
            continue
        arc = [
            f
            for f in range(a + 1, b)
            if any(
                v[1] < min(p[1], q[1]) - 0.018 * cam.height
                and v[1] > 0.15 * cam.height
                and min(p[0], q[0]) - 5 <= v[0] <= max(p[0], q[0]) + 5
                for v in cands[f]
            )
        ]
        if len(arc) < 0.2 * (b - a):
            continue
        r.end_won = 1 - end
        r.sure = 0.9
        r.twice = True
        r.outcome = "in" if r.hits[-1].end == r.end_won else "unknown"
        return


def follow_tail(rallies, signs, cands, changes):
    """Use a continuous ball track to keep a TV rally visible after the
    last identified stroke. Never cross a cut or a scoreboard change.
    """
    s = signs.sps
    spans = motion(cands, signs.cam, s)
    for i, r in enumerate(rallies):
        if len(r.hits) < 3:
            continue
        limit = rallies[i + 1].f0 - 1 if i + 1 < len(rallies) else len(cands) - 1
        limit = min(
            [limit]
            + [int(t * s) - 1 for t, *_ in changes if t * s > r.f_end]
            + [int(c) - 1 for c in signs.cuts if c > r.f_end]
        )
        for seq in spans:
            if seq[0] <= r.f_end < seq[-1] and seq[-1] - r.f_end < 8 * s:
                end = min(int(seq[-1]), limit)
                if r.stopped:
                    # A second, loose ball at the foot of the net can
                    # coexist with play. Only overrule on sustained motion.
                    moving = seq[(seq > r.f_end) & (seq <= end)]
                    if end - r.f_end < 2 * s or len(moving) < 0.35 * (end - r.f_end):
                        continue
                    r.net = r.stopped = False
                    r.outcome = "unknown"
                r.f_end = max(r.f_end, end)
                if not changes and r.f_end - r.hits[-1].f > 2 * s:
                    # Do not score the old last hit as a miss if play continued.
                    last = r.hits[-1]
                    replies = [
                        q
                        for q in signs._peaks(1 - last.end, last.f + round(0.5 * s), r.f_end)
                        if q.ball is not None
                        and q.score > 2
                        and speed(signs.swings, q.slot, q.f) > 3
                        and 0.35 * s < r.f_end - q.f < 1.3 * s
                    ]
                    if replies:
                        r.end_won, r.sure, r.outcome = None, 0.5, "unknown"
                        from .events import _add

                        old = r.f_end
                        _add(r, [max(replies, key=lambda q: q.score)], signs)
                        r.f_end = old
                        if any(
                            any(a[0] < 0.02 * signs.cam.width or a[0] > 0.98 * signs.cam.width for a in row)
                            for row in cands[old : min(limit + 1, old + round(0.5 * s))]
                        ):
                            r.end_won, r.sure = last.end, 0.64
        if i == len(rallies) - 1 and len(cands) - r.f_end <= 1.2 * s and r.board_end is None:
            r.incomplete = True
            r.sure = 0.5
            r.end_won = None
            r.outcome = "unknown"


def gaps(rallies, chains, signs):
    """Fixed wide shot. Rescue a chain already in play when the clip opens,
    and missed service runs with a visible ball and a receiver across the net.
    """
    from .events import rally_of, Rally, _add, _serve_of
    from .touch import Touch
    from .contacts import hand_height

    s, pl = signs.sps, signs.players
    n = len(signs.cands)
    if len(signs.cuts) or abs(signs.cam.center[1]) < 6 or n < 10 * s:
        return
    for r in rallies:
        if len(r.hits) == 1 and r.f0 > n - 2 * s and approach(pl, r.hits[0].slot, r.f0, s) > 1.2:
            r.incomplete = True
            r.f_end = n - 1
    if chains and not any(r.f0 < 5 * s for r in rallies):
        first = rally_of(chains[0], n)
        if len(first.hits) >= 4 and first.f0 < s and first.f_end < 6 * s:
            rallies.append(first)
    peaks = [t for end in (0, 1) for t in signs._peaks(end, 0, n - 1) if t.ball is not None and t.score > 1.3]
    for r in rallies:
        h = r.hits[0]
        if (
            not h.serve
            and 6.5 < abs(h.pos[1] - NET_Y) < 9
            and approach(pl, h.slot, h.f, s) > 1.4
            and np.all(abs(pl.pos[pl.side != h.end, h.f, 1] - NET_Y) > 6)
        ):
            h.serve = True
            _serve_of(r)
    for t in sorted(peaks, key=lambda t: -t.score):
        k, f = t.slot, t.f
        if t.score < 2 or any(r.f0 - 3 * s < f < r.f_end + 2 * s for r in rallies):
            continue
        if not (
            6.8 < abs(pl.pos[k, f, 1] - NET_Y) < 9 and approach(pl, k, f, s) > 1.25 and speed(signs.swings, k, f) > 2.1
        ):
            continue
        if not np.all(abs(pl.pos[pl.side != t.end, f, 1] - NET_Y) > 5.5):
            continue
        returns = [q for q in peaks if q.end != t.end and 0.65 * s < q.f - f < 1.6 * s]
        if not returns and f < n - 2 * s:
            continue
        touches = [t]
        if returns:
            reply = max(returns, key=lambda q: q.score)
            touches.append(reply)
            # After a very high lob the striker can disappear behind his partner.
            for j in range(reply.f + round(0.9 * s), min(n, reply.f + round(2.8 * s))):
                if not any(a[1] < 0.12 * signs.cam.height for a in signs.cands[j]):
                    continue
                choices = [
                    (speed(signs.swings, i, l), l, int(i))
                    for i in np.flatnonzero(pl.side == t.end)
                    for l in range(j, min(n, j + round(0.7 * s)))
                    if (hand_height(pl, i, l, s) or 0) > 0.17 and speed(signs.swings, i, l) > 3
                ]
                if choices:
                    _, l, i = max(choices, key=lambda a: a[1])
                    touches.append(Touch(l, i, t.end, 1.0, None))
                    break
        r = Rally([], f, trust=t.score)
        _add(r, touches, signs)
        r.hits[0].serve = True
        _serve_of(r)
        r.f_end = min(n - 1, r.hits[-1].f + round(0.6 * s))
        r.incomplete = r.f_end >= n - 1 or not returns
        if r.incomplete:
            r.f_end = n - 1
        if not any(r.f0 <= q.f_end and r.f_end >= q.f0 for q in rallies):
            rallies.append(r)
    rallies.sort(key=lambda r: r.f0)
    for i, r in enumerate(rallies):
        if len(r.hits) < 3 or r.stopped or r.hits[-1].touch:
            continue
        limit = min(n, rallies[i + 1].f0 if i + 1 < len(rallies) else n)
        h = r.hits[-1]
        candidates = [
            q for q in peaks if q.end != h.end and 0.45 * s < q.f - h.f < 1.7 * s and q.f < limit and q.score > 2.2
        ]
        if candidates and not (r.net or r.twice):
            q = max(candidates, key=lambda q: q.score)
            if speed(signs.swings, q.slot, q.f) > 3.2:
                old = r.f_end
                _add(r, [q], signs)
                r.f_end = max(old, q.f)


def cropped_serves(rallies, signs):
    """High rear camera. The serve may only become visible after contact.
    Require rapid upward travel in the image, diagonal play and a run in.
    """
    from .events import Rally, _add, _serve_of
    from .touch import Touch

    pl, s, cam, cs = signs.players, signs.sps, signs.cam, signs.cands
    if cam.center[2] < 4 or abs(cam.center[1]) > 5:
        return rallies
    near = np.flatnonzero(pl.side == 0)
    if len(near) != 2:
        return rallies
    for r in rallies:
        h = r.hits[0]
        if h.serve or h.end or h.pos[1] > 4.5 or len(r.hits) < 2 or r.hits[1].end == 0:
            continue
        i = max(0, h.f - round(0.4 * s))
        if not (pl.pos[h.slot, i, 1] < 2.5 and max(pl.pos[near, i, 1]) > 6 and np.all(pl.pos[pl.side == 1, i, 1] > 15)):
            continue
        # The tracker can swap partners mid-run when the server enters
        # the picture. Use a sustained flight starting at the bottom edge.
        y = [a[0, 1] for a in cs[i : h.f + 1] if len(a) == 1]
        if len(y) > 0.3 * s and y[0] > 0.9 * cam.height and y[-1] < 0.55 * cam.height and np.all(np.diff(y) < 0):
            h.serve = True
            _serve_of(r)
    starts = []
    for f, row in enumerate(cs):
        if not len(row) or f + s >= len(cs) or (starts and f - starts[-1][0] < 3 * s):
            continue
        if not np.any((row[:, 1] > 0.40 * cam.height) & (row[:, 1] < 0.65 * cam.height)):
            continue
        i = max(0, f - round(0.20 * s))
        k = int(near[np.argmin(pl.pos[near, i, 1])])
        if not (0 < pl.pos[k, i, 1] < 3.2 and approach(pl, k, i, s) > 1.1 and speed(signs.swings, k, i) > 2.6):
            continue
        if not np.all(pl.pos[pl.side == 1, i, 1] > 14.5) or max(pl.pos[near, i, 1]) < 6:
            continue
        if any(r.f0 + 1 * s < i < r.f_end for r in rallies):
            continue
        path = [
            a[0, :2] for a in cs[f : f + round(0.6 * s)] if len(a) and 0.16 * cam.height < a[0, 1] < 0.7 * cam.height
        ]
        if (
            len(path) < 0.32 * s
            or path[0][1] - path[-1][1] < 0.18 * cam.height
            or (path[-1][0] - path[0][0]) * (pl.pos[k, i, 0] - 5) >= 0
        ):
            continue
        starts.append((i, k))
    for f, k in starts:
        r = next((x for x in rallies if -0.45 * s < x.f0 - f < 3 * s), None)
        if r and abs(r.f0 - f) < 0.45 * s:
            r.hits[0].serve = True
            _serve_of(r)
            continue
        if r and r.hits[0].end != 1:
            continue
        retry = next(
            (
                x
                for x, j in starts
                if 3 * s < x - f <= 10 * s and k == j and np.linalg.norm(pl.pos[k, f] - pl.pos[k, x]) < 1
            ),
            None,
        )
        if not r and retry is None:
            continue
        start = Rally([], f, trust=2.0)
        _add(start, [Touch(f, k, 0, 1.0, None)], signs)
        start.hits[0].serve = True
        if r:
            r.hits[0].serve = False
            r.hits[:0] = start.hits
            r.fault = False
            _serve_of(r)
        else:
            start.f_end = f + round(1.25 * s)
            _serve_of(start)
            rallies.append(start)
    if starts and len(cs) - starts[-1][0] < 7 * s:
        for r in rallies:
            if (
                abs(r.f0 - starts[-1][0]) < 0.45 * s
                and len(cs) - r.f_end < 2.2 * s
                and any(
                    any(a[1] > 0.9 * cam.height for a in row)
                    for row in cs[max(0, r.f_end - round(0.2 * s)) : r.f_end + 2]
                )
            ):
                r.incomplete = True
    return sorted((r for r in rallies if len(r.hits) > 1 or r.f_end - r.f0 > 0.15 * s), key=lambda r: r.f0)


def net_return(r, signs):
    """Distinguish a return dying in the net from a spurious near volley.
    Track the incoming lane so that a spare ball at the net cannot decide it.
    """
    s, net = signs.sps, signs.net
    if net is None or signs.cam.center[2] < 4 or abs(signs.cam.center[1]) > 5 or len(r.hits) < 3:
        return
    prev, h = r.hits[-2:]
    if h.end or not prev.end or not 0.3 * s < h.f - prev.f < 1.3 * s or r.f_end - h.f > 0.2 * s:
        return
    if not speed(signs.swings, h.slot, h.f) <= 2.4:
        return
    near = (net.f >= h.f - 0.2 * s) & (net.f <= h.f) & (net.z > 0.85) & (net.z < 2.6)
    if near.sum() < 3 or net.z[near][0] - net.z[near][-1] < 0.5:
        return
    x = net.x[near][-1]
    after = (net.f > h.f + 0.25 * s) & (net.f < h.f + 1.5 * s) & (abs(net.x - x) < 1.6) & (net.z > 0) & (net.z < 0.4)
    if len(np.unique(net.f[after])) < 0.25 * s or np.ptp(net.f[after]) < 0.35 * s:
        return
    r.hits.pop()
    r.end_won, r.sure, r.outcome, r.stopped = 0, 0.84, "net", True
