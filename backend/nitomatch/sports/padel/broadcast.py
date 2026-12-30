"""Read changes of stable score cells in two supported broadcast layouts.

Coordinates are for a 1280x720 canvas. No roster or score text is needed.
A colour signature, the serving team marker and both game cells must agree
before using a change. Unrecognised broadcasts keep the court estimate.
"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Panel:
    layout: str
    server: int
    games: np.ndarray
    points: np.ndarray


def read_panel(a, layout):
    b, g, r = cv2.split(a)
    if layout == "cyan":
        mask = (b > 140) & (g > 88) & (r < 80) & (b.astype(int) - g > 28)
        if mask[6:48, 218:242].mean() < 0.70:
            return None
        markers = [mask[j : j + 14, :215].sum() for j in (9, 31)]
        games = np.array([g[j : j + 16, 244:261] > 185 for j in (8, 30)])
        points = np.array([g[j : j + 16, 264:284] < 157 for j in (8, 30)])
        # At love-all the white points column is hidden. A single
        # centred zero is equivalent to an absent column.
        for cell in points:
            if cell.mean() > 0.7 or not (cell[:, :5].any() or cell[:, 15:].any()):
                cell[:] = False
    else:
        mask = (r > 90) & (b > 45) & (g < 55)
        if min(mask[6:76, i : i + 34].mean() for i in (142, 213)) < 0.55:
            return None
        markers = [mask[j : j + 33, :141].sum() for j in (6, 43)]
        games = np.array([g[j : j + 31, 215:246] > 150 for j in (8, 44)])
        points = np.array([g[j : j + 31, 144:175] > 150 for j in (8, 44)])
    if max(markers) < 18 or min(markers) > 12 or not games.any(axis=(1, 2)).all():
        return None
    return Panel(layout, int(np.argmax(markers)), games, points)


def change(old, new):
    """Return the winning row and whether a game was completed."""
    if old.layout != new.layout:
        return None
    for game, a, b in ((True, old.games, new.games), (False, old.points, new.points)):
        delta = (a != b).sum(axis=(1, 2))
        threshold = (12 if game else 16) if old.layout == "cyan" else 42
        if max(delta) >= threshold:
            if min(delta) > threshold * 0.45 or (not game and old.server != new.server):
                return None
            return int(np.argmax(delta)), game
    return None


def updates(samples):
    old = None
    last = 0.0
    pending = []
    for t, panel in samples:
        if panel is None:
            pending.clear()
            continue
        if old is None or t - last > 2 or old.layout != panel.layout:
            old = panel
            pending.clear()
        last = t
        diff = change(old, panel)
        if not diff:
            pending.clear()
            if old.server != panel.server:
                old = panel
            continue
        if pending and pending[-1][1] != diff:
            pending.clear()
        pending.append((t, diff))
        if len(pending) == 3:
            yield pending[0][0], old.server, *diff
            old = panel
            pending.clear()


def visual_windows(deltas, sps):
    """Repeated isolated image jumps on a stable court indicate edited highlights."""
    from scipy.ndimage import median_filter

    if len(deltas) < sps * 12:
        return []
    d = np.asarray(deltas)
    local = median_filter(d, 2 * round(sps / 2) + 1)
    cuts = np.flatnonzero((d > 4) & (d > 3.2 * (local + 0.4)))
    if len(cuts) < 4 or len(cuts) * 35 * sps < len(d) or len(cuts) * 3 * sps > len(d):
        return []
    return [(int(f), bool(d[f] > 30)) for f in cuts]


def samples(video, colors=None, stride=1, deltas=None):
    cap = cv2.VideoCapture(str(video))
    step = max(1, round(cap.get(5) / 4))
    fps = cap.get(5)
    try:
        if not fps > 0:
            return
        i = 0
        last = None
        found = False
        while cap.grab():
            if i % step == 0 or (colors is not None and i % stride == 0):
                ok, frame = cap.retrieve()
                if not ok:
                    break
                if colors is not None and i % stride == 0:
                    from .glass import spots

                    colors.append(spots(frame))
                    if deltas is not None:
                        tile = cv2.resize(frame, (160, 90))[21:85]
                        deltas.append(0 if last is None else cv2.absdiff(tile, last).mean())
                        last = tile
                if i % step:
                    i += 1
                    continue
                h, w = frame.shape[:2]
                for layout, x, y, dx, dy in (("cyan", 12, 8, 294, 55), ("magenta", 986, 10, 254, 82)):
                    crop = frame[
                        round(y * h / 720) : round((y + dy) * h / 720), round(x * w / 1280) : round((x + dx) * w / 1280)
                    ]
                    panel = read_panel(cv2.resize(crop, (dx, dy)), layout) if crop.size else None
                    if panel is not None:
                        found = True
                        break
                yield i / fps, panel
                if colors is None and not found and i > fps * 10:
                    break
            i += 1
    finally:
        cap.release()


def formation(players, lo, hi):
    """The serving pair normally has one partner nearer the net."""
    from .court import NET_Y

    depth = abs(players.pos[:, lo:hi, 1] - NET_Y)
    if not depth.size or any(not np.any(players.side == e) for e in (0, 1)):
        return None
    diff = np.min(depth[players.side == 0], axis=0) - np.min(depth[players.side == 1], axis=0)
    finite = diff[np.isfinite(diff)]
    if not len(finite):
        return None
    margin = float(np.median(finite))
    return int(margin > 0) if abs(margin) > 0.65 else None


def edited(rallies, signs, changes, visual=()):
    """For highlights where the editor cuts at each score update, gather
    separated ball tracks inside the shot. A score alone never adds a hit.
    """
    from .events import Rally, _add, _serve_of
    from .court import NET_Y

    s = signs.sps
    cuts = np.asarray(signs.cuts)
    if not len(cuts) and not visual:
        return rallies
    windows = []
    for t, server, winner, game in changes:
        cut = int(cuts[np.argmin(abs(cuts - t * s))])
        if abs(cut - t * s) < 0.55 * s:
            windows.append((cut, server, winner))
    if visual:
        windows = [(f, None, None) for f, _ in visual]
    if len(windows) < 3 or len(windows) < 0.75 * len(changes):
        return rallies
    # The clip may stop before the final score update. Require the serve
    # and at least two ball-supported contacts, and do not infer a TV result.
    n = len(signs.cands)
    if visual or 3 * s < n - windows[-1][0] < 15 * s and not any(r.f0 >= windows[-1][0] for r in rallies):
        windows.append((n, None, None))
    result = []
    lo = 0
    for hi, server, winner in windows:
        group = [r for r in rallies if lo <= r.f0 < hi]
        if visual and dict(visual).get(lo) and dict(visual).get(hi):
            lo = hi
            continue
        if not 2 * s <= hi - lo < 45 * s:
            result.extend(group)
            lo = hi
            continue
        serving = formation(signs.players, lo, min(hi, lo + round(5 * s)))
        hits = [h for r in group for h in r.hits if h.f < hi]
        # Retain contacts with independent racket movement and a nearby ball.
        extra = []
        for end in (0, 1):
            for t in signs._peaks(end, lo, hi - 1):
                if t.ball is None or t.score < 1.45 or any(abs(t.f - h.f) < 0.35 * s for h in hits):
                    continue
                extra.append(t)
        extra.sort(key=lambda t: t.score, reverse=True)
        for t in extra:
            if t.score < (1.55 if visual else 2) and not any(h.end != t.end and abs(t.f - h.f) < 1.9 * s for h in hits):
                continue
            if any(abs(h.f - t.f) < (0.65 if h.end == t.end else 0.32) * s for h in hits):
                continue
            more = Rally([], t.f)
            _add(more, [t], signs)
            hits.extend(more.hits)
        hits.sort(key=lambda h: h.f)
        if not hits or (not group and len(hits) < 2):
            result.extend(group)
            lo = hi
            continue
        if visual:
            from .highlights import opener

            serving = formation(signs.players, lo, min(hi, lo + round(1.6 * s)))
            hits = opener(hits, signs, lo, hi, serving)
        if server is None and not visual:
            from .contacts import approach, speed
            from .touch import Touch

            if serving is None or hits[0].end == serving or not any(h.end == serving for h in hits):
                continue
            pl = signs.players
            candidates = []
            for k in np.flatnonzero(pl.side == serving):
                for f in range(max(lo, hits[0].f - round(1.8 * s)), hits[0].f - round(0.6 * s)):
                    v = speed(signs.swings, k, f)
                    if (
                        v > 3
                        and 6.8 < abs(pl.pos[k, f, 1] - NET_Y) < 9
                        and approach(pl, k, f, s) > 1.5
                        and np.all(abs(pl.pos[pl.side != serving, f, 1] - NET_Y) > 6)
                    ):
                        candidates.append((v, f, int(k)))
            if not candidates:
                continue
            _, f, k = max(candidates)
            start = Rally([], f)
            _add(start, [Touch(f, k, serving, 1.0, None)], signs)
            hits[:0] = start.hits
        first = hits[0]
        if first.touch and len(hits) > 1 and hits[1].end != first.end:
            # The first ball observation can be the preparatory bounce.
            # Prefer a strong swing shortly afterwards from the same player.
            for t in signs._peaks(first.end, first.f, min(first.f + round(0.6 * s), hits[1].f - round(0.5 * s))):
                if t.slot == first.slot and t.score > first.score and t.f > first.f:
                    start = Rally([], t.f)
                    _add(start, [t], signs)
                    hits[0] = first = start.hits[0]
                    break
        if (
            serving is None
            and first.touch
            and len(hits) > 1
            and hits[1].end != first.end
            and abs(first.pos[1] - NET_Y) > 6.5
        ):
            serving = first.end
        if serving is None and first.serve:
            serving = first.end
        for h in hits:
            h.serve = False
        first.serve = bool(first.end == serving and abs(first.pos[1] - NET_Y) > 6.5)
        if visual and first.serve and first.f - lo > 1.3 * s:
            # A high incoming lob already in the air is not a service toss.
            incoming = [a[0, 1] for a in signs.cands[max(lo, first.f - round(1.7 * s)) : first.f] if len(a)]
            if (
                len(incoming) > 0.6 * s
                and min(incoming) < 0.08 * signs.cam.height
                and max(incoming) > 0.3 * signs.cam.height
            ):
                first.serve = False
        # With one visible return, retain the available ball trace.
        end = max([hits[-1].f] + [min(hi - 1, r.f_end) for r in group])
        # Extend only with sustained moving ball observations before the cut.
        trailing = [
            j
            for j in range(max(end, hi - round(2 * s)), hi - 1)
            if any(
                0.005 * signs.cam.width < np.linalg.norm(a[:2] - b[:2]) < 0.15 * signs.cam.width
                for a in signs.cands[j]
                for b in signs.cands[j + 1]
            )
        ]
        if len(trailing) > 0.25 * s:
            end = max(end, trailing[-1])
        r = Rally(hits, min(hi - 1, max(end, hits[-1].f + round(0.55 * s))), trust=sum(q.trust for q in group))
        _serve_of(r)
        if serving is not None and server is not None:
            r.board_end = serving ^ server ^ winner
        r.board_cut = not visual
        r.visual_cut = hi if visual else None
        r.incomplete = hi == n and server is None
        result.append(r)
        lo = hi
    result.extend(r for r in rallies if r.f0 >= lo)
    return result


def confirm(r):
    if r.board_end is None:
        if r.board_cut:
            r.end_won, r.sure, r.outcome = None, 0.5, "unknown"
        return
    if r.end_won != r.board_end:
        r.outcome = "unknown"
    r.end_won = r.board_end
    r.sure = 0.97
    r.fault = False


def continuous(rallies, changes, sps):
    """Match delayed updates backwards, once each. A change can arrive
    during the next point, e.g. two consecutive updates after a long lag.
    """
    if any(r.board_cut for r in rallies):
        return
    before = len(rallies)
    for t, server, winner, game in reversed(changes):
        for i in range(before - 1, -1, -1):
            r = rallies[i]
            lag = t - r.f_end / sps
            if lag < -0.3:
                continue
            if lag > 25 or r.server_end is None or len(r.hits) < 2:
                break
            if lag > 10 and before == len(rallies):
                break
            r.board_end = r.server_end ^ server ^ winner
            confirm(r)
            before = i
            break
