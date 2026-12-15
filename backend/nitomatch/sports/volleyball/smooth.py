"""The players as they are drawn and counted: one steady place per player and per frame read.

What the detector gives shakes: a box is a few pixels larger or smaller from one frame to the next, the feet
are found a little higher or lower, and far from the camera a few pixels are half a metre on the floor. A
player is also lost for a moment behind another one or in a crowd at the net, and found again. Drawn as it is,
the box jumps, the dot on the plan of the court trembles and blinks, and the metres covered grow with every
shake.

Here each player's detections become one continuous track:

    one a frame   when two detections of the same identity share a frame, the one that follows the track
    pieces        the track is cut where it cannot be one person: another view (a cut of the video), a player
                  lost longer than FILL_S, a move faster than a player runs
    filled        inside a piece, a frame where the player was not seen gets a place, a box and a posture
                  between the frames around it (`est`: estimated, never on the other side of a cut)
    smoothed      the place on the floor over SMOOTH_PATH_S, the box over SMOOTH_BOX_S (short: it follows a
                  jump, and a camera that pans); a median first takes out single wrong frames

Nothing is invented beyond FILL_S, nor across a cut: a player out of the picture is not drawn.

The ball as it is drawn (`ball`): the path follows pieces of the ball's flight, and between them it is lost a
few frames (hidden by a player, blurred, out of the picture at the top). Joined as they are, the last place
seen and the next one make a long straight line, and when the next piece is something else (a head, a ball
of the warm-up) the ball seems to jump across the picture. Here:

    spikes        a point far from the flight the points just before it draw, and from the one the points
                  just after it draw, is not the ball (a touch stays: it ends one flight and starts the next)
    bridged       two pieces are joined when one flight goes through both (a ball out of the picture for a
                  moment, up to BALL_FLIGHT_S), or when they are close in time and the ball could have gone
                  from one to the other (a touch hidden by the players, up to BALL_TOUCH_S): the frames in
                  between follow that flight, or a curve that leaves and arrives at the ball's speeds
    carried on    a piece that is not joined to the next one goes on along its flight for BALL_LOST_S at
                  most, and stops where the next piece begins: the ball is never drawn twice, and never
                  joined by a line to what is not the same flight
Every place that was not seen is marked estimated; a line is only drawn inside one piece.
"""

from __future__ import annotations

import numpy as np

from . import motion

FILL_S = 1.5  # a player lost this long at most is drawn in between
SMOOTH_PATH_S = 0.16  # standard deviation of the smoothing of the place on the floor
SMOOTH_BOX_S = 0.07  # ...and of the box (it follows a jump: shorter)
RUN_MS = 7.0  # faster than this between two frames is another person, not a player who ran
RUN_GRACE_M = 0.6  # ...unless it is this little (the place of a far player shakes this much)
SAME_M = 0.6  # a player placed this near a team-mate who is seen is that team-mate, found under another identity
ON_COURT = 6  # players of one team on the court at once

BALL_FIT_S = 0.3  # the flight just before (after) a place is read on this much of the path
BALL_SIDE = 5  # ...and on this many points at most
BALL_SPIKE = 0.03  # of the picture's width: points this far off the line of their neighbours are not the ball
BALL_EXCURSION = 3  # ...when they are this many in a row at most
BALL_FLIGHT = 0.008  # of the width: how far (rms) points can be from one flight to be that flight
BALL_FLIGHT_S = 1.5  # two pieces of one flight are joined across this long a loss at most
BALL_TOUCH_S = 0.4  # two pieces of different flights (a touch not seen) across this long a loss at most
BALL_WIDTHS_S = 2.0  # the ball crosses the picture's width in half a second at most (a spike seen from the side)
BALL_LOST_S = 0.25  # a ball lost and not found again is carried on at its speed this long at most
BALL_SURE = 5  # ...after this many points of one flight
BALL_MIN = 3  # a piece of fewer points, joined to nothing, is not drawn
BALL_LOCAL = 1.6  # lost between two pieces, the ball goes this many times faster at most than seen around...
BALL_SLOW = 0.2  # ...or this share of its fastest (it may have been hit while hidden)


def _median3(values: np.ndarray) -> np.ndarray:
    """Running median over three samples, the ends kept: one wrong sample goes away, a turn stays."""
    if len(values) < 3:
        return values
    stacked = np.stack([values[:-2], values[1:-1], values[2:]])
    out = values.copy()
    out[1:-1] = np.median(stacked, axis=0)
    return out


def _gauss(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing along the first axis, `sigma` in samples, the ends held (no drift towards zero)."""
    if sigma < 0.5 or len(values) < 3:
        return values
    half = int(np.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values, [(half, half)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    if values.ndim == 1:
        return np.convolve(padded, kernel, mode="valid")
    return np.stack([np.convolve(padded[:, k], kernel, mode="valid") for k in range(values.shape[1])], axis=1)


def _fill(rows: np.ndarray, values: np.ndarray, every: np.ndarray) -> np.ndarray:
    """Values known at `rows`, linearly in between at `every` row of the piece; NaN columns stay NaN."""
    out = np.full((len(every),) + values.shape[1:], np.nan)
    flat = values.reshape(len(values), -1)
    filled = out.reshape(len(every), -1)
    for k in range(flat.shape[1]):
        known = np.isfinite(flat[:, k])
        if known.sum() >= 2:
            filled[:, k] = np.interp(every, rows[known], flat[known, k])
        elif known.sum() == 1:
            filled[:, k] = flat[known, k][0]
    return filled.reshape(out.shape)


def _pieces(rows: np.ndarray, views: np.ndarray, floor: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Where one player's sorted detections can be one continuous track: [start, stop) indices."""
    out, start = [], 0
    gap = max(1, int(round(FILL_S * fps)))
    for k in range(1, len(rows) + 1):
        if k < len(rows):
            dt = (rows[k] - rows[k - 1]) / fps
            moved = float(np.linalg.norm(floor[k] - floor[k - 1])) if np.isfinite(floor[[k - 1, k]]).all() else 0.0
            same = views[k] == views[k - 1] and rows[k] - rows[k - 1] <= gap
            same &= moved <= RUN_GRACE_M or moved / max(dt, 1e-6) <= RUN_MS
            if same:
                continue
        out.append((start, k))
        start = k
    return out


def _one_a_frame(own: np.ndarray, rows: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """Of the detections `own` (sorted by row), one per row: the nearest to the one kept before."""
    kept: list[int] = []
    for row in np.unique(rows):
        here = own[rows == row]
        if len(here) > 1 and kept:
            last = feet[kept[-1]]
            here = here[np.argsort(np.linalg.norm(feet[here] - last, axis=1))]
        kept.append(int(here[0]))
    return np.array(kept, int)


def tracks(people, view: np.ndarray, warp: np.ndarray, fps: float) -> dict:
    """Each player's continuous track, one entry per player and per frame read (sorted by frame, then player):
    `row`, `player`, `box` (video pixels), `path` (metres, NaN where the view has no camera), `jump`,
    `points` (posture on the reference picture), `est` (True: not seen, placed between the frames around)."""
    parts: dict[str, list] = {key: [] for key in ("row", "player", "box", "path", "jump", "points", "est")}
    players = np.unique(people.player[people.player >= 0])
    path_sigma, box_sigma = SMOOTH_PATH_S * fps, SMOOTH_BOX_S * fps
    for index in players:
        own = np.flatnonzero(people.player == index)
        own = own[np.argsort(people.row[own], kind="stable")]
        own = own[view[people.row[own]] >= 0]
        if not len(own):
            continue
        own = _one_a_frame(own, people.row[own], people.feet)
        rows = people.row[own]
        for a, b in _pieces(rows, people.view[own], people.path[own], fps):
            chosen = own[a:b]
            seen_rows = rows[a:b]
            every = np.arange(seen_rows[0], seen_rows[-1] + 1)
            seen = np.isin(every, seen_rows)
            # the box: on the video where the player was seen; in between, placed on the reference picture
            # (the camera may have turned meanwhile) and brought back to the video
            box = people.box[chosen].astype(float)
            corners = np.stack([box[:, :2], box[:, 2:]], axis=1)
            on_ref = np.stack([motion.apply(warp[seen_rows], corners[:, i]) for i in range(2)], axis=1)
            on_ref = _fill(seen_rows, on_ref.reshape(len(chosen), 4), every)
            back = np.linalg.inv(warp[every])
            box_px = np.concatenate([motion.apply(back, on_ref[:, :2]), motion.apply(back, on_ref[:, 2:])], axis=1)
            box_px[seen] = box
            path = _fill(seen_rows, people.path[chosen].astype(float), every)
            jump = _fill(seen_rows, people.jump[chosen].astype(float), every)
            if len(every) >= 3:
                # smoothed on the video itself: a camera that pans moves smoothly, a short window follows it, and
                # the camera's measured moves (less steady than the camera) stay out of the boxes seen
                box_px = _gauss(_median3(box_px), box_sigma)
                if np.isfinite(path).all():
                    path = _gauss(_median3(path), path_sigma)
            # a posture is only read where the player was seen: in between, the nearest one, moved with the feet
            nearest = np.clip(np.searchsorted(seen_rows, every), 0, len(seen_rows) - 1)
            before = np.clip(nearest - 1, 0, len(seen_rows) - 1)
            nearer = np.where(np.abs(seen_rows[before] - every) < np.abs(seen_rows[nearest] - every), before, nearest)
            points = people.points[chosen][nearer].astype(float)
            middle = (on_ref[:, :2] + on_ref[:, 2:]) / 2
            moved = middle - middle[np.searchsorted(every, seen_rows[nearer])]
            points[~seen, :, :2] += moved[~seen, None, :]
            parts["row"].append(every)
            parts["player"].append(np.full(len(every), index))
            parts["box"].append(box_px)
            parts["path"].append(path)
            parts["jump"].append(np.where(seen, jump, 0.0))
            parts["points"].append(points)
            parts["est"].append(~seen)
    if not parts["row"]:
        return {
            "row": np.zeros(0, np.int32),
            "player": np.zeros(0, np.int16),
            "box": np.zeros((0, 4), np.float32),
            "path": np.zeros((0, 2), np.float32),
            "jump": np.zeros(0, np.float32),
            "points": np.zeros((0, 17, 3), np.float32),
            "est": np.zeros(0, bool),
        }
    out = {key: np.concatenate(value) for key, value in parts.items()}
    order = np.lexsort((out["player"], out["row"]))
    return {
        "row": out["row"][order].astype(np.int32),
        "player": out["player"][order].astype(np.int16),
        "box": out["box"][order].astype(np.float32),
        "path": out["path"][order].astype(np.float32),
        "jump": out["jump"][order].astype(np.float32),
        "points": out["points"][order].astype(np.float32),
        "est": out["est"][order].astype(bool),
    }


def thin(drawn: dict, team: np.ndarray, on_court: int = ON_COURT) -> dict:
    """The tracks (from `tracks`) as they can be drawn: one person once, and no team with more players at
    once than it has on the court (`on_court`). A player lost is often found again under another identity,
    and while the old one is filled in both would be drawn; a person is sometimes seen as two boxes, followed
    as two players. On each frame, of the players of a team, those seen go first, the most seen over the
    match first; a player placed within SAME_M of one kept is that one, and past `on_court` the others are not
    drawn. `team`: the team of each player identity. Only what is drawn (and counted from it) changes: the
    rallies and the touches are read before, on everybody."""
    rows, est, path, player = drawn["row"], drawn["est"], drawn["path"], drawn["player"]
    sides = np.asarray(team)[player]
    seen_rows = np.bincount(player[~est], minlength=int(player.max()) + 1 if len(player) else 1)
    drop = np.zeros(len(rows), bool)
    bounds = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        for side in np.unique(sides[a:b]):
            here = a + np.flatnonzero(sides[a:b] == side)
            if len(here) < 2:
                continue
            here = here[np.lexsort((-seen_rows[player[here]], est[here]))]
            kept: list[int] = []
            for k in here:
                places = path[kept] if kept else np.zeros((0, 2))
                near = (
                    np.isfinite(path[k]).all()
                    and len(places)
                    and (np.linalg.norm(places - path[k], axis=1) < SAME_M).any()
                )
                if near or len(kept) >= on_court:
                    drop[k] = True
                else:
                    kept.append(k)
    return {key: value[~drop] for key, value in drawn.items()}


def _curve(t: np.ndarray, xy: np.ndarray):
    """The flight through points (per coordinate, time in seconds from t[0]): a parabola from four points over
    0.15 s, a line from two or three. None from fewer."""
    if len(t) < 2:
        return None
    degree = 2 if len(t) >= 4 and t[-1] - t[0] >= 0.15 else 1
    origin = float(t[0])
    return origin, [np.polyfit(t - origin, xy[:, k], degree) for k in range(2)]


def _place(curve, t) -> np.ndarray:
    origin, coefs = curve
    t = np.asarray(t, float) - origin
    return np.stack([np.polyval(c, t) for c in coefs], axis=-1)


def _speed(curve, t: float) -> np.ndarray:
    origin, coefs = curve
    return np.array([np.polyval(np.polyder(c), t - origin) for c in coefs])


def _spikes(rows: np.ndarray, xy: np.ndarray, group: np.ndarray, limit: float) -> np.ndarray:
    """The points (seen, sorted by row) that stick out of the path: one to BALL_EXCURSION points in a row that
    leave the line between the points just before and just after them, much further than those two are apart,
    and come back (a head, a hand taken for the ball for a moment). A touch stays: the ball turns there, it
    does not leap away and back."""
    out = np.zeros(len(rows), bool)
    for _ in range(2):
        kept = np.flatnonzero(~out)
        r, p, g = rows[kept], xy[kept], group[kept]
        for i in range(1, len(kept) - 1):
            for size in range(1, BALL_EXCURSION + 1):
                j, k = i - 1, i + size
                if k >= len(kept) or g[j] != g[i] or g[k] != g[i] or r[k] - r[j] > size + 2:
                    break
                share = ((r[i:k] - r[j]) / (r[k] - r[j]))[:, None]
                off = np.linalg.norm(p[i:k] - (p[j] + share * (p[k] - p[j])), axis=1)
                if off.min() > max(limit, 1.5 * np.linalg.norm(p[k] - p[j])):
                    out[kept[i:k]] = True
                    break
    return out


def _bridge(t0, p0, v0, t1, p1, v1, times) -> np.ndarray:
    """The curve that leaves p0 at speed v0 and reaches p1 at speed v1 (cubic Hermite), at `times`."""
    span = max(1e-6, t1 - t0)
    s = ((np.asarray(times, float) - t0) / span)[:, None]
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * p0 + h10 * span * v0 + h01 * p1 + h11 * span * v1


def ball(
    xy: np.ndarray,
    chain: np.ndarray,
    view: np.ndarray,
    warp: np.ndarray,
    size: tuple[float, float],
    fps: float,
    speed_px: dict | None = None,
) -> dict:
    """The ball as drawn, one entry per frame read: `px` (video pixels, NaN where it is not drawn), `ref` (on
    the reference picture of its view), `est` (True: not seen there, estimated) and `piece` (a line of the
    trail joins two frames of one piece only; -1 where nothing is drawn). `xy`: the path on the reference
    pictures, `chain`: its pieces as followed (see ball.path); `size`: the video's width and height; `speed_px`:
    the fastest the ball moves on each view's reference picture, pixels per second (by default BALL_WIDTHS_S
    widths a second)."""
    width, height = size
    rows = len(xy)
    out_ref = np.full((rows, 2), np.nan)
    est = np.zeros(rows, bool)
    piece = np.full(rows, -1, np.int32)
    seen = np.flatnonzero(np.isfinite(xy[:, 0]) & (view >= 0))
    if len(seen) >= 3:
        group = view[seen].astype(np.int64) * 1_000_000 + chain[seen]
        seen = seen[~_spikes(seen, xy[seen].astype(float), group, BALL_SPIKE * width)]
    if not len(seen):
        return {"px": out_ref.astype(np.float32), "ref": out_ref.astype(np.float32), "est": est, "piece": piece}
    points = xy[seen].astype(float)
    t = seen / fps
    speed_px = speed_px or {}

    def plausible(p0, filled, p1=None, at: int = 0, local: float | None = None) -> bool:
        """Whether the ball can go through these places, frame after frame, on the view of the frame `at`;
        `local`: how fast it went just before and after (pixels a second), when it was seen there."""
        fastest = float(speed_px.get(int(view[at]), BALL_WIDTHS_S * width))
        if local is not None:  # a slow ball does not cross the picture while it is lost, unless hit (then fast)
            fastest = min(fastest, max(BALL_LOCAL * local, BALL_SLOW * fastest))
        step_max = fastest / fps
        line = np.vstack([p0[None], filled] + ([p1[None]] if p1 is not None else []))
        return bool(np.isfinite(line).all() and np.linalg.norm(np.diff(line, axis=0), axis=1).max() <= step_max)

    def speed_at(indices: np.ndarray, at: float) -> np.ndarray | None:
        """The speed at `at` read on a few points (a line through them: a parabola would swing at its ends)."""
        if len(indices) < 2:
            return None
        return _speed(
            (float(t[indices[0]]), [np.polyfit(t[indices] - t[indices[0]], points[indices, k], 1) for k in range(2)]),
            at,
        )

    def join(a: int, b: int, before: np.ndarray, after: np.ndarray, flight_s: float, apart: bool) -> np.ndarray | None:
        """The places between the points a and b (indices of `seen`): one flight through the points around
        them, else a curve at the ball's speeds, else a straight line; None when none could be the ball.
        `apart`: a and b are in two pieces of the path (not followed from one to the other)."""
        v0, v1 = speed_at(before, t[a]), speed_at(after, t[b])
        speeds = [float(np.linalg.norm(v)) for v in (v0, v1) if v is not None]
        local = max(speeds) if apart and speeds else None
        between = np.arange(seen[a] + 1, seen[b])
        if not len(between):  # one frame after the other: the same ball if it can have gone that far
            empty = np.zeros((0, 2))
            return empty if plausible(points[a], empty, points[b], seen[a], local) else None
        gap = t[b] - t[a]
        both = np.r_[before, after]
        if gap <= flight_s and len(before) >= 2 and len(after) >= 2:
            one = _curve(t[both], points[both])
            off = np.linalg.norm(_place(one, t[both]) - points[both], axis=1)
            if np.sqrt(np.mean(off**2)) <= BALL_FLIGHT * width:
                filled = _place(one, between / fps)
                if plausible(points[a], filled, points[b], seen[a], local):
                    return filled
        if gap > BALL_TOUCH_S:
            return None
        straight = points[a] + (points[b] - points[a]) * ((between - seen[a]) / (seen[b] - seen[a]))[:, None]
        if not plausible(points[a], straight, points[b], seen[a], local):
            return None
        if v0 is not None and v1 is not None:
            curve = _bridge(t[a], points[a], v0, t[b], points[b], v1, between / fps)
            if plausible(points[a], curve, points[b], seen[a], local):
                return curve
        return straight

    # runs: what the path followed without a break (one chain, one view)
    cuts = np.flatnonzero((chain[seen[1:]] != chain[seen[:-1]]) | (view[seen[1:]] != view[seen[:-1]])) + 1
    runs = np.split(np.arange(len(seen)), cuts)
    number = 0
    previous = None  # the run drawn last, while the next one can still be joined to it
    for run in runs:
        filled = None
        if previous is not None and view[seen[previous[-1]]] == view[seen[run[0]]]:
            a, b = previous[-1], run[0]
            before = previous[t[a] - t[previous] <= BALL_FIT_S][-BALL_SIDE:]
            after = run[t[run] - t[b] <= BALL_FIT_S][:BALL_SIDE]
            filled = join(a, b, before, after, BALL_FLIGHT_S, True)
        if filled is not None:  # the same ball, lost for a moment: drawn on through the gap
            between = np.arange(seen[previous[-1]] + 1, seen[run[0]])
            out_ref[between], est[between], piece[between] = filled, True, number
        else:
            if previous is not None:
                number += 1
            previous = None
            if len(run) < BALL_MIN:
                continue  # a few points alone: not the ball found again yet
        out_ref[seen[run]] = points[run]
        piece[seen[run]] = number
        # inside a run, the frames the path skipped
        for k in np.flatnonzero(np.diff(seen[run]) > 1):
            a, b = run[k], run[k + 1]
            inside = join(a, b, run[max(0, k - 2) : k + 1], run[k + 1 : k + 4], BALL_FLIGHT_S, False)
            between = np.arange(seen[a] + 1, seen[b])
            if inside is None:  # the path went on, so the ball could: a straight line, as the path joins them
                inside = points[a] + (points[b] - points[a]) * ((between - seen[a]) / (seen[b] - seen[a]))[:, None]
            out_ref[between], est[between], piece[between] = inside, True, number
        previous = run
    # a piece that ends without being joined is carried on along its flight for a moment, out of the picture never
    drawn = np.flatnonzero(piece >= 0)
    if len(drawn):
        firsts = np.r_[drawn[0], drawn[1:][piece[drawn[1:]] != piece[drawn[:-1]]]]
        lasts = np.r_[drawn[:-1][piece[drawn[:-1]] != piece[drawn[1:]]], drawn[-1]]
        for last in lasts:
            own = np.flatnonzero(seen <= last)
            own = own[(piece[seen[own]] == piece[last]) & (t[own] >= last / fps - BALL_FIT_S)][-BALL_SIDE:]
            if len(own) < BALL_SURE or seen[own[-1]] != last:
                continue  # carried on only after a piece followed well, in one flight
            curve = _curve(t[own], points[own])
            if np.sqrt(np.mean(np.sum((_place(curve, t[own]) - points[own]) ** 2, axis=1))) > BALL_FLIGHT * width:
                continue
            speed = speed_at(own, float(t[own[-1]]))
            later = firsts[firsts > last]
            stop = min(last + int(round(BALL_LOST_S * fps)), int(later[0]) - 1 if len(later) else rows - 1)
            ahead = np.arange(last + 1, min(rows, stop + 1))
            ahead = ahead[: np.argmax(np.r_[view[ahead] != view[last], True])]
            if not len(ahead) or speed is None:
                continue
            places = points[own[-1]] + speed * ((ahead - last) / fps)[:, None]
            video = motion.apply(np.linalg.inv(warp[ahead]), places)
            inside = (video[:, 0] > 0) & (video[:, 0] < width) & (video[:, 1] > 0) & (video[:, 1] < height)
            ahead, places = ahead[: np.argmax(np.r_[~inside, True])], places[: np.argmax(np.r_[~inside, True])]
            if len(ahead) and plausible(points[own[-1]], places, at=last):
                out_ref[ahead], est[ahead], piece[ahead] = places, True, piece[last]
    px = np.full((rows, 2), np.nan)
    drawn = np.flatnonzero(np.isfinite(out_ref[:, 0]))
    if len(drawn):
        px[drawn] = motion.apply(np.linalg.inv(warp[drawn]), out_ref[drawn])
    return {"px": px.astype(np.float32), "ref": out_ref.astype(np.float32), "est": est, "piece": piece}
