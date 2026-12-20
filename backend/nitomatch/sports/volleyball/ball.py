"""The ball: from the detector's weak boxes to one path on the picture, where it is touched, how it flies.

A volleyball on an amateur video is a dozen pixels wide, blurred when it is hit, lost in front of the public.
The detector (detect.py) therefore keeps every box that may be the ball, down to a very low score, and this
module makes sense of them:

    candidates   the boxes of each frame on their view's reference picture, without those that never move (a
                 logo, a ball held by a ball retriever, a lamp)
    path         the one path through them: the chain of boxes that moves as a ball can, found over the whole
                 video at once (dynamic programming); the ball may be missing on some frames
    kinks        where the path breaks: the speed on the picture changes at once. A ball in the air only bends
                 slowly (gravity, drag); a hand, the floor or the net turn it within one frame
    Flight       between two kinks the ball is in free flight: with one camera its depth is unknown on one
                 picture, but a flight obeys gravity, and where it starts and ends is known (the player who
                 touched it stands on the floor, at a known place). `fly` and `fit` give the flight in metres

Everything is in pixels of a view's reference picture (motion.views), so a camera that pans does not bend the
paths."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import motion

BIN_PX = 16  # the picture cut in squares of this size to find what never moves
STILL_SHARE, STILL_MIN = 0.02, 30  # a square with a box on this share of the frames (and this many) holds no ball
LOOK_BACK = 10  # the path may miss the ball on this many frames read in a row
START_COST, SKIP_COST, MOVE_COST = 2.4, 0.22, 0.7
BOX_WORTH, MOVING_WORTH = 0.2, 0.3  # what a box of the detector is worth at least, and something that moves
BOXED, BOXED_MIN = 0.25, 2  # a piece of path is seen by the detector on this share of its points, and this many
SMALL, BIG = 0.4, 3.2  # a ball looks this many times smaller or bigger than in the middle of the court, at most
STILL_S = 0.4  # a piece of path this long that goes nowhere is not a ball in play
STILL_PASSES = 6
HELD_S, HELD_GAP, HELD_MOVE = (
    0.5,
    4,
    0.3,
)  # in one person's box this long (gaps of frames allowed), moving less than this share of the box
BALL_MS = 38.0  # nothing in volleyball flies faster (137 km/h)
MIN_CHAIN = 4  # boxes in a row that make a piece of path
KINK_WINDOW_S = 0.2  # the speed is read on this much path before and after a frame
KINK_MS = 6.0  # a change of speed over this (m/s, at the scale of the court) is a touch
KINK_APART_S = 0.17
GRAVITY = 9.81
DRAG = 0.033  # 1/m: air drag of a volleyball (0.27 kg, 21 cm, Cd about 0.45): a 25 m/s serve loses 20 m/s each second
RADIUS = 0.105
STEP_S = 1 / 120
OUTLIER_PX = 14.0  # a point of the path this far from the flight fitted through the others is not the ball
NEAR_WEIGHT = 0.25  # how much the likely place of an unanchored flight weighs against a metre off a line of sight


def _on_reference(
    points: np.ndarray, row: np.ndarray, view: np.ndarray, warp: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    placed = view[row] >= 0
    own = np.where(placed[:, None, None], warp[row], np.eye(3))
    moved = np.einsum("nij,nj->ni", own, np.c_[points, np.ones(len(points))])
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = moved[:, :2] / moved[:, 2:3]
    return ref, placed & np.isfinite(ref).all(axis=1)


def _held(row: np.ndarray, centre: np.ndarray, people: tuple, rows: int, fps: float) -> np.ndarray:
    """The candidates that stay in the box of one person without moving much in it: a ball held under an arm,
    a head taken for a ball. `people`: (row, box on the video, track) of everybody seen."""
    p_row, p_box, p_track = people
    dead = np.zeros(len(row), bool)
    p_order = np.argsort(p_row, kind="stable")
    p_bounds = np.searchsorted(p_row[p_order], np.arange(rows + 1))
    order = np.argsort(row, kind="stable")
    bounds = np.searchsorted(row[order], np.arange(rows + 1))
    inside: dict[int, list[tuple[int, int, float, float]]] = {}  # track -> row, candidate, place in the box
    for r in range(rows):
        here, who = order[bounds[r] : bounds[r + 1]], p_order[p_bounds[r] : p_bounds[r + 1]]
        if not len(here) or not len(who):
            continue
        box = p_box[who].astype(float)
        size = np.maximum(1.0, box[:, 2:] - box[:, :2])
        offset = (centre[here][:, None, :] - (box[:, :2] + box[:, 2:])[None] / 2) / size[None]
        for c, p in zip(*np.nonzero((np.abs(offset) <= 0.5).all(axis=2) & (p_track[who] >= 0)[None])):
            inside.setdefault(int(p_track[who[p]]), []).append((r, int(here[c]), *offset[c, p]))
    for items in inside.values():
        at = np.array([item[0] for item in items])
        breaks = np.flatnonzero(np.diff(at) > HELD_GAP) + 1
        for run in np.split(np.arange(len(items)), breaks):
            if (at[run[-1]] - at[run[0]]) / fps < HELD_S:
                continue
            offsets = np.array([items[k][2:] for k in run])
            if np.abs(offsets - np.median(offsets, axis=0)).max() <= HELD_MOVE:
                dead[[items[k][1] for k in run]] = True
    return dead


def candidates(found: dict, people: tuple | None = None, ball_px: dict | None = None) -> dict:
    """What may be the ball: the detector's boxes and the small things that move (motion.py), each with its
    row (index of the frame read), view, place on the reference picture, size and worth. Those that stay in one
    place of the video (an on-screen logo) or of the hall (a lamp, a board that blinks), and those somebody
    holds (`people`: row, box on the video and track of everybody seen), are left out; so is what has not the
    size of a ball (`ball_px`: per view, the width of a ball in the middle of the court on the reference
    picture). `boxed` tells the candidates the detector saw."""
    frames = found["frame"]
    view, warp, _ = motion.views(found)
    row = np.searchsorted(frames, found["b_frame"]).astype(np.int32)
    box = found["b_box"].astype(float)
    centre = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    size = ((box[:, 2] - box[:, 0]) + (box[:, 3] - box[:, 1])) / 2
    worth = BOX_WORTH + np.minimum(found["b_conf"].astype(float), 0.4) / 0.4
    boxed = np.ones(len(row), bool)
    if "d_frame" in found and len(found["d_frame"]):
        moving_row = np.searchsorted(frames, found["d_frame"]).astype(np.int32)
        moving = found["d_xy"].astype(float)
        # a box of the detector that also moves is surer; the moving thing itself is then the same candidate
        twice = np.zeros(len(moving), bool)
        order = np.argsort(row, kind="stable")
        bounds = np.searchsorted(row[order], np.arange(len(frames) + 1))
        for k, (r, place) in enumerate(zip(moving_row, moving)):
            near = order[bounds[r] : bounds[r + 1]]
            if len(near):
                away = np.linalg.norm(centre[near] - place, axis=1)
                best = int(np.argmin(away))
                if away[best] <= max(6.0, 0.8 * size[near[best]]):
                    worth[near[best]] += MOVING_WORTH
                    twice[k] = True
        row = np.r_[row, moving_row[~twice]]
        centre = np.r_[centre, moving[~twice]]
        size = np.r_[size, found["d_size"].astype(float)[~twice]]
        worth = np.r_[worth, np.full(int((~twice).sum()), MOVING_WORTH)]
        boxed = np.r_[boxed, np.zeros(int((~twice).sum()), bool)]
    ref, keep = _on_reference(centre, row, view, warp)
    if people is not None and len(people[0]):
        fps = found["meta"]["fps"] / found["meta"]["stride"]
        keep &= ~_held(row, centre, people, len(frames), fps)
    if ball_px:
        # on the reference picture a thing is as much bigger as its frame was zoomed out
        zoom = np.sqrt(np.abs(np.linalg.det(warp[row][:, :2, :2])))
        wide = np.array([ball_px.get(int(v), np.nan) for v in view[row]])
        with np.errstate(invalid="ignore"):
            keep &= ~((size * zoom < SMALL * wide) | (size * zoom > BIG * wide))
    for where in (centre, ref):  # on the screen, then in the hall
        for v in np.unique(view[row][keep]):
            chosen = np.flatnonzero(keep & (view[row] == v))
            if not len(chosen):
                continue
            cell = np.floor(where[chosen] / BIN_PX).astype(np.int64)
            key = cell[:, 0] * 100003 + cell[:, 1]
            pairs = np.unique(np.c_[key, row[chosen]], axis=0)  # one count per frame
            keys, counts = np.unique(pairs[:, 0], return_counts=True)
            rows_of_view = int((view == v).sum())
            still = keys[counts > max(STILL_MIN, STILL_SHARE * rows_of_view)]
            keep[chosen[np.isin(key, still)]] = False
    order = np.argsort(row[keep], kind="stable")
    named = (("row", row), ("view", view[row]), ("xy", ref), ("worth", worth), ("size", size), ("boxed", boxed))
    return {key: value[keep][order] for key, value in named}


@dataclass
class Path:
    xy: np.ndarray  # (rows, 2) on the reference picture, NaN where the ball is not seen
    conf: np.ndarray  # the worth of what was followed there (0 where nothing)
    view: np.ndarray  # the view of each frame read
    chain: np.ndarray  # number of the piece of path each frame belongs to, -1


def _link(seen: dict, alive: np.ndarray, view: np.ndarray, rows: int, reach) -> list[np.ndarray]:
    """The chains of candidates that make the best path: each chain moves as a ball can (never further than
    `reach(view)` pixels a frame), may skip a few frames, and starting a new chain costs. Returns the
    candidates' indices, chain after chain."""
    index = np.flatnonzero(alive)
    row_of, xy, worth = seen["row"][index], seen["xy"][index], seen["worth"][index]
    bounds = np.searchsorted(row_of, np.arange(rows + 1))
    best_before = np.zeros(rows + 1)  # best total up to (not including) each row
    before_from = np.full(rows + 1, -1, np.int64)  # the candidate that ends the best total before each row
    score = np.full(len(index), -np.inf)
    back = np.full(len(index), -1, np.int64)  # previous candidate of the chain, -1: the chain starts here
    resumed = np.full(len(index), -1, np.int64)  # for a chain's start: the candidate the total before it ended on
    for r in range(rows):
        a, b = bounds[r], bounds[r + 1]
        if b > a:
            step = reach(view[r])
            total = np.full(b - a, best_before[r] - START_COST)
            origin = np.full(b - a, -1, np.int64)
            for gap in range(1, LOOK_BACK + 1):
                if r - gap < 0 or view[r - gap] != view[r]:
                    break
                pa, pb = bounds[r - gap], bounds[r - gap + 1]
                if pb == pa:
                    continue
                away = np.linalg.norm(xy[a:b, None, :] - xy[None, pa:pb, :], axis=2) / (step * gap)
                cost = MOVE_COST * away**2 + SKIP_COST * (gap - 1)
                through = np.where(away <= 1.0, score[None, pa:pb] - cost, -np.inf)
                k = np.argmax(through, axis=1)
                value = through[np.arange(b - a), k]
                better = value > total
                total[better], origin[better] = value[better], pa + k[better]
            score[a:b] = total + worth[a:b]
            back[a:b] = origin
            resumed[a:b] = np.where(origin < 0, before_from[r], -1)
        top = a + int(np.argmax(score[a:b])) if b > a else -1
        if top >= 0 and score[top] > best_before[r]:
            best_before[r + 1], before_from[r + 1] = score[top], top
        else:
            best_before[r + 1], before_from[r + 1] = best_before[r], before_from[r]
    at, pieces = before_from[rows], []
    while at >= 0:
        piece = []
        while True:
            piece.append(at)
            if back[at] < 0:
                break
            at = back[at]
        pieces.append(index[np.array(piece[::-1])])
        at = resumed[at]
    return pieces[::-1]


def path(
    found: dict,
    speed_px: float | dict | None = None,
    still_px: float | dict | None = None,
    people: tuple | None = None,
    ball_px: dict | None = None,
) -> Path:
    """The ball's path. `speed_px`: the fastest a ball moves on the reference picture, pixels per second (a
    number, or one per view; by default two picture widths a second). `still_px`: a ball that stays within this
    many pixels for STILL_S is not in play (by default 1.5% of the width). `people`: see candidates().

    The chains are found, what does not move in them is thrown away with its candidates (a ball lying on the
    floor, a mark of the floor the detector takes for a ball), and the chains are found again without them:
    what was hidden behind them, a ball in the air seen on fewer frames, then comes out."""
    rows = len(found["frame"])
    fps = found["meta"]["fps"] / found["meta"]["stride"]
    view, _, _ = motion.views(found)
    seen = candidates(found, people, ball_px)
    width = found["meta"]["width"]

    def of(value, v: int, default: float) -> float:
        if isinstance(value, dict):
            return float(value.get(int(v), default))
        return float(value or default)

    alive = np.ones(len(seen["row"]), bool)
    pieces: list[np.ndarray] = []
    span = STILL_S * fps
    for _ in range(STILL_PASSES):
        pieces = _link(seen, alive, view, rows, lambda v: of(speed_px, v, 2.0 * width) / fps)
        dropped = False
        for piece in pieces:
            if seen["boxed"][piece].sum() < max(BOXED_MIN, BOXED * len(piece)):
                # a shadow, a limb: it moves, but the detector hardly ever takes it for a ball
                alive[piece] = False
                dropped = True
                continue
            at, places = seen["row"][piece], seen["xy"][piece]
            least = of(still_px, seen["view"][piece[0]], 0.015 * width)
            last = np.searchsorted(at, at + span, side="right") - 1
            for i in np.flatnonzero(at[last] - at >= 0.8 * span):
                window = places[i : last[i] + 1]
                if np.linalg.norm(window - np.median(window, axis=0), axis=1).max() < least:
                    alive[piece[i : last[i] + 1]] = False
                    dropped = True
        if not dropped:
            break
    out = Path(np.full((rows, 2), np.nan), np.zeros(rows), view, np.full(rows, -1, np.int32))
    number = 0
    for piece in pieces:
        if len(piece) < MIN_CHAIN:
            continue
        at = seen["row"][piece]
        out.xy[at] = seen["xy"][piece]
        out.conf[at] = seen["worth"][piece]
        out.chain[at[0] : at[-1] + 1] = number
        number += 1
    return out


def _fit(times: np.ndarray, values: np.ndarray, at: float) -> tuple[np.ndarray, np.ndarray]:
    """Place and speed at `at` of the points (time, value) by a line (few points) or a parabola."""
    degree = 2 if len(times) >= 5 else 1
    coefficients = np.polyfit(times - at, values, degree)
    return coefficients[-1], coefficients[-2]


@dataclass
class Kink:
    row: int  # the frame read nearest to the touch
    t: float  # seconds, from the first frame read
    xy: np.ndarray  # where the ball was, on the reference picture
    change: float  # of speed, pixels per second
    before: np.ndarray  # speed before, pixels per second (NaN at the start of a piece of path)
    after: np.ndarray
    edge: str = ""  # "start" / "end" of a piece of path: the ball appears or is lost there


def kinks(track: Path, fps: float, metre_px: float) -> list[Kink]:
    """Where the ball is touched, and where each piece of path starts and ends. `metre_px`: pixels per metre
    on the court, to tell a touch from the noise of the boxes."""
    out: list[Kink] = []
    window = max(3, int(round(KINK_WINDOW_S * fps)))
    least = KINK_MS * metre_px
    for number in range(int(track.chain.max()) + 1 if len(track.chain) else 0):
        rows = np.flatnonzero((track.chain == number) & np.isfinite(track.xy[:, 0]))
        if len(rows) < MIN_CHAIN:
            continue
        times, places = rows / fps, track.xy[rows]
        found = []
        for i in range(2, len(rows) - 2):
            lo = max(0, i - window)
            hi = min(len(rows), i + window + 1)
            if times[i] - times[lo] > 2 * KINK_WINDOW_S or times[hi - 1] - times[i] > 2 * KINK_WINDOW_S:
                continue
            _, before = _fit(times[lo : i + 1], places[lo : i + 1], times[i])
            _, after = _fit(times[i:hi], places[i:hi], times[i])
            found.append((float(np.linalg.norm(after - before)), i, before, after))
        found.sort(key=lambda item: -item[0])
        taken: list[int] = []
        for change, i, before, after in found:
            if change < least:
                break
            if any(abs(times[i] - times[j]) < KINK_APART_S for j in taken):
                continue
            taken.append(i)
            out.append(Kink(int(rows[i]), float(times[i]), places[i].copy(), change, before, after))
        n = min(len(rows), window + 1)
        _, leaving = _fit(times[:n], places[:n], times[0])
        _, arriving = _fit(times[-n:], places[-n:], times[-1])
        nothing = np.full(2, np.nan)
        out.append(Kink(int(rows[0]), float(times[0]), places[0].copy(), 0.0, nothing, leaving, "start"))
        out.append(Kink(int(rows[-1]), float(times[-1]), places[-1].copy(), 0.0, arriving, nothing, "end"))
    out.sort(key=lambda k: (k.t, k.edge == "start"))
    return out


# ---------------------------------------------------------------------------------------------- in metres


def fly(p0, v0, times) -> np.ndarray:
    """Where a ball that leaves `p0` at speed `v0` is after each of `times` (seconds, increasing): gravity and
    air drag, stepped finely. (N, 3)."""
    times = np.asarray(times, float)
    out = np.zeros((len(times), 3))
    p, v, now = np.array(p0, float), np.array(v0, float), 0.0
    for k, t in enumerate(times):
        while now < t - 1e-9:
            h = min(STEP_S, t - now)
            # midpoint step
            a1 = -DRAG * np.linalg.norm(v) * v - [0, 0, GRAVITY]
            vm = v + a1 * h / 2
            am = -DRAG * np.linalg.norm(vm) * vm - [0, 0, GRAVITY]
            p = p + vm * h
            v = v + am * h
            now += h
        out[k] = p
    return out


def speed_after(v0, seconds: float) -> np.ndarray:
    """The speed of a ball `seconds` after it left at `v0`."""
    v, now = np.array(v0, float), 0.0
    while now < seconds - 1e-9:
        h = min(STEP_S, seconds - now)
        a = -DRAG * np.linalg.norm(v) * v - [0, 0, GRAVITY]
        vm = v + a * h / 2
        v = v + (-DRAG * np.linalg.norm(vm) * vm - [0, 0, GRAVITY]) * h
        now += h
    return v


@dataclass
class Flight:
    t0: float
    t1: float
    p0: np.ndarray  # metres
    v0: np.ndarray  # metres per second
    rms_px: float
    seen: int  # frames it was fitted on
    anchored: tuple = (False, False)  # whether its start and its end were known places

    def at(self, times) -> np.ndarray:
        return fly(self.p0, self.v0, np.clip(np.asarray(times, float) - self.t0, 0.0, None))

    @property
    def p1(self) -> np.ndarray:
        return self.at([self.t1])[0]

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.v0))

    def to_floor(self, limit_s: float = 3.0) -> tuple[float, np.ndarray] | None:
        """When and where the ball would reach the floor if nothing touches it (None: not within limit_s)."""
        times = np.arange(0.0, limit_s, 1 / 60)
        places = fly(self.p0, self.v0, times)
        down = np.flatnonzero(places[:, 2] <= RADIUS)
        down = down[down > 0]
        if not len(down):
            return None
        k = int(down[0])
        a, b = places[k - 1], places[k]
        share = (a[2] - RADIUS) / max(1e-9, a[2] - b[2])
        return float(self.t0 + times[k - 1] + share / 60), a + (b - a) * share

    def crossing(self, y: float) -> tuple[float, np.ndarray] | None:
        """When and where the flight goes through the plane of the net (None: it does not)."""
        times = np.arange(0.0, max(1 / 60, self.t1 - self.t0) + 1 / 60, 1 / 60)
        places = fly(self.p0, self.v0, times)
        side = np.sign(places[:, 1] - y)
        change = np.flatnonzero(side[1:] * side[:-1] < 0)
        if not len(change):
            return None
        k = int(change[0])
        a, b = places[k], places[k + 1]
        share = (y - a[1]) / (b[1] - a[1])
        return float(self.t0 + times[k] + share / 60), a + (b - a) * share


def between(p0, p1, t0: float, t1: float) -> Flight:
    """The flight from one place to another in a given time, when the ball was not seen in between (the drag
    of the air is left out: it is a likely flight, not a measured one)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    span = max(1e-3, t1 - t0)
    v0 = (p1 - p0) / span + np.array([0.0, 0.0, GRAVITY * span / 2])
    for _ in range(4):  # with the drag: aim again until the flight ends where it should
        v0 += (p1 - fly(p0, v0, [span])[0]) / span
    return Flight(float(t0), float(t1), p0.copy(), v0, 0.0, 0, (True, True))


def ray_point(model, pixel, floor_xy) -> tuple[np.ndarray, float]:
    """The point of a pixel's line of sight that is nearest the vertical above a place of the floor: where the
    ball is when it is in the hands of someone standing there. Returns the point and how far (metres, on the
    plan) the line of sight passes from that vertical."""
    origin = model.position()
    ray = (model.rays([pixel]) @ model.rotation)[0]
    flat = ray[:2]
    along = float((np.asarray(floor_xy, float) - origin[:2]) @ flat / max(1e-12, flat @ flat))
    point = origin + along * ray
    return point, float(np.linalg.norm(point[:2] - floor_xy))


def ray_floor(model, pixel, height: float = RADIUS) -> np.ndarray | None:
    """Where a pixel's line of sight meets the floor (the ball's centre is `height` above it)."""
    origin = model.position()
    ray = (model.rays([pixel]) @ model.rotation)[0]
    if ray[2] >= -1e-9:
        return None
    along = (height - origin[2]) / ray[2]
    return origin + along * ray


def fit(
    model, times, pixels, t0: float, t1: float, start=None, end=None, near=None, anchor_px: float = 40.0
) -> Flight | None:
    """The flight seen at `pixels` (reference picture) at `times`, between t0 and t1. `start` / `end`: where
    it begins and ends when known (metres); `near`: with no known start, a place the ball is likely not far
    from (one camera does not tell the depth of a short flight); `anchor_px`: how many pixels a metre off a
    known end weighs. Points of the path that are not on the flight (the path took something else for the
    ball for a frame or two) are left out."""
    times, pixels = np.asarray(times, float), np.asarray(pixels, float).reshape(-1, 2)
    known = (start is not None) + (end is not None)
    if len(times) < (2 if known else 5) or (not known and near is None):
        return None
    flight = _fit_once(model, times, pixels, t0, t1, start, end, near, anchor_px)
    if flight is None or len(times) < 6:
        return flight
    off = np.linalg.norm(model.to_image(flight.at(times)) - pixels, axis=1)
    off = np.where(np.isfinite(off), off, 1e3)
    keep = off <= max(OUTLIER_PX, 3.0 * float(np.median(off)))
    if keep.all() or keep.sum() < max(4, 0.6 * len(times)):
        return flight
    again = _fit_once(model, times[keep], pixels[keep], t0, t1, start, end, near, anchor_px)
    return again or flight


def _fit_once(model, times, pixels, t0, t1, start, end, near, anchor_px) -> Flight | None:
    origin = model.position()
    rays = model.rays(pixels) @ model.rotation
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    tau = times - t0
    span = max(1e-3, t1 - t0)
    gravity = np.array([0.0, 0.0, -GRAVITY])
    # first without drag: the place along each line of sight is linear in (p0, v0)
    rows, right = [], []
    for d, s in zip(rays, tau):
        across = np.eye(3) - np.outer(d, d)
        rows.append(np.c_[across, across * s])
        right.append(across @ (origin - 0.5 * gravity * s * s))
    if start is not None:
        rows.append(np.c_[np.eye(3), np.zeros((3, 3))] * 30.0)
        right.append(np.asarray(start, float) * 30.0)
    elif near is not None:
        rows.append(np.c_[np.eye(3), np.zeros((3, 3))] * NEAR_WEIGHT)
        right.append(np.asarray(near, float) * NEAR_WEIGHT)
    if end is not None:
        rows.append(np.c_[np.eye(3), np.eye(3) * span] * 3.0)
        right.append((np.asarray(end, float) - 0.5 * gravity * span * span) * 3.0)
    system, target = np.vstack(rows), np.concatenate(right)
    if np.linalg.matrix_rank(system) < 6:
        return None
    x = np.linalg.lstsq(system, target, rcond=None)[0]
    if start is not None:
        x[:3] = start
    free = slice(3, 6) if start is not None else slice(0, 6)

    def residuals(x):
        every = np.r_[tau, span] if end is not None else tau
        order = np.argsort(every)
        places = np.zeros((len(every), 3))
        with np.errstate(all="ignore"):
            places[order] = fly(x[:3], np.clip(x[3:], -60, 60), np.clip(every[order], 0.0, None))
            seen = model.to_image(places[: len(tau)]) - pixels
        out = np.where(np.isfinite(seen), seen, 500.0).ravel()
        if end is not None:
            out = np.r_[out, np.nan_to_num(places[-1] - end, nan=50.0) * anchor_px]
        if start is None and near is not None:
            out = np.r_[out, (x[:3] - near) * NEAR_WEIGHT * anchor_px / 8]
        return out

    current = residuals(x)
    damping = 1e-2
    for _ in range(25):
        jacobian = np.zeros((len(current), 6))
        for k in range(free.start, free.stop):
            step = np.zeros(6)
            step[k] = 1e-3
            jacobian[:, k] = (residuals(x + step) - current) / 1e-3
        j = jacobian[:, free]
        try:
            move = np.linalg.solve(j.T @ j + damping * np.eye(j.shape[1]), -j.T @ current)
        except np.linalg.LinAlgError:
            break
        trial = x.copy()
        trial[free] += move
        new = residuals(trial)
        if new @ new < current @ current:
            gain = (current @ current - new @ new) / max(1e-9, current @ current)
            x, current, damping = trial, new, max(1e-5, damping / 3)
            if gain < 1e-5:
                break
        else:
            damping *= 5
            if damping > 1e4:
                break
    seen = current[: 2 * len(tau)]
    rms = float(np.sqrt(np.mean(seen**2))) if len(seen) else 0.0
    return Flight(
        float(t0), float(t1), x[:3].copy(), x[3:].copy(), rms, len(times), (start is not None, end is not None)
    )
