"""The ball, followed through the video of one camera, from the boxes of detections.csv.

The detector sees the ball on about half of the frames, and sometimes sees one where there is none: a mark on the
pitch, a lamp, a white shoe. Taken instant by instant (the best box of each one, at least 0.25), the ball of a
54-minute match was known 65 % of the time, and lost for 2 s or more a quarter of the time. Here the whole video is
read at once, weak boxes included (from 0.1):

- the spots of the image where a "ball" is seen all match long are not the ball (STATIC_*): left out. A camera that
  follows play keeps the ball near the middle of its image, which is then no spot at all: its spots are directions
  (`directions`), and a box the detector is sure of is not left out for the weak ones of its spot;
- the ball is the path through the boxes that collects the most score without ever going faster than a ball can.
  How fast that is in pixels is told by the ball itself: a ball is 22 cm wide, so one seen 15 pixels wide cannot
  move more than 40 pixels from one frame to the next at 60 frames a second (35 m/s). A box off that path, however
  sure the detector is, is something else; a weak box on it is the ball;
- unseen for longer than LINK_S, the path may start again anywhere (the ball came back from behind a player, from
  the net), for a price: a lone box far from everything is not worth it.

Written next to tracks.csv as ball.csv (one row per frame where the ball is seen); `fuse` puts it on the pitch.

On the pitch (`lift`): one camera sees where the ball is in the image, not how far. Rolling, it is where the bottom
of its box meets the ground. In the air, that place is metres too far (a ball 1 m up, seen from a camera 2.5 m high,
lands 1.7 times too far) and it flies about the radar. But a ball is 22 cm wide: how wide it is in the image tells
how far it is. A box clearly wider than a ball lying "there" would be is a ball in the air, placed along its line
of sight at the distance its width tells; one far too narrow is not a ball (a shoe, a sock).

The width tells little from far away: from a stand 70 m from the ball, a box one pixel wider is a ball 2 m nearer,
and the boxes are known to a few pixels. The path tells more (`fly`): between two touches a ball in the air has
one path only, where it left, how fast, and the fall (P0 + V t - g t² / 2, less what the air takes from a fast
ball). The fall is known, so the lines of sight of a few frames give the six numbers, and with them how far the
ball is: no width is needed. A ball that rolls goes straight on the ground, slowing down. Each stretch of sightings
is cut into pieces that one or the other explains (`paths`); a piece that only a flight explains is placed on that
flight, whatever its boxes' widths say. The ground helps the fall: a flight leaves it or comes back to it, and the
flights of a match tell together how far off its falls are (a camera that turns, a pitch whose size is a guess).
What is seen in the air and cannot be placed (off a flight's path before it lands, sweeping the ground faster than
a ball can) is said to be SOMEWHERE on its line of sight, for a second camera to place, rather than put on the
ground metres away.
"""

import csv
import math
from pathlib import Path

import numpy as np

FIELDS = ["frame", "time", "conf", "x1", "y1", "x2", "y2"]
BALL_M = 0.22  # width of a ball (size 4 or 5)
SPEED = 35.0  # m/s: a ball does not go faster (a hard shot is about 30)
SLACK_PX = 8.0  # ...plus this, for the jitter of the boxes
LINK_S = 2.0  # the path goes from a box to another one at most this long after
GAP_COST = 0.01  # each frame unseen on the way costs this (a score of 0.5 on 1 frame out of 50 is still worth it)
JUMP_COST = 1.5  # a step as long as the ball can go costs this (the square of the share of it otherwise)
RESTART = 1.0  # starting again anywhere after LINK_S unseen: a few weak boxes are not worth it
FLOOR = 0.12  # what a box is worth: its score less this (the detector gives 0.10 to 0.15 to shoes and hands)
#                        The three were 0.5, 0.6 and 0 until the 23 Nov match was looked at action by action: with the
#                        ball in the net for 5 s, the path went to a blue shoe 15 m away (4 boxes of 0.12 to 0.36 in
#                        1 s), then to a hand, then to another shoe, and the goal went to the player whose hand it was
CELL_PX = 12  # the image cut in squares of this size, the match in spans of BUCKET_S...
BUCKET_S = 5.0
STATIC_SHARE = 0.15  # ...a square with a ball box in this share of the spans is something that does not move
STATIC_WEAK = 0.03  # (the centre spot at kick-offs: 6 %); from this share when the boxes are weak (median score
WEAK_CONF = 0.25  # below WEAK_CONF: a mark on the pitch, a lamp)
SURE_CONF = 0.4  # ...or, when the camera follows play, the ball rolling over that mark: a box this sure stays
AIR_MORE = 1.25  # a ball this many times wider than one lying where its box meets the ground is in the air...
SMALL = 0.75  # ...one this much narrower is not a ball...
SMALL_CONF = 0.4  # ...unless the detector is this sure of it (a ball half hidden by a foot, by the net)
SIZE_ERR_PX = 1.5  # ...the width of a box being known this well (the benefit of the doubt goes to "lying there")
AIR_SMOOTH_S = 0.07  # ...and "wider" being judged on the boxes this long before and after as well (their median)
AIR_M = 0.4  # under this height the ball is on the ground: placed where its box meets it (more precise)
AIR_FAR_M = 60.0  # no ball is seen further than this
BLUR_PX = 6.5  # a small ball looks wider than it is (blur, the margin of the box): seen² = true² + this².
#                        23 Nov match, 96,000 boxes: a ball 6 px wide is seen 9.4 px wide, one of 20 px 21 px
BLUR_FIT = 500  # with this many boxes, the blur is measured on the match itself (see `blur_px`)
G = 9.81  # m/s²: how a ball in the air falls, which is what tells how far it is (`fly`)
AIR = 0.0133  # per metre: the air slows a ball down by this times its speed squared (430 g, 22 cm wide, a drag
#                        coefficient of 0.25). At 27 m/s that is as hard as the ground pulls it: a long ball is
#                        a metre short of where it would be after half a second, 3.5 m after a second
AIR_STEP_S = 0.05  # ...worked out step by step, this long (`_thrown`)
AIR_ROUNDS = 12  # ...the speed of a flight being looked for in this many rounds at most...
AIR_SETTLED = 0.01  # ...or until it no longer changes by this much (m/s)...
AIR_NUDGE = 0.05  # ...each round trying it this much faster each way (m/s), to see where that leads
PATH_GAP_S = 0.5  # a free path (a flight, a roll) goes on through this long unseen
PATH_FIRST = 8  # sightings a piece of path starts with...
PATH_STEP = 2  # ...and grows by, at least
PATH_FIT = 0.2  # a path explains sightings it passes this close to: this share of the ball's width in the image...
PATH_FIT_PX = 2.0  # ...(the root of the mean square of the gaps), and no less than this
ROLL_SLOWING = 8.0  # m/s²: a ball that rolls slows down no faster than this...
ROLL_GAINING = 2.0  # ...and hardly speeds up (a slope, the wind): what does is not rolling
FLIGHT_S = 0.5  # a flight lasts at least this long: shorter, its fall bends its path by less than the boxes are
#                        known (0.3 s: 11 cm, a few pixels) and the distance it tells is metres off. Seen on a
#                        five-a-side pitch filmed by two cameras: hops of 0.3 s, 20 cm high for the two of them,
#                        were put 4 to 5 m nearer and 70 cm high...
FLIGHT_FALL = 8.0  # ...and its fall bends its path by this many times what the flight misses its sightings by...
FLIGHT_CLEAR = 0.6  # ...is this many times closer to the sightings than the best roll...
FLIGHT_TOP_M = 0.6  # ...rises at least this high (lower, the ground place is as good)...
FLIGHT_HIGH_M = 30.0  # ...and no higher than this...
FLIGHT_UNDER_M = 0.5  # ...never goes this far under the ground...
FLIGHT_SPEED = 1.15 * SPEED  # ...nor faster than a ball can
FLIGHT_JOIN_S = 1.0  # two pieces of flight this close in time are one flight when one path explains both
FLIGHT_OUT = 3.0  # a sighting this many times further from a flight than the others are (their median) is not of it
FLIGHT_TRIES = 12  # the ends of a flight are put right in this many rounds at most
FLIGHT_STRETCH = 1.3  # the flights whose lower end is on the ground this many times further from the camera than
#                        their fall tells, or nearer, at most, say how far off the falls of the match are...
FLIGHT_SCALE_N = 5  # ...when there are this many (their median: `paths`)
FLIGHT_NEAR = 1.1  # a flight whose lower end would be on the ground no more than this many times further than
#                        that is put there: it left the ground or came back to it (higher: a header, a volley)
FLIGHT_REST_S = 1.0  # what is seen off a flight's path this long before it and after it, while its ball has not
#                        left the ground yet or come down, is in the air too: the camera cannot say where
SOMEWHERE = 2  # `fly`'s answer for such a sighting (0: on the ground, 1: in the air there, -1: not a ball)
PACE_S = 0.2  # a ball whose place on the ground goes faster than a ball can (SPEED) over this long is not on
#                        the ground: seen from the side, a ball in the air sweeps the ground behind it several
#                        times faster than it flies. Two cameras on a five-a-side pitch: 1 in 1,000 of the
#                        balls truly on the ground goes that fast, placed a metre off as it is


def read_boxes(detections_csv: Path) -> tuple[np.ndarray, float]:
    """The ball boxes of detections.csv: rows (frame, time, conf, x1, y1, x2, y2) in time order, and the video's
    frame rate."""
    rows, last = [], (0, 0.0)
    with detections_csv.open(encoding="utf-8") as f:
        reader = csv.reader(f)
        head = next(reader, [])
        at = {name: k for k, name in enumerate(head)}
        if head:
            frame, time, kind, conf = at["frame"], at["time"], at["kind"], at["conf"]
            box = [at[k] for k in ("x1", "y1", "x2", "y2")]
            for r in reader:
                if r[kind] == "ball":
                    rows.append((float(r[frame]), float(r[time]), float(r[conf]), *(float(r[k]) for k in box)))
                last = (r[frame], r[time])
    table = np.array(rows, float).reshape(-1, 7)
    table = table[np.argsort(table[:, 0], kind="stable")]
    fps = float(last[0]) / float(last[1]) if float(last[1]) > 0 else 25.0
    return table, fps


def _middles(boxes: np.ndarray) -> np.ndarray:
    return np.c_[(boxes[:, 3] + boxes[:, 5]) / 2, (boxes[:, 4] + boxes[:, 6]) / 2]


def still(boxes: np.ndarray, places: np.ndarray | None = None) -> np.ndarray:
    """True for the boxes on a spot of the image where a ball is seen all match long (not the ball). `places` (N, 2),
    for a camera that follows play: where each box is, in pixels that do not move with the camera (`directions`).
    The ball rolls over the marks too: there, a box the detector is sure of (SURE_CONF) stays when the others of its
    spot are weak."""
    if not len(boxes):
        return np.zeros(0, bool)
    sure = np.inf if places is None else SURE_CONF
    places = _middles(boxes) if places is None else places
    cell = (places[:, 0] // CELL_PX).astype(np.int64) * 100003 + (places[:, 1] // CELL_PX).astype(np.int64)
    bucket = (boxes[:, 1] // BUCKET_S).astype(np.int64)
    spans = max(int(bucket.max() - bucket.min()) + 1, 1)
    out = np.zeros(len(boxes), bool)
    if spans < 12:  # under a minute of video: nothing can be said to be there "all along"
        return out
    order = np.argsort(cell, kind="stable")
    edges = np.flatnonzero(np.r_[True, cell[order][1:] != cell[order][:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        mine = order[a:b]
        share = len(np.unique(bucket[mine])) / spans
        weak = np.median(boxes[mine, 2]) < WEAK_CONF
        if share >= STATIC_SHARE or (share >= STATIC_WEAK and weak):
            out[mine] = boxes[mine, 2] < sure if weak else True
    return out


def directions(boxes: np.ndarray, calibration) -> np.ndarray | None:
    """Where each box is seen from a camera that follows play (`calibration` with its movement, drift.follow): how far
    to the side and how far down of where the calibration's picture looks, in pixels of that picture's middle (N, 2).
    An angle, not a pixel of that picture: it would stretch what is far from where it looks. None for a camera that
    does not follow play."""
    if not len(boxes) or not getattr(getattr(calibration, "drift", None), "follows", False):
        return None
    model = calibration.model
    x, y, z = model.rays(calibration.still(boxes[:, 1], _middles(boxes))).T
    return np.nan_to_num(np.c_[np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))]) * model.focal * model.scale


def follow(boxes: np.ndarray, fps: float) -> np.ndarray:
    """The boxes that are the ball: indices into `boxes` (rows frame, time, conf, x1, y1, x2, y2 in time order), at
    most one per frame."""
    n = len(boxes)
    if not n:
        return np.zeros(0, int)
    frame = boxes[:, 0]
    centre = np.c_[(boxes[:, 3] + boxes[:, 5]) / 2, (boxes[:, 4] + boxes[:, 6]) / 2]
    size = np.maximum((boxes[:, 5] - boxes[:, 3] + boxes[:, 6] - boxes[:, 4]) / 2, 4.0)
    conf = boxes[:, 2]
    per_frame = SPEED / fps / BALL_M  # how many times its own width the ball can move between two frames
    window = LINK_S * fps
    best = np.empty(n)
    back = np.full(n, -1)
    first = np.searchsorted(frame, frame - window, "left")  # first box at most LINK_S before
    before = np.searchsorted(frame, frame, "left")  # first box of the same frame
    top, top_at = np.full(n + 1, -np.inf), np.full(n + 1, -1)  # the best path ending before box k
    for j in range(n):
        value, origin = 0.0, -1  # a path starting here
        lo, hi = first[j], before[j]
        if lo > 0 and top[lo] - RESTART > value:  # ...or again after a long time unseen
            value, origin = top[lo] - RESTART, top_at[lo]
        if hi > lo:
            steps = frame[j] - frame[lo:hi]
            reach = per_frame * np.maximum(size[lo:hi], size[j]) * steps + SLACK_PX
            dist = np.linalg.norm(centre[lo:hi] - centre[j], axis=1)
            link = best[lo:hi] - GAP_COST * (steps - 1) - JUMP_COST * (dist / reach) ** 2
            link[dist > reach] = -np.inf
            k = int(np.argmax(link))
            if link[k] > value:
                value, origin = link[k], lo + k
        best[j] = value + conf[j] - FLOOR
        back[j] = origin
        top[j + 1], top_at[j + 1] = (best[j], j) if best[j] > top[j] else (top[j], top_at[j])
    out, at = [], int(np.argmax(best))
    while at >= 0:
        out.append(at)
        at = int(back[at])
    return np.array(out[::-1], int)


def _up(model) -> float:
    """+1 or -1: the side of the ground the camera is on (a calibration may count heights downwards)."""
    return -1.0 if model.position()[2] < 0 else 1.0


def lying_px(model, ground: np.ndarray) -> np.ndarray:
    """How wide (pixels) a ball lying at these places of the pitch (N, 2) is in the image; NaN off the image."""
    ground = np.asarray(ground, float).reshape(-1, 2)
    centre = np.c_[ground, np.full(len(ground), _up(model) * BALL_M / 2)]
    side = np.cross(centre - model.position(), [0.0, 0.0, 1.0])
    with np.errstate(invalid="ignore"):
        side = side / np.maximum(np.linalg.norm(side, axis=1), 1e-9)[:, None] * BALL_M / 2
        return np.linalg.norm(model.to_image(centre + side) - model.to_image(centre - side), axis=1)


def widths(boxes: np.ndarray) -> np.ndarray:
    """The width of the ball of each box (x1, y1, x2, y2): its smaller side (a ball going fast is drawn out)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])


def blur_px(model, boxes: np.ndarray) -> float:
    """BLUR_PX measured on these boxes: most of them are a ball on the ground, so the median of seen² - lying²
    is the blur². With too few boxes, BLUR_PX."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if len(boxes) < BLUR_FIT:
        return BLUR_PX
    lying = lying_px(model, model.to_ground(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]))
    known = np.isfinite(lying) & (lying >= 4.0)
    if known.sum() < BLUR_FIT:
        return BLUR_PX
    return float(np.sqrt(np.clip(np.median(widths(boxes)[known] ** 2 - lying[known] ** 2), 0.0, (2 * BLUR_PX) ** 2)))


def _around(values: np.ndarray, times: np.ndarray | None, spread: float) -> np.ndarray:
    """Each value replaced by the median of the values at most `spread` seconds from it (rows in time order)."""
    if times is None or len(values) < 3:
        return values
    reach = 6
    stack = np.full((2 * reach + 1, len(values)), np.nan)
    for n, shift in enumerate(range(-reach, reach + 1)):
        lo, hi = max(0, -shift), len(values) - max(0, shift)
        near = np.abs(times[lo + shift : hi + shift] - times[lo:hi]) <= spread
        stack[n, lo:hi] = np.where(near, values[lo + shift : hi + shift], np.nan)
    return np.nanmedian(stack, axis=0)


def lift(
    model, boxes: np.ndarray, blur: float = BLUR_PX, times: np.ndarray | None = None, conf: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Where the ball of each box (x1, y1, x2, y2) is on the pitch: (N, 3) metres, height included, and what it
    is (N,): 0 on the ground (where the bottom of the box meets it), 1 in the air (along its line of sight, at the
    distance its width tells: a box above the horizon, or clearly wider than a ball lying there, SIZE_ERR_PX
    taken off), -1 not a ball (far too narrow for where it is, SIZE_ERR_PX added, the detector not sure of it:
    `conf`; or nowhere). With `times` (rows in time order), "wider" is judged over a few frames (AIR_SMOOTH_S)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    seen = widths(boxes)
    ground = model.to_ground(np.c_[middle[:, 0], boxes[:, 3]])
    lying = lying_px(model, ground)

    def true(width):
        return np.sqrt(np.maximum(width**2 - blur**2, 1.0))

    with np.errstate(invalid="ignore", divide="ignore"):
        wider = _around(np.where(np.isfinite(lying), true(seen - SIZE_ERR_PX) / lying, np.inf), times, AIR_SMOOTH_S)
        # 0: lying there; 1: in the air for sure; between the two, between the two places (no jump at take-off)
        share = np.clip((wider - 1.0) / (AIR_MORE - 1.0), 0.0, 1.0)
        small = np.isfinite(lying) & (true(seen + SIZE_ERR_PX) < SMALL * lying)
        if conf is not None:
            small &= np.asarray(conf, float) < SMALL_CONF
    # how far: the angle a ball of that width fills, between the lines of sight of its two sides
    half = np.c_[true(seen) / 2, np.zeros(len(boxes))]
    left, right = model.rays(middle - half), model.rays(middle + half)
    cos = (left * right).sum(axis=1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
    angle = np.arccos(np.clip(cos, -1.0, 1.0))
    sight = model.rays(middle) @ model.rotation
    sight = sight / np.linalg.norm(sight, axis=1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = BALL_M / angle
    flying = model.position() + sight * far[:, None]
    flying[:, 2] *= _up(model)  # heights count upwards from here on
    out = np.c_[ground, np.full(len(boxes), BALL_M / 2)]
    with np.errstate(invalid="ignore"):
        told = np.isfinite(far) & (far <= AIR_FAR_M) & (flying[:, 2] > BALL_M / 2)
    mixed = told & np.isfinite(lying) & (share > 0)
    out[mixed] += share[mixed, None] * (flying[mixed] - out[mixed])
    above = told & ~np.isfinite(lying)  # above the horizon: nowhere on the ground
    out[above] = flying[above]
    kind = np.where(out[:, 2] >= AIR_M, 1, 0)
    kind[small | ~np.isfinite(out[:, 0])] = -1
    return out, kind


def _thrown(speed, lasts: float, up: float) -> np.ndarray:
    """How far a ball going at `speed` (x, y, z in the pitch frame) is from where it was, every AIR_STEP_S for
    `lasts` seconds (back in time when negative): rows (seconds, x, y, z) in time order. It falls (G) and the air
    slows it down (AIR)."""
    step = AIR_STEP_S if lasts >= 0 else -AIR_STEP_S
    fall = -G * up

    def pull(v):
        air = AIR * math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (-air * v[0], -air * v[1], fall - air * v[2])

    def moved(v, a, by):
        return (v[0] + by * a[0], v[1] + by * a[1], v[2] + by * a[2])

    place, v = (0.0, 0.0, 0.0), tuple(float(x) for x in speed)
    rows = [(0.0, *place)]
    for n in range(1, int(abs(lasts) / AIR_STEP_S) + 2):
        a1 = pull(v)
        v2 = moved(v, a1, step / 2)
        a2 = pull(v2)
        v3 = moved(v, a2, step / 2)
        a3 = pull(v3)
        v4 = moved(v, a3, step)
        a4 = pull(v4)
        place = tuple(place[k] + step / 6 * (v[k] + 2 * v2[k] + 2 * v3[k] + v4[k]) for k in range(3))
        v = tuple(v[k] + step / 6 * (a1[k] + 2 * a2[k] + 2 * a3[k] + a4[k]) for k in range(3))
        rows.append((n * step, *place))
    return np.array(rows if step > 0 else rows[::-1])


class _Seen:
    """The sightings of a camera as `paths` needs them: the middle of each box, its line of sight in the pitch
    frame, where its ball would be if it lay on the ground, and how wide it is."""

    def __init__(self, model, boxes: np.ndarray, times: np.ndarray):
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        self.model, self.times = model, np.asarray(times, float)
        self.up, self.eye = _up(model), model.position()
        self.middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
        self.width = widths(boxes)
        sight = model.rays(self.middle) @ model.rotation
        self.sight = sight / np.linalg.norm(sight, axis=1)[:, None]
        # the matrices whose product with a vector is its cross product with each line of sight
        d, self.cross = self.sight, np.zeros((len(boxes), 3, 3))
        self.cross[:, 0, 1], self.cross[:, 0, 2] = -d[:, 2], d[:, 1]
        self.cross[:, 1, 0], self.cross[:, 1, 2] = d[:, 2], -d[:, 0]
        self.cross[:, 2, 0], self.cross[:, 2, 1] = -d[:, 1], d[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            along = (self.up * BALL_M / 2 - self.eye[2]) / d[:, 2]
        self.lying = self.eye + d * along[:, None]  # the centre of a ball lying where the line of sight comes down
        self.lying[~(along > 0)] = np.nan
        self.flights = {}  # the flights already found, by their sightings

    def pace(self) -> np.ndarray:
        """How fast the place where each ball would lie goes (m/s), from PACE_S / 2 before it to as long after;
        NaN where the ball is not seen half that long around it, or would lie nowhere."""
        first = np.searchsorted(self.times, self.times - PACE_S / 2 - 1e-6)
        last = np.searchsorted(self.times, self.times + PACE_S / 2 + 1e-6) - 1
        lasts = self.times[last] - self.times[first]
        with np.errstate(invalid="ignore", divide="ignore"):
            pace = np.linalg.norm(self.lying[last, :2] - self.lying[first, :2], axis=1) / lasts
        return np.where(lasts >= 0.45 * PACE_S, pace, np.nan)  # half of it at either end of a stretch

    def gaps(self, points: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """How far from each of the sightings `rows` the camera sees these points (pitch frame), in pixels."""
        with np.errstate(invalid="ignore"):
            gap = np.linalg.norm(self.model.to_image(points) - self.middle[rows], axis=1)
        return np.where(np.isfinite(gap), gap, np.inf)

    def off(self, points: np.ndarray, rows: np.ndarray) -> float:
        """How far from the sightings `rows` a path through `points` (pitch frame) passes, in pixels (the root of
        the mean square)."""
        return float(np.sqrt(np.mean(self.gaps(points, rows) ** 2)))

    def close(self, rows: np.ndarray) -> float:
        """How close (pixels) a path must pass to these sightings to explain them."""
        return max(PATH_FIT_PX, PATH_FIT * float(np.median(self.width[rows])))

    def along(self, start: np.ndarray, tau) -> np.ndarray:
        """Where the flight `start` (where it is and how fast at 0: P0, V) is `tau` seconds later (earlier when
        negative), in the pitch frame: it falls, and the air slows it down."""
        tau = np.asarray(tau, float)
        out = np.empty((len(tau), 3))
        for later in (tau >= 0, tau < 0):
            if later.any():
                way = _thrown(start[3:], float(tau[later][np.argmax(np.abs(tau[later]))]), self.up)
                out[later] = start[:3] + np.c_[[np.interp(tau[later], way[:, 0], way[:, k]) for k in (1, 2, 3)]].T
        return out

    def flight(self, rows: np.ndarray, air: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
        """The flight through these sightings: where it starts and how fast (6,), its points at their instants
        (pitch frame) and how far from them it passes (pixels). Each line of sight says the ball is on it:
        sight x (P0 + V t + bend - eye) = 0, which is linear in P0 and V when the bend of the path is known. The
        fall alone bends it the same for every ball (`air` False: quick, and close enough to the sightings to
        tell a flight from a roll). But the air slows a fast ball down, and a flight that only falls explains
        that by a ball going away from the camera: metres off. What the air does depends on the speed, so the
        speed is looked for (three numbers; for each, the best start is known at once), going each round where
        the lines of sight are missed by less, by smaller steps when a round misses them by more."""
        key = (rows.tobytes(), air)
        if key in self.flights:
            return self.flights[key]
        tau = self.times[rows] - self.times[rows[0]]
        cross = self.cross[rows]
        fall = np.c_[np.zeros((len(rows), 2)), -0.5 * G * self.up * tau**2]
        design = np.concatenate([cross, cross * tau[:, None, None]], axis=2).reshape(-1, 6)
        target = np.einsum("nij,nj->ni", cross, self.eye - fall).reshape(-1)
        start = np.linalg.lstsq(design, target, rcond=None)[0]
        if not air:
            points = start[:3] + start[3:] * tau[:, None] + fall
            self.flights[key] = start, points, self.off(points, rows)
            return self.flights[key]
        from_start = cross.reshape(-1, 3)
        to_start = np.linalg.pinv(from_start)
        still = np.zeros(3)

        def missed(speed):
            """What the lines of sight are missed by at that speed, from the best start, and that start."""
            gone = np.einsum("nij,nj->ni", cross, self.along(np.r_[still, speed], tau) - self.eye).reshape(-1)
            place = -to_start @ gone
            return from_start @ place + gone, place

        speed = start[3:]
        miss, place = missed(speed)
        damp = 1e-3
        for _ in range(AIR_ROUNDS):
            slope = np.c_[[(missed(speed + AIR_NUDGE * way)[0] - miss) / AIR_NUDGE for way in np.eye(3)]].T
            pull, bowl = slope.T @ miss, slope.T @ slope
            better = None
            while damp < 1e6:
                step = -np.linalg.solve(bowl + damp * np.diag(np.diag(bowl)), pull)
                tried = missed(speed + step)
                if tried[0] @ tried[0] < miss @ miss:
                    better = step
                    break
                damp *= 10
            if better is None:
                break
            speed, (miss, place), damp = speed + better, tried, max(damp / 10, 1e-6)
            if np.linalg.norm(better) < AIR_SETTLED:
                break
        start = np.r_[place, speed]
        points = self.along(start, tau)
        self.flights[key] = start, points, self.off(points, rows)
        return self.flights[key]

    def roll(self, rows: np.ndarray) -> float:
        """How far from these sightings (pixels) the best roll passes: straight on the ground, slowing down evenly
        (ROLL_SLOWING at most). Infinite when the ball cannot be on the ground there."""
        lying = self.lying[rows]
        if not np.isfinite(lying).all():
            return np.inf
        tau = self.times[rows] - self.times[rows[0]]
        middle = lying[:, :2].mean(axis=0)
        way = np.linalg.svd(lying[:, :2] - middle, full_matrices=False)[2][0]  # the line the ball goes along
        along = (lying[:, :2] - middle) @ way
        fitted = np.polyfit(tau, along, 2) if len(rows) > 3 else np.r_[0.0, np.polyfit(tau, along, 1)]
        forwards = fitted[1] + fitted[0] * tau[-1] >= 0  # its speed half-way: which way it goes along that line
        gaining = 2 * fitted[0] * (1.0 if forwards else -1.0)
        if gaining > ROLL_GAINING or gaining < -ROLL_SLOWING:
            # no ball rolls like that: the best that does goes at an even speed
            fitted = np.r_[0.0, np.polyfit(tau, along, 1)]
        points = np.c_[middle + np.polyval(fitted, tau)[:, None] * way, np.full(len(rows), self.up * BALL_M / 2)]
        return self.off(points, rows)

    def flies(self, rows: np.ndarray) -> np.ndarray | None:
        """The points of the flight through these sightings (x, y, height upwards), or None when they are not one
        (see FLIGHT_*): a flight explains them, clearly better than any roll, and goes where a ball can."""
        lasts = self.times[rows[-1]] - self.times[rows[0]]
        if lasts < FLIGHT_S:
            return None
        close, roll = self.close(rows), self.roll(rows)
        if roll <= close:
            return None
        start, points, off = self.flight(rows)
        if off > close or off >= FLIGHT_CLEAR * roll:
            return None
        half = points[len(points) // 2]
        with np.errstate(invalid="ignore"):
            metre = np.linalg.norm(np.diff(self.model.to_image(np.array([half, half + [0.0, 0.0, 1.0]])), axis=0))
        if not G * lasts**2 / 8 * metre >= FLIGHT_FALL * max(off, 1.0):  # how far the fall bends the path, in pixels
            return None
        height = self.up * points[:, 2]
        top = float((self.up * self.along(start, np.linspace(0.0, lasts, 40))[:, 2]).max())  # seen or not
        if top < FLIGHT_TOP_M or top > FLIGHT_HIGH_M or height.min() < -FLIGHT_UNDER_M:
            return None
        if np.linalg.norm(start[3:]) > FLIGHT_SPEED:
            return None
        return np.c_[points[:, :2], self.up * points[:, 2]]

    def grounded(self, rows: np.ndarray) -> float:
        """How many times further from the camera than its fall tells the flight through these sightings would
        have the lower of its two ends on the ground (infinite when that end is as high as the camera)."""
        points = self.flight(rows)[1]
        eye = self.up * self.eye[2]
        low = min(self.up * points[0, 2], self.up * points[-1, 2])
        return (eye - BALL_M / 2) / (eye - low) if eye > low else np.inf

    def span(self, rows: np.ndarray, far: float = 1.0) -> tuple[float, float]:
        """When the ball of the flight through these sightings left the ground and when it comes down, as its
        path tells (put `far` times further from the camera), FLIGHT_REST_S before its first sighting and after
        its last at most."""
        start, eye = self.flight(rows)[0], self.up * self.eye[2]
        first, last = self.times[rows[0]], self.times[rows[-1]]
        before = np.linspace(-FLIGHT_REST_S, 0.0, 26)
        down = eye + far * (self.up * self.along(start, before)[:, 2] - eye) <= BALL_M / 2
        after = np.linspace(last - first, last - first + FLIGHT_REST_S, 26)
        landed = eye + far * (self.up * self.along(start, after)[:, 2] - eye) <= BALL_M / 2
        return (
            first + (before[np.flatnonzero(down)[-1]] if down.any() else -FLIGHT_REST_S),
            first + (after[np.flatnonzero(landed)[0]] if landed.any() else after[-1]),
        )

    def settle(self, rows: np.ndarray, floor: int, ceiling: int) -> np.ndarray:
        """The rows of a flight with its two ends put right. A piece is grown while a path stays close to its
        sightings on the whole, so its ends hold a few frames of what came before and after (the ball still on
        the ground, already at a player's feet), which pull the flight off by a metre. The sightings at either end
        that the flight of the others does not pass close to (FLIGHT_OUT times what it misses the others by) are
        left out; then those just before, just after and in between that it does pass close to are taken in
        (between `floor` and `ceiling`, no further than PATH_GAP_S from the flight)."""
        for _ in range(FLIGHT_TRIES):
            start, points, _ = self.flight(rows)
            gap = self.gaps(points, rows)
            limit = max(PATH_FIT_PX, FLIGHT_OUT * float(np.median(gap)))
            a, b = 0, len(rows)
            while b - a > PATH_FIRST and gap[a] > limit:
                a += 1
            while b - a > PATH_FIRST and gap[b - 1] > limit:
                b -= 1
            trimmed = rows[a:b]
            start = self.flight(trimmed)[0] if len(trimmed) < len(rows) else start
            near = np.arange(max(floor, trimmed[0] - 1), min(ceiling, trimmed[-1] + 2))
            near = near[~np.isin(near, trimmed)]
            there = self.along(start, self.times[near] - self.times[trimmed[0]])
            reach = np.minimum(
                np.abs(self.times[near] - self.times[trimmed[0]]), np.abs(self.times[near] - self.times[trimmed[-1]])
            )
            inside = (near > trimmed[0]) & (near < trimmed[-1])
            fits = (self.gaps(there, near) <= limit) & (self.up * there[:, 2] >= -FLIGHT_UNDER_M)
            taken = near[fits & (inside | (reach <= PATH_GAP_S))]
            settled = np.union1d(trimmed, taken)
            if len(settled) == len(rows) and (settled == rows).all():
                break
            rows = settled
        return rows


def paths(model, boxes: np.ndarray, times: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, tuple[float, float]]]:
    """The flights among the sightings of the ball (boxes x1, y1, x2, y2 as the calibration frame shows them, in
    time order): a list of (rows, points, span), the rows of each flight, where the ball is at each of them (x, y,
    height upwards, in metres), and when it left the ground and comes down (`_Seen.span`). The sightings are cut
    into pieces a free path explains, a flight or a roll, each
    as long as it can be (a touch, a bounce ends it); the ends of a piece of flight are put right (`settle`), and
    it joins the next one when one flight explains both (the ball unseen for a while, a box that is not the ball
    in between).

    The same path seen from the camera can be any flight nearer or further, falling as much slower or faster:
    the fall says which, but 10 or 20 % off when the camera turns to follow the ball or the size of the pitch is a
    guess, which is a metre of height, and 7 m on the ground from a stand. The ground says it better: a flight
    leaves it or comes back to it more often than not (a kick, a bounce). How many times further from the camera
    the flights of the match must be for their lower end to be on the ground (their median) is how far off its
    falls are: 1.02 on a five-a-side pitch filmed by two fixed cameras, which say 1.02 to 1.05 themselves; 1.10
    for a camera that follows an eleven-a-side match from a stand, its bounces 1.2 m up otherwise. Each flight is
    put that many times further; and with its lower end on the ground when that is hardly further (FLIGHT_NEAR),
    or nearer."""
    seen = _Seen(model, boxes, times)
    n = len(seen.times)
    if n < PATH_FIRST:
        return []

    def explained(a: int, b: int) -> bool:
        rows = np.arange(a, b)
        close = seen.close(rows)
        return seen.flight(rows, air=False)[2] <= close or seen.roll(rows) <= close

    pieces = []
    edges = np.flatnonzero(np.r_[True, np.diff(seen.times) > PATH_GAP_S, True])
    for first, stop in zip(edges[:-1], edges[1:]):
        at = first
        while stop - at >= PATH_FIRST:
            end = at + PATH_FIRST
            if not explained(at, end):
                at += PATH_STEP
                continue
            step = PATH_STEP
            while end < stop:
                further = min(end + step, stop)
                if explained(at, further):
                    end, step = further, max(PATH_STEP, (further - at) // 6)
                elif step > PATH_STEP:
                    step = PATH_STEP  # too far at once: closer steps
                else:
                    break
            pieces.append((at, end, first))
            at = end - 1  # the sighting where a path ends is where the next one starts
    found = [np.arange(a, b) for a, b, _ in pieces if seen.flies(np.arange(a, b)) is not None]
    flights = []
    for k, rows in enumerate(found):
        floor = flights[-1][-1] + 1 if flights else 0
        ceiling = found[k + 1][0] if k + 1 < len(found) else n
        if rows[-1] < floor:
            continue
        rows = seen.settle(rows[rows >= floor], floor, ceiling)
        if flights and seen.times[rows[0]] - seen.times[flights[-1][-1]] <= FLIGHT_JOIN_S:
            both = np.union1d(flights[-1], rows)
            if seen.flies(both) is not None:
                flights[-1] = seen.settle(both, flights[-2][-1] + 1 if len(flights) > 1 else 0, ceiling)
                continue
        if seen.flies(rows) is not None:
            flights.append(rows)
    flights = [rows for rows in flights if seen.flies(rows) is not None]
    grounded = np.array([seen.grounded(rows) for rows in flights])
    fair = grounded[(grounded >= 1 / FLIGHT_STRETCH) & (grounded <= FLIGHT_STRETCH)]
    scale = float(np.median(fair)) if len(fair) >= FLIGHT_SCALE_N else 1.0
    out = []
    for rows, own in zip(flights, grounded):
        far = float(own) if own <= FLIGHT_NEAR * scale else scale
        points = seen.eye + far * (seen.flight(rows)[1] - seen.eye)
        out.append((rows, np.c_[points[:, :2], seen.up * points[:, 2]], seen.span(rows, far)))
    return out


def fly(model, boxes: np.ndarray, times: np.ndarray, place: np.ndarray, kind: np.ndarray):
    """`lift`'s answer (place, kind) with the flights the path tells (`paths`) put on their flight: a ball in
    the air is where its fall says, whatever the width of its boxes told. What is seen off a flight's path while
    its ball is in the air (before the first sighting the flight explains, after the last: the ball was headed, or
    the air and the camera are not known well enough) is in the air too, the camera cannot say where: SOMEWHERE,
    rather than metres away where its box meets the ground. So is a ball on the ground whose place there goes
    faster than a ball can (PACE_S): a flight too short, or seen too little, to be placed. The other sightings
    stay as they were."""
    place, kind = np.array(place, float), np.array(kind)
    times = np.asarray(times, float)
    if len(times):
        with np.errstate(invalid="ignore"):
            kind[(kind == 0) & (_Seen(model, boxes, times).pace() > SPEED)] = SOMEWHERE
    found = paths(model, boxes, times)
    for _, _, (left, down) in found:
        kind[(times > left) & (times < down) & (kind >= 0)] = SOMEWHERE
    for rows, points, _ in found:
        place[rows] = points
        kind[rows] = np.where(points[:, 2] >= AIR_M, 1, 0)
    return place, kind


def follow_file(detections_csv: Path, out_csv: Path | None = None, calibration=None) -> dict:
    """detections.csv -> ball.csv next to it (or `out_csv`); returns what was done. `calibration`, with its movement
    (drift.follow), is needed for a camera that follows play (`directions`)."""
    boxes, fps = read_boxes(detections_csv)
    fixed = still(boxes, directions(boxes, calibration))
    moving = boxes[~fixed]
    kept = moving[follow(moving, fps)]
    out_csv = out_csv or detections_csv.with_name("ball.csv")
    part = out_csv.with_name(out_csv.name + ".part")
    with part.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows([[int(r[0]), round(r[1], 3), round(r[2], 3), *np.round(r[3:], 1)] for r in kept])
    part.replace(out_csv)
    frames = int(boxes[:, 0].max()) + 1 if len(boxes) else 0
    return {
        "path": out_csv,
        "boxes": len(boxes),
        "still": int(fixed.sum()),
        "kept": len(kept),
        "fps": fps,
        "seen": len(kept) / frames if frames else 0.0,
    }


def read(path: Path) -> np.ndarray:
    """ball.csv -> rows (frame, time, conf, x1, y1, x2, y2)."""
    with path.open(encoding="utf-8") as f:
        rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
    return np.array(rows, float).reshape(-1, 7)
