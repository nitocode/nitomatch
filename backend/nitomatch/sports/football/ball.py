"""The ball, followed through the video of one camera, from the boxes of detections.csv.

The detector sees the ball on about half of the frames, and sometimes sees one where there is none: a mark on the
pitch, a lamp, a white shoe. Taken instant by instant (the best box of each one, at least 0.25), the ball of a
54-minute match was known 65 % of the time, and lost for 2 s or more a quarter of the time. Here the whole video is
read at once, weak boxes included (from 0.1):

- the spots of the image where a "ball" is seen all match long are not the ball (STATIC_*): left out;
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
"""
import csv
from pathlib import Path

import numpy as np

FIELDS = ["frame", "time", "conf", "x1", "y1", "x2", "y2"]
BALL_M = 0.22          # width of a ball (size 4 or 5)
SPEED = 35.0           # m/s: a ball does not go faster (a hard shot is about 30)
SLACK_PX = 8.0         # ...plus this, for the jitter of the boxes
LINK_S = 2.0           # the path goes from a box to another one at most this long after
GAP_COST = 0.01        # each frame unseen on the way costs this (a score of 0.5 on 1 frame out of 50 is still worth it)
JUMP_COST = 1.5        # a step as long as the ball can go costs this (the square of the share of it otherwise)
RESTART = 1.0          # starting again anywhere after LINK_S unseen: a few weak boxes are not worth it
FLOOR = 0.12           # what a box is worth: its score less this (the detector gives 0.10 to 0.15 to shoes and hands)
#                        The three were 0.5, 0.6 and 0 until the 23 Nov match was looked at action by action: with the
#                        ball in the net for 5 s, the path went to a blue shoe 15 m away (4 boxes of 0.12 to 0.36 in
#                        1 s), then to a hand, then to another shoe, and the goal went to the player whose hand it was
CELL_PX = 12           # the image cut in squares of this size, the match in spans of BUCKET_S...
BUCKET_S = 5.0
STATIC_SHARE = 0.15    # ...a square with a ball box in this share of the spans is something that does not move
STATIC_WEAK = 0.03     # (the centre spot at kick-offs: 6 %); from this share when the boxes are weak (median score
WEAK_CONF = 0.25       # below WEAK_CONF: a mark on the pitch, a lamp)
AIR_MORE = 1.25        # a ball this many times wider than one lying where its box meets the ground is in the air...
SMALL = 0.75           # ...one this much narrower is not a ball...
SMALL_CONF = 0.4       # ...unless the detector is this sure of it (a ball half hidden by a foot, by the net)
SIZE_ERR_PX = 1.5      # ...the width of a box being known this well (the benefit of the doubt goes to "lying there")
AIR_SMOOTH_S = 0.07    # ...and "wider" being judged on the boxes this long before and after as well (their median)
AIR_M = 0.4            # under this height the ball is on the ground: placed where its box meets it (more precise)
AIR_FAR_M = 60.0       # no ball is seen further than this
BLUR_PX = 6.5          # a small ball looks wider than it is (blur, the margin of the box): seen² = true² + this².
#                        23 Nov match, 96,000 boxes: a ball 6 px wide is seen 9.4 px wide, one of 20 px 21 px
BLUR_FIT = 500         # with this many boxes, the blur is measured on the match itself (see `blur_px`)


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


def still(boxes: np.ndarray) -> np.ndarray:
    """True for the boxes on a spot of the image where a ball is seen all match long (not the ball)."""
    if not len(boxes):
        return np.zeros(0, bool)
    cx, cy = (boxes[:, 3] + boxes[:, 5]) / 2, (boxes[:, 4] + boxes[:, 6]) / 2
    cell = (cx // CELL_PX).astype(np.int64) * 100003 + (cy // CELL_PX).astype(np.int64)
    bucket = (boxes[:, 1] // BUCKET_S).astype(np.int64)
    spans = max(int(bucket.max() - bucket.min()) + 1, 1)
    out = np.zeros(len(boxes), bool)
    if spans < 12:   # under a minute of video: nothing can be said to be there "all along"
        return out
    order = np.argsort(cell, kind="stable")
    edges = np.flatnonzero(np.r_[True, cell[order][1:] != cell[order][:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        mine = order[a:b]
        share = len(np.unique(bucket[mine])) / spans
        if share >= STATIC_SHARE or (share >= STATIC_WEAK and np.median(boxes[mine, 2]) < WEAK_CONF):
            out[mine] = True
    return out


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
    per_frame = SPEED / fps / BALL_M   # how many times its own width the ball can move between two frames
    window = LINK_S * fps
    best = np.empty(n)
    back = np.full(n, -1)
    first = np.searchsorted(frame, frame - window, "left")     # first box at most LINK_S before
    before = np.searchsorted(frame, frame, "left")              # first box of the same frame
    top, top_at = np.full(n + 1, -np.inf), np.full(n + 1, -1)   # the best path ending before box k
    for j in range(n):
        value, origin = 0.0, -1                                 # a path starting here
        lo, hi = first[j], before[j]
        if lo > 0 and top[lo] - RESTART > value:                # ...or again after a long time unseen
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
        near = np.abs(times[lo + shift:hi + shift] - times[lo:hi]) <= spread
        stack[n, lo:hi] = np.where(near, values[lo + shift:hi + shift], np.nan)
    return np.nanmedian(stack, axis=0)


def lift(model, boxes: np.ndarray, blur: float = BLUR_PX, times: np.ndarray | None = None,
         conf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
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
        return np.sqrt(np.maximum(width ** 2 - blur ** 2, 1.0))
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
    flying[:, 2] *= _up(model)   # heights count upwards from here on
    out = np.c_[ground, np.full(len(boxes), BALL_M / 2)]
    with np.errstate(invalid="ignore"):
        told = np.isfinite(far) & (far <= AIR_FAR_M) & (flying[:, 2] > BALL_M / 2)
    mixed = told & np.isfinite(lying) & (share > 0)
    out[mixed] += share[mixed, None] * (flying[mixed] - out[mixed])
    above = told & ~np.isfinite(lying)   # above the horizon: nowhere on the ground
    out[above] = flying[above]
    kind = np.where(out[:, 2] >= AIR_M, 1, 0)
    kind[small | ~np.isfinite(out[:, 0])] = -1
    return out, kind


def follow_file(detections_csv: Path, out_csv: Path | None = None) -> dict:
    """detections.csv -> ball.csv next to it (or `out_csv`); returns what was done."""
    boxes, fps = read_boxes(detections_csv)
    fixed = still(boxes)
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
    return {"path": out_csv, "boxes": len(boxes), "still": int(fixed.sum()), "kept": len(kept), "fps": fps,
            "seen": len(kept) / frames if frames else 0.0}


def read(path: Path) -> np.ndarray:
    """ball.csv -> rows (frame, time, conf, x1, y1, x2, y2)."""
    with path.open(encoding="utf-8") as f:
        rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
    return np.array(rows, float).reshape(-1, 7)
