"""Who the goalkeeper is in a sequence, and what their body does, frame by frame.

The camera is in or behind the goal: the goalkeeper is the person it sees the largest for the longest. `follow`
finds them the way football's ball.py finds the ball: the path through the people of every frame that collects the
most size without ever jumping further than a person can move. The path never teleports: from one box to the next,
however long the goalkeeper was unseen in between, it goes no further than a goalkeeper runs or dives in that time,
and never further than REACH_MAX of their size. Once their shirt is known, the people in another colour are not
followed at all (a player running past while the goalkeeper is a blur). A click of the owner ("the goalkeeper is
here") pins the path where the camera was fooled (a team-mate on the line at a corner, someone walking past the
lens).

From the goalkeeper's 17 points, `Body` then gives, on every frame:

- how many pixels a metre is at their distance (`scale`): shoulder to hip, hip to knee and knee to ankle make
  0.78 of someone's height whatever the posture (SEGMENTS), and the camera sees them full length now and then
  (the highest values of the last seconds). No goal has to be marked for it: every length the analysis gives
  without a marked goal (how far a dive went, how high a hand was) comes from the goalkeeper's own height;
- the middle of the body, where the trunk points, and how far it is tilted from how the goalkeeper stands in
  this view (`lean`). "Upright" is not "up in the image": seen from the top corner of the net, through a
  fisheye, someone standing is tilted. So the direction of the trunk while standing is read from the
  sequence itself (`upright`), or told by the camera's calibration when the goal is marked;
- which way the goalkeeper faces the camera (`facing`): from behind, their left shoulder is on the left of the
  image; from the front (a camera on the pitch), on the right. The goalkeeper's left and right follow from it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = 11, 12, 13, 14, 15, 16
SHOULDERS, HIPS, KNEES, ANKLES, WRISTS = (5, 6), (11, 12), (13, 14), (15, 16), (9, 10)

HEIGHT_M = 1.80  # the goalkeeper's height when it is not given
# shares of someone's height (Drillis & Contini): shoulder at 0.818, hip at 0.530, knee at 0.285, ankle at 0.039
TRUNK, THIGH, SHANK = 0.288, 0.245, 0.246
SEGMENTS = TRUNK + THIGH + SHANK
HIP_UP = 0.49  # the hips above the ankles, standing
SEEN = 0.3  # a point is used from this score
SURE = 0.5  # ...and measured with (the scale) from this one
# following the goalkeeper
CANDIDATES = 6  # per frame, the largest people
LINK_S = 1.5  # the path goes from a box to another at most this long after (later: a restart, below)
# ...and at most this many times the person's size further, per second (a dive: the middle of the body at 5 m/s,
# the box changing from standing to lying on top; a person's size is about 1 m). The size is the smaller of the two
# boxes: a player nearer the camera, larger, does not lengthen the step towards them...
REACH_S = 6.0
REACH_MAX = 3.0  # ...this many times at most, however long after: the goalkeeper keeps their goal
SLACK_PX = 12.0
SIZE_CHANGE = 1.7  # a person does not get this many times larger or smaller between two boxes
GAP_COST = 0.3  # of the score of a box, per frame unseen on the way
JUMP_COST = 1.0  # of the score of a box, for a step as long as allowed
RESTART_S = 1.0  # seen again after LINK_S: only for this long of presence, within REACH_MAX of where they were
SMALLER = 0.45  # ...and only someone at least this size, against the goalkeeper's usual one
PIN = 1000.0  # what a click of the owner is worth
OTHER_SHIRT = 80.0  # a shirt this far from the goalkeeper's (B, G, R) is worth half; 1.5 times as far, not followed
# the body
SMOOTH_S = 0.1  # the points are averaged over this long (the detector's jitter)
BRIDGE_S = 0.35  # unseen for this long at most, the goalkeeper is placed between where they were and are
SCALE_S = 1.5  # the scale is read on the frames this long before and after...
SCALE_TOP = 85  # ...at this percentile (seen full length)
CALM = 0.35  # sizes per second: slower than this, and not lower than usual, the goalkeeper stands


def size_of(boxes: np.ndarray) -> np.ndarray:
    """The size of someone, whatever their posture: the square root of the area of their box (standing or lying,
    about 0.6 of their height)."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    return np.sqrt(np.maximum(boxes[:, 2] - boxes[:, 0], 1.0) * np.maximum(boxes[:, 3] - boxes[:, 1], 1.0))


def _best_path(frame, centre, size, gain, weight, fps, restart, allowed) -> np.ndarray:
    """The path through the boxes (rows in frame order) that collects the most `gain`: indices, one per frame at
    most. `weight`: what a box is worth for its size alone (the costs are shares of it); `restart`: what
    starting again after LINK_S unseen costs (inf: never), within REACH_MAX of the person's size of where the path
    was; `allowed`: the boxes it may start again on."""
    n = len(frame)
    window = LINK_S * fps
    first = np.searchsorted(frame, frame - window, "left")
    before = np.searchsorted(frame, frame, "left")
    best, back = np.empty(n), np.full(n, -1)
    for j in range(n):
        value, origin = 0.0, -1
        lo, hi = first[j], before[j]
        if allowed[j] and lo > 0 and np.isfinite(restart):
            # seen again: near where the path was, never across the picture
            reach = REACH_MAX * np.minimum(size[:lo], size[j]) + SLACK_PX
            near = np.linalg.norm(centre[:lo] - centre[j], axis=1) <= reach
            if near.any():
                k = int(np.argmax(np.where(near, best[:lo], -np.inf)))
                if best[k] - restart > value:
                    value, origin = best[k] - restart, k
        if hi > lo:
            steps = frame[j] - frame[lo:hi]
            larger = np.maximum(size[lo:hi], size[j])
            reach = np.minimum(REACH_S * steps / fps, REACH_MAX) * np.minimum(size[lo:hi], size[j]) + SLACK_PX
            dist = np.linalg.norm(centre[lo:hi] - centre[j], axis=1)
            ratio = larger / np.minimum(size[lo:hi], size[j])
            cost = (GAP_COST * (steps - 1) + JUMP_COST * (dist / reach) ** 2) * np.minimum(weight[lo:hi], weight[j])
            link = best[lo:hi] - cost
            link[(dist > reach) | (ratio > SIZE_CHANGE)] = -np.inf
            k = int(np.argmax(link))
            if link[k] > value:
                value, origin = link[k], lo + k
        best[j] = value + gain[j]
        back[j] = origin
    out, at = [], int(np.argmax(best)) if n else -1
    while at >= 0:
        out.append(at)
        at = int(back[at])
    return np.array(out[::-1], int)


def follow(
    frame: np.ndarray, boxes: np.ndarray, fps: float, pins: list[tuple[int, float, float]] = (), shirts=None
) -> np.ndarray:
    """The boxes that are the goalkeeper: indices into `boxes` (people of one sequence, rows in frame order),
    one per frame at most. `pins`: (frame, x, y) where the owner clicked the goalkeeper. `shirts`: the colour of
    each one's shirt (N, 3): the goalkeeper does not wear the players' colours, so once they are found a box of
    another colour is worth less than nothing (a player running past while the goalkeeper is a blur)."""
    frame = np.asarray(frame)
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    if not len(boxes):
        return np.zeros(0, int)
    size = size_of(boxes)
    # the largest few of each frame
    keep = np.zeros(len(boxes), bool)
    edges = np.flatnonzero(np.r_[True, frame[1:] != frame[:-1], True])
    for a, b in zip(edges[:-1], edges[1:]):
        keep[a + np.argsort(-size[a:b])[:CANDIDATES]] = True
    weight = size / max(float(np.percentile(size, 95)), 1.0)
    bonus = np.zeros(len(boxes))
    for at, x, y in pins:
        near = np.flatnonzero(np.abs(frame - at) <= 3)
        if not len(near):
            continue
        inside = near[(boxes[near, 0] <= x) & (x <= boxes[near, 2]) & (boxes[near, 1] <= y) & (y <= boxes[near, 3])]
        for f in np.unique(frame[inside]):
            same = inside[frame[inside] == f]
            chosen = same[np.argmin(size[same])]  # the smallest box around the click: the person, not a group
            keep[frame == f] = False
            keep[chosen] = True
            bonus[chosen] = PIN
    index = np.flatnonzero(keep)
    f, s, w = frame[index], size[index], weight[index]
    c = np.c_[(boxes[index, 0] + boxes[index, 2]) / 2, (boxes[index, 1] + boxes[index, 3]) / 2]
    everyone = np.ones(len(index), bool)
    path = _best_path(f, c, s, w + bonus[index], w, fps, np.inf, everyone)
    if not len(path):
        return np.zeros(0, int)
    usual = float(np.median(s[path]))
    restart = RESTART_S * fps * float(np.median(w[path]))
    gain = w.copy()
    if shirts is not None:
        colours = np.asarray(shirts, float).reshape(-1, 3)[index]
        worn = colours[path][np.isfinite(colours[path]).all(axis=1)]
        if len(worn) >= 5:
            away = np.linalg.norm(colours - np.median(worn, axis=0), axis=1)
            factor = np.clip(1.5 - away / OTHER_SHIRT, -0.5, 1.0)
            gain = w * np.where(np.isfinite(factor), factor, 0.7)
            # someone in another colour is not the goalkeeper: left out, unless the owner clicked them
            other = (factor < 0) & (bonus[index] == 0)
            index, f, s, w, c, gain = index[~other], f[~other], s[~other], w[~other], c[~other], gain[~other]
    path = _best_path(f, c, s, gain + bonus[index], w, fps, restart, s >= SMALLER * usual)
    return index[path]


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """A moving average over `window` rows that skips the NaN (rows in time order, any number of columns)."""
    if window <= 1 or len(values) < 2:
        return values.copy()
    flat = values.reshape(len(values), -1)
    known = np.isfinite(flat)
    kernel = np.ones(window)
    total = np.apply_along_axis(lambda v: np.convolve(v, kernel, "same"), 0, np.where(known, flat, 0.0))
    count = np.apply_along_axis(lambda v: np.convolve(v, kernel, "same"), 0, known.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(known & (count > 0), total / count, np.nan)
    return out.reshape(values.shape)


def _bridge(values: np.ndarray, times: np.ndarray, longest: float) -> np.ndarray:
    """NaN runs no longer than `longest` seconds filled in a straight line between their two ends."""
    out = values.copy()
    flat = out.reshape(len(out), -1)
    for column in range(flat.shape[1]):
        v = flat[:, column]
        known = np.flatnonzero(np.isfinite(v))
        for a, b in zip(known[:-1], known[1:]):
            if b - a > 1 and times[b] - times[a] <= longest:
                v[a + 1 : b] = np.interp(times[a + 1 : b], [times[a], times[b]], [v[a], v[b]])
    return out


def _rolling_top(values: np.ndarray, times: np.ndarray, spread: float, percentile: float) -> np.ndarray:
    """The percentile of the known values at most `spread` seconds from each row; NaN with fewer than 4."""
    out = np.full(len(values), np.nan)
    lo = np.searchsorted(times, times - spread, "left")
    hi = np.searchsorted(times, times + spread, "right")
    for i in range(len(values)):
        near = values[lo[i] : hi[i]]
        near = near[np.isfinite(near)]
        if len(near) >= 4:
            out[i] = np.percentile(near, percentile)
    return out


def _mid(points: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    """The middle of two points (F, 2): of the two when both are seen, the one seen otherwise, else NaN."""
    a, b = points[:, pair[0], :2], points[:, pair[1], :2]
    with np.errstate(invalid="ignore"):
        return np.where(np.isfinite(a) & np.isfinite(b), (a + b) / 2, np.where(np.isfinite(a), a, b))


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The angle between the directions a and b (N, 2), in degrees (0 to 180)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


@dataclass
class Body:
    """The goalkeeper through one sequence: one row per frame analysed, NaN where they are not seen."""

    frame: np.ndarray  # (F,) frames of the video
    t: np.ndarray  # (F,) seconds
    seen: np.ndarray  # (F,) the detector saw them on this frame
    box: np.ndarray  # (F, 4)
    points: np.ndarray  # (F, 17, 2) pixels, smoothed; NaN for a point not seen
    centre: np.ndarray  # (F, 2) the middle of shoulders and hips
    scale: np.ndarray  # (F,) pixels per metre at the goalkeeper's distance
    trunk: np.ndarray  # (F, 2) from the hips to the shoulders (pixels)
    upright: np.ndarray  # (2,) where the trunk points when the goalkeeper stands, in this view
    lean: np.ndarray  # (F,) degrees between the trunk and `upright`
    tall: np.ndarray  # (F,) how high the body stands along `upright`, as a share of the goalkeeper's height
    speed: np.ndarray  # (F,) metres a second, of the centre
    velocity: np.ndarray  # (F, 2) metres a second: to the right of the image, down the image
    facing: str  # "behind" (the camera sees the goalkeeper's back) or "front"
    height_m: float

    @property
    def share_seen(self) -> float:
        return float(self.seen.mean()) if len(self.seen) else 0.0

    def metres(self, pixels):
        """A length or a displacement in pixels, in metres at the goalkeeper's distance (rows of `scale`)."""
        return np.asarray(pixels, float) / (self.scale[:, None] if np.ndim(pixels) == 2 else self.scale)

    def right(self, dx):
        """A displacement to the right of the image, as one to the goalkeeper's right (they face the pitch)."""
        return np.asarray(dx, float) * (1.0 if self.facing == "behind" else -1.0)


def body(
    frame: np.ndarray,
    boxes: np.ndarray,
    points: np.ndarray,
    all_frames: np.ndarray,
    fps: float,
    height_m: float = HEIGHT_M,
    upright=None,
) -> Body:
    """The goalkeeper's body on every frame of a sequence, from the boxes and points `follow` chose (`frame`,
    `boxes`, `points` (K, 17, 3)); `all_frames`: the frames analysed in the sequence. `upright`: a function giving,
    for image points (N, 2), the direction of "up" there (from a marked goal), else read from the sequence."""
    all_frames = np.asarray(all_frames)
    n = len(all_frames)
    t = all_frames / fps
    at = np.searchsorted(all_frames, frame)
    seen = np.zeros(n, bool)
    seen[at] = True
    box = np.full((n, 4), np.nan)
    box[at] = boxes
    raw = np.full((n, 17, 2), np.nan)
    score = np.zeros((n, 17))
    raw[at] = points[:, :, :2]
    score[at] = points[:, :, 2]
    raw[score < SEEN] = np.nan
    step = float(np.median(np.diff(t))) if n > 1 else 1.0 / fps
    window = max(1, int(round(SMOOTH_S / step)) | 1)
    smooth = _smooth(_bridge(raw, t, BRIDGE_S), window)
    box = _bridge(box, t, BRIDGE_S)
    shoulders, hips = _mid(smooth, SHOULDERS), _mid(smooth, HIPS)
    with np.errstate(invalid="ignore"):
        centre = np.where(np.isfinite(shoulders) & np.isfinite(hips), (shoulders + hips) / 2, np.nan)
    # where the trunk is not seen (a dive across the lens), the middle of the box stands for the centre
    middle = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    centre = np.where(np.isfinite(centre), centre, middle)
    trunk = shoulders - hips

    # the scale: the body's segments seen full length (points the detector is sure of)
    sure = np.full((n, 17, 2), np.nan)
    sure[at] = points[:, :, :2]
    low = np.zeros((n, 17), bool)
    low[at] = points[:, :, 2] < SURE
    sure[low | ~seen[:, None]] = np.nan
    length = np.linalg.norm(_mid(sure, SHOULDERS) - _mid(sure, HIPS), axis=1)
    legs = []
    for hip, knee, ankle in ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE)):
        legs.append(
            np.linalg.norm(sure[:, hip] - sure[:, knee], axis=1)
            + np.linalg.norm(sure[:, knee] - sure[:, ankle], axis=1)
        )
    leg = np.fmax(legs[0], legs[1])
    whole = (length + leg) / (SEGMENTS * height_m)
    scale = _rolling_top(whole, t, SCALE_S, SCALE_TOP)
    known = whole[np.isfinite(whole)]
    fallback = float(np.percentile(known, SCALE_TOP)) if len(known) >= 4 else np.nan
    if not np.isfinite(fallback):  # no leg ever seen whole: the box of someone standing is about their height
        sizes = size_of(box[np.isfinite(box[:, 0])]) if np.isfinite(box[:, 0]).any() else np.array([100.0])
        fallback = float(np.median(sizes)) / (0.6 * height_m)
    scale = np.where(np.isfinite(scale), scale, fallback)
    scale = _smooth(scale, max(1, int(round(0.5 / step)) | 1))

    # speed of the centre, in metres a second
    velocity = np.full((n, 2), np.nan)
    if n > 2:
        velocity[1:-1] = (centre[2:] - centre[:-2]) / (t[2:] - t[:-2])[:, None]
        velocity[0], velocity[-1] = velocity[1], velocity[-2]
    velocity = _smooth(velocity / scale[:, None], window)
    speed = np.linalg.norm(velocity, axis=1)

    # upright: where the trunk points while the goalkeeper stands still, as tall as usual
    with np.errstate(invalid="ignore"):
        tall = np.linalg.norm(trunk, axis=1) / scale
    if upright is not None:
        up = upright(np.where(np.isfinite(centre), centre, 0.0))
        lean = _angle(trunk, up)
        usual = np.nanmedian(up, axis=0) if n else np.array([0.0, -1.0])
    else:
        with np.errstate(invalid="ignore"):
            calm = np.isfinite(tall) & (speed < CALM * 0.6 * height_m) & (tall >= 0.7 * TRUNK * height_m)
        if calm.sum() >= 5:
            unit = trunk[calm] / np.linalg.norm(trunk[calm], axis=1)[:, None]
            usual = np.median(unit, axis=0)
        else:
            usual = np.array([0.0, -1.0])
        usual = usual / max(float(np.linalg.norm(usual)), 1e-9)
        up = np.tile(usual, (n, 1))
        lean = _angle(trunk, up)
    # how high the body stands: its box, measured along "up" (a box does not need the points to be seen)
    extent = np.abs(up[:, 0]) * (box[:, 2] - box[:, 0]) + np.abs(up[:, 1]) * (box[:, 3] - box[:, 1])
    stands = extent / (scale * height_m)
    # ...against how high it is when standing still (1.0), whatever the view makes of it
    with np.errstate(invalid="ignore"):
        quiet = np.isfinite(stands) & (speed < CALM * 0.6 * height_m) & (lean < 25)
    if quiet.sum() >= 5:
        stands = stands / max(float(np.median(stands[quiet])), 1e-6)

    # facing: seen from behind, the left shoulder is on the left of the image
    across = smooth[:, R_SHOULDER, 0] - smooth[:, L_SHOULDER, 0]
    with np.errstate(invalid="ignore"):
        standing = np.isfinite(across) & (lean < 30)
    facing = "behind" if not standing.any() or float(np.median(across[standing])) >= 0 else "front"

    return Body(
        all_frames, t, seen, box, smooth, centre, scale, trunk, usual, lean, stands, speed, velocity, facing, height_m
    )
