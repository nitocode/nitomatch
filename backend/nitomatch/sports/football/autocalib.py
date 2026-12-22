"""The marks of a camera that follows play, found without clicks: from the white lines of the pitch it films.

A camera that turns and zooms from one place never shows the whole pitch at once, and who filmed it may have
nothing to click on a frame (one camera, a 4K picture of a part of the pitch at a time). Its movement, measured
first (drift.py), says how each frame sits in the first frame's picture. From that and the painted lines:

1. the focal length of the first frame: the maps of a camera that only turns and zooms are K0 R Kt^-1, and the
   focal for which they are all turns is the camera's (self-calibration of a rotating camera);
2. the ground: the long straight lines of every frame, turned into directions seen from the first camera, meet
   at two vanishing points square to each other (the pitch's length and its width); the ground is square to both;
3. the pitch from above: every line pixel of every frame laid on the ground (the camera one unit high) draws the
   lines of the pitch up to scale; the drawing of the pitch is slid and stretched over it until they lie on each
   other: its scale is the camera's height, its place the camera's;
4. clicks: on the frames, the line pixels along each line of the placed drawing are taken as if clicked along it,
   and the marks where two of them cross as if clicked on them. `calibrate.fit_following` fits the camera on them
   as on clicks made by hand, and the owner can check them, move one, add or remove some before saving.

A lens that bends the picture (a wide one: one or two percent at the corners) is told first: the measured movement
is then made that of one camera behind that lens (settle.py), the marks are searched through it, and the bend is
kept that holds the lines found best (`find`). The movement made is given back with the clicks: it is the one
they hold through, to write as the camera's drift.json.

OpenCV and numpy; the frames are read once, small (about 960 pixels wide).
"""

import logging
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .calibrate import Clicks, PitchSize
from .formats import PitchKind
from .lens import KnownPoint, LinePoints

log = logging.getLogger(__name__)

WORK_WIDTH = 960  # the frames are looked at this wide
FRAMES = 48  # frames read over the video, at most
NEXT_FRAMES = 2  # the people taken out of a frame's lines: those of a frame the detector looked at this near
# the lens's bend: tried at these shares of what the movement alone tells (settle.solve), further when the best
# is the first or the last of them
BENDS, BENDS_BELOW, BENDS_ABOVE = (0.4, 0.6, 0.8, 1.0, 1.2, 1.5), (0.25, 0.1), (1.9, 2.4)


class NotFound(ValueError):
    """The lines of the pitch could not be found well enough to place it: clicks by hand are needed."""


@dataclass
class Found:
    """What `find` found, with what it was found from, to draw it and to check it."""

    clicks: Clicks
    focal_px: float  # of the first frame
    height_m: float  # of the camera above the ground
    position: tuple  # of the camera on the pitch (x, y), metres
    size: tuple  # length, width of the pitch, metres
    agreement: float  # share of the drawn lines seen in the video, and of the lines seen that are drawn (0 to 1)
    notes: list = field(default_factory=list)
    fit: object = None  # calibrate.fit_following on the clicks
    # the camera's movement made that of one camera behind a lens that bends (settle.py), when the lens does: the
    # clicks hold through it, not through the measured one (to write as the camera's drift.json)
    motion: object = None


# ---- 1. the lines of each frame -----------------------------------------------------------------------------
def turf(hsv):
    """The pitch in a frame (uint8 0/1): pixels of the turf's colour (its hue found at the bottom of the frame,
    where the pitch is), the holes the players and the lines make filled, a few pixels more around it (the lines
    on its edges). Its colour varies from a pitch to another (dry yellow grass, deep green turf), hence the hue
    measured rather than fixed."""
    import cv2

    hue, sat, val = cv2.split(hsv)
    green = (hue > 15) & (hue < 100) & (sat > 40) & (val > 30)
    bottom = hue[hsv.shape[0] * 3 // 5 :][green[hsv.shape[0] * 3 // 5 :]]
    if len(bottom) < 100:
        return np.zeros(hue.shape, np.uint8)
    usual = int(np.argmax(np.bincount(bottom, minlength=180)))
    grass = (green & (np.abs(hue.astype(int) - usual) <= 9)).astype(np.uint8)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grass)
    big = np.zeros(count, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] > 0.02 * grass.size
    pitch = big[labels].astype(np.uint8)
    # holes: what is not pitch and touches no edge of the frame
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - pitch)
    h, w = pitch.shape
    for i in range(1, count):
        x, y, bw, bh = stats[i, :4]
        if x > 0 and y > 0 and x + bw < w and y + bh < h:
            pitch[labels == i] = 1
    return cv2.dilate(pitch, np.ones((9, 9), np.uint8))


def line_mask(frame, scale: float, people=()):
    """Pixels of the white lines painted on the pitch of a frame, at `scale` (uint8 0/1). Brighter and paler than
    the turf around them, a few pixels away (thin, or as thick as a line seen close), much more than the turf's
    own grain there; in pieces longer than wide; outside the boxes of the `people` detected on the frame (their
    socks, their shirts). `people`: boxes (x1, y1, x2, y2) in pixels of the frame."""
    import cv2

    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    _, sat, val = cv2.split(hsv)
    pitch = turf(hsv)
    for x1, y1, x2, y2 in people:
        pad = 0.15 * (x2 - x1)
        cv2.rectangle(
            pitch,
            (int((x1 - pad) * scale), int((y1 - pad) * scale)),
            (int((x2 + pad) * scale), int((y2 + pad) * scale)),
            0,
            -1,
        )
    lines = np.zeros(val.shape, bool)
    for size in (9, 25):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        bright = cv2.morphologyEx(val, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
        pale = cv2.morphologyEx(sat, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
        # the turf's own grain around: on the pitch only (the stands, the walls beyond it are busier)
        reach = (4 * size + 1, 4 * size + 1)
        grain = cv2.blur(bright * pitch, reach) / np.maximum(cv2.blur(pitch.astype(np.float32), reach), 1e-3)
        lines |= (bright > np.maximum(8.0, 2.5 * grain)) & (pale > 10)
    lines = (lines & (pitch > 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(lines)
    keep = np.zeros(count, bool)
    for i in range(1, count):
        w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        keep[i] = max(w, h) >= 20 and area <= 12 * max(w, h)
    return keep[labels].astype(np.uint8), small


def people_at(detections: Path, times, fps: float) -> dict:
    """The boxes of the people detected (detections.csv of `detect`) on the frames nearest to each of `times`:
    {index in times: [(x1, y1, x2, y2), ...]}. Empty when the file is not there. The detector may have looked at 1
    frame out of 2 (a fast video on a full-size pitch): then the people of the frame next to it, a hundredth of a
    second away."""
    import csv

    out = {i: [] for i in range(len(times))}
    looked = detected_frames(detections)
    if not len(looked):
        return out
    frames = defaultdict(list)  # frame looked at -> the indices of `times` it stands for
    for i, at in enumerate(times):
        nearest = int(looked[np.abs(looked - at * fps).argmin()])
        if abs(nearest - at * fps) <= NEXT_FRAMES:
            frames[nearest].append(i)
    with Path(detections).open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("kind") != "person":
                continue
            found = frames.get(int(row["frame"])) or frames.get(int(round(float(row["time"]) * fps))) or ()
            for i in found:
                out[i].append(tuple(float(row[k]) for k in ("x1", "y1", "x2", "y2")))
    return out


def detected_frames(detections: Path | None) -> np.ndarray:
    """The frames the detector looked at (detections.csv of `detect`), in order; empty without the file."""
    import csv

    if not detections or not Path(detections).exists():
        return np.array([], int)
    with Path(detections).open(encoding="utf-8") as f:
        return np.unique(np.array([int(row["frame"]) for row in csv.DictReader(f)], int))


def sample(video: Path, motion, frames: int = FRAMES, detections: Path | None = None, progress=None):
    """`frames` frames spread over the video, as line masks: (seconds, masks, scale). `detections`: the
    detections.csv of the camera, to take the people out of the lines; `progress(share)`: called after each frame."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH) or motion.size[0]
        last = min(count / fps - 0.5, float(motion.times[-1])) if count else float(motion.times[-1])
        scale = min(1.0, WORK_WIDTH / width)
        wanted = [round(at * fps) / fps for at in np.linspace(0.0, max(0.0, last), frames)]
        people = people_at(detections, wanted, fps)
        times, masks = [], []
        for i, at in enumerate(wanted):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(round(at * fps)))
            ok, frame = capture.read()
            if not ok:
                continue
            mask, _ = line_mask(frame, scale, people[i])
            times.append(float(at))
            masks.append(mask)
            if progress:
                progress((i + 1) / len(wanted))
    finally:
        capture.release()
    if not masks:
        raise NotFound("the video could not be read")
    return np.array(times), np.array(masks), scale


# ---- 2. the first frame's focal length, the ground's directions -------------------------------------------
def first_focal(motion) -> float | None:
    """The focal length of the first frame (pixels) for which the maps of the video are turns: each map is
    K0 R Kt^-1 (K0, Kt: the lens of the first frame and of frame t, square pixels, centred), so K0^-1 M has two
    columns of the same length as the third over Kt's focal, square to each other. None when the camera did not
    turn enough to tell (the maps all near the same)."""
    width, height = motion.size
    centre = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]])
    picks = np.linspace(0, len(motion.maps) - 1, min(400, len(motion.maps))).astype(int)
    maps = np.array([centre @ m @ np.linalg.inv(centre) for m in np.asarray(motion.maps)[picks]])
    turned = [np.linalg.norm(m / m[2, 2] - np.eye(3)) for m in maps]
    if np.percentile(turned, 90) < 0.02:
        return None

    def spread(focal):
        out = []
        for m in maps:
            n = np.diag([1 / focal, 1 / focal, 1.0]) @ m
            then = np.linalg.norm(n[:, 2]) / np.sqrt((n[:, 0] @ n[:, 0] + n[:, 1] @ n[:, 1]) / 2)
            turn = n @ np.diag([then, then, 1.0])
            turn /= np.cbrt(abs(np.linalg.det(turn)))
            out.append(np.linalg.norm(turn.T @ turn - np.eye(3)))
        return float(np.median(out))

    from scipy.optimize import minimize_scalar

    grid = np.geomspace(0.3, 8.0, 40) * width
    values = [spread(f) for f in grid]
    best = int(np.argmin(values))
    if values[best] > 0.5 * np.median(values):  # no clear minimum: the focal does not show
        return None
    low, high = grid[max(0, best - 1)], grid[min(len(grid) - 1, best + 1)]
    return float(minimize_scalar(spread, bounds=(low, high), method="bounded", options={"xatol": 1.0}).x)


def _rays(motion, lens_inv, at, pixels):
    """Pixels of the frame at second `at` -> unit directions of the first frame's camera."""
    m = motion.map_at([at])[0]
    rays = (lens_inv @ m @ np.c_[pixels, np.ones(len(pixels))].T).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def level_up(tilt, roll):
    """The ground's up seen from a camera (x right, y down, forward) looking `tilt` radians below the horizon,
    turned `roll` radians about the way it looks."""
    return np.array([np.sin(roll) * np.cos(tilt), -np.cos(roll) * np.cos(tilt), -np.sin(tilt)])


def _level_pair(normals, weights, near, tilts=(0.0, 70.0), roll=20.0):
    """The two directions of the pitch (square to each other, on one ground) that the most line length meets at,
    the ground seen by a camera held level: below the horizon by `tilts` degrees, turned by `roll` degrees at most
    (a camera filming a match is not tipped on its side). Searched over the tilt, the roll and the way the pitch
    lies on that ground, coarse then fine. `normals`: of the planes through the camera and each straight line seen,
    `weights`: the lines' lengths. Free of the camera's tilt, the most supported pair of a wide view may be two
    unrelated directions (lines of the small pitches painted across a big one, a line seen in a frame and another
    frame's), which would tip the ground on its side."""
    ways = np.radians(np.arange(0, 180, 0.25))

    def pair_at(tilt, turn, tolerance):
        """The most line length a pair of square directions meets at, on the ground of that tilt and roll."""
        up = level_up(np.radians(tilt), np.radians(turn))
        e1 = np.cross(up, [0, 0, 1.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        directions = np.cos(ways)[:, None] * e1 + np.sin(ways)[:, None] * e2  # on the ground
        support = (np.abs(directions @ normals.T) < tolerance).astype(np.float32) @ weights
        pair = support + np.roll(support, -len(ways) // 2)  # each way and the one square to it
        k = int(np.argmax(pair[: len(ways) // 2]))
        return float(pair[k]), directions[k], directions[k + len(ways) // 2]

    # every degree with a wider tolerance (the peak of a zoomed view is narrower than a degree), then the best
    # few again, finely, with the true one
    coarse = sorted(
        (
            (pair_at(tilt, turn, 2 * near)[0], tilt, turn)
            for tilt in np.arange(tilts[0], tilts[1] + 0.1, 1.0)
            for turn in np.arange(-roll, roll + 0.1, 1.0)
        ),
        reverse=True,
    )
    tried, best = [], (-1.0, None, None)
    for _, tilt, turn in coarse:
        if any(abs(tilt - t) <= 1.5 and abs(turn - r) <= 1.5 for t, r in tried):
            continue
        tried.append((tilt, turn))
        for fine_tilt in np.arange(tilt - 1, tilt + 1.01, 0.25):
            for fine_turn in np.arange(turn - 1, turn + 1.01, 0.25):
                found = pair_at(fine_tilt, fine_turn, near)
                if found[0] > best[0]:
                    best = found
        if len(tried) >= 5:
            break
    _, first, second = best
    return first, second


def ground_axes(motion, focal, times, masks, scale):
    """The pitch's directions seen from the first camera: (x along the length, to the right; y across, towards
    the camera; up), from the vanishing points of the long straight lines of every frame."""
    import cv2

    width, height = motion.size
    lens_inv = np.linalg.inv(np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1.0]]))
    normals, weights = [], []
    for at, mask in zip(times, masks):
        found = cv2.HoughLinesP(
            mask * 255, 1, np.pi / 720, threshold=40, minLineLength=mask.shape[1] // 12, maxLineGap=8
        )
        for x1, y1, x2, y2 in (found if found is not None else np.zeros((0, 4))).reshape(-1, 4):
            a, b = _rays(motion, lens_inv, at, np.array([[x1, y1], [x2, y2]], float) / scale)
            normal = np.cross(a, b)
            normals.append(normal / np.linalg.norm(normal))
            weights.append(np.hypot(x2 - x1, y2 - y1))
    if len(normals) < 6:
        raise NotFound("too few straight lines in the video")
    normals, weights = np.array(normals), np.array(weights)
    near = np.sin(np.radians(0.5))

    first, second = _level_pair(normals, weights, near)
    # each direction again, from the lines that meet there (least squares), square to the other
    for _ in range(3):
        for k in range(2):
            this, other = (first, second) if k == 0 else (second, first)
            near_this = np.abs(normals @ this) < near
            if near_this.sum() < 3:
                continue
            across = np.eye(3) - np.outer(other, other)
            spread = across @ (normals[near_this].T * weights[near_this]) @ normals[near_this] @ across
            values, vectors = np.linalg.eigh(spread + np.outer(other, other) * 1e9)
            found = vectors[:, 0] * np.sign(vectors[:, 0] @ this)
            first, second = (found, second) if k == 0 else (first, found)
    # up: the way of a camera held level (its picture's up, more or less); across (y): the way the camera looks,
    # on the ground, the other way
    seen = np.concatenate(
        [
            _rays(motion, lens_inv, at, np.argwhere(mask)[::7, ::-1].astype(float) / scale)
            for at, mask in zip(times, masks)
        ]
    )
    up = np.cross(first, second)
    up /= np.linalg.norm(up)
    if up[1] > 0:
        up = -up
    look = (seen - np.outer(seen @ up, up)).mean(0)
    across = max((first, second), key=lambda d: abs(d @ look))
    across = -across if across @ look > 0 else across
    along = np.cross(up, across)  # x right on the map, y down it, so (x, y, up) turns the other way
    return np.array([along, across, up]), lens_inv


# ---- 3. the pitch from above --------------------------------------------------------------------------------
def drawing(kind: PitchKind, length: float, width: float, goal: float):
    """The lines painted on a pitch of that kind and size, as polylines in metres (x along the length from the
    left goal line, y across from the top touchline)."""
    lines = [
        [(0, 0), (length, 0)],
        [(0, width), (length, width)],
        [(0, 0), (0, width)],
        [(length, 0), (length, width)],
        [(length / 2, 0), (length / 2, width)],
    ]
    for area in kind.areas:
        half = goal / 2 + area.beyond_m
        for start, way in ((0.0, 1), (length, -1)):
            end = start + way * area.depth_m
            lines.append(
                [(start, width / 2 - half), (end, width / 2 - half), (end, width / 2 + half), (start, width / 2 + half)]
            )
    radius = kind.circle[1] if kind.circle else kind.circle_drawn_m
    turn = np.linspace(0, 2 * np.pi, 73)
    lines.append(list(zip(length / 2 + radius * np.cos(turn), width / 2 + radius * np.sin(turn))))
    if kind.arc and kind.spot and kind.areas:
        spot, depth = kind.spot[1], kind.areas[0].depth_m
        if radius > depth - spot:
            half = np.arccos((depth - spot) / radius)
            turn = np.linspace(-half, half, 25)
            for start, way in ((0.0, 1), (length, -1)):
                lines.append(list(zip(start + way * (spot + radius * np.cos(turn)), width / 2 + radius * np.sin(turn))))
    return [np.array(line, float) for line in lines]


def _along(lines, step):
    out = []
    for line in lines:
        for a, b in zip(line[:-1], line[1:]):
            n = max(2, int(np.hypot(*(b - a)) / step) + 1)
            out.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
    return np.concatenate(out)


def drawn_points(kind: PitchKind, goal: float, step: float):
    """Points along the lines of the pitch, every `step` metres or so, for any length and width: a function
    (length, width) -> (N, 2) metres. Every point of the drawing moves in a straight line with the length and the
    width (the lines are at fixed distances from a goal line, a touchline or the middle), so they are computed once,
    at the usual size, with how much they move for one metre more of each."""
    length, width = kind.size[:2]
    usual = drawing(kind, length, width, goal)
    counts = [[max(2, int(np.hypot(*(b - a)) / step) + 1) for a, b in zip(line[:-1], line[1:])] for line in usual]

    def points(lines):
        out = []
        for line, each in zip(lines, counts):
            for a, b, n in zip(line[:-1], line[1:], each):
                out.append(a + np.linspace(0, 1, n)[:, None] * (b - a))
        return np.concatenate(out)

    base = points(usual)
    longer = points(drawing(kind, length + 1, width, goal)) - base
    wider = points(drawing(kind, length, width + 1, goal)) - base
    return lambda L, W: base + (L - length) * longer + (W - width) * wider


def _segments(lines):
    return np.concatenate([np.c_[line[:-1], line[1:]] for line in lines])


def _distance(points, segments):
    """Distance of each point (N, 2) to the nearest of the segments (M, 4)."""
    a, b = segments[:, :2], segments[:, 2:]
    d = b - a
    t = np.clip(((points[:, None, :] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-12), 0, 1)
    nearest = a + t[..., None] * d
    return np.sqrt(((points[:, None, :] - nearest) ** 2).sum(-1)).min(1)


@dataclass
class TopView:
    """The ground seen from above, the first camera one unit above (0, 0): x, y as on the map of the pitch (y
    towards the camera). `lines`: how much each place looks like a line; `seen`: whether a frame showed it."""

    lines: np.ndarray
    seen: np.ndarray
    origin: np.ndarray  # ground position of pixel (0, 0)
    step: float  # camera heights per pixel

    def pixels(self, ground):
        return (np.asarray(ground) - self.origin) / self.step


def top_view(motion, lens_inv, axes, times, masks, scale) -> TopView:
    import cv2

    width, height = motion.size
    grid = np.stack(np.meshgrid(np.linspace(0, width, 97), np.linspace(0, height, 55)), -1).reshape(-1, 2)

    def ground(at, pixels):
        rays = _rays(motion, lens_inv, at, pixels) @ axes.T
        below = rays[:, 2] < -0.02
        out = rays[below, :2] / -rays[below, 2:3]
        return out[np.hypot(out[:, 0], out[:, 1]) < 25]

    lines = [ground(at, np.argwhere(mask)[:, ::-1].astype(float) / scale) for at, mask in zip(times, masks)]
    shown = [ground(at, grid) for at in times]
    every = np.concatenate(lines)
    if len(every) < 500:
        raise NotFound("too few line pixels on the ground")
    low, high = np.percentile(every, 0.5, axis=0) - 0.5, np.percentile(every, 99.5, axis=0) + 0.5
    step = float(max(high - low) / 900)
    shape = (int((high[1] - low[1]) / step) + 1, int((high[0] - low[0]) / step) + 1)

    def raster(points):
        image = np.zeros(shape, np.float32)
        at = ((points - low) / step).astype(int)
        inside = (at[:, 0] >= 0) & (at[:, 1] >= 0) & (at[:, 0] < shape[1]) & (at[:, 1] < shape[0])
        np.add.at(image, (at[inside, 1], at[inside, 0]), 1)
        return image

    density = raster(every)
    dense = (density >= np.percentile(density[density > 0], 60)).astype(np.float32)
    smooth = cv2.GaussianBlur(dense, (0, 0), 1.5)
    contrast = smooth - cv2.GaussianBlur(smooth, (0, 0), 6.0)  # a line stands out of what is around it
    seen = raster(np.concatenate(shown)) > 0
    seen = cv2.dilate(seen.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    return TopView(contrast, seen, low, step)


def agreement_of(view: TopView, kind: PitchKind, goal: float):
    """How well a pitch placed as (camera height in metres, x and y of the top view's origin in camera heights,
    length, width) lies on the lines seen from above: how near its drawn lines are to lines seen where a frame
    showed the ground, and the lines seen to its drawn lines, together (their harmonic mean, 0 to 1)."""
    import cv2

    data = view.lines > 0.08
    found = np.argwhere(data & view.seen)
    if len(found) < 200:
        raise NotFound("too few lines seen from above")
    found = found[np.random.default_rng(0).choice(len(found), min(5000, len(found)), replace=False)]
    to_found = cv2.distanceTransform((~data).astype(np.uint8), cv2.DIST_L2, 3)
    shape = data.shape
    half_shape = ((shape[0] + 1) // 2, (shape[1] + 1) // 2)
    along = drawn_points(kind, goal, 1.0)

    def agreement(params, tolerance_m=0.75):
        height, tx, ty, length, width = params
        if not (0.5 < height < 200 and 20 < length < 200 and 10 < width < 150):
            return 0.0
        lines = [(line / height + (tx, ty) - view.origin) / view.step for line in drawing(kind, length, width, goal)]
        near = max(1.0, tolerance_m / height / view.step)
        samples = (along(length, width) / height + (tx, ty) - view.origin) / view.step
        inside = (
            (samples[:, 0] >= 0)
            & (samples[:, 1] >= 0)
            & (samples[:, 0] < shape[1] - 1)
            & (samples[:, 1] < shape[0] - 1)
        )
        at = samples[inside].astype(int)
        shown = view.seen[at[:, 1], at[:, 0]]
        if shown.sum() < 50:
            return 0.0
        drawn_seen = np.exp(-((to_found[at[shown, 1], at[shown, 0]] / near) ** 2)).mean()
        canvas = np.ones(half_shape, np.uint8)  # drawn half as fine: as good to measure a distance, four times faster
        cv2.polylines(canvas, [np.round(line * 8).astype(np.int32) for line in lines], False, 0, 1, cv2.LINE_8, 4)
        to_drawn = 2 * cv2.distanceTransform(canvas, cv2.DIST_L2, 3)
        seen_drawn = np.exp(-((to_drawn[found[:, 0] // 2, found[:, 1] // 2] / near) ** 2)).mean()
        return float(2 * drawn_seen * seen_drawn / max(drawn_seen + seen_drawn, 1e-9))

    return agreement


def place(view: TopView, kind: PitchKind, goal: float):
    """The drawing of the pitch laid on the lines seen from above: (camera height in metres, x and y of the
    camera on the pitch, length, width) and how well they agree (0 to 1), the best first, a few that differ. Every
    height and size of the usual range is slid over the view (template matching, on a view half as fine); the best
    places are refined."""
    import cv2
    from scipy.optimize import minimize

    agreement = agreement_of(view, kind, goal)
    usual_length, usual_width, _ = kind.size
    lines = cv2.resize(
        np.clip(view.lines, 0, None).astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA
    )
    step, pad = view.step * 2, 3
    candidates = []
    for height in np.geomspace(2.0, 60.0, 70):
        for stretch_l in (0.9, 1.0, 1.1):
            for stretch_w in (0.9, 1.0, 1.1):
                length, width = usual_length * stretch_l, usual_width * stretch_w
                size = (int(width / height / step) + 2 * pad, int(length / height / step) + 2 * pad)
                if size[0] >= lines.shape[0] or size[1] >= lines.shape[1] or size[1] < 24:
                    continue
                template = np.zeros(size, np.float32)
                for line in drawing(kind, length, width, goal):
                    cv2.polylines(template, [(line / height / step + pad).astype(np.int32)], False, 1.0, 1)
                match = cv2.matchTemplate(lines, template, cv2.TM_CCORR)
                _, _, _, at = cv2.minMaxLoc(match)
                tx = view.origin[0] + (at[0] + pad) * step
                ty = view.origin[1] + (at[1] + pad) * step
                candidates.append((height, tx, ty, length, width))
    if not candidates:
        raise NotFound("the pitch does not fit what was seen")
    scored = sorted(((agreement(c), c) for c in candidates), key=lambda s: -s[0])
    placed = []
    for _, start in scored[:6]:
        refined = minimize(
            lambda p: -agreement(p),
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 500, "initial_simplex": _simplex(start)},
        )
        height, tx, ty, length, width = refined.x
        where = (height, -tx * height, -ty * height, length, width)
        if all(
            np.hypot(where[1] - other[1], where[2] - other[2]) > 3 or abs(where[3] - other[3]) > 5
            for _, other in placed
        ):
            placed.append((-refined.fun, where))
    if not placed:
        raise NotFound("the pitch does not fit what was seen")
    return sorted(placed, key=lambda p: -p[0])  # [(agreement, (camera height, x, y, length, width)), ...]


def _simplex(start):
    height, tx, ty, length, width = start
    steps = np.diag([0.08 * height, 3 / height, 3 / height, 0.05 * length, 0.05 * width])
    return np.vstack([start, start + steps])


def refine(
    motion, model, length, width, kind, goal, times, masks, scale, fixed=(None, None), reaches=(24.0, 12.0, 6.0)
):
    """The camera of the first frame and the pitch's size adjusted so that the drawn pitch lies on the line pixels
    of every frame: the mean distance from its drawn points to the nearest line pixel, no further than a reach (in
    pixels of the frames looked at), over the points each frame shows; far first, then nearer (`reaches`). Starts
    from `model` (lens.CameraModel) and (length, width); `fixed`: a length or a width given by the match file.
    -> (model, length, width, mean distance at the last reach)."""
    import cv2
    from scipy.ndimage import map_coordinates
    from scipy.optimize import minimize

    from .lens import CameraModel, rodrigues

    w, h = motion.size
    half = float(np.hypot(w, h) / 2)
    far = [cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3) for m in masks]
    backs = np.linalg.inv(motion.map_at(times))
    found = (
        model.focal * half,
        np.asarray(model.rotation, float),
        model.position(),
        (fixed[0] or length, fixed[1] or width),
    )
    steps = np.diag([0.02, 0.002, 0.002, 0.002, 0.5, 0.5, 0.3, 0.02, 0.02])
    along = drawn_points(kind, goal, 0.5)
    value = reaches[-1]
    for reach in reaches:
        distances = [cv2.GaussianBlur(np.minimum(d, reach), (0, 0), 1.0) for d in far]
        focal0, rotation0, place0, (length0, width0) = found

        def unpack(p, focal0=focal0, rotation0=rotation0, place0=place0, length0=length0, width0=width0):
            return (
                focal0 * np.exp(p[0]),
                rodrigues(p[1:4]) @ rotation0,
                place0 + p[4:7],
                (fixed[0] or length0 * np.exp(p[7]), fixed[1] or width0 * np.exp(p[8])),
            )

        def cost(p, unpack=unpack, distances=distances, reach=reach):
            focal, rotation, place, (L, W) = unpack(p)
            if not (0.2 * w < focal < 30 * w and place[2] < -0.5 and 20 < L < 200 and 10 < W < 150):
                return reach
            points = along(L, W)
            cam = (np.c_[points, np.zeros(len(points))] - place) @ rotation.T
            cam = cam[cam[:, 2] > 0.5]
            first = np.c_[
                focal * cam[:, 0] / cam[:, 2] + w / 2, focal * cam[:, 1] / cam[:, 2] + h / 2, np.ones(len(cam))
            ]
            total, count = 0.0, 0
            for back, distance in zip(backs, distances):
                seen = first @ back.T
                seen = seen[:, :2] / seen[:, 2:3] * scale
                inside = (
                    (seen[:, 0] >= 0)
                    & (seen[:, 1] >= 0)
                    & (seen[:, 0] < distance.shape[1] - 1)
                    & (seen[:, 1] < distance.shape[0] - 1)
                )
                if inside.any():
                    total += float(map_coordinates(distance, seen[inside, ::-1].T, order=1).sum())
                    count += int(inside.sum())
            return total / count if count > 200 else reach

        result = minimize(
            cost, np.zeros(9), method="Powell", options={"xtol": 1e-3, "ftol": 1e-4, "maxfev": 1500, "direc": steps}
        )
        found, value = unpack(result.x), float(result.fun)
    focal, rotation, place, (L, W) = found
    better = CameraModel(int(w), int(h), focal / half, 0.0, 0.0, rotation, -rotation @ place)
    return better, float(L), float(W), value


def model_projector(motion, model):
    """`project(at, ground)` of a camera of the first frame (lens.CameraModel): pitch points -> pixels of the
    frame at `at`."""

    def project(at, ground):
        first = model.to_image(np.asarray(ground, float))
        back = np.linalg.inv(motion.map_at([at])[0])
        out = (back @ np.c_[first, np.ones(len(first))].T).T
        return out[:, :2] / out[:, 2:3]

    return project


# ---- 4. as if clicked ----------------------------------------------------------------------------------------
def named_lines(kind: PitchKind, length: float, width: float, goal: float) -> dict:
    """The straight lines of the pitch by the names the clicks give them (pitch.lines), each with its axis, its
    value and where it starts and ends along the other axis."""
    out = {
        "top touchline": ("y", 0.0, (0.0, length)),
        "bottom touchline": ("y", width, (0.0, length)),
        "left goal line": ("x", 0.0, (0.0, width)),
        "right goal line": ("x", length, (0.0, width)),
        "halfway line": ("x", length / 2, (0.0, width)),
    }
    for area in kind.areas:
        half = goal / 2 + area.beyond_m
        top, bottom = width / 2 - half, width / 2 + half
        for side, start, way in (("left", 0.0, 1), ("right", length, -1)):
            end = start + way * area.depth_m
            out[f"{side} {area.name} line"] = ("x", end, (top, bottom))
            out[f"{side} {area.name}, top side"] = ("y", top, tuple(sorted((start, end))))
            out[f"{side} {area.name}, bottom side"] = ("y", bottom, tuple(sorted((start, end))))
    return out


def found_clicks(camera, video, motion, project, size, kind, times, masks, scale, band_px=48.0, per_line=3) -> Clicks:
    """On the frames, the line pixels along each straight line of the pitch as `project(at, ground)` draws it on
    the frame at second `at`, as if clicked along it (on the `per_line` frames that show most of it), and the
    marks where two of them cross on the same frame. `band_px`: how far a painted line may be from where it is
    drawn, in pixels of the video."""
    from .pitch import landmarks

    length, width, goal = size
    w, h = motion.size
    straight = named_lines(kind, length, width, goal)
    marks = landmarks(length, width, goal, full=kind.name)
    curves = [line for line in drawing(kind, length, width, goal)[5 + 2 * len(kind.areas) :]]  # circle, arcs

    def visible(points):
        return (
            np.isfinite(points).all(1)
            & (points[:, 0] > 0)
            & (points[:, 1] > 0)
            & (points[:, 0] < w)
            & (points[:, 1] < h)
        )

    found = {}  # name -> [(spread, at, line points, fit)]
    for at, mask in zip(times, masks):
        pixels = np.argwhere(mask)[:, ::-1].astype(float) / scale
        if len(pixels) < 50:
            continue
        drawn, names = [], []
        for name, (axis, value, (lo, hi)) in straight.items():
            run = np.linspace(lo, hi, 120)
            ground = np.c_[np.full_like(run, value), run] if axis == "x" else np.c_[run, np.full_like(run, value)]
            seen = project(at, ground)
            if visible(seen).sum() >= 10:
                drawn.append(seen)
                names.append(name)
        for curve in curves:
            seen = project(at, curve)
            if visible(seen).sum() >= 5:
                drawn.append(seen)
                names.append(None)
        if not names:
            continue
        distances = np.stack([_distance(pixels, _finite_segments(line)) for line in drawn], 1)
        nearest = distances.argmin(1)
        for k, name in enumerate(names):
            if name is None:
                continue
            seen = drawn[k][visible(drawn[k])]
            span = np.hypot(*(seen[-1] - seen[0]))
            along = pixels[(nearest == k) & (distances[:, k] < band_px)]
            fit = _straight(along, scale)
            if fit is None:
                continue
            mean, direction, low, high = fit
            if high - low < max(0.05 * w, 0.35 * span):  # a short piece: not sure it is this line
                continue
            found.setdefault(name, []).append((high - low, float(at), fit))
    clicks = Clicks(camera, int(w), int(h), str(video), float(times[0]))
    chosen = {}  # at -> {name: fit}
    for name, pieces in found.items():
        axis, value, _ = straight[name]
        for _, at, fit in sorted(pieces, key=lambda p: -p[0])[:per_line]:
            mean, direction, low, high = fit
            cut = np.linspace(low, high, 5)
            clicks.lines.append(
                LinePoints(name, axis, value, [tuple(map(float, mean + s * direction)) for s in cut], at_s=at)
            )
            chosen.setdefault(at, {})[name] = fit
    for at, fitted in sorted(chosen.items()):
        clicks.points.extend(_crossings(fitted, marks, straight, at))
    clicks.at_s = min(chosen) if chosen else float(times[0])
    if len(clicks.lines) < 4:
        raise NotFound("too few lines of the pitch found on the frames")
    return clicks


def _finite_segments(points):
    keep = np.isfinite(points).all(1)
    points = points[keep]
    return np.c_[points[:-1], points[1:]] if len(points) > 1 else np.zeros((0, 4))


def _straight(pixels, scale):
    """The straight line through pixels taken along a painted line: (a point, its direction, where it starts and
    ends along it), from the pixels near it (the paint is a few pixels wide); None for too few."""
    if len(pixels) < 30:
        return None
    keep = np.ones(len(pixels), bool)
    for tolerance in (8.0, 3.0):
        mean = pixels[keep].mean(0)
        _, _, vt = np.linalg.svd(pixels[keep] - mean, full_matrices=False)
        keep = np.abs((pixels - mean) @ vt[1]) < max(2.0, tolerance / scale / 4)
        if keep.sum() < 25:
            return None
    mean = pixels[keep].mean(0)
    _, _, vt = np.linalg.svd(pixels[keep] - mean, full_matrices=False)
    spread = (pixels[keep] - mean) @ vt[0]
    return mean, vt[0], float(np.percentile(spread, 2)), float(np.percentile(spread, 98))


def _crossings(fitted, marks, straight, at):
    """The marks where two lines found on the same frame cross, near the end of both."""
    out = []
    for name, (mx, my) in marks.items():
        through = [
            n
            for n, (axis, value, (lo, hi)) in straight.items()
            if n in fitted
            and abs((mx if axis == "x" else my) - value) < 1e-6
            and lo - 1e-6 <= (my if axis == "x" else mx) <= hi + 1e-6
        ]
        xs = [n for n in through if straight[n][0] == "x"]
        ys = [n for n in through if straight[n][0] == "y"]
        if not xs or not ys:
            continue
        (p, u, a0, a1), (q, v, b0, b1) = fitted[xs[0]], fitted[ys[0]]
        matrix = np.array([u, -v]).T
        if abs(np.linalg.det(matrix)) < 0.05:
            continue
        s, t = np.linalg.solve(matrix, q - p)
        reach = 0.25 * max(a1 - a0, b1 - b0)  # two long pieces cross where the mark is, even hidden
        if a0 - reach <= s <= a1 + reach and b0 - reach <= t <= b1 + reach:
            point = p + s * u
            out.append(KnownPoint(name, (mx, my), (float(point[0]), float(point[1])), at_s=float(at)))
    return out


# ---- all of it -----------------------------------------------------------------------------------------------
def placed_projector(motion, focal, axes, placed):
    """`project(at, ground)` of the pitch as `place` laid it: pitch points -> pixels of the frame at `at`."""
    height, cx, cy, _, _ = placed
    w, h = motion.size
    lens = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])

    def project(at, ground):
        rel = np.c_[(ground[:, 0] - cx) / height, (ground[:, 1] - cy) / height, -np.ones(len(ground))]
        first = (lens @ (rel @ axes).T).T
        first[first[:, 2] <= 1e-6] = np.nan
        back = np.linalg.inv(motion.map_at([at])[0])
        out = (back @ np.c_[first[:, :2] / first[:, 2:3], np.ones(len(first))].T).T
        return out[:, :2] / out[:, 2:3]

    return project


def fitted_projector(camera, fit, motion):
    """`project(at, ground)` of a fitted camera (calibrate.fit_following)."""
    from .calibrate import Seen, following

    _, drawn = following(camera, fit, motion)
    return lambda at, ground: Seen(drawn, at).to_image(ground)


def placed_camera(motion, focal, axes, placed):
    """The camera of the first frame as `place` found it (lens.CameraModel), and the pitch's (length, width)."""
    from .lens import CameraModel

    height, cx, cy, length, width = placed
    w, h = motion.size
    along, across, up = axes
    rotation = np.c_[along, across, -up]  # pitch (x, y, z down) -> the first camera (x right, y down, forward)
    translation = -rotation @ np.array([cx, cy, -height])
    return CameraModel(int(w), int(h), focal / float(np.hypot(w, h) / 2), 0.0, 0.0, rotation, translation), (
        length,
        width,
    )


def straightened(masks, motion, scale: float):
    """The line masks of frames (`sample`) redrawn without the lens's bend (`motion.bend`): what the maps of such
    a movement go between."""
    import cv2

    height, width = masks[0].shape
    xs, ys = np.meshgrid(np.arange(width, dtype=float), np.arange(height, dtype=float))
    there = motion.bent(np.c_[xs.ravel(), ys.ravel()] / scale) * scale  # where the frame shows each pixel
    there = np.where(np.isfinite(there), there, -1.0).astype(np.float32)
    map_x, map_y = there[:, 0].reshape(height, width), there[:, 1].reshape(height, width)
    return np.array([cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST) for mask in masks])


def _as_shown(clicks: Clicks, motion) -> Clicks:
    """Clicks found on straightened pictures, where the frames of the video show them."""
    if not motion.bend:
        return clicks
    points = []
    for p in clicks.points:
        pixel = motion.bent([p.pixel])[0]
        if np.isfinite(pixel).all():
            points.append(replace(p, pixel=(float(pixel[0]), float(pixel[1]))))
    lines = []
    for ln in clicks.lines:
        pixels = motion.bent(ln.pixels)
        if np.isfinite(pixels).all():
            lines.append(replace(ln, pixels=[(float(x), float(y)) for x, y in pixels]))
    return replace(clicks, points=points, lines=lines)


def _lens(video, motion):
    """The ties of the movement and the lens they tell (settle.py), when that lens bends the picture; None when
    it does not, or when the camera did not turn enough to tell."""
    from . import settle

    focal = first_focal(motion)
    if focal is None:
        return None
    try:
        ties = settle.tie(video, motion, focal)
        solved = settle.solve(motion, ties)
    except ValueError as error:
        log.info("the lens is not told: %s", error)
        return None
    log.info(
        "%d ties, %d pairs: focal %.0f -> %.0f px, bend %+.4f, matches left %.2f px",
        len(ties.frames),
        len(ties.pairs),
        focal,
        solved.focal,
        solved.k1,
        solved.left_px,
    )
    return (ties, solved) if abs(solved.k1) >= settle.BEND_MIN else None


def _best_bend(camera, video, motion, ties, solved, found: Found, size, times, masks, scale, rounds) -> Found:
    """The lens's bend that holds the clicks found best, and the clicks found again through it. The movement
    alone tells the bend loosely (settle.py); the lines of the pitch tell it sharply: the clicks, found with the
    bend the movement tells, are fitted again (calibrate.fit_following) with the movement made for other bends
    (`BENDS`), and the one that leaves them nearest is kept."""
    from . import settle
    from .calibrate import click_times, fit_following

    rows = sorted({int(np.argmin(np.abs(motion.times - at))) for at in click_times(found.clicks)})
    start, tried = (found.fit.model, found.fit.size), {}

    def fitted(share):
        one = settle.solve(motion, ties, share * solved.k1, solved.x)
        try:
            fit = fit_following(found.clicks, size, settle.settle(motion, ties, one, rows), start)
        except ValueError:
            return
        tried[share] = (fit.rms_px, one, fit)
        log.info(
            "bend %+.4f (focal %.0f px): the clicks %.1f px, %.1f x %.1f m",
            one.k1,
            one.focal,
            fit.rms_px,
            *fit.size[:2],
        )

    for share in BENDS:
        fitted(share)
    if not tried:
        return found
    for end, more in ((min(BENDS), BENDS_BELOW), (max(BENDS), BENDS_ABOVE)):
        for share in more:  # the best at an end: further that way, as long as it gets better
            if min(tried, key=lambda s: tried[s][0]) != end:
                break
            fitted(share)
            end = share if share in tried else end
    best = min(tried, key=lambda s: tried[s][0])
    near = sorted(tried)
    at = near.index(best)
    if 0 < at < len(near) - 1:  # between its two neighbours: where a curve through the three is lowest
        x, y = np.array(near[at - 1 : at + 2]), np.array([tried[k][0] for k in near[at - 1 : at + 2]])
        a, b, _ = np.polyfit(x, y, 2)
        if a > 0 and x[0] < -b / (2 * a) < x[2]:
            fitted(float(-b / (2 * a)))
    _, one, fit = tried[min(tried, key=lambda s: tried[s][0])]
    made = settle.settle(motion, ties, one)
    notes = [
        *found.notes,
        f"the lens bends the picture (k1 {one.k1:+.4f}): the camera's movement was made again for it",
    ]
    # the clicks again, along the lines the camera fitted through that movement draws
    flat, kind = replace(made, bend=0.0), size.layout()
    project = fitted_projector(camera, fit, flat)
    clicks, again = _marks(
        camera,
        video,
        flat,
        size,
        kind,
        times,
        straightened(masks, made, scale),
        scale,
        project,
        fit.size,
        (fit.model, fit.size),
        rounds,
    )
    if clicks is not None and again.rms_px <= 1.25 * fit.rms_px:
        clicks, fit = _as_shown(clicks, made), again
    else:
        clicks = found.clicks
    place, half = fit.model.position(), float(np.hypot(*motion.size) / 2)
    log.info(
        "bend kept %+.4f: %d lines, %d marks, %.1f px, %.1f x %.1f m",
        one.k1,
        len(clicks.lines),
        len(clicks.points),
        fit.rms_px,
        *fit.size[:2],
    )
    return Found(
        clicks,
        float(fit.model.focal * half),
        float(-place[2]),
        (float(place[0]), float(place[1])),
        (float(fit.size[0]), float(fit.size[1])),
        found.agreement,
        notes,
        fit,
        made,
    )


def find(
    camera: str,
    video: Path,
    motion,
    size: PitchSize,
    detections: Path | None = None,
    frames: int = FRAMES,
    rounds: int = 1,
    progress=None,
) -> Found:
    """The clicks of a camera that follows play, found on its video (`motion`: its movement as measured, drift.py;
    `detections`: its detections.csv, to take the people out of the lines). `progress(share, what)`: called as it
    goes. See `find_in`. When the lens bends the picture, the movement is first made that of one camera behind it
    (settle.py) and the bend kept that holds the clicks best (`_best_bend`): `Found.motion` is then the movement
    the clicks hold through."""
    if motion is None or not motion.follows:
        raise NotFound("the camera's movement is to be measured first")
    times, masks, scale = sample(
        video, motion, frames, detections, lambda share: progress and progress(0.25 * share, "lines")
    )
    lens = None if motion.bend else _lens(video, motion)
    if progress:
        progress(0.3, "lines")
    if lens is None:
        return find_in(camera, str(video), motion, size, times, masks, scale, rounds, progress)
    from .settle import settle

    ties, solved = lens
    try:
        found = find_in(camera, str(video), settle(motion, ties, solved), size, times, masks, scale, rounds, progress)
    except NotFound as error:  # not through that lens: as before, through the movement as measured
        log.info("not found with the lens's bend (%s): searched again without", error)
        return find_in(camera, str(video), motion, size, times, masks, scale, rounds, progress)
    return _best_bend(camera, str(video), motion, ties, solved, found, size, times, masks, scale, rounds)


def find_in(
    camera: str, video: str, motion, size: PitchSize, times, masks, scale: float, rounds: int = 1, progress=None
) -> Found:
    """The clicks of a camera that follows play, from the line masks of frames of its video (`sample`): the
    first frame's focal length from the movement, the ground from the lines' vanishing points, the pitch placed on
    the view from above and adjusted on the frames, then the line pixels along its lines taken as clicks, fitted
    (calibrate.fit_following, from the camera adjusted) and found again `rounds` times along the lines the fit
    draws, kept when they fit as well. A movement behind a lens that bends (`motion.bend`, settle.py): the masks
    are straightened first, as its maps go between straightened pictures, and the clicks are given back where
    the frames show them."""

    def tell(share, what):
        if progress:
            progress(share, what)

    shown = motion
    if motion.bend:
        masks, motion = straightened(masks, motion, scale), replace(motion, bend=0.0)
    notes = []
    focal = first_focal(motion)
    if focal is None:
        focal = 1.2 * motion.size[0]
        notes.append("the camera barely turned: its focal length is guessed")
    axes, _ = ground_axes(motion, focal, times, masks, scale)
    kind, goal = size.layout(), size.nominal().goal_width_m
    fixed, best, w, h = size.values()[:2], None, *motion.size
    few = np.unique(np.linspace(0, len(times) - 1, min(16, len(times))).astype(int))  # to compare the places
    # the pitch placed on the view from above, each place it offers adjusted on (a few) frames; then the view drawn
    # again from the camera adjusted (its ground better known than from the vanishing points alone)
    for turn in range(3):
        tell(0.35 + 0.15 * turn, "pitch")
        lens_inv = np.linalg.inv(np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]]))
        view = top_view(motion, lens_inv, axes, times, masks, scale)
        before = best
        for agreement, placed in place(view, kind, goal)[: 4 if turn == 0 else 2]:
            model, (length, width) = placed_camera(motion, focal, axes, placed)
            adjusted = refine(motion, model, length, width, kind, goal, times[few], masks[few], scale, fixed)
            log.info(
                "placed %s (agreement %.3f) -> camera %s, %.1f x %.1f m, %.2f px off",
                np.round(placed, 1),
                agreement,
                np.round(adjusted[0].position(), 1),
                adjusted[1],
                adjusted[2],
                adjusted[3],
            )
            if best is None or adjusted[3] < best[0][3]:
                best = (adjusted, agreement, placed)
        if before is not None and (
            best is before or np.linalg.norm(best[0][0].position() - before[0][0].position()) < 1.0
        ):
            break
        model = best[0][0]
        focal = float(model.focal * np.hypot(w, h) / 2)
        axes = np.array([model.rotation[:, 0], model.rotation[:, 1], -model.rotation[:, 2]])
    (model, length, width, _), agreement, placed = best
    tell(0.8, "pitch")
    model, length, width, distance = refine(
        motion, model, length, width, kind, goal, times, masks, scale, fixed, (6.0,)
    )
    log.info(
        "on every frame: camera %s, %.1f x %.1f m, %.2f px off", np.round(model.position(), 1), length, width, distance
    )
    height, cx, cy = -model.position()[2], *model.position()[:2]
    project, where, start = model_projector(motion, model), (length, width, goal), (model, (length, width, goal))
    clicks, fit = _marks(camera, video, motion, size, kind, times, masks, scale, project, where, start, rounds, tell)
    if clicks is None:
        raise NotFound("the lines found do not hold the camera")
    tell(1.0, "marks")
    return Found(
        _as_shown(clicks, shown),
        focal,
        float(height),
        (float(cx), float(cy)),
        (float(length), float(width)),
        float(agreement),
        notes,
        fit,
    )


def _marks(camera, video, motion, size, kind, times, masks, scale, project, where, start, rounds=1, tell=None):
    """The clicks along the lines `project` draws (a pitch of the size `where`), fitted from the camera `start`,
    then found again `rounds` times along the lines the fit draws, kept when they fit as well: (clicks, fit), or
    (None, None) when the lines found do not hold a camera."""
    from .calibrate import fit_following

    band = 6.0 / scale
    clicks, fit = None, None
    for turn in range(rounds + 1):
        if tell:
            tell(0.86 + 0.12 * turn / (rounds + 1), "marks")
        try:
            again = found_clicks(camera, video, motion, project, where, kind, times, masks, scale, band)
            refit = fit_following(again, size, motion, start)
        except ValueError as error:
            log.info("clicks refused: %s", error)
            break
        log.info(
            "%d lines, %d marks: %.1f px, %.1f x %.1f m",
            len(again.lines),
            len(again.points),
            refit.rms_px,
            *refit.size[:2],
        )
        if fit is not None and not refit.rms_px <= 1.25 * fit.rms_px:
            break
        clicks, fit = again, refit
        project, where, band = fitted_projector(camera, fit, motion), fit.size, 6.0 / scale
        start = (fit.model, fit.size)
    return clicks, fit
