"""The movement of a camera that follows play, behind a lens that bends the picture.

`drift.measure_following` gives each frame a free map (eight numbers) onto the first one. That is right for a
camera that turns and zooms behind a lens that keeps straight lines straight. A wide lens bends them a little, by
one or two percent at the corners: each map then hides some of the bend, the maps chained from keyframe to keyframe
are not the movement of any camera, and no camera holds the marks of both ends of the pitch (4K wide test clip: 30
marks read by eye on 7 frames, left 55 px from the best camera; 13 px with what follows).

So the movement is made that of ONE camera, turning and zooming behind ONE lens:
- "ties": frames kept each time the camera looks further than TIE_DEG from all those kept, and corners matched
  between every two of them that share enough of their pictures (`tie`, which reads the video);
- all ties at once: the turn of each, the focal length of the first frame and the lens's bend (k1) that leave the
  matches nearest (`solve`). The zoom of each tie stays the measured one: found with the rest, it is hardly better
  on a wide lens (4K wide test clip: the marks read by eye 15 px away instead of 16) and worse on a long one,
  where the matches tell it poorly (zoomed 4K test clip: the worst mark 161 px away instead of 78). It drifts a
  little with the bend, as the maps do (2.5 % from one goal to the other for a bend of 2 %, tests/test_settle.py);
- every frame: its turn and zoom from its measured map to the nearest tie, read on straightened pixels (`settle`).
The maps made go between the pictures without the bend (drift.Drift.bend, .straight, .bent).

The ties alone tell the bend loosely: a little more bend with a longer focal length leaves the matches as near
(wide clip: 4.1 px left with k1 from 0.012 to 0.036, when the marks read by eye are left 13 px at 0.018 and 54 px
at 0.036). The pitch tells it sharply: autocalib.py tries several bends and keeps the one that holds best the
lines it found (`autocalib.find`)."""

from dataclasses import dataclass, replace

import numpy as np

from .drift import Drift, apply, corners, normalised
from .lens import rodrigues, undistort

TIE_DEG = 6.0  # a frame is a tie when the camera looks this far from every tie kept: neighbours share most of a view
REACH_DEG = 26.0  # two ties are matched when they look no further apart than this
SCALE = 0.5  # the ties are matched on pictures this much smaller, as the movement was measured
CELLS, PER_CELL = (12, 20), 8  # corners of a tie, as drift.CELLS and PER_CELL
MIN_SHARED = 150  # two ties are matched when this many corners of one are in the other's picture...
MIN_MATCHED = 100  # ...and this many are found there, agreeing on one map (within AGREE_PX, small picture)
AGREE_PX = 4.0
PAIR_MATCHES = 250  # matches kept for a pair of ties, at most
GRID = (12, 8)  # the places of a frame its turn is read on (columns, rows)
ZOOM_REACH = 0.15  # the zoom of a frame is looked for this far around the measured one
BEND_MIN = 0.005  # a lens "bends": k1 at least this (half a percent at the corners, 11 px of a 4K picture)


@dataclass
class Ties:
    """What `tie` found: `frames`, the rows of the movement kept as ties (the first one is row 0); `pairs`, for two
    ties a < b (indexes in `frames`), the same corners in both, in pixels of the video: (a, b, in a (N, 2), in b
    (N, 2)); `turns` and `zooms`: of every row of the movement, the nearest turn of a camera (first camera <-
    that frame's) and its zoom since the first frame, as measured (`nearest_turns`); `focal`: the first frame's
    focal length they were read with, pixels."""

    frames: list
    pairs: list
    turns: np.ndarray
    zooms: np.ndarray
    focal: float


@dataclass
class Solved:
    """What `solve` found: the turn of each tie (first camera <- the tie's) and its zoom since the first frame (the
    measured one), the first frame's focal length (pixels), the lens's bend, how far the matches are left (pixels
    of the video, rms), and its numbers (to start another `solve` from)."""

    spins: list
    zooms: list
    focal: float
    k1: float
    left_px: float
    x: np.ndarray


def nearest_turns(motion: Drift, focal: float) -> tuple[np.ndarray, np.ndarray]:
    """For each map of `motion` (a frame's pixels -> the first frame's), the nearest map a camera that turns and
    zooms makes, K0 R Kt^-1: the turns R (N, 3, 3) and the zooms ft / f0 (N,). `focal`: f0, pixels."""
    width, height = motion.size
    centre = np.array([[1.0, 0.0, -width / 2], [0.0, 1.0, -height / 2], [0.0, 0.0, 1.0]])
    # K0^-1 M (centred) = R Kt^-1: two columns as long as 1 / ft, the third as long as 1
    n = np.diag([1 / focal, 1 / focal, 1.0]) @ centre @ np.asarray(motion.maps, float) @ np.linalg.inv(centre)
    n = n / np.cbrt(np.abs(np.linalg.det(n)))[:, None, None]
    then = np.linalg.norm(n[:, :, 2], axis=1) / np.sqrt(((n[:, :, 0] ** 2).sum(1) + (n[:, :, 1] ** 2).sum(1)) / 2)
    scaled = n.copy()
    scaled[:, :, :2] *= then[:, None, None]
    u, _, vt = np.linalg.svd(scaled)
    flip = np.ones((len(n), 3))
    flip[:, 2] = np.linalg.det(u @ vt)
    return (u * flip[:, None, :]) @ vt, then / focal


def tie_frames(turns: np.ndarray) -> list:
    """The rows kept as ties: the first, then each one where the camera looks further than TIE_DEG from all those
    kept. `turns`: of every row (`nearest_turns`)."""
    looks = turns[:, :, 2]
    frames = [0]
    for k in range(1, len(looks)):
        if np.degrees(np.arccos(np.clip(looks[frames] @ looks[k], -1.0, 1.0))).min() > TIE_DEG:
            frames.append(k)
    return frames


def tie(video, motion: Drift, focal: float, progress=None) -> Ties:
    """The ties of a camera's movement and the corners matched between them, read on its video. `focal`: the first
    frame's focal length as the measured maps tell it (autocalib.first_focal); `progress(share)`."""
    import cv2

    turns, zooms = nearest_turns(motion, focal)
    looks = turns[:, :, 2]  # where each frame looks, in the first camera
    frames = tie_frames(turns)
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        greys = []
        for n, k in enumerate(frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(motion.times[k]) * fps)))
            ok, image = capture.read()
            if not ok:
                greys.append(None)
                continue
            image = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
            greys.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            if progress:
                progress(0.5 * (n + 1) / len(frames))
    finally:
        capture.release()
    small = np.diag([SCALE, SCALE, 1.0])
    flow = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    rng = np.random.default_rng(0)
    pairs = []
    for a in range(len(frames)):
        for b in range(a + 1, len(frames)):
            if greys[a] is None or greys[b] is None:
                continue
            if np.degrees(np.arccos(np.clip(looks[frames[a]] @ looks[frames[b]], -1.0, 1.0))) > REACH_DEG:
                continue
            # tie a drawn as tie b shows it (through the measured maps), so that the corners are found near
            b_to_a = small @ np.linalg.inv(motion.maps[frames[a]]) @ motion.maps[frames[b]] @ np.linalg.inv(small)
            a_to_b, shape = np.linalg.inv(b_to_a), greys[b].shape[::-1]
            drawn = cv2.warpPerspective(greys[a], a_to_b, shape)
            shown = cv2.warpPerspective(np.ones_like(greys[a]), a_to_b, shape) > 0
            points = corners(greys[b], CELLS, PER_CELL)
            at = np.int32(np.round(points.reshape(-1, 2)))
            points = points[shown[np.clip(at[:, 1], 0, shape[1] - 1), np.clip(at[:, 0], 0, shape[0] - 1)]]
            if len(points) < MIN_SHARED:
                continue
            there, ok, _ = cv2.calcOpticalFlowPyrLK(greys[b], drawn, points, None, **flow)
            home, ok2, _ = cv2.calcOpticalFlowPyrLK(drawn, greys[b], there, None, **flow)
            good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(home - points, axis=1) < 1.0)
            if good.sum() < MIN_MATCHED:
                continue
            in_b = points[good] / SCALE
            in_a = apply(b_to_a, there[good]) / SCALE
            keep = np.isfinite(in_a).all(1)
            in_a, in_b = in_a[keep], in_b[keep]
            if len(in_a) < MIN_MATCHED:
                continue
            _, agree = cv2.findHomography(in_b, in_a, cv2.RANSAC, AGREE_PX / SCALE)
            agree = np.zeros(len(in_a), bool) if agree is None else agree.ravel().astype(bool)
            if agree.sum() < MIN_MATCHED:
                continue
            pick = rng.choice(int(agree.sum()), min(PAIR_MATCHES, int(agree.sum())), replace=False)
            pairs.append((a, b, in_a[agree][pick], in_b[agree][pick]))
        if progress:
            progress(0.5 + 0.5 * (a + 1) / len(frames))
    return Ties(frames, pairs, turns, zooms, float(focal))


def solve(motion: Drift, ties: Ties, k1: float | None = None, start: np.ndarray | None = None) -> Solved:
    """All ties at once: the turn of each, the first frame's focal length and the lens's bend that leave the
    matched corners nearest (each seen in one tie, sent through both turns, where the other tie shows it). The
    zoom of each tie stays the measured one. `k1`: the bend when it is given, else found with the rest. `start`:
    the numbers of an earlier `solve`."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    width, height = motion.size
    middle, half = np.array([width / 2, height / 2]), float(np.hypot(width, height) / 2)
    count = len(ties.frames)
    # the corners with the half diagonal as unit, from the middle, and their distance from it, squared
    seen = [
        (
            (in_a - middle) / half,
            (in_b - middle) / half,
            ((in_a - middle) ** 2).sum(1) / half**2,
            ((in_b - middle) ** 2).sum(1) / half**2,
        )
        for _, _, in_a, in_b in ties.pairs
    ]
    zooms = [float(ties.zooms[k]) for k in ties.frames]
    first = [ties.turns[k] for k in ties.frames]

    def unpack(x):
        spins = [first[0]] + [rodrigues(x[3 * k : 3 * k + 3]) @ first[k + 1] for k in range(count - 1)]
        return spins, ties.focal * float(np.exp(x[3 * (count - 1)])), float(x[-1]) if k1 is None else float(k1)

    def left(x):
        spins, focal, bend = unpack(x)
        out = []
        for (a, b, _, _), (q_a, q_b, r_a, r_b) in zip(ties.pairs, seen):
            rays = np.c_[q_b / (1 + bend * r_b)[:, None] * half / (focal * zooms[b]), np.ones(len(q_b))]
            rays = rays @ (spins[a].T @ spins[b]).T
            with np.errstate(divide="ignore", invalid="ignore"):
                there = rays[:, :2] / rays[:, 2:3] * focal * zooms[a] / half
            out.append(((there - q_a / (1 + bend * r_a)[:, None]) * half).ravel())
        out = np.concatenate(out) if out else np.zeros(0)
        return np.where(np.isfinite(out), out, 1e4)

    size = 3 * (count - 1) + 1 + (k1 is None)
    rows = sum(2 * len(p[2]) for p in ties.pairs)
    if not rows or count < 2:
        raise ValueError("the camera did not turn enough to tell its lens")
    depends = lil_matrix((rows, size), dtype=int)
    row = 0
    for a, b, in_a, _ in ties.pairs:
        for tie_index in (a, b):
            if tie_index:
                depends[row : row + 2 * len(in_a), 3 * (tie_index - 1) : 3 * tie_index] = 1
        depends[row : row + 2 * len(in_a), 3 * (count - 1) :] = 1
        row += 2 * len(in_a)
    x0 = np.zeros(size)
    if start is not None:
        x0[: 3 * (count - 1) + 1] = start[: 3 * (count - 1) + 1]
        if k1 is None and len(start) == size:
            x0[-1] = start[-1]
    result = least_squares(left, x0, jac_sparsity=depends, loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=60)
    spins, focal, bend = unpack(result.x)
    off = left(result.x).reshape(-1, 2)
    return Solved(spins, zooms, focal, bend, float(np.sqrt((off**2).sum(1).mean())), result.x)


def again(video, motion: Drift, k1: float) -> Drift | None:
    """A movement measured anew, made that of one camera behind a lens whose bend is known (the one a search of
    the marks kept, autocalib.py): the same ties, the same fit, so the calibration made through that search holds
    through it. None when the camera did not turn enough to tell."""
    from .autocalib import first_focal

    focal = first_focal(motion)
    if focal is None:
        return None
    try:
        ties = tie(video, motion, focal)
        return settle(motion, ties, solve(motion, ties, k1, solve(motion, ties).x))
    except ValueError:
        return None


def _turn_between(a: np.ndarray, b: np.ndarray, weights: np.ndarray):
    """For each row: the turn that sends the unit vectors a (F, G, 3) onto b, each pair counting for its weight
    (F, G), and how far they are left (radians, rms)."""
    u, s, vt = np.linalg.svd(np.einsum("fg,fgi,fgj->fij", weights, a, b))
    v, ut = np.swapaxes(vt, 1, 2), np.swapaxes(u, 1, 2)
    way = np.linalg.det(v @ ut)
    flip = np.ones((len(a), 3))
    flip[:, 2] = way
    total = np.maximum(weights.sum(1), 1e-9)
    left = np.sqrt(np.maximum(2 * total - 2 * (s[:, 0] + s[:, 1] + way * s[:, 2]), 0.0) / total)
    return (v * flip[:, None, :]) @ ut, left


def settle(motion: Drift, ties: Ties, solved: Solved, each=None) -> Drift:
    """The movement made that of the one camera `solve` found: every frame (or the rows `each`) gets the turn and
    the zoom that send it onto its nearest tie as its measured map does, read on a grid of its straightened
    pixels. The maps then go between straightened pictures (`bend` set); `left_px`: how far the measured map of
    each frame is left from the one kept (pixels, rms over the grid)."""
    width, height = motion.size
    middle, half = np.array([width / 2, height / 2]), float(np.hypot(width, height) / 2)
    rows = np.arange(len(motion.times)) if each is None else np.asarray(each, int)
    focal, bend = solved.focal, solved.k1
    grid = np.array(
        [[x, y] for x in np.linspace(0.04, 0.96, GRID[0]) * width for y in np.linspace(0.04, 0.96, GRID[1]) * height]
    )

    def flat(pixels):
        """Pixels (..., 2) -> the same without the lens's bend, from the middle of the picture."""
        return undistort((pixels.reshape(-1, 2) - middle) / half, bend, 0.0)[0].reshape(pixels.shape) * half

    def rays(centred, zoom):
        """Straightened pixels (F, G, 2) or (G, 2), seen at `zoom` (F,) -> unit directions of that camera."""
        scaled = centred / (focal * zoom)[:, None, None]
        out = np.concatenate([scaled, np.ones((*scaled.shape[:2], 1))], axis=2)
        return out / np.linalg.norm(out, axis=2, keepdims=True)

    looks = ties.turns[:, :, 2]
    nearest = np.argmax(looks[rows] @ looks[ties.frames].T, axis=1)
    lens_first = np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])
    maps, left = np.empty((len(rows), 3, 3)), np.empty(len(rows))
    here = flat(grid)
    golden = (np.sqrt(5.0) - 1) / 2
    for n, tie_row in enumerate(ties.frames):
        mine = np.where(nearest == n)[0]
        if not len(mine):
            continue
        local = np.linalg.inv(motion.maps[tie_row]) @ np.asarray(motion.maps, float)[rows[mine]]  # frame -> its tie
        sent = np.einsum("fij,gj->fgi", local, np.c_[grid, np.ones(len(grid))])
        with np.errstate(divide="ignore", invalid="ignore"):
            there = sent[:, :, :2] / sent[:, :, 2:3]
        ahead = (sent[:, :, 2] > 0) & np.isfinite(there).all(2)
        there = np.where(ahead[:, :, None], there, 0.0)
        inside = ahead & (there[:, :, 0] >= 0) & (there[:, :, 0] < width)
        inside &= (there[:, :, 1] >= 0) & (there[:, :, 1] < height)
        weights = np.where((inside.sum(1) >= 12)[:, None], inside, ahead).astype(float)
        target = rays(flat(there), np.full(len(mine), float(solved.zooms[n])))
        measured = ties.zooms[rows[mine]]
        low, high = measured * (1 - ZOOM_REACH), measured * (1 + ZOOM_REACH)
        for _ in range(26):  # the zoom that leaves the grid nearest, for every frame at once (golden section)
            one, two = high - golden * (high - low), low + golden * (high - low)
            worse = (
                _turn_between(rays(here, one), target, weights)[1] > _turn_between(rays(here, two), target, weights)[1]
            )
            low, high = np.where(worse, one, low), np.where(worse, high, two)
        zoom = (low + high) / 2
        turn, missed = _turn_between(rays(here, zoom), target, weights)
        lens_then = np.zeros((len(mine), 3, 3))
        lens_then[:, 0, 0] = lens_then[:, 1, 1] = 1 / (focal * zoom)
        lens_then[:, 0, 2], lens_then[:, 1, 2] = -width / 2 / (focal * zoom), -height / 2 / (focal * zoom)
        lens_then[:, 2, 2] = 1.0
        maps[mine] = lens_first @ (solved.spins[n] @ turn) @ lens_then
        left[mine] = missed * focal
    kept = list(motion.kept) if each is None and len(motion.kept) == len(rows) else [0] * len(rows)
    return replace(
        motion,
        times=np.asarray(motion.times, float)[rows],
        turns=np.zeros((len(rows), 3)),
        maps=normalised(maps, motion.size),
        kept=kept,
        left_px=[round(float(v), 2) for v in left],
        bend=float(bend),
    )
