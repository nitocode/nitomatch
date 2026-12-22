"""A camera that moves a little: the video put back on one view of the court.

The whole analysis rests on a camera that stays still: the court is clicked once, on one frame,
and every position on the floor, the background the shuttle is told from and the 3D camera come
from it. A phone clamped to a balcony, a tripod somebody walks into or a swaying pole break that
without anybody noticing: at the far end of the court, where a metre is a dozen pixels, a view
that slid by 40 px puts the players metres away from where they stand, out of the lines, and
the people behind the court inside them.

So before anything is detected, the camera's own movement is measured and taken off:
  * `probe_view` looks at frames spread over the video. When the court stays where it was clicked,
    the camera is still: nothing is done, the video is analysed as it is;
  * otherwise `place_frames` places every frame and `write_steady` writes the video again as a
    still camera would have filmed it. The rest of the analysis works on that video.

Frames are placed on the **floor of the court**: the homography between two views of one plane is
exact, whether the camera turned, slid or zoomed. (Matching the whole picture would settle for a
compromise between the floor, the walls and the net.) What stands above the floor is only as
steady as the camera stayed in place, which is what a camera that moves "a little" does.
Every frame is matched to one clean picture of the floor (the median of the frames probed,
without the players), never to the frame before: errors do not add up over a match.
"""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .cancel import checkpoint
from .court import COURT_LENGTH, COURT_WIDTH, Court
from .video import VideoWriter, iter_frames, prefetch, probe

VERSION = 1  # of what is kept in the results folder
WORK_W = 960  # frames are matched reduced to this width
PROBES = 48  # frames looked at to tell whether the camera moves
FLOOR_M = 1.2  # the floor this far around the court is matched too
CELL_M = 0.75  # marks are spread over the floor: at most PER_CELL in each square of this side
PER_CELL = 5
BACK_PX = 0.7  # a mark followed there and back must come home this close (at WORK_W)
AGREE_PX = 1.0  # marks that agree on one movement of the floor, within this (at WORK_W)
ENOUGH = 24  # marks that agree, at least, for a frame to be placed
SHARE = 0.35  # ... and this share of the marks the frame should show
SPREAD = 9  # ... in as many different squares of the floor, at least
# The camera moves when the court is off by both on more than MOVED_SHARE of the frames probed: a
# view from the floor of the hall turns a third of a pixel into 10 cm at the far baseline
MOVED_PX = 1.5  # for a picture 1280 wide
MOVED_M = 0.10
MOVED_SHARE = 0.05
PAD_MAX = 0.08  # the steady picture may be this much larger on each side, to keep what frames saw of the court
SMOOTH_S = 0.12  # the movement measured is smoothed over this long (seconds)
JUMP_PX = 5.0  # the view moved at least this much from one frame to the next, and stays there: a cut, or a bump
GAP_S = 1.0  # frames that could not be placed: the movement goes straight through them, up to this long
QUALITY = 17  # crf of the steady video: it is only an intermediate


# ------------------------------------------------------------------ the floor
def _reduced(frame: np.ndarray) -> np.ndarray:
    """Grey picture at WORK_W, without what is wider than its lines (light, shadows)."""
    h, w = frame.shape[:2]
    if w > WORK_W:
        frame = cv2.resize(frame, (WORK_W, int(round(h * WORK_W / w))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.addWeighted(g, 1.5, cv2.blur(g, (31, 31)), -1.5, 128)


def _move(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return Court._apply(H, pts)


def _scaled(H: np.ndarray, here: float, there: float) -> np.ndarray:
    """The homography H from one picture to another, for the first one reduced by `here` and the
    second one by `there`."""
    H = np.diag([there, there, 1.0]) @ H @ np.diag([1 / here, 1 / here, 1.0])
    return H / H[2, 2]


def _scale(width: int) -> float:
    return min(1.0, WORK_W / width)


class Floor:
    """The marks of the floor of the court on one picture, and where a frame sees them."""

    def __init__(self, picture: np.ndarray, corners: np.ndarray):
        self.height, self.width = picture.shape[:2]
        self.scale = _scale(self.width)
        self.ref = _reduced(picture)
        court = Court(np.asarray(corners, float) * self.scale)
        h, w = self.ref.shape
        yy, xx = np.mgrid[0:h, 0:w]
        on_floor = self._on_floor(court, np.stack([xx.ravel(), yy.ravel()], axis=1)).reshape(h, w)
        found = cv2.goodFeaturesToTrack(self.ref, 4000, 0.004, 4, mask=on_floor.astype(np.uint8), blockSize=5)
        pts = np.zeros((0, 2), np.float32) if found is None else found.reshape(-1, 2)
        cells = np.floor(court.to_court(pts) / CELL_M).astype(int) if len(pts) else np.zeros((0, 2), int)
        kept, count = [], {}
        for i, c in enumerate(map(tuple, cells)):  # the clearest first
            if count.get(c, 0) < PER_CELL:
                count[c] = count.get(c, 0) + 1
                kept.append(i)
        self.marks = pts[kept].astype(np.float32)
        self.cells = np.floor(cells[kept] / 2).astype(int)

    @staticmethod
    def _on_floor(court: Court, pts: np.ndarray) -> np.ndarray:
        """Which pixels show the floor in or around the court (never what is above its horizon)."""
        H = court.H_img_to_court
        depth = pts @ H[2, :2] + H[2, 2]
        ahead = depth * (court.image_corners.mean(axis=0) @ H[2, :2] + H[2, 2]) > 0
        x, y = court.to_court(pts).T
        m = FLOOR_M
        return ahead & (x >= -m) & (x <= COURT_WIDTH + m) & (y >= -m) & (y <= COURT_LENGTH + m)

    def place(self, frame: np.ndarray, guess: np.ndarray, rough: bool = False) -> tuple[np.ndarray, float] | None:
        """Homography from the pixels of `frame` to those of this picture, starting from `guess`,
        and the share of the marks that agree with it; None when the floor is not recognised.
        `rough`: the guess may be far off (dozens of pixels)."""
        if len(self.marks) < ENOUGH:
            return None
        return self._place(_reduced(frame), _scale(frame.shape[1]), guess, rough)

    def _place(self, small: np.ndarray, s: float, guess: np.ndarray, rough: bool) -> tuple[np.ndarray, float] | None:
        """`place` for a frame already reduced (by `s`)."""
        h, w = self.ref.shape
        fh, fw = small.shape
        H = _scaled(guess, s, self.scale)
        home = None
        for turn in range(5 if rough else 2):
            seen = _move(np.linalg.inv(H), self.marks)
            inside = (seen[:, 0] >= 2) & (seen[:, 0] < fw - 2) & (seen[:, 1] >= 2) & (seen[:, 1] < fh - 2)
            if inside.sum() < ENOUGH:
                return None
            p0 = self.marks[inside].reshape(-1, 1, 2)
            warped = cv2.warpPerspective(small, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            how = {"winSize": (21, 21), "maxLevel": 3} if rough and turn < 2 else {"winSize": (15, 15), "maxLevel": 1}
            p1, ok, _ = cv2.calcOpticalFlowPyrLK(self.ref, warped, p0, None, **how)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(warped, self.ref, p1, None, **how)
            good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm((back - p0)[:, 0], axis=1) < BACK_PX)
            if good.sum() < ENOUGH:
                return None
            D, agree = cv2.findHomography(p1[good], p0[good], cv2.RANSAC, AGREE_PX)
            if D is None:
                return None
            agree = agree.ravel().astype(bool)
            H = D @ H
            H /= H[2, 2]
            home = (int(agree.sum()), int(inside.sum()), len(np.unique(self.cells[inside][good][agree], axis=0)))
            if np.linalg.norm(_move(D, p1[good][agree][:, 0]) - p1[good][agree][:, 0], axis=1).max() < 0.4:
                break
        n, shown, spread = home
        if n < ENOUGH or n < SHARE * shown or spread < SPREAD or not _sane(H, fw, fh):
            return None
        return _scaled(H, 1 / s, 1 / self.scale), n / shown

    def find(self, frame: np.ndarray, guesses: list[np.ndarray]) -> tuple[np.ndarray, float] | None:
        """`place` when nothing sure is known of the view: from each guess, then from what the
        whole picture has in common with this one."""
        small, s = _reduced(frame), _scale(frame.shape[1])
        best = None
        for guess in guesses:
            got = self._place(small, s, guess, True) if len(self.marks) >= ENOUGH else None
            if got is not None and (best is None or got[1] > best[1]):
                best = got
        if best is not None and best[1] > 0.6:
            return best
        rough = self._alike(small, s)
        got = self._place(small, s, rough, True) if rough is not None and len(self.marks) >= ENOUGH else None
        return got if got is not None and (best is None or got[1] > best[1]) else best

    def _alike(self, small: np.ndarray, s: float) -> np.ndarray | None:
        """A first idea of the homography, from features matched over the whole picture (ORB)."""
        orb = cv2.ORB_create(2500)
        if not hasattr(self, "_orb"):
            self._orb = orb.detectAndCompute(self.ref, None)
        k0, d0 = self._orb
        k1, d1 = orb.detectAndCompute(small, None)
        if d0 is None or d1 is None or len(k0) < ENOUGH or len(k1) < ENOUGH:
            return None
        pairs = [p for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d0, k=2) if len(p) == 2]
        good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(good) < ENOUGH:
            return None
        here = np.float32([k1[m.queryIdx].pt for m in good])
        there = np.float32([k0[m.trainIdx].pt for m in good])
        H, agree = cv2.findHomography(here, there, cv2.RANSAC, 3.0)
        if H is None or int(agree.sum()) < ENOUGH or not _sane(H, small.shape[1], small.shape[0]):
            return None
        return _scaled(H, 1 / s, 1 / self.scale)


def _sane(H: np.ndarray, w: float, h: float) -> bool:
    """A view of the same camera moved a little: the picture stays about as large and in place."""
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    depth = box @ H[2, :2] + H[2, 2]
    if (depth <= 0.05).any():
        return False
    p = _move(H, box)
    area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
    return 0.4 < area / (w * h) < 2.5 and float(np.linalg.norm(p.mean(axis=0) - box.mean(axis=0))) < 0.4 * w


# --------------------------------------------------------- does the camera move?
def court_offset(H: np.ndarray, corners: np.ndarray, width: int, height: int) -> tuple[float, float]:
    """How far the court, as a frame shows it, is from where it was clicked, for a frame placed by
    H: the largest over the court, in pixels (of a picture 1280 wide) and in metres."""
    court = Court(np.asarray(corners, float))
    xs, ys = np.meshgrid(np.linspace(0, COURT_WIDTH, 4), np.linspace(0, COURT_LENGTH, 6))
    here = court.to_image(np.stack([xs.ravel(), ys.ravel()], axis=1))
    shown = (here[:, 0] >= 0) & (here[:, 0] < width) & (here[:, 1] >= 0) & (here[:, 1] < height)
    here = here[shown] if shown.any() else here
    there = _move(np.linalg.inv(H), here)
    px = np.linalg.norm(there - here, axis=1) * 1280 / width
    m = np.linalg.norm(court.to_court(there) - court.to_court(here), axis=1)
    return float(px.max()), float(m.max())


@dataclass
class Probe:
    times: np.ndarray  # of the frames probed that were placed (frame numbers)
    warps: list[np.ndarray]  # their pixels -> those of the picture the court was clicked on
    frames: list[np.ndarray]
    moves: bool


def probe_view(video: Path, reference: np.ndarray, corners, start: int = 0, count: int = PROBES) -> Probe:
    """Frames spread over the video, placed on the reference picture (the one the court was
    clicked on), going away from frame `start`: does the camera move?"""
    n = max(1, probe(video)["n_frames"])
    floor = Floor(reference, corners)
    h, w = reference.shape[:2]
    at = np.unique(np.linspace(0, max(0, n - 2), count).astype(int))
    order = [*at[at >= start], None, *at[at < start][::-1]]
    found: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    last = np.eye(3)
    cap = cv2.VideoCapture(str(video))
    try:
        for f in order:
            checkpoint()
            if f is None:
                last = np.eye(3)
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, frame = cap.read()
            if not ok or frame.shape != reference.shape:
                continue
            got = floor.find(frame, [last] if np.allclose(last, np.eye(3)) else [last, np.eye(3)])
            if got is not None:
                last = got[0]
                found[int(f)] = (got[0], frame)
    finally:
        cap.release()
    times = np.array(sorted(found), int)
    warps = [found[f][0] for f in times]
    off = [court_offset(H, corners, w, h) for H in warps]
    far = [px > MOVED_PX and m > MOVED_M for px, m in off]
    # a handful of frames placed says nothing of the camera (a court hardly in view, another camera)
    moves = len(times) >= 5 and float(np.mean(far)) > MOVED_SHARE
    return Probe(times, warps, [found[f][1] for f in times], moves)


# ------------------------------------------------------------------ the view kept
@dataclass
class View:
    """The still view the video is written on."""

    to_view: np.ndarray  # pixels of the reference picture -> pixels of the steady video
    width: int
    height: int
    pad: tuple[int, int]  # added on the left and on the right, above and below

    def corners(self, corners) -> list[list[float]]:
        return _move(self.to_view, np.asarray(corners, float)).tolist()

    def boxes(self, boxes) -> list[list[float]]:
        """Boxes [x1, y1, x2, y2] of the reference picture, on the steady video."""
        out = []
        for x1, y1, x2, y2 in boxes:
            p = _move(self.to_view, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], float))
            out.append([*p.min(axis=0).tolist(), *p.max(axis=0).tolist()])
        return out


def choose_view(seen: Probe, corners, width: int, height: int) -> View:
    """The frame probed whose view is the most in the middle of all of them, so that as little of
    the others as possible falls outside, made a little larger all round when frames show parts
    of the court (or its surroundings) that this one does not."""
    court = Court(np.asarray(corners, float))
    outline = court.image_polygon(0.0)
    placed = np.array([_move(np.linalg.inv(H), outline) for H in seen.warps])  # the court on every frame
    apart = np.linalg.norm(placed[:, None] - placed[None], axis=3).max(axis=2)
    middle = int(np.argmin(np.median(apart, axis=1)))
    to_view = np.linalg.inv(seen.warps[middle])
    # floor in and around the court: where the view has it, and on how many frames it is seen
    xs, ys = np.meshgrid(np.linspace(-1.0, COURT_WIDTH + 1.0, 12), np.linspace(-1.5, COURT_LENGTH + 1.5, 20))
    on_ref = court.to_image(np.stack([xs.ravel(), ys.ravel()], axis=1))
    shown = np.zeros(len(on_ref))
    for H in seen.warps:
        p = _move(np.linalg.inv(H), on_ref)
        shown += (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)
    wanted = _move(to_view, on_ref)[shown >= 0.05 * len(seen.warps)]
    share = 0.0
    if len(wanted):
        over_x = np.maximum(-wanted[:, 0], wanted[:, 0] - width).max() / width
        over_y = np.maximum(-wanted[:, 1], wanted[:, 1] - height).max() / height
        share = float(np.clip(max(over_x, over_y), 0.0, PAD_MAX))
    # the same share on every side: the picture keeps its shape, and the camera's axis its place
    # in the middle (the 3D camera counts on it)
    px, py = (2 * int(np.ceil(share * v / 2)) for v in (width, height))
    to_view = np.array([[1, 0, px], [0, 1, py], [0, 0, 1.0]]) @ to_view
    return View(to_view / to_view[2, 2], width + 2 * px, height + 2 * py, (px, py))


def clean_picture(seen: Probe, view: View, most: int = 31) -> np.ndarray:
    """The view without anybody on it: the median of the frames probed, moved onto it."""
    pick = np.unique(np.linspace(0, len(seen.warps) - 1, min(most, len(seen.warps))).astype(int))
    s = min(1.0, 1920 / view.width)  # 4K frames: a smaller picture is enough, and fits in memory
    size = (int(round(view.width * s)), int(round(view.height * s)))
    stack = np.zeros((len(pick), size[1], size[0], 3), np.uint8)
    high = np.zeros((size[1], size[0]), bool)
    for k, i in enumerate(pick):
        frame = seen.frames[i]
        H = np.diag([s, s, 1.0]) @ view.to_view @ seen.warps[i]
        stack[k] = cv2.warpPerspective(frame, H, size, flags=cv2.INTER_LINEAR)
        out = cv2.warpPerspective(np.full(frame.shape[:2], 255, np.uint8), H, size) < 250
        # what a frame does not show counts for nothing: as many darkest as brightest values
        stack[k][out] = np.where(high[out], 255, 0)[:, None]
        high[out] = ~high[out]
    picture = np.empty_like(stack[0])
    for y in range(0, size[1], 120):
        picture[y : y + 120] = np.median(stack[:, y : y + 120], axis=0)
    return picture if s == 1.0 else cv2.resize(picture, (view.width, view.height), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ every frame
def place_frames(
    video: Path, floor: Floor, guess: Callable[[int], np.ndarray], progress: Callable[[float], None] = lambda f: None
) -> np.ndarray:
    """(n, 3, 3): from the pixels of every frame to those of the floor's picture, NaN for a frame
    where the floor is not recognised. `guess(f)`: an idea of it, from the frames probed."""
    total = max(1, probe(video)["n_frames"])
    out: list[np.ndarray] = []
    last, lost = None, 0
    with closing(prefetch(iter_frames(video), depth=16)) as frames:
        for f, frame in enumerate(frames):
            if f % 16 == 0:
                checkpoint()
                progress(min(0.999, f / total))
            got = floor.place(frame, last) if last is not None else None
            if got is None and lost % 5 == 0:  # lost: looked for again, not on every frame (it is slow)
                got = floor.find(frame, [g for g in (last, guess(f)) if g is not None])
            lost = 0 if got is not None else lost + 1
            if got is not None:
                last = got[0]
            elif lost > 5:
                last = None
            out.append(got[0] if got is not None else np.full((3, 3), np.nan))
    return np.array(out) if out else np.zeros((0, 3, 3))


def view_jumps(path: np.ndarray) -> np.ndarray:
    """Frames where the view is suddenly elsewhere, and stays there: two shots put end to end, with
    the camera moved in between, or a blow. `path` (n, 8): four points of the picture on each frame."""
    n = len(path)
    if n < 6:
        return np.zeros(0, int)
    move = np.abs(np.diff(path, axis=0)).max(axis=1)
    out = []
    for f in np.flatnonzero(move > 0.6 * JUMP_PX) + 1:
        before, after = np.median(path[max(0, f - 3) : f], axis=0), np.median(path[f : f + 3], axis=0)
        step = float(np.abs(after - before).max())
        if step > JUMP_PX and move[f - 1] > 0.6 * step:
            out.append(f)
    return np.array(out, int)


def smooth_warps(warps: np.ndarray, box: np.ndarray, fps: float) -> tuple[np.ndarray, list[int]]:
    """The movement without the noise of its measure: where four points of the picture (`box`) go,
    a frame that jumps away from its neighbours dropped, short gaps bridged, lightly smoothed (not
    across the jumps of the view, whose frames are returned too)."""
    from scipy.ndimage import median_filter
    from scipy.signal import savgol_filter

    n = len(warps)
    ok = np.isfinite(warps[:, 0, 0]) if n else np.zeros(0, bool)
    if ok.sum() < 5:
        return warps, []
    path = np.full((n, 8), np.nan)
    path[ok] = [_move(np.linalg.inv(H), box).ravel() for H in warps[ok]]
    # the frames in one piece: a gap longer than GAP_S separates two of them
    idx = np.flatnonzero(ok)
    pieces = np.split(idx, np.flatnonzero(np.diff(idx) > max(1, GAP_S * fps)) + 1)
    out = np.full_like(warps, np.nan)
    win = max(3, int(round(SMOOTH_S * fps)) | 1)
    jumps: list[int] = []
    for piece in pieces:
        at = np.arange(piece[0], piece[-1] + 1)
        whole = np.stack([np.interp(at, piece, path[piece, c]) for c in range(8)], axis=1)
        found = view_jumps(whole)
        jumps += at[found].tolist()
        for part in np.split(np.arange(len(at)), found):
            p = whole[part]
            if len(p) >= 5:
                calm = median_filter(p, size=(5, 1), mode="nearest")
                odd = np.abs(p - calm).max(axis=1) > 3.0
                p[odd] = calm[odd]
            if len(p) > win:
                p = savgol_filter(p, win, min(2, win - 1), axis=0, mode="interp")
            for f, q in zip(at[part], p):
                out[f] = cv2.getPerspectiveTransform(q.reshape(4, 2).astype(np.float32), box.astype(np.float32))
    return out, jumps


def write_steady(
    video: Path,
    out_path: Path,
    warps: np.ndarray,
    view: View,
    picture: np.ndarray,
    progress: Callable[[float], None] = lambda f: None,
) -> None:
    """The video on the still view (sound kept). What a frame does not show of it is taken from
    the clean picture; a frame that was not placed (another camera) is left as it is."""
    writer = VideoWriter(out_path, view.width, view.height, probe(video)["fps"], audio_from=video, crf=QUALITY)
    size, (px, py) = (view.width, view.height), view.pad
    n = len(warps)
    try:
        with closing(prefetch(iter_frames(video), depth=16)) as frames:
            for f, frame in enumerate(frames):
                if f % 16 == 0:
                    checkpoint()
                    progress(min(0.999, f / max(1, n)))
                H = warps[f] if f < n else warps[-1]
                if np.isfinite(H).all():
                    img = picture.copy()
                    cv2.warpPerspective(
                        frame, H, size, dst=img, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_TRANSPARENT
                    )
                else:
                    img = cv2.copyMakeBorder(frame, py, py, px, px, cv2.BORDER_CONSTANT)
                writer.write(img)
    except BaseException:
        writer.abort()
        raise
    writer.close()


# ------------------------------------------------------------------ the step
@dataclass
class Steady:
    path: Path
    view: View
    token: str  # what the detections made on this video are kept for
    jumps: list[int]  # frames where the view was suddenly elsewhere (see view_jumps)


def _key(corners, init_time: float, part) -> dict:
    return {
        "version": VERSION,
        "corners": np.round(np.asarray(corners, float), 1).tolist(),
        "init_time": round(float(init_time), 3),
        "trim": [round(float(v), 2) for v in part] if part else None,
    }


def kept(out_dir: Path, corners, init_time: float, part, any_key: bool = False) -> tuple[bool, Steady | None]:
    """(known, steady): what an earlier run found for the same court, reference frame and part of
    the video. `steady` is None when the camera is still. `any_key`: whatever run it was."""
    try:
        data = json.loads((out_dir / "steady.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, None
    if not any_key and data.get("key") != _key(corners, init_time, part):
        return False, None
    if not data["moves"]:
        return True, None
    path = out_dir / "steady.mp4"
    if not path.exists():
        return False, None
    view = View(np.array(data["to_view"]), data["width"], data["height"], tuple(data["pad"]))
    return True, Steady(path, view, data["token"], data["jumps"])


def lost(out_dir: Path) -> bool:
    """The camera moves, as an earlier run found, but its still video is gone: an analysis brought from
    another computer comes without it (exchange.py). What was detected on it needs it back."""
    try:
        moves = json.loads((out_dir / "steady.json").read_text(encoding="utf-8"))["moves"]
    except (OSError, ValueError, KeyError):
        return False
    return bool(moves) and not (out_dir / "steady.mp4").exists()


def steady_video(
    video: Path,
    out_dir: Path,
    reference: np.ndarray,
    corners,
    init_time: float,
    part=None,
    start: int = 0,
    progress: Callable[[float], None] = lambda f: None,
) -> Steady | None:
    """The video as a still camera would have filmed it, or None when the camera is still.

    `reference`: the picture the court was clicked on (`corners`), at `init_time` of the video as
    it was imported; `part`: the part of it `video` holds (start, end), `start`: the frame of
    `video` closest to the reference. Kept in `out_dir` for the next run (`kept`)."""
    key = _key(corners, init_time, part)
    info = {"key": key, "moves": False}
    steady = None
    seen = probe_view(video, reference, corners, start)
    if seen.moves:
        h, w = reference.shape[:2]
        fps = probe(video)["fps"]
        view = choose_view(seen, corners, w, h)
        picture = clean_picture(seen, view)
        floor = Floor(picture, view.corners(corners))
        near = np.array([view.to_view @ H for H in seen.warps])
        seen.frames.clear()

        def guess(f: int) -> np.ndarray:
            H = near[int(np.argmin(np.abs(seen.times - f)))]
            return H / H[2, 2]

        warps = place_frames(video, floor, guess, lambda p: progress(0.6 * p))
        box = np.array([[0, 0], [view.width, 0], [view.width, view.height], [0, view.height]], float)
        warps, jumps = smooth_warps(warps, box, fps)
        placed = float(np.isfinite(warps[:, 0, 0]).mean()) if len(warps) else 0.0
        off = [court_offset(H, view.corners(corners), view.width, view.height)[0] for H in near]
        print(
            f"[nitobad] the camera moves (the court by up to {max(off):.0f} px): video put back on one view, "
            f"{100 * placed:.1f} % of the frames placed, {len(floor.marks)} marks on the floor"
        )
        if placed > 0.5:
            tmp = out_dir / "steady.tmp.mp4"
            try:
                write_steady(video, tmp, warps, view, picture, lambda p: progress(0.6 + 0.4 * p))
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            tmp.replace(out_dir / "steady.mp4")
            token = json.dumps(key, sort_keys=True)
            info.update(
                moves=True,
                to_view=view.to_view.tolist(),
                width=view.width,
                height=view.height,
                pad=list(view.pad),
                token=token,
                jumps=jumps,
                offset_px=round(max(off), 1),
                placed=round(placed, 4),
            )
            steady = Steady(out_dir / "steady.mp4", view, token, jumps)
    if steady is None:
        (out_dir / "steady.mp4").unlink(missing_ok=True)
    (out_dir / "steady.json").write_text(json.dumps(info), encoding="utf-8")
    return steady
