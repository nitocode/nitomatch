"""One reading of the video for everything the graphics card has to find: the ball and the people with their poses.

The video is brought to the size the ball's network was trained for: 720 lines, more when the table is far from the
camera (`work_scale`). Every pixel of the analysis is one of this "work" picture, in the view the table's corners were
clicked on (steady.py).

A match is mostly waiting: towels, balls picked up, titles, replays. The ball is first looked for four times a second,
close over the table, where every ball of a rally comes by; where it is seen moving, every frame is read, from a little
before to a little after (a serve starts with a toss, a point ends with a ball that falls). The network costs what its
window measures: the ball is followed from the places it was seen at, as far as the players hit it, in windows ten to
twenty times smaller than that space, and where it is lost it is looked for once further around the table, then close
over it again. People are found on those stretches only, about ten times a second.

Caches in the match folder: `ball.npz` (candidates per frame, the frames read, the camera's movement, the cuts) and
`people.pkl`, each with the key it was computed for (the table, the models).
"""

from __future__ import annotations

import copy
import os
import pickle
import time
from collections import deque
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nitobad.cancel import checkpoint
from nitobad.config import settings
from nitobad.detect import Detection
from nitobad.device import current
from nitobad.outputs import whole
from nitobad.video import iter_frames, prefetch, probe

from . import ball as ballmod
from .cores import every_core
from .glare import Surface
from .poses import Poses
from .steady import STILL_PX, Shake, Steady, shift
from .streaks import Streaks, merge
from .table import LENGTH, WIDTH

FEWEST_LINES, MOST_LINES = 720, 1080  # of the work picture; more would not fit in memory at 60 frames a second
BALL_PX = 6.0  # the ball's width in the pictures the network learnt from
SCAN_S = 0.24  # between two looks for the ball
MOVES_S = 0.75  # the ball moves if two looks this close saw it in two places
BLOCK_S = 1.0  # read together
BEFORE_S, AFTER_S = 1.3, 0.9  # read around the moments it moves
MOVED_PX = 12.0
SURE = 0.35
AROUND_PX = 84  # room left around the ball in a small window
SMALL = ((256, 192), (384, 256), (512, 320))  # their sizes
HOLE_S = 0.07  # a hole shorter than this in the ball's path is left
STATIC_S = 12.0  # a mark on the floor is known from the looks of the last seconds
BATCH_PX = 1.5e6
PEOPLE_FPS = 10.0
PEOPLE_IMGSZ = 960  # the players are the largest people of the picture: half the detector's size is enough
ROOM = (2.2, 2.6, -0.45, 1.5)  # metres: beside the table, behind it, and the heights over it, where the ball may be
AROUND = (1.0, 1.6, -0.3, 1.2)  # the same, closer: where a lost ball is looked for first
CROSSING = (0.5, 0.9, -0.1, 0.9)  # closer still: every ball of a rally goes by here at each stroke
VERSION = 6


def work_scale(height: int, ball_px: float = BALL_PX) -> float:
    """What a video of this height is reduced by. `ball_px`: how wide the ball is at the table's far end, once at
    `FEWEST_LINES`: a smaller ball than the network learnt from is missed there, just where the points are decided."""
    lines = np.clip(FEWEST_LINES * BALL_PX / max(ball_px, 1e-6), FEWEST_LINES, MOST_LINES)
    return min(1.0, round(float(lines)) / height)


def tiny(frame: np.ndarray) -> np.ndarray:
    """The picture in 64 x 36, to tell a cut from a movement. In two steps, whole pixels first: in one, OpenCV takes
    eight milliseconds, more than to decode the frame."""
    h, w = frame.shape[:2]
    k = max(1, min(w // 256, h // 144))
    small = cv2.resize(frame[: h // k * k, : w // k * k], (w // k, h // k), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)


def people_step(fps: float) -> int:
    return max(1, int(round(fps / PEOPLE_FPS)))


def ball_window(cam, width: int, height: int, spare: int = 0, room=ROOM) -> ballmod.Window:
    """Where the ball can be seen: over the table, and as far around it as players hit it (`room`)."""
    aside, behind, low, high = room
    box = np.array(
        [[x, y, z] for x in (-aside, WIDTH + aside) for y in (-behind, LENGTH + behind) for z in (low, high)]
    )
    p = cam.project(box)
    return ballmod.Window.around((*p.min(axis=0), *p.max(axis=0)), width, height, spare)


@dataclass
class Seen:
    fps: float
    n: int  # frames
    width: int  # of the work picture
    height: int
    ball: list[np.ndarray]  # candidates of every frame (k, 3): x, y, peak
    read: np.ndarray  # (n,) the frames where the ball was looked for
    cuts: np.ndarray  # frames that begin another picture (an edited video)
    shake: Shake  # the camera's movement, per frame
    people: list[list[Detection]]  # of every sample
    people_frames: np.ndarray  # the samples' frames


def detected(out_dir: Path) -> bool:
    """Whether the detections of a folder were kept: a match brought from a bundle (bundle.py) has none."""
    return (out_dir / "ball.npz").exists() and (out_dir / "people.pkl").exists()


def detect_video(video: Path, cam, corners, reference: np.ndarray, out_dir: Path, progress=None) -> Seen:
    """`cam`, `corners`, `reference` (the picture the corners were clicked on): all at the work size."""
    meta = probe(video)
    n, fps = meta["n_frames"], meta["fps"]
    H, W = reference.shape[:2]
    key = {"v": VERSION, "view": Steady.VERSION, "corners": np.round(corners, 1).tolist(), "n": n, "size": [W, H]}
    people_key = {**key, "pose": [settings.pose_model, PEOPLE_IMGSZ], "step": people_step(fps)}
    ball_cache, people_cache = out_dir / "ball.npz", out_dir / "people.pkl"
    if detected(out_dir):
        with open(people_cache, "rb") as fh:
            kept = pickle.load(fh)
        with np.load(ball_cache, allow_pickle=True) as z:
            if z["key"].item() == key and kept["key"] == people_key:
                ball = np.split(z["cands"], z["ends"][:-1])
                shake = Shake(z["to_cur"] if len(z["to_cur"]) else None)
                return Seen(fps, n, W, H, ball, z["read"], z["cuts"], shake, kept["people"], kept["frames"])
    started, busy = time.time(), others()
    run = _Reading(cam, corners, reference, fps, n)
    with every_core():  # once the models are loaded: Ultralytics is imported with them
        run.go(video, progress)
    seen = run.result()
    with whole(ball_cache) as new:
        np.savez_compressed(
            new,
            key=np.array(key, dtype=object),
            cands=np.concatenate(seen.ball) if seen.ball else np.zeros((0, 3), np.float32),
            ends=np.cumsum([len(c) for c in seen.ball]),
            read=seen.read,
            cuts=seen.cuts,
            to_cur=seen.shake.to_cur if seen.shake.moving else np.zeros((0, 3, 3)),
            took_s=round(time.time() - started, 1),
            device=f"{current().name}, {os.cpu_count()} cores",
            busy=round((others() - busy) / (time.time() - started), 1),
        )
    with whole(people_cache) as new, open(new, "wb") as fh:
        pickle.dump({"key": people_key, "people": seen.people, "frames": seen.people_frames}, fh)
    return seen


def others() -> float:
    """The seconds of processor used so far by the other programs of this computer: beside a heavy one, the same
    detection was four times as long. NaN without psutil (it comes with Ultralytics)."""
    try:
        import psutil
    except ImportError:
        return float("nan")
    t = psutil.cpu_times()
    return sum(t) - t.idle - getattr(t, "iowait", 0.0) - time.process_time()


def took(out_dir: Path) -> dict:
    """How long the detections kept in a folder took, on what, and how many cores the other programs used meanwhile:
    {} when they do not say."""
    try:
        with np.load(out_dir / "ball.npz") as z:
            out = {"detect_s": float(z["took_s"]), "device": str(z["device"])}
            return out if np.isnan(z["busy"]) else {**out, "busy": float(z["busy"])}
    except (OSError, KeyError, ValueError):
        return {}


class _Reading:
    def __init__(self, cam, corners, reference: np.ndarray, fps: float, n: int):
        self.fps, self.n = fps, n
        self.H, self.W = reference.shape[:2]
        self.win = ball_window(cam, self.W, self.H, spare=self.W // 8)  # all a turning camera may show
        self.near = ball_window(cam, self.W, self.H, room=CROSSING)  # where a ball not seen yet is looked for
        self.around = ball_window(cam, self.W, self.H, room=AROUND)  # where a lost one is, first
        self.gap = ballmod.spread(fps)
        self.every = max(1, int(round(SCAN_S * fps)))
        self.step = people_step(fps)
        self.scan_eye = Steady(reference, corners)
        self.eye = copy.copy(self.scan_eye)
        self.det = ballmod.BallDetector()
        self.pose = Poses()
        self.still = STILL_PX * self.H / 1080
        self.frames: dict[int, np.ndarray] = {}
        self.turn: dict[int, np.ndarray | None] = {}  # frame -> homography (None: another view)
        self.scan: dict[int, tuple] = {}  # frame looked at -> (homography or None, moving?, the ball or None)
        self.at: dict[int, np.ndarray] = {}  # frame -> the ball, where it is seen for sure
        self.spots: deque[np.ndarray] = deque(maxlen=max(8, int(STATIC_S / SCAN_S)))  # what the last looks saw
        self.cands = [np.zeros((0, 3), np.float32) for _ in range(n)]
        self.read = np.zeros(n, bool)
        self.to_cur = np.full((n, 3, 3), np.nan)
        self.people: list[list[Detection]] = []
        self.people_frames: list[int] = []
        self.moved = False
        room = ball_window(cam, self.W, self.H)  # what one picture shows of it
        self.sizes = [s for s in SMALL if s[0] <= room.w and s[1] <= room.h]
        self.wait_people: list[tuple[int, np.ndarray]] = []
        self.streaks = Streaks(cam, self.W, self.H)
        self.surface = Surface(corners, self.W, self.H)
        self.diff = np.zeros(n, np.float32)

    # ---------------------------------------------------------- reading
    def go(self, video: Path, progress) -> None:
        t0 = time.time()
        k = self.H / probe(video)["height"]

        def small():
            for frame in iter_frames(video):
                if k != 1.0:
                    frame = cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
                yield frame, tiny(frame)

        waiting: list[int] = []  # looks that need a picture not read yet
        decided = 0  # frames before this one are settled: read, or left
        block = max(self.every, int(BLOCK_S * self.fps))
        last, f = None, -1
        with closing(prefetch(small(), depth=16)) as frames:
            for f, (frame, seen) in enumerate(frames):
                if f >= self.n:
                    f = self.n - 1
                    break
                self.frames[f] = frame
                self.diff[f] = 0.0 if last is None else float(np.abs(seen - last).mean())
                last = seen
                if f % self.every == 0:
                    waiting.append(f)
                if not waiting or f < waiting[0] + self.gap:
                    continue
                known = waiting.pop(0)
                self._look(known)
                end = known - int((BEFORE_S + 0.4) * self.fps)
                if end - decided >= block:
                    decided = self._settle(decided, end)
                    checkpoint()
                    if progress:
                        progress("detect", min(0.999, f / max(1, self.n)))
        for g in waiting:
            self._look(g)
        self._settle(decided, f + 1)
        self._find_people(True)
        self.frames.clear()
        took = time.time() - t0
        print(f"[table tennis] detection: {f + 1} frames, {int(self.read.sum())} read one by one, in {took:.0f}s")
        if progress:
            progress("detect", 1.0)

    def _look(self, f: int) -> None:
        """Looks for the ball close over the table in frame `f`."""
        M = self.scan_eye.find(self.frames[f])
        moving = M is not None and shift(M, self.W, self.H) > self.still
        self.scan[f] = (M, moving, None)
        if M is None:
            return
        self.turn[f] = M if moving else np.eye(3)
        self.moved |= moving
        x0, y0, *size = self.surface.window
        self.surface.look(self._cut(f, x0, y0, size))
        self._ask((self.near.w, self.near.h), [self._zone(f, self.near)])
        c = self.cands[f]
        self.spots.append(c[c[:, 2] >= SURE, :2])
        self.scan[f] = (M, moving, self.at.get(f))

    def _alive(self, f: int) -> bool:
        """Whether the ball moves around the moment `f` was looked at."""
        a = self.scan.get(f)
        if a is None or a[2] is None:
            return False
        for g in range(1, int(MOVES_S / SCAN_S) + 1):
            for h in (f - g * self.every, f + g * self.every):
                b = self.scan.get(h)
                if b is not None and b[2] is not None and np.hypot(*(a[2] - b[2])) > MOVED_PX:
                    return True
        return False

    def _settle(self, start: int, end: int) -> int:
        """Reads, or leaves, the frames from `start` up to `end`."""
        if end <= start:
            return start
        before, after = int(BEFORE_S * self.fps), int(AFTER_S * self.fps)
        lo = (start - after) // self.every * self.every
        alive = [f for f in range(max(0, lo), end + before + self.every, self.every) if self._alive(f)]
        self._read([f for f in range(start, end) if any(f - after <= a <= f + before for a in alive)])
        for store in (self.frames, self.turn):
            for f in [f for f in store if f < end - self.gap - 1]:
                del store[f]
        for store in (self.scan, self.at):
            for f in [f for f in store if f < end - after - 8 * self.every]:
                del store[f]
        return end

    # ---------------------------------------------------------- a stretch, frame by frame
    def _view(self, f: int) -> np.ndarray | None:
        """The camera's movement at frame `f` (None: another view)."""
        if f in self.turn:
            return self.turn[f]
        a = self.scan.get(f // self.every * self.every)
        b = self.scan.get((f // self.every + 1) * self.every, a)
        if a and b and a[0] is not None and b[0] is not None and not a[1] and not b[1]:
            M = np.eye(3)
        else:
            M = self.eye.find(self.frames[f]) if f in self.frames else None
            if M is None and a and b and a[0] is not None and b[0] is not None:
                # the same view just before and just after: too much was hidden, the camera did not go away
                u = f / self.every - f // self.every
                M = (1 - u) * a[0] + u * b[0]
            self.moved |= M is not None and shift(M, self.W, self.H) > self.still
        self.turn[f] = M
        return M

    def _read(self, frames: list[int]) -> None:
        """The people of these frames, then the ball. It is followed from where it was seen, one or two frames at a
        time on both sides, in small windows; where it gets lost, it is looked for around the table in the middle of the
        hole, which gives a place to start again from."""
        todo = []
        for f in frames:
            M = self._view(f)
            if M is None:
                continue
            self.read[f] = True
            self.to_cur[f] = M
            if f not in self.at:
                todo.append(f)
            if f % self.step == 0:
                frame = self.frames[f]
                self.wait_people.append((f, frame if np.array_equal(M, np.eye(3)) else self.eye.warp(frame, M)))
                self._find_people(False)
        left = np.array(todo, int)
        tried: set[tuple[int, int]] = set()  # (frame, the one it was looked for from; -1: searched around the table)
        while len(left):
            asked = self._plan(left, tried)
            if not asked:
                break
            for size, part in asked.items():
                self._ask(size, part)
            left = np.array([f for f in left if f not in self.at], int)
        x0, y0, *size = self.streaks.window
        for f in frames:  # a second look over the table
            seen = [self._piece(g, x0, y0, size) for g in (f - self.gap, f, f + self.gap)]
            if all(p is not None for p in seen):
                self.cands[f] = merge(self.cands[f], self.streaks.find(*seen), ballmod.KEEP)

    def _plan(self, left: np.ndarray, tried: set) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
        """What to look at next: windows by size, each (frame, x0, y0)."""
        out: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        known = np.array(sorted(self.at), int)
        near, hole = 2, max(2, int(HOLE_S * self.fps))
        where = np.searchsorted(known, left)
        for i in np.unique(where):  # the frames between two places known, or before the first, or after the last
            part = left[where == i]
            a = int(known[i - 1]) if i > 0 else -(10**9)
            b = int(known[i]) if i < len(known) else 10**9
            some = False
            for f in part.tolist():
                da, db = f - a, b - f
                if min(da, db) > near:
                    continue
                g, h = (a, b) if da <= db else (b, a)
                if (f, g) in tried:
                    continue
                some = True
                tried.add((f, g))
                p = self.at[g]
                if max(da, db) <= near + 1:  # just between the two
                    p, spread = (p + self.at[h]) / 2, np.abs(p - self.at[h]) / 2
                else:  # it goes on, or it was hit there
                    way = self._speed(g, 1 if g == b else -1) * (f - g)
                    p, spread = p + way / 2, np.abs(way) / 2
                size = next((s for s in self.sizes[min(da, db) - 1 :] if np.all(spread + AROUND_PX <= np.array(s) / 2)),
                            self.sizes[-1])  # fmt: skip
                out.setdefault(size, []).append((f, *self._put(f, p, size)))
            if some:
                continue
            zone = self.near if any(h == -1 and a < g < b for g, h in tried) else self.around
            free = [f for f in part.tolist() if (f, -1) not in tried]
            runs = np.split(np.array(free, int), np.flatnonzero(np.diff(free) != 1) + 1) if free else []
            for run in runs:
                if len(run) >= hole:
                    f = int(run[len(run) // 2])
                    tried.add((f, -1))
                    out.setdefault((zone.w, zone.h), []).append(self._zone(f, zone))
        return out

    def _speed(self, f: int, way: int) -> np.ndarray:
        """Pixels per frame of the ball at frame `f`, from the frames on the side `way` (+1: after)."""
        for d in (1, 2, 3):
            q = self.at.get(f + way * d)
            if q is not None:
                return (q - self.at[f]) * way / d
        return np.zeros(2)

    def _put(self, f: int, p: np.ndarray, size: tuple[int, int]) -> tuple[int, int]:
        """The first pixel of a window of this size around `p`, inside what may be seen."""
        x0 = int(np.clip(p[0] - size[0] / 2, self.win.x0, self.win.x0 + self.win.w - size[0]))
        return x0, int(np.clip(p[1] - size[1] / 2, self.win.y0, self.win.y0 + self.win.h - size[1]))

    def _zone(self, f: int, zone: ballmod.Window) -> tuple[int, int, int]:
        """The window `zone`, moved to where frame `f` shows it when the camera turned."""
        mid = np.array([self.W / 2, self.H / 2, 1.0])
        q = np.linalg.solve(self.turn[f], mid)
        x0 = zone.x0 + q[0] / q[2] - mid[0]
        return f, int(np.clip(x0, self.win.x0, self.win.x0 + self.win.w - zone.w)), zone.y0

    def _piece(self, f: int, x0: int, y0: int, size: tuple[int, int]) -> np.ndarray | None:
        """A piece of the reference picture as frame `f` shows it, to look for the ball in (None: it does not)."""
        piece = self._cut(f, x0, y0, size)
        if piece is None:
            return None
        still = np.array_equal(self.turn[f], np.eye(3))
        return self.surface.paint(piece, x0, y0, (f, self.frames[f]) if still else None)

    def _cut(self, f: int, x0: int, y0: int, size: tuple[int, int]) -> np.ndarray | None:
        M = self._view(f) if f in self.frames else None
        if M is None:
            return None
        still = np.array_equal(M, np.eye(3))
        return ballmod.Window(x0, y0, *size).cut(self.frames[f], None if still else M)

    def _ask(self, size: tuple[int, int], asked: list[tuple[int, int, int]]) -> None:
        batch = max(1, min(24, int(BATCH_PX // (size[0] * size[1]))))
        for i in range(0, len(asked), batch):
            part = asked[i : i + batch]
            crops, triples = [], []
            for f, x0, y0 in part:
                own = self._piece(f, x0, y0, size)
                near = [self._piece(g, x0, y0, size) for g in (f - self.gap, f + self.gap)]
                triples.append((len(crops), len(crops) + 1, len(crops) + 2))
                crops += [own if near[0] is None else near[0], own, own if near[1] is None else near[1]]
            for (f, _, _), c in zip(part, self.det.find(crops, triples, [q[1:] for q in part])):
                old = self.cands[f]
                if len(old) and len(c):  # looked for from both sides: one list
                    far = np.hypot(*(old[:, None, :2] - c[None, :, :2]).transpose(2, 0, 1)).min(axis=1) > 4
                    c = np.concatenate([c, old[far]])
                    c = c[np.argsort(-c[:, 2])][: ballmod.KEEP]
                self.cands[f] = c if len(c) else old
                for x, y, peak in c:
                    if peak >= SURE and not self._static(x, y):
                        self.at[f] = np.array([x, y], np.float64)
                        break

    def _static(self, x: float, y: float) -> bool:
        """A mark that looks like a ball: seen on one spot look after look."""
        times = sum(bool(len(p)) and bool((np.abs(p - (x, y)).max(axis=1) < 3.0).any()) for p in self.spots)
        return times >= max(6, 0.2 * self.spots.maxlen)

    def _find_people(self, last: bool) -> None:
        size = settings.batch_size
        while len(self.wait_people) >= size or (last and self.wait_people):
            part, self.wait_people = self.wait_people[:size], self.wait_people[size:]
            for (f, _), dets in zip(part, self.pose.detect([im for _, im in part], PEOPLE_IMGSZ)):
                self.people.append(dets)
                self.people_frames.append(f)

    # ---------------------------------------------------------- the end
    def result(self) -> Seen:
        d = self.diff
        around = np.array([np.median(d[max(0, i - 12) : i + 13]) for i in range(len(d))]) if len(d) else d
        cuts = np.flatnonzero((d > 14.0) & (d > 5.0 * around + 2.0))
        shake = Shake(self.to_cur if self.moved or not self.read.all() else None)
        frames = np.array(self.people_frames, int)
        return Seen(self.fps, self.n, self.W, self.H, self.cands, self.read, cuts, shake, self.people, frames)
