"""The umpire's board: the score itself, when it is in the picture.

Two numbers side by side, or one above the other, that go up as a table tennis score does: that is all that is asked of
a board, so a flip board, a lit one or a banner drawn on the video will do. Nothing is to be clicked.

- **finding it** (`find`): on some pictures of the whole video, whatever stands out light on dark or dark on light and
  has the shape of a number is read by a small network taught on drawn numbers (`board_train.py`). Two places side by
  side, or one above the other, of the same size, whose numbers change through the video and follow one another as a
  score does (`likeness`), are the board. Shirts, clocks and posters do not do that. A television's banner has a row
  for each player, with the games won before the points: one player's games and points are not a score (`games_won`).
  When two pairs of places look as good as one another, none is taken;
- **reading it** (`read`): twice a second, around these two places (the umpire moves the board a little).

What is read is a clue, not the truth: a player may hide the board, the umpire turns the page late, turns the wrong one
and mends it a few points later. `scoring.py` weighs it with all the rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from nitobad.cancel import checkpoint
from nitobad.config import MODELS_DIR
from nitobad.video import Capture

from .scoring import Shown

WEIGHTS = MODELS_DIR / "table-tennis-board" / "board.npz"  # without it no board is looked for
PATCH = (32, 40)  # a number is read in a patch of this size (height, width), 0.68 of it tall
FILL = 0.68
MOST = 20  # the highest number read
NONE = MOST + 1
SURE = 0.6  # a reading counts from here
TALL = (9, 110)  # pixels: the height of a number
LOOK_S = 8.0  # the board is looked for on a picture every this many seconds...
PARTS = 4  # ... first on one in this many of them
STEP_S = 0.5  # it is read on one every this many


def net():
    from torch import nn

    def step(a: int, b: int, *more):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(), *more]

    return nn.Sequential(
        *step(1, 16, nn.MaxPool2d(2)), *step(16, 32), *step(32, 32, nn.MaxPool2d(2)), *step(32, 48, nn.MaxPool2d(2)),
        *step(48, 48), nn.Flatten(), nn.Dropout(0.2), nn.Linear(48 * 4 * 5, NONE + 1),
    )  # fmt: skip


def level(patches: np.ndarray) -> np.ndarray:
    """Patches (n, h, w) of any light, as the reader knows them."""
    x = patches.astype(np.float32)
    x -= x.mean(axis=(1, 2), keepdims=True)
    return x / (x.std(axis=(1, 2), keepdims=True) + 8.0)


@lru_cache(1)
def _reader():
    import torch

    model = net()
    with np.load(WEIGHTS) as z:
        model.load_state_dict(
            {k: torch.from_numpy(z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
        )
    return model.eval()


def numbers(patches: np.ndarray) -> np.ndarray:
    """What each patch (n, h, w) shows: (n, NONE + 1) probabilities. On the processor: the patches are few."""
    import torch

    if not len(patches):
        return np.zeros((0, NONE + 1), np.float32)
    with torch.inference_mode():
        x = torch.from_numpy(level(patches))[:, None]
        return torch.cat([_reader()(p).softmax(1) for p in x.split(1024)]).numpy()


def blobs(grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What may be a number: boxes (n, 4) x0, y0, x1, y1, and whether each is dark on light. Two digits that do not
    touch give a box each, and one for both."""
    boxes, dark = [], []
    for inverted in (False, True):
        im = 255 - grey if inverted else grey
        seen = set()
        for side in (15, 31, 71):
            near = cv2.boxFilter(im, -1, (side, side))
            mask = (im > cv2.add(near, 12)).astype(np.uint8)
            n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
            x, y, w, h, area = st[1:].T if n > 1 else np.zeros((5, 0), int)
            ok = (h >= TALL[0]) & (h <= TALL[1]) & (w <= 1.9 * h) & (w >= 0.14 * h) & (area > 0.12 * w * h)
            got = np.c_[x, y, x + w, y + h][ok]
            got = got[np.argsort(got[:, 0])]
            both = []
            for i, a in enumerate(got):
                size = a[3] - a[1]
                for b in got[i + 1 : i + 40]:
                    if b[0] > a[2] + 0.5 * size:
                        break
                    if (
                        b[0] >= a[2] - 0.15 * size
                        and abs(b[1] - a[1]) < 0.2 * size
                        and abs(b[3] - a[3]) < 0.2 * size
                        and b[2] - a[0] < 1.9 * size
                    ):
                        both.append((a[0], min(a[1], b[1]), b[2], max(a[3], b[3])))
            for q in [*map(tuple, got), *both]:
                key = tuple(int(v) // 2 for v in q)
                if key not in seen:
                    seen.add(key)
                    boxes.append(q)
                    dark.append(inverted)
    return np.array(boxes, np.float32).reshape(-1, 4), np.array(dark, bool)


def cut(grey: np.ndarray, boxes: np.ndarray, dark: np.ndarray) -> np.ndarray:
    """A patch around each box, the number light on dark."""
    out = np.empty((len(boxes), *PATCH), np.uint8)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        s = PATCH[0] * FILL / (y1 - y0)
        M = np.array([[s, 0, PATCH[1] / 2 - s * (x0 + x1) / 2], [0, s, PATCH[0] / 2 - s * (y0 + y1) / 2]])
        out[k] = cv2.warpAffine(grey, M, (PATCH[1], PATCH[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out[dark] = 255 - out[dark]
    return out


def seen(grey: np.ndarray, sure: float = SURE) -> np.ndarray:
    """The numbers of a picture: (n, 6) x, y of the middle, height, number, how sure, whether dark on light."""
    boxes, dark = blobs(grey)
    p = numbers(cut(grey, boxes, dark))
    if not len(p):
        return np.zeros((0, 6), np.float32)
    n = p[:, :NONE].argmax(axis=1)
    s = p[np.arange(len(p)), n]
    ok = s >= sure
    b = boxes[ok]
    return np.c_[(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 3] - b[:, 1], n[ok], s[ok], dark[ok]].astype(
        np.float32
    )


# --------------------------------------------------------------- where it is
AWAY = 1.2  # heights of a number: the board moves less than this
FEWEST = 8  # pictures where both numbers are read, to believe it is a board
LIKE = 0.8  # share of them that follow one another as a score does
POINT_S = 5.0  # no two points closer than this
RIVAL = 0.9  # another pair of places that does this much as well: nobody can tell which one is the score


@dataclass
class Board:
    """Where the two numbers are: the middle of each and their height, pixels of the video. On a banner with a row for
    each player, `left` is the upper one."""

    left: tuple[float, float]
    right: tuple[float, float]
    tall: float
    dark: bool = False  # dark numbers on a light ground


def _near(at: np.ndarray, x: float, y: float, tall: float) -> np.ndarray:
    ok = np.hypot(at[:, 0] - x, at[:, 1] - y) < AWAY * tall
    return ok & (at[:, 2] > tall / 1.35) & (at[:, 2] < tall * 1.35)


def follows(a: tuple[int, int], b: tuple[int, int], dt: float) -> bool:
    """Whether the board may show `b` some `dt` seconds after `a`."""
    most = 1 + dt / POINT_S
    up = b[0] >= a[0] and b[1] >= a[1] and sum(b) - sum(a) <= most
    return up or (max(a) + most >= 11 and sum(b) <= most)  # else another game has begun


def likeness(t: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """How much two numbers go as a score does: 0 when they do not, else the more the longer."""
    if len(t) < FEWEST:
        return 0.0
    pairs = list(zip(left.tolist(), right.tolist()))
    moves = [(a, b, dt) for a, b, dt in zip(pairs, pairs[1:], np.diff(t)) if a != b]
    if len(moves) < 5 or min(len(set(left.tolist())), len(set(right.tolist()))) < 3:
        return 0.0
    good = sum(follows(*m) for m in moves)
    return float(good) if good >= LIKE * len(moves) else 0.0


def games_won(games: np.ndarray, points: np.ndarray) -> bool:
    """Whether the first number counts the games: it goes up when the other one starts again."""
    up, again = np.diff(games) > 0, np.diff(points) < 0
    return bool(up.any() and (up & again).sum() >= 0.5 * up.sum())


def _paired(a: tuple, b: tuple) -> bool:
    """Whether two places may be the two numbers of a board: side by side, or one above the other."""
    tall, right, down = (a[2] + b[2]) / 2, b[0] - a[0], b[1] - a[1]
    beside = 1.2 * tall < right < 14 * tall and abs(down) < 1.2 * tall
    above = 1.2 * tall < down < 4 * tall and abs(right) < 0.8 * tall
    return (beside or above) and a[2] / 1.35 < b[2] < a[2] * 1.35 and a[4] == b[4]


def place(times: np.ndarray, looks: list[np.ndarray]) -> Board | None:
    """The board, from the numbers seen (`seen`) on pictures of the whole video."""
    rows = [np.c_[np.full(len(q), i), q] for i, q in enumerate(looks) if len(q)]
    if not rows:
        return None
    every = np.concatenate(rows)
    left = np.ones(len(every), bool)
    sites = []
    for k in np.argsort(-every[:, 5]):
        if not left[k]:
            continue
        x, y, tall = every[k, 1:4]
        mine = _near(every[:, 1:4], x, y, tall)
        q = every[mine]
        x, y, tall = np.median(q[:, 1:4], axis=0)
        mine = _near(every[:, 1:4], x, y, tall)
        left[mine] = False
        left[k] = False
        q = every[mine]
        if len(np.unique(q[:, 0])) < FEWEST or len(np.unique(q[:, 4])) < 3:
            continue
        said = {int(r[0]): int(r[4]) for r in q[np.argsort(q[:, 5])]}  # the surest of each picture
        sites.append((float(x), float(y), float(tall), said, bool(np.median(q[:, 6]) > 0.5)))
    pairs = []
    for a in sites:
        for b in sites:
            if not _paired(a, b):
                continue
            both = sorted(set(a[3]) & set(b[3]))
            left_n, right_n = np.array([a[3][i] for i in both]), np.array([b[3][i] for i in both])
            like = likeness(times[both], left_n, right_n)
            if like > 0 and not games_won(left_n, right_n) and not games_won(right_n, left_n):
                pairs.append((like, Board(a[:2], b[:2], (a[2] + b[2]) / 2, a[4])))
    if not pairs:
        return None
    pairs.sort(key=lambda p: -p[0])
    best, found = pairs[0]
    for like, other in pairs[1:]:
        away = max(np.hypot(*np.subtract(p, q)) for p, q in ((found.left, other.left), (found.right, other.right)))
        if like >= RIVAL * best and away > AWAY * found.tall:
            return None
    return found


# the board moves as one: both numbers are looked for at the same shifts, in heights of a number
SHIFTS = np.array([(dx, dy) for dy in np.arange(-0.75, 0.76, 0.25) for dx in np.arange(-1.0, 1.01, 0.25)], np.float32)
SIZES = (0.92, 1.1)
STILL_S = 15.0  # it stays in its place about this long


def look(grey: np.ndarray, board: Board) -> np.ndarray:
    """What is read at each shift: (2 sides, shifts, NONE + 1) probabilities, the best of the sizes tried."""
    boxes = []
    for x, y in (board.left, board.right):
        for size in SIZES:
            h = board.tall * size
            m = np.array([x, y]) + SHIFTS * board.tall
            boxes.append(np.c_[m - (0.3 * h, h / 2), m + (0.3 * h, h / 2)])
    at = np.concatenate(boxes)
    p = numbers(cut(grey, at, np.full(len(at), board.dark))).reshape(2, len(SIZES), len(SHIFTS), NONE + 1)
    best = p[..., :NONE].max(axis=-1).argmax(axis=1)
    return np.take_along_axis(p, best[:, None, :, None], axis=1)[:, 0]


def settle(p: np.ndarray, step_s: float = STEP_S) -> np.ndarray:
    """(looks, 4): left number, how sure, right number, how sure. `p` (looks, 2, shifts, NONE + 1): from `look`. The
    place of the board is the one where both numbers show best over the looks around."""
    sure = p[..., :NONE].max(axis=-1)
    both = sure.sum(axis=1) + 2.0 * sure.min(axis=1)
    wide = int(STILL_S / step_s)
    total = np.cumsum(np.concatenate([np.zeros((1, both.shape[1])), both]), axis=0)
    n = len(p)
    hi, lo = np.minimum(np.arange(n) + wide + 1, n), np.maximum(np.arange(n) - wide, 0)
    where = (total[hi] - total[lo]).argmax(axis=1)
    out = np.empty((n, 4), np.float32)
    for k, w in enumerate(where):
        near = np.abs(SHIFTS - SHIFTS[w]).max(axis=1) < 0.26
        for side in (0, 1):
            q = p[k, side][near][:, :NONE].max(axis=0)
            out[k, 2 * side : 2 * side + 2] = q.argmax(), q.max()
    return out


def find(video: Path) -> Board | None:
    """The board of a video, None when there is none. Looked for all through it, more and more closely."""
    cap = Capture(video)
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(LOOK_S, n / fps / 240)  # a long video is looked at no more than a short one
    frames = np.arange(0.5 * step * fps, n, step * fps).astype(int)
    times, got = [], []
    try:
        for part in range(PARTS):
            for f in frames[part::PARTS]:
                checkpoint()
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                ok, im = cap.read()
                if ok and im is not None:
                    times.append(f / fps)
                    got.append(seen(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)))
            order = np.argsort(times)
            board = place(np.array(times)[order], [got[i] for i in order])
            if board:
                return board
    finally:
        cap.release()
    return None


def read(video: Path, board: Board) -> np.ndarray:
    """(n, 5): the seconds, then the left number, how sure, the right number, how sure."""
    cap = Capture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step, f, times, out = max(1, round(STEP_S * fps)), 0, [], []
    try:
        while cap.grab():
            if f % step == 0:
                checkpoint()
                ok, im = cap.retrieve()
                if ok and im is not None:
                    times.append(f / fps)
                    out.append(look(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), board).astype(np.float16))
            f += 1
    finally:
        cap.release()
    if not out:
        return np.zeros((0, 5), np.float32)
    return np.c_[times, settle(np.stack(out).astype(np.float32), step / fps)].astype(np.float32)


def looks(video: Path) -> np.ndarray | None:
    """What the board of this video says all along it (`read`), None when none is found."""
    board = find(video) if WEIGHTS.exists() else None
    return read(video, board) if board else None


# --------------------------------------------------------------- what it says
BEFORE_S = 5.0  # the board is trusted from this long before a rally, once the umpire had time to turn the page
AFTER_S = 40.0  # ... and this long after the last one


def shown(looks: np.ndarray | None, spans: list[tuple[float, float]]) -> list[Shown] | None:
    """What the board showed before each rally ended, then after the last one. `looks` (n, 5): the seconds, and what
    `look` read; `spans`: the first and last second of each rally."""
    if looks is None or not len(looks) or not spans:
        return None
    t = looks[:, 0]
    out = []
    for k in range(len(spans) + 1):
        after = spans[k - 1][1] if k else -1e9
        a, b = spans[k] if k < len(spans) else (after + AFTER_S, after + AFTER_S)
        now = (
            looks[(t > max(after + 1.0, a - BEFORE_S)) & (t < b)]
            if k < len(spans)
            else looks[(t > after + 2) & (t < b)]
        )
        rest = looks[(t > after + 1.0) & (t < b)]
        both = []
        for side in (1, 3):
            q = now if (now[:, side] >= 0).any() else rest[rest[:, side] >= 0][-3:]
            share: dict[int, float] = {}
            for n, sure in q[q[:, side] >= 0][:, side : side + 2]:
                share[int(n)] = share.get(int(n), 0.0) + float(sure) ** 2
            total = sum(share.values())
            both.append({n: v / total for n, v in share.items()} if total > 0.2 else {})
        out.append(Shown(*both))
    return out
