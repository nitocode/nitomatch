"""Step `scoreboard`: the score shown on the video (the banner of a five-a-side complex), found without reading it.

Many complexes film their pitches with a banner: a clock, and the score of each team on either side of it. The
score is the surest goal count there is: the ball is lost often (blurred, hidden, in a corner the cameras see
badly), the banner never. Like the clock (sync.py), its digits are found by how they change, not by reading them:
- the banner: small cells around the clock that hardly ever change (the pitch changes all the time);
- a digit: a group of such cells that changes a few times in the match, for good (it stays the new way), and not
  with the clock's ticks. Each change is a goal of the team of that side;
- when the whole banner goes away for a while (an advert, a replay, half time) nothing is counted then; what it shows
  before and after is compared, a goal scored meanwhile is counted when it comes back.
Which team each side is comes later: `events` looks at the goal mouth the ball went into just before each change.

    football scoreboard data/clips/match/cam1.mp4 -o runs/match/scoreboard.json

Measured on a 53-minute match filmed by two cameras of a complex (same banner on both): the 18 changes found on one
camera are those of the other, at the same second; each comes 2 to 17 s after the ball entered a goal mouth.
"""

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE = 2.0  # pictures looked at per second
CELL = 4  # banner cells of CELL x CELL pixels
STILL = 2.0  # a cell is still from one picture to the next when its grey level moves less than this
STILL_SHARE = 0.8  # banner cells are still at least this share of the time (digit edges flicker)
BLOCK_S = 5.0  # first search: the median picture of each block of this many seconds...
BLOCK_JUMP = 25.0  # ...a cell that jumps by more than this between two calm blocks changed for good
BLOCK_CALM = 8.0  # ...calm: moving less than this from one block to the next
GAP_SHARE = 0.3  # this share of the banner changing at once: the banner went away (or came back)
WINDOW_S = 8.0  # a change: the median picture over this long before and after...
GUARD_S = 1.0  # ...leaving out this long around the moment itself (the change, a fade)
CHANGE_MIN = 5.0  # ...differ by at least this much (grey levels, RMS; digits: 11 to 31, noise below 1.3)...
NOISE_TIMES = 4.0  # ...and by this many times the digit's own noise (its 99th percentile)
APART_S = 20.0  # two goals of a team are at least this far apart
MAX_CHANGES = 60  # a digit changing more often than that is something else (an advert, a timer)
PROBE_S = 20.0  # the clock looked for this long at each place first, the full window only where one ticks


@dataclass
class Side:
    """One side of the score: where it is and when it changed (video time, seconds)."""

    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    changes: list[float] = field(default_factory=list)
    strength: list[float] = field(default_factory=list)


@dataclass
class Scoreboard:
    sides: list[Side]  # left to right; empty when the video shows no score
    clock_box: tuple[int, int, int, int] | None
    gaps: list[tuple[float, float]]  # times the banner was away
    seconds: float  # video length looked at

    @property
    def found(self) -> bool:
        return bool(self.sides)

    @property
    def score(self) -> list[int]:
        return [len(s.changes) for s in self.sides]

    def to_json(self, video: Path | None = None, camera: str | None = None) -> dict:
        return {
            "format": "nitofoot.scoreboard",
            "version": 1,
            "video": str(video) if video else None,
            "camera": camera,
            "found": self.found,
            "rate": RATE,
            "seconds": round(self.seconds, 1),
            "clock_box": list(self.clock_box) if self.clock_box else None,
            "gaps": [[round(a, 1), round(b, 1)] for a, b in self.gaps],
            "score": self.score,
            "sides": [
                {
                    "box": list(s.box),
                    "changes": [round(t, 1) for t in s.changes],
                    "strength": [round(v, 1) for v in s.strength],
                }
                for s in self.sides
            ],
        }


# ---- the pictures -------------------------------------------------------------------------------------------------


def band_rows(clock_box: tuple[int, int, int, int], height: int) -> tuple[int, int]:
    """The rows of the banner: the clock's, and twice its height above and below (the score sits beside it)."""
    _, y1, _, y2 = clock_box
    h = y2 - y1
    top = max(0, (y1 - 2 * h) // CELL * CELL)
    bottom = min(height, -(-(y2 + 2 * h) // CELL) * CELL)
    return top, bottom


def read_band(video: Path, top: int, bottom: int, rate: float = RATE, log=None) -> tuple[np.ndarray, np.ndarray]:
    """Grey cells (T, rows, cols) of the band [top, bottom) of the whole video, `rate` pictures a second, and their
    times. ffmpeg when there is one (a whole match in about 40 s on a laptop), else OpenCV."""
    import cv2

    from .video import ffmpeg_exe

    capture = cv2.VideoCapture(str(video))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    capture.release()
    width -= width % CELL
    rows, cols = (bottom - top) // CELL, width // CELL
    pictures = []

    def reduce(grey):
        pictures.append(grey.reshape(rows, CELL, cols, CELL).mean(axis=(1, 3)).astype(np.uint8))
        if log and len(pictures) % int(60 * rate) == 0:
            log(f"frame {int(len(pictures) / rate * fps)} ({len(pictures) / rate:.0f} s of video)")

    ffmpeg = ffmpeg_exe()
    if ffmpeg:
        size = width * (bottom - top)
        process = subprocess.Popen(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(video),
                "-vf",
                f"fps={rate},crop={width}:{bottom - top}:0:{top},format=gray",
                "-f",
                "rawvideo",
                "-",
            ],
            stdout=subprocess.PIPE,
        )
        try:
            while True:
                chunk = process.stdout.read(size)
                if len(chunk) < size:
                    break
                reduce(np.frombuffer(chunk, np.uint8).reshape(bottom - top, width))
        finally:
            process.stdout.close()
            process.wait()
    else:
        capture = cv2.VideoCapture(str(video))
        step, index, wanted = fps / rate, 0, 0.0
        while True:
            if index < round(wanted):
                if not capture.grab():
                    break
                index += 1
                continue
            ok, image = capture.read()
            if not ok:
                break
            index += 1
            wanted += step
            reduce(cv2.cvtColor(image[top:bottom, :width], cv2.COLOR_BGR2GRAY))
        capture.release()
    cells = np.array(pictures, np.uint8) if pictures else np.zeros((0, rows, cols), np.uint8)
    return cells, np.arange(len(cells)) / rate


# ---- the digits ---------------------------------------------------------------------------------------------------


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """Groups of cells of the mask touching each other (8 neighbours, one empty cell between them allowed)."""
    seen = np.zeros_like(mask, bool)
    out = []
    for r, c in zip(*np.nonzero(mask)):
        if seen[r, c]:
            continue
        stack, group = [(r, c)], []
        seen[r, c] = True
        while stack:
            y, x = stack.pop()
            group.append((y, x))
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    v, u = y + dy, x + dx
                    if 0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u] and not seen[v, u]:
                        seen[v, u] = True
                        stack.append((v, u))
        out.append(group)
    return out


def banner_away(cells: np.ndarray, still: np.ndarray, rate: float = RATE) -> list[tuple[float, float]]:
    """The times the banner is not there (an advert, a replay, a black screen): most of its still cells look
    unlike usual (their median over the video). Runs of at least 2 s, joined when less than 2 s apart."""
    if not still.any():
        return []
    usual = np.median(cells[:, still], axis=0)
    unlike = (np.abs(cells[:, still] - usual) > 3 * BLOCK_CALM).mean(axis=1) > GAP_SHARE  # (T,)
    edges = np.diff(np.r_[0, unlike.astype(int), 0])
    runs = [(a, b) for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)) if b - a >= 2 * rate]
    joined = []
    for a, b in runs:
        if joined and a - joined[-1][1] < 2 * rate:
            joined[-1] = (joined[-1][0], b)
        else:
            joined.append((a, b))
    return [(a / rate, b / rate) for a, b in joined]


def change_curve(signature: np.ndarray, rate: float = RATE) -> np.ndarray:
    """How much a group of cells differs between before and after each picture (RMS of the median pictures over
    WINDOW_S before and after, GUARD_S left out around the moment)."""
    w, g = int(WINDOW_S * rate), int(GUARD_S * rate)
    out = np.zeros(len(signature))
    for t in range(w + g, len(signature) - w - g):
        before = np.median(signature[t - g - w : t - g], axis=0)
        after = np.median(signature[t + g : t + g + w], axis=0)
        out[t] = np.sqrt(np.mean((before - after) ** 2))
    return out


def peaks(curve: np.ndarray, threshold: float, apart: int) -> list[int]:
    """The highest points of the curve above the threshold, at least `apart` pictures from each other. A change
    makes a plateau (the medians before and after differ as long as each window is mostly on its side): its
    middle is the moment."""
    out = []
    for t in np.argsort(-curve):
        if curve[t] < threshold:
            break
        if all(abs(int(t) - p) >= apart for p in out):
            top = 0.9 * curve[t]
            a = b = int(t)
            while a > 0 and curve[a - 1] >= top:
                a -= 1
            while b < len(curve) - 1 and curve[b + 1] >= top:
                b += 1
            out.append((a + b) // 2)
    return sorted(out)


def find_sides(
    cells: np.ndarray, clock_cells: tuple[int, int, int, int] | None = None, rate: float = RATE
) -> tuple[list[Side], list[tuple[float, float]]]:
    """The sides of the score in a band of cells (T, rows, cols) and the times the banner was away. clock_cells =
    the clock's cells (col1, row1, col2, row2, included) in the band, left out."""
    cells = cells.astype(np.float32)
    T, rows, cols = cells.shape
    block = int(BLOCK_S * rate)
    if T < 6 * block:
        return [], []
    still_share = (np.abs(np.diff(cells, axis=0)) < STILL).mean(axis=0)
    still = still_share >= STILL_SHARE
    steady = still_share >= 0.5  # not the pitch (the edges of a digit may flicker a little)
    if clock_cells is not None:
        c1, r1, c2, r2 = clock_cells
        still[max(0, r1 - 1) : r2 + 2, max(0, c1 - 2) : c2 + 3] = False
    gaps = banner_away(cells, still, rate)
    K = T // block
    blocks = np.median(cells[: K * block].reshape(K, block, rows, cols), axis=1)
    jump = np.zeros((K, rows, cols), bool)  # jump[k]: changed for good between blocks k - 1 and k + 1
    for k in range(2, K - 2):
        jump[k] = (
            (np.abs(blocks[k + 1] - blocks[k - 1]) > BLOCK_JUMP)
            & (np.abs(blocks[k - 1] - blocks[k - 2]) < BLOCK_CALM)
            & (np.abs(blocks[k + 2] - blocks[k + 1]) < BLOCK_CALM)
        )
    near_away = np.zeros(K, bool)
    for a, b in gaps:
        near_away[max(0, int(a / BLOCK_S) - 2) : int(b / BLOCK_S) + 3] = True
    own = (jump & ~near_away[:, None, None]).sum(axis=0)
    candidates = still & (own >= 1) & (own <= MAX_CHANGES)
    apart = int(APART_S * rate)
    sides = []
    for group in _components(candidates):
        if len(group) < 3:
            continue
        ys, xs = zip(*group)
        # the whole digit: a cell more around what changed (a "1" and an "8" do not light the same cells), banner
        # cells only (not the pitch above or below it)
        r1, r2 = max(min(ys) - 1, 0), min(max(ys) + 1, rows - 1)
        c1, c2 = max(min(xs) - 2, 0), min(max(xs) + 2, cols - 1)
        box_still = steady[r1 : r2 + 1, c1 : c2 + 1].copy()
        box_still[np.array(ys) - r1, np.array(xs) - c1] = True
        signature = cells[:, r1 : r2 + 1, c1 : c2 + 1][:, box_still]
        curve = change_curve(signature, rate)
        inside = np.zeros(T, bool)
        margin = WINDOW_S + GUARD_S + 2.0  # the banner may fade out and in
        for a, b in gaps:  # nothing counted while the banner is away...
            inside[max(0, int((a - margin) * rate)) : int((b + margin) * rate)] = True
        # its noise: the curve away from anything that could be a change
        busy = (
            np.convolve((curve >= CHANGE_MIN).astype(float), np.ones(2 * int((WINDOW_S + GUARD_S) * rate) + 1), "same")
            > 0
        )
        edge = int((WINDOW_S + GUARD_S) * rate)  # the curve is not measured this close to the ends
        measured = np.zeros(T, bool)
        measured[edge : T - edge] = True
        quiet = curve[measured & ~inside & ~busy]
        if len(quiet) < 0.2 * T:  # changing all the time: not a digit
            continue
        threshold = max(CHANGE_MIN, NOISE_TIMES * float(np.percentile(quiet, 99)))
        found = [t for t in peaks(np.where(inside, 0, curve), threshold, apart)]
        strength = [float(curve[t]) for t in found]
        for a, b in gaps:  # ...but what it showed before and after is compared
            lo, hi = int(a * rate), int(b * rate)
            if lo - int(WINDOW_S * rate) < 0 or hi + int(WINDOW_S * rate) > T:
                continue
            before = np.median(signature[lo - int(WINDOW_S * rate) : lo], axis=0)
            after = np.median(signature[hi : hi + int(WINDOW_S * rate)], axis=0)
            gap_change = float(np.sqrt(np.mean((before - after) ** 2)))
            if gap_change >= threshold:
                found.append(hi)
                strength.append(gap_change)
        if not found or len(found) > MAX_CHANGES:
            continue
        order = np.argsort(found)
        changes = [found[i] / rate for i in order]
        if periodic(changes):  # the clock's minutes (every 60 s), not a score
            continue
        sides.append(
            Side(
                (int(c1 * CELL), int(r1 * CELL), int((c2 + 1) * CELL), int((r2 + 1) * CELL)),
                [float(t) for t in changes],
                [float(strength[i]) for i in order],
            )
        )
    clock_px = (
        None
        if clock_cells is None
        else (clock_cells[0] * CELL, clock_cells[1] * CELL, (clock_cells[2] + 1) * CELL, (clock_cells[3] + 1) * CELL)
    )
    return _pick(sides, clock_px), [(float(a), float(b)) for a, b in gaps]


def periodic(changes: list[float]) -> bool:
    """Changes at a steady pace (most gaps within 10 % of their median): a clock's digit, not goals."""
    if len(changes) < 6:
        return False
    gaps = np.diff(changes)
    median = float(np.median(gaps))
    return float(np.mean(np.abs(gaps - median) <= 0.1 * median)) >= 0.7


def _pick(sides: list[Side], clock_box: tuple[int, int, int, int] | None = None) -> list[Side]:
    """The two sides of the score among the groups found. A group whose changes all come with another group's
    (the tens digit appearing at 10, a second stroke of a digit) joins it; a group right beside the clock is one
    of its digits (the tens of minutes, the hours). Then the two sides of the score sit about as far from the
    clock on either side; without such a pair, the two groups that change most."""
    sides = sorted(sides, key=lambda s: -len(s.changes))
    kept = []
    for s in sides:
        host = next((k for k in kept if all(min(abs(t - u) for u in k.changes) <= 3.0 for t in s.changes)), None)
        if host is not None:
            x1, y1, x2, y2 = host.box
            host.box = (min(x1, s.box[0]), min(y1, s.box[1]), max(x2, s.box[2]), max(y2, s.box[3]))
            continue
        kept.append(s)
    if clock_box is None:
        return sorted(kept[:2], key=lambda s: s.box[0])
    x1, y1, x2, y2 = clock_box
    width, centre = x2 - x1, (x1 + x2) / 2
    beside = [
        s
        for s in kept
        if s.box[2] > x1 - width / 2
        and s.box[0] < x2 + width / 2
        and s.box[3] > y1 - (y2 - y1)
        and s.box[1] < y2 + (y2 - y1)
    ]
    kept = [s for s in kept if s not in beside]
    middle = [(s, (s.box[0] + s.box[2]) / 2 - centre) for s in kept]
    pairs = [
        (a, b) for a, da in middle if da < 0 for b, db in middle if db > 0 and abs(-da - db) <= 0.25 * max(-da, db)
    ]
    if pairs:
        a, b = max(pairs, key=lambda p: len(p[0].changes) + len(p[1].changes))
        return [a, b]
    return sorted(kept[:2], key=lambda s: s.box[0])


def read(video: Path, log=None) -> Scoreboard:
    """The score banner of a video: its clock first (where the banner is), then the digits around it."""
    import cv2

    from .sync import find_clock

    capture = cv2.VideoCapture(str(video))
    frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS) or 25.0
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    length = frames / fps if frames > 0 else 0.0
    clock, looked = None, set()
    for start in (60.0, 0.0, 300.0, length / 2, length / 4):  # past a possible advert first
        # ...not again over what an earlier look saw (a quarter of a 4-minute video: 62 s, after 60 s)
        if not (start == 0 or start + 30 < length) or any(abs(start - s) < PROBE_S for s in looked):
            continue
        looked.add(start)
        # a short look first: most videos have no clock, and every second of them is decoded to know it
        if find_clock(video, start, min(PROBE_S, length - start) if length else PROBE_S) is None:
            continue
        # 90 s: the minutes digit changes in it, and joins the clock's box (left out of the score)
        clock = find_clock(video, start, min(90.0, max(30.0, length - start)))
        if clock is not None:
            break
    if clock is None:
        if log:
            log("no clock on the video: no score banner looked for")
        return Scoreboard([], None, [], length)
    top, bottom = band_rows(clock.box, height)
    if log:
        log(f"clock at {clock.box}: looking at the rows {top}-{bottom} for the score")
    cells, _ = read_band(video, top, bottom, log=log)
    x1, y1, x2, y2 = clock.box
    clock_cells = (x1 // CELL, (y1 - top) // CELL, (x2 - 1) // CELL, (y2 - 1 - top) // CELL)
    sides, gaps = find_sides(cells, clock_cells)
    sides = [Side((s.box[0], s.box[1] + top, s.box[2], s.box[3] + top), s.changes, s.strength) for s in sides]
    return Scoreboard(sides, tuple(int(v) for v in clock.box), gaps, len(cells) / RATE)


def write(path: Path, board: Scoreboard, video: Path | None = None, camera: str | None = None) -> Path:
    part = path.with_name(path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(board.to_json(video, camera), indent=1) + "\n", encoding="utf-8")
    part.replace(path)
    return path


def load(path: Path, offset_s: float = 0.0) -> dict | None:
    """scoreboard.json with its times in match time (the camera's offset added); None when absent or no score."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not data.get("found"):
        return None
    for s in data["sides"]:
        s["changes"] = [t + offset_s for t in s["changes"]]
    data["gaps"] = [[a + offset_s, b + offset_s] for a, b in data["gaps"]]
    return data
