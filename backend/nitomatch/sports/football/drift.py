"""Step `drift`: how the camera turned since the frame it was calibrated on, all along the video.

A "fixed" camera is clamped to a post or hangs behind a net. A ball in that net, a hand on the post, and it turns
a little: one degree is 20 pixels, and 20 pixels are 6 metres for a player standing 20 m from a camera 2.5 m high.
On the 23 Nov match the camera turned five times between the 31st and the 44th minute, 1.8 degrees in all: for
the last 23 minutes every player of the far half was placed 5 to 15 m too far, most of them behind the goal line.

A camera that turns without changing place sends every viewing direction to another one, by one rotation whatever
is in the picture. So, every few seconds:
- the corners of the calibration frame (spread over the whole picture: walls, boards, lines, posts) are looked for
  in the frame of that moment (optical flow, checked both ways);
- the rotation that sends their directions (through the lens model) onto the new ones is fitted, leaving out
  what does not follow (players, the score banner, which is drawn on the picture and never moves);
- where the rotation changes from one look to the next, more looks are taken in between, down to a tenth of a
  second: the camera settled somewhere else (it "turned"), or it only swung for a second or two and came back (a
  "shake": on that match, each time a shot ended in the net the camera hangs behind, up to 30 pixels).
Then a pixel seen at any time is sent back to where the calibration frame would show it (`Drift.still`), and
everything that places people or the ball on the pitch works as if the camera had never moved.

    football drift runs/match/cam1/tracks.csv --match data/matches/match/match.yaml --camera cam1

Written next to tracks.csv (drift.json). The steps that follow read it by themselves (`follow`).
"""
import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .lens import CameraModel, turned

FORMAT = "nitofoot.drift"
FILE = "drift.json"
EVERY_S = 5.0        # one look at the video every this many seconds...
FINE_S = 0.1         # ...and where the camera turned between two looks, down to this
JUMP_DEG = 0.03      # turned between two looks: by more than this (half a pixel)
CELLS = (8, 12)      # corners are taken in each cell of this grid (rows, columns), so that they cover the picture
PER_CELL = 12        # ...this many per cell at most
BACK_PX = 1.0        # a corner followed there and back must come home this close
MIN_KEPT = 40        # a look counts when this many corners agree on one rotation...
MAX_LEFT_PX = 2.0    # ...to this many pixels (median)
MOVED_PX = 1.0       # below this the camera "did not move" (what is said to the owner; the numbers are kept)
TURN_PX = 2.0        # the camera "turned": after it moved, the picture stays this far from where it was
SHAKE_PX = 3.0       # a shake worth telling: the picture swinging by this much, and coming back


def rotation_between(a: np.ndarray, b: np.ndarray, rounds: int = 5, floor: float = 2e-4) -> tuple[np.ndarray, np.ndarray]:
    """The rotation R with b ~ a @ R.T (rows: unit vectors seen before and after), and the rows that agree with it.
    Robust: at each round the rows further off than three times the median (`floor` radians at least) are left
    out: players walked away with their corners, the rest of the picture did not."""
    keep = np.ones(len(a), bool)
    matrix = np.eye(3)
    for _ in range(rounds):
        if keep.sum() < 3:
            break
        u, _, vt = np.linalg.svd(b[keep].T @ a[keep])
        matrix = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
        off = np.linalg.norm(a @ matrix.T - b, axis=1)
        keep = off <= max(3 * float(np.median(off[keep])), floor)
    return matrix, keep


def rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """3x3 rotation -> rotation vector (radians): the inverse of lens.rodrigues, for the small turns of a camera."""
    angle = float(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1.0, 1.0)))
    axis = np.array([matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]])
    norm = float(np.linalg.norm(axis))
    return np.zeros(3) if norm < 1e-12 else axis / norm * angle


@dataclass
class Drift:
    """How a camera turned since its calibration frame: at each of `times` (seconds of the video, increasing), the
    rotation vector (radians, camera frame) that sends what the calibration frame saw onto what is seen then."""
    times: np.ndarray
    turns: np.ndarray
    at_s: float = 5.0
    camera: str | None = None
    kept: list = field(default_factory=list)       # per look: corners that agree
    left_px: list = field(default_factory=list)    # per look: how far they are from the rotation (median, pixels)
    every_s: float = EVERY_S                       # the looks are this far apart, closer where the camera moved

    def turn(self, times) -> np.ndarray:
        """The rotation vector at each of `times` (N, 3): between two looks, in a straight line."""
        times = np.asarray(times, float).ravel()
        if not len(self.times):
            return np.zeros((len(times), 3))
        return np.stack([np.interp(times, self.times, self.turns[:, k]) for k in range(3)], axis=1)

    def _send(self, model: CameraModel, times, pixels, back: bool) -> np.ndarray:
        pixels = np.asarray(pixels, float)
        points = pixels.reshape(-1, 2)
        times = np.asarray(times, float).ravel()
        each = np.repeat(times, points.shape[0] // max(len(times), 1)) if len(times) else times
        if len(each) != len(points):
            raise ValueError("one time per pixel (or per box)")
        turns = self.turn(each)
        out = model.to_pixels(turned(model.rays(points), -turns if back else turns))
        return out.reshape(pixels.shape)

    def still(self, model: CameraModel, times, pixels) -> np.ndarray:
        """Pixels (N, 2), or boxes (N, 4), seen at `times` (N,) -> where the calibration frame would show them."""
        return self._send(model, times, pixels, back=True)

    def moved(self, model: CameraModel, times, pixels) -> np.ndarray:
        """The other way: pixels of the calibration frame -> where they are seen at `times`."""
        return self._send(model, times, pixels, back=False)

    def shift_px(self, model: CameraModel, times) -> np.ndarray:
        """How far the middle of the picture moved since the calibration frame, in pixels, at each of `times`."""
        times = np.asarray(times, float).ravel()
        centre = np.tile(model.centre, (len(times), 1))
        return np.linalg.norm(self.moved(model, times, centre) - centre, axis=1)

    def episodes(self, model: CameraModel) -> list[dict]:
        """The moments the camera moved: each run of looks closer than `every_s` (more looks were taken there
        because the rotation changed). For each: when the picture starts moving (`t`) and the calm look after it
        (`until`), how far the middle of the picture is after it from where it was before (`px`: 0 for a shake,
        the camera came back), how far it swung meanwhile (`swing_px`), and the turn that stayed (`deg`)."""
        out = []
        if len(self.times) < 2:
            return out
        centre = np.tile(model.centre, (len(self.times), 1))
        there = self.moved(model, self.times, centre)
        close = np.diff(self.times) < 0.9 * self.every_s
        k = 0
        while k < len(close):
            if not close[k]:
                k += 1
                continue
            end = k
            while end + 1 < len(close) and close[end + 1]:
                end += 1
            a, b = max(k - 1, 0), min(end + 2, len(self.times) - 1)   # the calm looks before and after
            away = np.linalg.norm(there[a:b + 1] - there[a], axis=1)
            swing = away.max()
            first = a + int(np.argmax(away >= MOVED_PX)) if (away >= MOVED_PX).any() else k
            out.append({"t": round(float(self.times[first]), 2), "until": round(float(self.times[end + 1]), 2),
                        "px": round(float(np.linalg.norm(there[b] - there[a])), 1),
                        "swing_px": round(float(swing), 1),
                        "deg": round(float(np.degrees(np.linalg.norm(self.turns[b] - self.turns[a]))), 2)})
            k = end + 1
        return out

    def summary(self, model: CameraModel) -> dict:
        """What to tell the owner: how far the camera is from its calibration at most between two shakes and at the
        end (pixels in the middle of the picture, degrees), when it turned for good and when it only shook."""
        if not len(self.times):
            return {"max_px": 0.0, "max_deg": 0.0, "end_px": 0.0, "moved": False, "turns": [], "shakes": []}
        shift = self.shift_px(model, self.times)
        angle = np.degrees(np.linalg.norm(self.turns, axis=1))
        calm = np.ones(len(self.times), bool)   # the looks outside the shakes
        found = self.episodes(model)
        for e in found:
            calm &= ~((self.times >= e["t"]) & (self.times < e["until"]))
        calm = calm if calm.any() else ~calm
        return {"max_px": round(float(shift[calm].max()), 1), "max_deg": round(float(angle[calm].max()), 2),
                "end_px": round(float(shift[-1]), 1), "moved": bool(shift[calm].max() >= MOVED_PX),
                "turns": [e for e in found if e["px"] >= TURN_PX],
                "shakes": [e for e in found if e["px"] < TURN_PX and e["swing_px"] >= SHAKE_PX]}

    def save(self, path: Path, model: CameraModel | None = None, note: str | None = None) -> Path:
        rows = []
        for k, (t, turn) in enumerate(zip(self.times, np.degrees(self.turns))):
            row = [round(float(t), 2), *(round(float(v), 4) for v in turn)]
            if k < len(self.kept):
                row += [int(self.kept[k]), round(float(self.left_px[k]), 2)]
            rows.append(row)
        document = {"format": FORMAT, "version": 1, "camera": self.camera, "at_s": self.at_s, "every_s": self.every_s,
                    "columns": ["time_s", "turn_x_deg", "turn_y_deg", "turn_z_deg", "corners", "left_px"],
                    "summary": self.summary(model) if model is not None else None, "note": note, "rows": rows}
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")
        part.replace(path)
        return path

    @staticmethod
    def load(path: Path) -> "Drift":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: not a drift file")
        rows = np.array([r[:4] for r in data.get("rows") or []], float).reshape(-1, 4)
        more = [r for r in data.get("rows") or [] if len(r) >= 6]
        return Drift(rows[:, 0], np.radians(rows[:, 1:4]), float(data.get("at_s") or 0.0), data.get("camera"),
                     [r[4] for r in more], [r[5] for r in more], float(data.get("every_s") or EVERY_S))


def corners(grey: np.ndarray, cells: tuple[int, int] = CELLS, per_cell: int = PER_CELL) -> np.ndarray:
    """Corners to follow (N, 2), a few in each cell of a grid: all over the picture, not only where it is busiest
    (a rotation is only known well from points far apart)."""
    import cv2
    height, width = grey.shape
    out = []
    for i in range(cells[0]):
        for j in range(cells[1]):
            y0, y1 = i * height // cells[0], (i + 1) * height // cells[0]
            x0, x1 = j * width // cells[1], (j + 1) * width // cells[1]
            found = cv2.goodFeaturesToTrack(grey[y0:y1, x0:x1], per_cell, 0.02, 10)
            if found is not None:
                out.append(found.reshape(-1, 2) + [x0, y0])
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 2), np.float32)


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class _Reader:
    """Frames of a video in grey, by time; reads on when the next one is near, seeks otherwise."""

    def __init__(self, video: Path):
        import cv2
        self.cv2 = cv2
        self.capture = cv2.VideoCapture(str(video))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or 25.0
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.at = 0

    def grey(self, seconds: float):
        index = int(round(seconds * self.fps))
        if index < self.at or index - self.at > 2 * self.fps:
            self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, index)
            self.at = index
        while self.at < index and self.capture.grab():
            self.at += 1
        ok, image = self.capture.read()
        self.at += 1
        return self.cv2.cvtColor(image, self.cv2.COLOR_BGR2GRAY) if ok else None

    def close(self):
        self.capture.release()


def measure(video: Path, model: CameraModel, at_s: float = 5.0, every_s: float = EVERY_S, camera: str | None = None,
            log=None) -> Drift:
    """Looks at the video every `every_s` seconds (closer where the camera turns) and returns how it turned since
    the frame at `at_s`, the one the calibration was clicked on. Looks where too few corners agree (the picture
    hidden, a blur) are left out: the turn there is taken from the looks around."""
    import cv2
    reader = _Reader(Path(video))
    try:
        length = reader.total / reader.fps
        scale = (reader.capture.get(cv2.CAP_PROP_FRAME_WIDTH) or model.width) / model.width
        first = reader.grey(min(at_s, max(length - 1.0, 0.0)))
        if first is None:
            raise ValueError(f"could not read {video} at {at_s:g} s")
        points = corners(first)
        if len(points) < MIN_KEPT:
            raise ValueError(f"{video}: too few corners to follow in the calibration frame ({len(points)})")
        before = _unit(model.rays(points / scale))
        flow = dict(winSize=(31, 31), maxLevel=4,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        nowhere = np.zeros(3)

        def look(seconds: float, starts: list):
            """The turn at that second, or None. The corners are searched from where each of `starts` (turns found
            near that second) puts them, then from where the calibration frame has them: the first that works."""
            grey = reader.grey(seconds)
            if grey is None:
                return None
            for start in [*starts, nowhere]:
                guess = model.to_pixels(turned(before, np.tile(start, (len(before), 1)))) * scale
                guess = np.where(np.isfinite(guess), guess, points).astype(np.float32)
                there, ok, _ = cv2.calcOpticalFlowPyrLK(first, grey, points, guess.copy(),
                                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow)
                home, ok2, _ = cv2.calcOpticalFlowPyrLK(grey, first, there, points.copy(),
                                                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow)
                good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(home - points, axis=1) < BACK_PX)
                if good.sum() < MIN_KEPT:
                    continue
                matrix, keep = rotation_between(before[good], _unit(model.rays(there[good] / scale)))
                if keep.sum() < MIN_KEPT:
                    continue
                sent = model.to_pixels(before[good][keep] @ matrix.T) * scale
                left = float(np.median(np.linalg.norm(sent - there[good][keep], axis=1)))
                if left <= MAX_LEFT_PX * scale:
                    return rotation_vector(matrix), int(keep.sum()), left / scale
            return None

        found = {}
        times = np.arange(0.0, max(length - 0.5, 0.0), every_s)
        last = nowhere
        for n, t in enumerate(times):
            got = look(float(t), [last])
            if got is not None:
                found[float(t)] = got
                last = got[0]
            if log and n % 60 == 0:
                log(f"  frame {int(t * reader.fps)} ({t:.0f} s)")
        # where the camera turned between two looks: more looks in between, down to FINE_S
        todo = sorted(found)
        todo = list(zip(todo, todo[1:]))[::-1]
        while todo:
            a, b = todo.pop()   # in time order: the video is read forwards
            if b - a <= FINE_S * 1.5:
                continue
            if np.degrees(np.linalg.norm(found[b][0] - found[a][0])) < JUMP_DEG:
                continue
            for share in (0.5, 0.25, 0.75):   # the middle; blurred while the camera swings: a quarter, three quarters
                mid = round(round((a + share * (b - a)) / FINE_S) * FINE_S, 3)
                got = look(mid, [found[a][0], found[b][0]]) if a < mid < b and mid not in found else None
                if got is not None:
                    found[mid] = got
                    todo += [(mid, b), (a, mid)]
                    break
    finally:
        reader.close()
    order = sorted(found)
    return Drift(np.array(order), np.array([found[t][0] for t in order]).reshape(-1, 3), float(at_s), camera,
                 [found[t][1] for t in order], [found[t][2] for t in order], float(every_s))


def reference_time(calibration, calibration_path: Path | None = None) -> float:
    """The second of the video the calibration was clicked on: written in the calibration since it follows the
    camera, read from the clicks file next to older ones, 5 s (the default of `calibrate`) when nothing says."""
    if getattr(calibration, "at_s", None) is not None:
        return float(calibration.at_s)
    if calibration_path is not None and calibration.points_file:
        clicks = Path(calibration_path).with_name(calibration.points_file)
        if clicks.exists():
            import yaml
            data = yaml.safe_load(clicks.read_text(encoding="utf-8")) or {}
            if data.get("at_s") is not None:
                return float(data["at_s"])
    return 5.0


def follow(calibration, folder: Path):
    """The calibration of a camera, following the camera if `folder` (where its tracks.csv is) has a drift.json:
    `calibration.still` then sends pixels back to the calibration frame. Without the file, the calibration as it
    is (a camera that did not move, an analysis made before this step existed)."""
    path = Path(folder) / FILE
    if not path.exists():
        return calibration
    try:
        found = Drift.load(path)
    except (ValueError, OSError, KeyError, IndexError):
        return calibration
    return replace(calibration, drift=found) if len(found.times) else calibration


def run(video: Path, calibration, output: Path, calibration_path: Path | None = None, every_s: float = EVERY_S,
        log=None) -> dict:
    """Measures the drift of one camera and writes drift.json. A video it cannot be measured on (nothing to
    follow in the picture, unreadable) gives a file without looks and a `note`: the steps that follow then use the
    calibration as it is, as before this step existed."""
    at_s = reference_time(calibration, calibration_path)
    note = None
    try:
        found = measure(Path(video), calibration.model, at_s, every_s, calibration.camera, log=log)
    except ValueError as error:
        found, note = Drift(np.zeros(0), np.zeros((0, 3)), float(at_s), calibration.camera, every_s=every_s), str(error)
    found.save(Path(output), calibration.model, note)
    return {"path": Path(output), "drift": found, "at_s": at_s, "note": note, **found.summary(calibration.model)}
