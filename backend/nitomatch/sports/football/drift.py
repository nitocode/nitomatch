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

A camera that follows play (someone turns and zooms it, or it does so by itself: the usual way to film a full-size
pitch) is another matter: it turns by a hundred degrees and nothing of the calibration frame stays in the picture.
It still turns around one place, so what it sees at any moment is the picture of any other moment redrawn by one
map (a homography), zoom included. `measure_following` finds that map for every frame: from the frame before
(corners followed by optical flow), then against a keyframe, a frame kept each time the picture shows something
new, so that the errors of thousands of small steps do not add up. `Drift.maps` holds them; with the calibration
(fitted on marks clicked on any frames, calibrate.py) every pixel of every frame goes to its place on the pitch.
Behind a lens that bends the picture, these maps are made the movement of one camera (settle.py): they then go
between the pictures without the bend (`Drift.bend`, `Drift.straight`).
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .lens import CameraModel, distort, turned, undistort

FORMAT = "nitofoot.drift"
FILE = "drift.json"
MEASURED = "drift.measured.json"  # the movement as measured, kept next to the one made of it (settle.py)
# the movement of a camera that follows play measured while the graphics card detected the players (`detect
# --movement`): the step `drift` takes it rather than measure it again (it took as long as the detection on a 4K clip)
AHEAD = "drift.ahead.json"
EVERY_S = 5.0  # one look at the video every this many seconds...
FINE_S = 0.1  # ...and where the camera turned between two looks, down to this
JUMP_DEG = 0.03  # turned between two looks: by more than this (half a pixel)
CELLS = (8, 12)  # corners are taken in each cell of this grid (rows, columns), so that they cover the picture
PER_CELL = 12  # ...this many per cell at most
BACK_PX = 1.0  # a corner followed there and back must come home this close
MIN_KEPT = 40  # a look counts when this many corners agree on one rotation...
MAX_LEFT_PX = 2.0  # ...to this many pixels (median)
MOVED_PX = 1.0  # below this the camera "did not move" (what is said to the owner; the numbers are kept)
TURN_PX = 2.0  # the camera "turned": after it moved, the picture stays this far from where it was
SHAKE_PX = 3.0  # a shake worth telling: the picture swinging by this much, and coming back
# a camera that follows play
# measured on pictures this much smaller (twice as fast; corners stay sharp enough). Not smaller: a 4K video
# measured 960 pixels wide moved by up to 900 px from what it measured 1920 wide, and its marks were not found
FOLLOW_SCALE = 0.5
FOLLOW_CELLS, FOLLOW_PER_CELL = (6, 10), 10  # corners per frame, as CELLS and PER_CELL
FOLLOW_LEFT_PX = 1.0  # a frame agrees with its keyframe when the corners are left this close (median, small picture)
KEY_SHARE = 0.5  # a frame becomes a keyframe when the keyframe that shows the most of it shows less than this
FOLLOWS_MOVE = 0.03  # the camera "follows play": the picture moves by more than this share of its width in a second...
FOLLOWS_SHARE = 0.25  # ...in this share of the looks


def rotation_between(
    a: np.ndarray, b: np.ndarray, rounds: int = 5, floor: float = 2e-4
) -> tuple[np.ndarray, np.ndarray]:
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
    kept: list = field(default_factory=list)  # per look: corners that agree
    left_px: list = field(default_factory=list)  # per look: how far they are from the rotation (median, pixels)
    every_s: float = EVERY_S  # the looks are this far apart, closer where the camera moved
    # a camera that follows play: at each of `times` (every frame), the 3x3 map that sends the picture of that
    # moment onto the calibration's picture (`turns` is then not used)
    maps: np.ndarray | None = None
    size: tuple | None = None  # ...the size of the picture the maps were measured on
    keyframes: int = 0  # ...and how many keyframes it took
    # ...behind a lens that bends the picture (settle.py): the lens's k1 (lens.undistort, the picture's half
    # diagonal as unit); the maps then go between the pictures without the bend ("straightened")
    bend: float = 0.0

    @property
    def follows(self) -> bool:
        return self.maps is not None

    def map_at(self, times) -> np.ndarray:
        """The map at each of `times` (N, 3, 3): between two frames, in a straight line (they are nearly the same)."""
        times = np.asarray(times, float).ravel()
        if len(self.times) < 2:
            return np.tile(self.maps[:1] if len(self.times) else np.eye(3)[None], (len(times), 1, 1))
        at = np.clip(np.searchsorted(self.times, times), 1, len(self.times) - 1)
        before, after = self.times[at - 1], self.times[at]
        share = np.clip((times - before) / np.maximum(after - before, 1e-9), 0.0, 1.0)[:, None, None]
        return (1 - share) * self.maps[at - 1] + share * self.maps[at]

    def straight(self, pixels) -> np.ndarray:
        """Pixels of a frame (N, 2) -> where the same frame without the lens's bend shows them: what the maps
        take. The same pixels for a lens that does not bend."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        if not self.bend:
            return pixels
        middle, half = np.array(self.size, float) / 2, float(np.hypot(*self.size) / 2)
        return undistort((pixels - middle) / half, self.bend, 0.0)[0] * half + middle

    def bent(self, pixels) -> np.ndarray:
        """The other way: pixels of a straightened frame -> where the frame shows them."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        if not self.bend:
            return pixels
        middle, half = np.array(self.size, float) / 2, float(np.hypot(*self.size) / 2)
        return distort((pixels - middle) / half, self.bend, 0.0) * half + middle

    def through(self, onto: np.ndarray) -> "Drift":
        """The same camera, its maps leading to another picture: `onto` sends the picture they led to onto it
        (the picture of the calibration, which is not a frame of the video: see calibrate.level)."""
        return replace(self, maps=normalised(np.asarray(onto, float) @ self.maps, self.size))

    def _through(self, each: np.ndarray, pixels: np.ndarray, back: bool) -> np.ndarray:
        maps = self.map_at(each)
        if not back:
            return self.bent(apply(np.linalg.inv(maps), pixels.reshape(-1, 2))).reshape(pixels.shape)
        if pixels.ndim == 2 and pixels.shape[1] == 4:
            # a box holds someone standing: their feet and their head each go to their place, and the box is drawn
            # again around them, upright (the calibration's picture is level: what stands is upright in it). The
            # two corners of the box sent one by one would lean with the picture, and the feet with them
            maps = maps[::2]
            middle = (pixels[:, 0] + pixels[:, 2]) / 2
            feet = apply(maps, self.straight(np.c_[middle, pixels[:, 3]]))
            head = apply(maps, self.straight(np.c_[middle, pixels[:, 1]]))
            left, right = self.straight(pixels[:, [0, 3]]), self.straight(pixels[:, [2, 3]])
            wide = np.linalg.norm(apply(maps, right) - apply(maps, left), axis=1)
            tall = np.linalg.norm(feet - head, axis=1)
            return np.c_[feet[:, 0] - wide / 2, feet[:, 1] - tall, feet[:, 0] + wide / 2, feet[:, 1]]
        return apply(maps, self.straight(pixels.reshape(-1, 2))).reshape(pixels.shape)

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
        if self.maps is not None:
            return self._through(each, pixels, back)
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
        if len(self.times) < 2 or self.maps is not None:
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
            a, b = max(k - 1, 0), min(end + 2, len(self.times) - 1)  # the calm looks before and after
            away = np.linalg.norm(there[a : b + 1] - there[a], axis=1)
            swing = away.max()
            first = a + int(np.argmax(away >= MOVED_PX)) if (away >= MOVED_PX).any() else k
            out.append(
                {
                    "t": round(float(self.times[first]), 2),
                    "until": round(float(self.times[end + 1]), 2),
                    "px": round(float(np.linalg.norm(there[b] - there[a])), 1),
                    "swing_px": round(float(swing), 1),
                    "deg": round(float(np.degrees(np.linalg.norm(self.turns[b] - self.turns[a]))), 2),
                }
            )
            k = end + 1
        return out

    def summary(self, model: CameraModel) -> dict:
        """What to tell the owner: how far the camera is from its calibration at most between two shakes and at the
        end (pixels in the middle of the picture, degrees), when it turned for good and when it only shook."""
        if not len(self.times):
            return {"max_px": 0.0, "max_deg": 0.0, "end_px": 0.0, "moved": False, "turns": [], "shakes": []}
        if self.maps is not None:  # it follows play: how far it looks from where the calibration's picture looks
            there = self.still(model, self.times, np.tile(model.centre, (len(self.times), 1)))
            rays = model.rays(there)
            angle = np.degrees(np.arccos(np.clip(rays[:, 2] / np.linalg.norm(rays, axis=1), -1.0, 1.0)))
            away = np.linalg.norm(there - model.centre, axis=1)
            return {
                "max_px": round(float(np.nanmax(away)), 1),
                "max_deg": round(float(np.nanmax(angle)), 1),
                "end_px": round(float(away[-1]), 1),
                "moved": True,
                "follows": True,
                "keyframes": int(self.keyframes),
                "turns": [],
                "shakes": [],
            }
        shift = self.shift_px(model, self.times)
        angle = np.degrees(np.linalg.norm(self.turns, axis=1))
        calm = np.ones(len(self.times), bool)  # the looks outside the shakes
        found = self.episodes(model)
        for e in found:
            calm &= ~((self.times >= e["t"]) & (self.times < e["until"]))
        calm = calm if calm.any() else ~calm
        return {
            "max_px": round(float(shift[calm].max()), 1),
            "max_deg": round(float(angle[calm].max()), 2),
            "end_px": round(float(shift[-1]), 1),
            "moved": bool(shift[calm].max() >= MOVED_PX),
            "turns": [e for e in found if e["px"] >= TURN_PX],
            "shakes": [e for e in found if e["px"] < TURN_PX and e["swing_px"] >= SHAKE_PX],
        }

    def save(self, path: Path, model: CameraModel | None = None, note: str | None = None) -> Path:
        if self.maps is not None:
            return self._save_maps(path, note)
        rows = []
        for k, (t, turn) in enumerate(zip(self.times, np.degrees(self.turns))):
            row = [round(float(t), 2), *(round(float(v), 4) for v in turn)]
            if k < len(self.kept):
                row += [int(self.kept[k]), round(float(self.left_px[k]), 2)]
            rows.append(row)
        document = {
            "format": FORMAT,
            "version": 1,
            "camera": self.camera,
            "at_s": self.at_s,
            "every_s": self.every_s,
            "columns": ["time_s", "turn_x_deg", "turn_y_deg", "turn_z_deg", "corners", "left_px"],
            "summary": self.summary(model) if model is not None else None,
            "note": note,
            "rows": rows,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8")
        part.replace(path)
        return path

    def _save_maps(self, path: Path, note: str | None = None) -> Path:
        missing = [0] * len(self.times)  # a movement not measured on a video (made, or a test's): no corners counted
        rows = [
            [round(float(t), 4), *(float(f"{v:.9g}") for v in m.ravel()), int(k), round(float(left), 2)]
            for t, m, k, left in zip(self.times, self.maps, [*self.kept, *missing], [*self.left_px, *missing])
        ]
        document = {
            "format": FORMAT,
            "version": 2,
            "camera": self.camera,
            "follows": True,
            "at_s": self.at_s,
            "every_s": self.every_s,
            "size": list(self.size or ()),
            "keyframes": int(self.keyframes),
            # the lens bends the picture: the maps go between the pictures without the bend (settle.py)
            **({"lens": {"k1": float(f"{self.bend:.6g}")}} if self.bend else {}),
            "columns": ["time_s", *(f"m{i}{j}" for i in "123" for j in "123"), "corners", "left_px"],
            # what the interface says of it; how far it turned is only known with the calibration
            "summary": {
                "moved": True,
                "follows": True,
                "keyframes": int(self.keyframes),
                "max_px": None,
                "max_deg": None,
                "end_px": None,
                "turns": [],
                "shakes": [],
            },
            "note": note,
            "rows": rows,
        }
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
        if data.get("follows"):
            rows = np.array(data.get("rows") or [], float).reshape(-1, 12)
            return Drift(
                rows[:, 0],
                np.zeros((len(rows), 3)),
                float(data.get("at_s") or 0.0),
                data.get("camera"),
                rows[:, 10].astype(int).tolist(),
                rows[:, 11].tolist(),
                float(data.get("every_s") or EVERY_S),
                maps=rows[:, 1:10].reshape(-1, 3, 3),
                size=tuple(data.get("size") or ()) or None,
                keyframes=int(data.get("keyframes") or 0),
                bend=float((data.get("lens") or {}).get("k1") or 0.0),
            )
        rows = np.array([r[:4] for r in data.get("rows") or []], float).reshape(-1, 4)
        more = [r for r in data.get("rows") or [] if len(r) >= 6]
        return Drift(
            rows[:, 0],
            np.radians(rows[:, 1:4]),
            float(data.get("at_s") or 0.0),
            data.get("camera"),
            [r[4] for r in more],
            [r[5] for r in more],
            float(data.get("every_s") or EVERY_S),
        )


def apply(maps: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points (N, 2) sent through the 3x3 map of the same row (N, 3, 3), or through one map for all. NaN for what
    the map sends behind the picture."""
    points = np.asarray(points, float).reshape(-1, 2)
    maps = np.asarray(maps, float)
    sent = np.einsum("ij,nj->ni" if maps.ndim == 2 else "nij,nj->ni", maps, np.c_[points, np.ones(len(points))])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = sent[:, :2] / sent[:, 2:3]
    out[~(sent[:, 2] > 0)] = np.nan
    return out


def normalised(maps: np.ndarray, size: tuple | None = None) -> np.ndarray:
    """The same maps (N, 3, 3), each written with a size of 1 and the right way round: a map means the same times
    any number, and two frames in a row then have nearly the same nine numbers. The right way round (a positive
    determinant): what the map sends in front of the picture it leads to gets a positive third number, what it
    sends behind it (more than a quarter turn away) a negative one."""
    maps = np.asarray(maps, float).reshape(-1, 3, 3)
    way = np.sign(np.linalg.det(maps))
    return maps / (np.linalg.norm(maps, axis=(1, 2)) * np.where(way == 0, 1.0, way))[:, None, None]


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


def measure(
    video: Path, model: CameraModel, at_s: float = 5.0, every_s: float = EVERY_S, camera: str | None = None, log=None
) -> Drift:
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
        flow = dict(winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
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
                there, ok, _ = cv2.calcOpticalFlowPyrLK(
                    first, grey, points, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow
                )
                home, ok2, _ = cv2.calcOpticalFlowPyrLK(
                    grey, first, there, points.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **flow
                )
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
            a, b = todo.pop()  # in time order: the video is read forwards
            if b - a <= FINE_S * 1.5:
                continue
            if np.degrees(np.linalg.norm(found[b][0] - found[a][0])) < JUMP_DEG:
                continue
            for share in (0.5, 0.25, 0.75):  # the middle; blurred while the camera swings: a quarter, three quarters
                mid = round(round((a + share * (b - a)) / FINE_S) * FINE_S, 3)
                got = look(mid, [found[a][0], found[b][0]]) if a < mid < b and mid not in found else None
                if got is not None:
                    found[mid] = got
                    todo += [(mid, b), (a, mid)]
                    break
    finally:
        reader.close()
    order = sorted(found)
    return Drift(
        np.array(order),
        np.array([found[t][0] for t in order]).reshape(-1, 3),
        float(at_s),
        camera,
        [found[t][1] for t in order],
        [found[t][2] for t in order],
        float(every_s),
    )


def _agree(first, second, points: np.ndarray, flow: dict):
    """The map that sends the corners `points` of one picture onto the other, how many of them agree with it and
    how far they are left from it (median, pixels); None when too few do. What moves (players) does not agree."""
    import cv2

    if len(points) < MIN_KEPT:
        return None
    there, ok, _ = cv2.calcOpticalFlowPyrLK(first, second, points, None, **flow)
    home, ok2, _ = cv2.calcOpticalFlowPyrLK(second, first, there, None, **flow)
    good = (ok.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(home - points, axis=1) < BACK_PX)
    if good.sum() < MIN_KEPT:
        return None
    found, kept = cv2.findHomography(points[good], there[good], cv2.RANSAC, 1.5)
    if found is None or kept.sum() < MIN_KEPT:
        return None
    kept = kept.ravel().astype(bool)
    sent = cv2.perspectiveTransform(points[good][kept].reshape(-1, 1, 2), found).reshape(-1, 2)
    return found, int(kept.sum()), float(np.median(np.linalg.norm(sent - there[good][kept], axis=1)))


def _shown(to_key: np.ndarray, shape: tuple) -> tuple[float, float]:
    """How much of a frame a keyframe shows (the share of a grid of its points), and how many times bigger things
    are in the keyframe, `to_key` sending the frame onto the keyframe."""
    height, width = shape
    gx, gy = np.meshgrid(np.linspace(0.1, 0.9, 6) * width, np.linspace(0.1, 0.9, 4) * height)
    there = apply(to_key, np.c_[gx.ravel(), gy.ravel()])
    with np.errstate(invalid="ignore"):
        inside = (there[:, 0] >= 0) & (there[:, 0] < width) & (there[:, 1] >= 0) & (there[:, 1] < height)
    middle = np.array([width / 2, height / 2])
    a, b, c = apply(to_key, [middle, middle + [8.0, 0.0], middle + [0.0, 8.0]])
    if not np.isfinite([a, b, c]).all():
        return float(inside.mean()), 0.0
    return float(inside.mean()), float(np.sqrt(abs(np.linalg.det(np.c_[b - a, c - a]))) / 8.0)


def measure_following(
    video: Path, camera: str | None = None, log=None, scale: float = FOLLOW_SCALE, on_frame=None
) -> Drift:
    """A camera that follows play: for every frame of the video, the map that sends it onto the first frame (see
    the top of this file). Returns them as a `Drift` (`maps`), in pixels of the video. `on_frame`, when given, is
    told how many frames were measured, every 250 (a worker reports it, and stops there when told to). The pictures
    are `scale` times smaller, made small and grey by `frames.py` (a 4K frame in 3 ms, 38 by way of OpenCV's BGR)."""
    import cv2

    from .frames import frames, size as video_size

    width, height, fps, _ = video_size(video)
    if not width or not height:
        raise ValueError(f"could not read {video}")
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    flow = dict(winSize=(21, 21), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    keys = []  # the keyframes: picture, its map to the first frame, and that map the other way
    maps, kept, left = [], [], []
    before, to_first, step = None, np.eye(3), np.eye(3)
    size = (width, height)
    reading = frames(video, grey=small_size)
    try:
        for _, grey in reading:
            points = corners(grey, FOLLOW_CELLS, FOLLOW_PER_CELL)
            agree, off = 0, 0.0
            if before is None:
                keys.append((grey, np.eye(3), np.eye(3)))
            else:
                # from the frame before; blurred (it turns fast), it goes on turning as it did
                found = _agree(before[0], grey, before[1], flow)
                step = found[0] if found else step
                guess = to_first @ np.linalg.inv(step)
                # then against the keyframe that shows the most of this frame, at the nearest zoom: the keyframe is
                # drawn as this frame should show it, and what is left between the two is measured
                scores = []
                for _, _, back in keys:
                    share, zoom = _shown(back @ guess, grey.shape)
                    scores.append(share * min(zoom, 1 / zoom) if zoom else 0.0)
                best = int(np.argmax(scores))
                key, key_map, back = keys[best]
                to_key = back @ guess
                drawn = cv2.warpPerspective(key, np.linalg.inv(to_key), grey.shape[::-1])
                there = apply(to_key, points)
                with np.errstate(invalid="ignore"):
                    inside = (
                        (there[:, 0] >= 4)
                        & (there[:, 0] < grey.shape[1] - 4)
                        & (there[:, 1] >= 4)
                        & (there[:, 1] < grey.shape[0] - 4)
                    )
                fine = _agree(grey, drawn, points[inside], flow)
                if fine is not None and fine[2] <= FOLLOW_LEFT_PX:
                    to_first = key_map @ to_key @ fine[0]
                    agree, off = fine[1], fine[2]
                else:
                    to_first = guess
                if scores[best] < KEY_SHARE and found is not None:  # something new in the picture, and sharp
                    keys.append((grey, to_first, np.linalg.inv(to_first)))
            maps.append(to_first)
            kept.append(agree)
            left.append(off / scale)
            before = (grey, points)
            if (len(maps) - 1) % 250 == 0:
                if log:
                    log(f"  frame {len(maps) - 1} ({(len(maps) - 1) / fps:.0f} s)")
                if on_frame:
                    on_frame(len(maps) - 1)
    finally:
        reading.close()
    if len(maps) < 2:
        raise ValueError(f"could not read {video}")
    # the maps were measured on small pictures: here in pixels of the video
    small = np.diag([small_size[0] / width, small_size[1] / height, 1.0])
    maps = normalised(np.linalg.inv(small) @ np.array(maps) @ small, size)
    return Drift(
        np.arange(len(maps)) / fps,
        np.zeros((len(maps), 3)),
        0.0,
        camera,
        kept,
        left,
        1.0 / fps,
        maps=maps,
        size=size,
        keyframes=len(keys),
    )


def follows_play(video: Path, looks: int = 16) -> bool:
    """Does this camera follow play (it turns all along), or does it stand still? A few pairs of frames a second
    apart, spread over the video: the picture of a fixed camera does not move between them."""
    import cv2

    reader = _Reader(Path(video))
    flow = dict(winSize=(31, 31), maxLevel=5, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    try:
        length = reader.total / reader.fps
        if length < 3.0:
            return False
        moved = []
        for t in np.linspace(0.05 * length, 0.95 * length - 1.0, looks):
            first, second = reader.grey(float(t)), reader.grey(float(t) + 1.0)
            if first is None or second is None:
                continue
            points = corners(first)
            if len(points) < MIN_KEPT:  # nothing to follow in that picture (hidden, plain): it tells nothing
                continue
            found = _agree(first, second, points, flow)
            if found is None:  # nothing of the picture is left a second later: it moved, and fast
                moved.append(True)
                continue
            middle = np.array([[first.shape[1] / 2, first.shape[0] / 2]])
            moved.append(bool(np.linalg.norm(apply(found[0], middle) - middle) > FOLLOWS_MOVE * first.shape[1]))
    finally:
        reader.close()
    return len(moved) >= 4 and float(np.mean(moved)) >= FOLLOWS_SHARE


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


def as_measured(folder: Path):
    """The movement of the camera of this folder as it was measured: the file kept aside when the marks search
    made it the movement of one camera (`keep_settled`), else drift.json. None when not measured, or not that of a
    camera that follows play."""
    for name in (MEASURED, FILE):
        try:
            found = Drift.load(Path(folder) / name)
        except (OSError, ValueError, KeyError, IndexError):
            continue
        if found.follows and not found.bend:
            return found
    return None


def keep_settled(folder: Path, settled: "Drift") -> Path:
    """Writes the movement made of the measured one (settle.py) as the camera's drift.json: what every step reads.
    The measured one is kept next to it (drift.measured.json), for the marks to be searched again from it."""
    path, aside = Path(folder) / FILE, Path(folder) / MEASURED
    if path.exists() and not aside.exists():
        try:
            measured = not Drift.load(path).bend
        except (OSError, ValueError, KeyError, IndexError):
            measured = False
        if measured:
            path.replace(aside)
    return settled.save(path)


def keep_measured(folder: Path) -> None:
    """The movement as measured is the camera's drift.json again: the one kept aside by `keep_settled` put back
    (marks searched again, and found this time through the movement as measured)."""
    path, aside = Path(folder) / FILE, Path(folder) / MEASURED
    if aside.exists():
        aside.replace(path)


def bend_of(path: Path) -> float:
    """The lens's bend the movement written there goes with (0: none, no file, not a movement)."""
    try:
        return float((json.loads(Path(path).read_text(encoding="utf-8")).get("lens") or {}).get("k1") or 0.0)
    except (OSError, ValueError, AttributeError, TypeError):
        return 0.0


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
    if found.follows:
        # its maps lead to the first frame; the calibration made for it says how that frame sits in its own picture
        onto = getattr(calibration, "reference", None)
        return replace(calibration, drift=found.through(np.array(onto, float))) if onto is not None else calibration
    return replace(calibration, drift=found) if len(found.times) else calibration


def _measure_into(video: str, path: str) -> None:
    _yield_to_others()
    measure_following(Path(video)).save(Path(path))


def _yield_to_others() -> None:
    """Lowers the priority of this process: it takes the processor the detection leaves (the detection, which feeds
    the graphics card, used 6 of 16 threads and was 40 % slower with this measure beside it at the same priority)."""
    import os

    try:
        if os.name == "nt":
            import ctypes

            below_normal = 0x4000  # BELOW_NORMAL_PRIORITY_CLASS; this process: the handle -1, pointer-wide
            ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), below_normal)
        else:
            os.nice(10)
    except (OSError, AttributeError):
        pass


def measure_ahead(video: Path, folder: Path):
    """Starts measuring the movement of a camera that follows play in a process of its own, to be written to
    AHEAD in `folder` (the camera's run folder), while the players are detected. Returns `wait()`, which waits for
    it and says whether it was written. Stopping the detection stops it (app.kill_tree)."""
    import multiprocessing

    target = Path(folder) / AHEAD
    target.unlink(missing_ok=True)
    process = multiprocessing.get_context("spawn").Process(
        target=_measure_into, args=(str(video), str(target)), daemon=True
    )
    process.start()

    def wait() -> bool:
        process.join()
        return process.exitcode == 0 and target.exists()

    return wait


def ahead(video: Path, folder: Path) -> "Drift | None":
    """The movement measured while the players were detected (`measure_ahead`), when it is that of this video as it
    is now, a camera that follows play; taken (the file is removed: measured again, if asked, next time)."""
    path = Path(folder) / AHEAD
    try:
        fresh = path.stat().st_mtime >= Path(video).stat().st_mtime
        found = Drift.load(path) if fresh else None
    except (OSError, ValueError, KeyError, IndexError):
        found = None
    path.unlink(missing_ok=True)
    if found is None or not found.follows or found.bend or len(found.times) < 2:
        return None
    from .frames import size

    width, height = size(Path(video))[:2]
    return found if tuple(found.size or ()) == (width, height) else None


def run(
    video: Path,
    calibration,
    output: Path,
    calibration_path: Path | None = None,
    every_s: float = EVERY_S,
    log=None,
    follows: bool | None = None,
) -> dict:
    """Measures the drift of one camera and writes drift.json. A video it cannot be measured on (nothing to
    follow in the picture, unreadable) gives a file without looks and a `note`: the steps that follow then use the
    calibration as it is, as before this step existed.
    A camera that follows play (`follows`; None: the video tells) is measured frame by frame, with or without a
    calibration: the calibration of such a camera is made after this step, from marks clicked on any frames.
    Measured again after its marks were found behind a lens that bends the picture (drift.json there with a
    lens), its movement is made again for that lens (settle.py): the calibration made then still holds."""
    if follows or (follows is None and follows_play(Path(video))):
        bend = bend_of(Path(output)) if Path(output).name == FILE else 0.0
        found = ahead(Path(video), Path(output).parent)
        if found is not None:
            if log:
                log("measured while the players were detected")
            found.camera = getattr(calibration, "camera", None)
        else:
            found = measure_following(Path(video), getattr(calibration, "camera", None), log=log)
        found.save(Path(output))
        Path(output).with_name(MEASURED).unlink(missing_ok=True)  # of an earlier measure (see `as_measured`)
        note = None
        if bend:
            from .settle import again

            made = again(Path(video), found, bend)
            if made is None:
                note = "its marks were found through a lens this measure does not tell: find them again"
            else:
                keep_settled(Path(output).parent, made)
                found = made
        return {
            "path": Path(output),
            "drift": found,
            "at_s": 0.0,
            "note": note,
            "follows": True,
            "moved": True,
            "keyframes": found.keyframes,
            "turns": [],
            "shakes": [],
        }
    if calibration is None:
        raise ValueError("this camera does not follow play: calibrate it first")
    at_s = reference_time(calibration, calibration_path)
    note = None
    try:
        found = measure(Path(video), calibration.model, at_s, every_s, calibration.camera, log=log)
    except ValueError as error:
        found, note = Drift(np.zeros(0), np.zeros((0, 3)), float(at_s), calibration.camera, every_s=every_s), str(error)
    found.save(Path(output), calibration.model, note)
    return {"path": Path(output), "drift": found, "at_s": at_s, "note": note, **found.summary(calibration.model)}
