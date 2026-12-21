"""Reads the shirt numbers (part of step `identify`).

On a full-size pitch filmed by one camera that follows play, a player leaves the picture every few seconds and
comes back among ten team-mates in the same kit: colours and heights tell them apart too little (first test,
11-a-side: read by eye, the pieces given to one player showed two or three different numbers). The number on his
back does.

- **the views**: every piece of a team is looked at every STEP_S, where its box is whole and MIN_PX tall or more
  (smaller, the digits are a few pixels: a guess);
- **the back**: the pose model finds shoulders and hips on each view. Seen from behind (his left shoulder on the
  left of the picture), the torso is set upright in a square patch (`torso`): the number is then at the same place
  and of the same size whatever the box, the lean of the player and the zoom;
- **the reader**: a small network taught on drawn shirts only (`numbers_train.py`: no labelled video is needed)
  says how many digits it sees (none, one, two), which, and how sure it is;
- **the vote**: a piece's number is the one its views said the most, each view counting for how sure it was
  (`vote`). A two-digit number half hidden by an arm reads as one of its digits: one digit said less often than a
  two-digit number that holds it counts for that number. A piece gets a number only when enough views said it and
  few said another one: a wrong number is worse than none (it would name another player).

`identify` then takes the numbered pieces as it takes the pieces the owner named: the same number in a team is
the same player, two numbers are two players.

What was read is kept in numbers.npz next to tracks.csv: running the step again reads only what is new. The
reader's weights (NUMBERS, in NitoMatch's models folder) are made by `football numbers-train`; without them no
number is read and `identify` works as before.
"""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

NUMBERS = "shirt-numbers.pt"  # the reader's weights, in the models folder
POSE = "yolo11m-pose.pt"  # shoulders and hips (YOLO)...
RFDETR_POSE = "rfdetr-keypoint"  # ...or RF-DETR's keypoint model, with NITOMATCH_DETECTOR=rfdetr...
RFDETR_POSE_SIZE = 384  # ...the view stretched to a square this big (a multiple of its 24-pixel grid; 288 misread more)
CACHE = "numbers.npz"  # what was read, next to tracks.csv
VERSION = 1  # of the reader and of the patch: readings made otherwise are read again
PATCH = 64  # the torso patch, in pixels
MIN_PX = 100  # a box smaller than this is not read (digits under about 15 px)
STEP_S = 0.25  # one view of a piece every this many seconds
CROP = (192, 128)  # the view given to the pose model (height, width)
POSE_CONF = 0.3  # shoulders and hips found less surely: no patch
BACK = 0.25  # seen from behind: the shoulders at least this wide (over the length of the torso),
#                                the left one on the left
SHOULDERS, HIPS = 0.2, 0.85  # where the shoulders and the hips are in the patch, from its top
SURE = 0.5  # a view counts when the reader is at least this sure
MIN_WEIGHT = 1.5  # a piece's number: said by views whose sureness adds up to this at least...
MIN_SHARE = 0.6  # ...and to this share of all that was said
PART = 0.5  # one digit of a two-digit number said more often: counts this much for it
SEEK_FRAMES = 250  # reading the video: further than this to the next view, jump rather than decode


def torso(image: np.ndarray, points: np.ndarray, size: int = PATCH) -> tuple[np.ndarray | None, float]:
    """The torso of a player set upright in a square of `size` pixels, and how he is turned. points = the 17
    points of the pose model (x, y, confidence), in the pixels of `image`. The shoulders come on the line at
    SHOULDERS of the height, the hips at HIPS; turned > 0: seen from behind, its size the width of the shoulders
    over the length of the torso (about 0.6 from straight behind). (None, 0) when shoulders or hips are not found."""
    import cv2

    left, right, left_hip, right_hip = points[5], points[6], points[11], points[12]
    if min(left[2], right[2], left_hip[2], right_hip[2]) < POSE_CONF:
        return None, 0.0
    top, bottom = (left[:2] + right[:2]) / 2, (left_hip[:2] + right_hip[:2]) / 2
    length = float(np.linalg.norm(bottom - top))
    if length < 8:
        return None, 0.0
    turned = float(right[0] - left[0]) / length
    down = (bottom - top) / length
    across = np.array([down[1], -down[0]])
    if across[0] < 0:
        across = -across
    side = length / (HIPS - SHOULDERS)
    centre = top + down * (0.5 - SHOULDERS) * side
    corner = centre - (across + down) * side / 2
    source = np.float32([corner, corner + across * side, corner + down * side])
    target = np.float32([[0, 0], [size, 0], [0, size]])
    patch = cv2.warpAffine(
        image,
        cv2.getAffineTransform(source, target),
        (size, size),
        flags=cv2.INTER_AREA if side > 1.5 * size else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return patch, turned


def network(width: int = 32):
    """The reader: a torso patch in grey levels (1 x PATCH x PATCH) -> how many digits (0: none that can be read,
    1, 2), the first one, the second one. About 1.6 million weights."""
    from torch import nn

    def block(a, b):
        return nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    class Reader(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                block(1, width), block(width, width * 2), block(width * 2, width * 4), block(width * 4, width * 6)
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(width * 6 * (PATCH // 16) ** 2, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
            )
            self.count, self.first, self.second = nn.Linear(256, 3), nn.Linear(256, 10), nn.Linear(256, 10)

        def forward(self, x):
            x = self.head(self.features(x))
            return self.count(x), self.first(x), self.second(x)

    return Reader()


def normalise(patches):
    """Grey patches (n, PATCH, PATCH), 0 to 255 -> what the reader takes: (n, 1, PATCH, PATCH), each patch with
    mean 0 and deviation 1 (a white number on a dark shirt in the shade and in the sun: the same picture)."""
    x = patches.float().unsqueeze(1)
    mean = x.mean(dim=(2, 3), keepdim=True)
    return (x - mean) / x.std(dim=(2, 3), keepdim=True).clamp_min(4.0)


def said(count: np.ndarray, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the reader says of each patch, from its three answers as probabilities: the number (-1: none) and how
    sure it is (the chance it gives to that number, digits and count together)."""
    digits = count.argmax(axis=1)
    number = np.where(
        digits == 0, -1, np.where(digits == 1, first.argmax(axis=1), first.argmax(axis=1) * 10 + second.argmax(axis=1))
    )
    sure = np.where(
        digits == 0,
        count[:, 0],
        np.where(digits == 1, count[:, 1] * first.max(axis=1), count[:, 2] * first.max(axis=1) * second.max(axis=1)),
    )
    return number.astype(int), sure.astype(float)


class Reading:
    """The pose model and the reader, loaded once: `read(views)` -> for each view (number, sure, turned)."""

    def __init__(self, reader: Path, pose: str | None = None, device: str | None = None):
        import torch

        from nitobad.detectors import family

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pose_name = pose or pose_model()
        self.rfdetr = family(self.pose_name) == "rfdetr"
        if self.rfdetr:
            from nitobad.detectors.rfdetr import Detector

            self.pose = Detector.shared(self.pose_name, RFDETR_POSE_SIZE)
        else:
            from ultralytics import YOLO

            from .hardware import weights

            self.pose = YOLO(weights(self.pose_name))  # downloaded on first use, into NitoMatch's models folder
        self.reader = network().to(self.device)
        self.reader.load_state_dict(torch.load(reader, map_location=self.device))
        self.reader.eval()

    def read(self, image: np.ndarray, boxes: list) -> list[tuple[int, float, float]]:
        """The players of one picture, each in its box (x1, y1, x2, y2): the number on his back (-1: none), how
        sure, how he is turned (0: shoulders and hips not found)."""
        import cv2
        import torch

        if not len(boxes):
            return []
        height, width = CROP
        crops, back = [], []
        for x1, y1, x2, y2 in boxes:
            tall = (y2 - y1) * 1.1
            wide = tall * width / height
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            source = np.float32(
                [[cx - wide / 2, cy - tall / 2], [cx + wide / 2, cy - tall / 2], [cx - wide / 2, cy + tall / 2]]
            )
            onto = cv2.getAffineTransform(source, np.float32([[0, 0], [width, 0], [0, height]]))
            crops.append(
                cv2.warpAffine(image, onto, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            )
            back.append(cv2.invertAffineTransform(onto))
        patches, turns = [], []
        for (boxes, found), onto in zip(self._people(crops), back):
            patch, turned = None, 0.0
            if len(boxes):
                best = int(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).argmax())
                xy, conf = found[best, :, :2], found[best, :, 2]  # the player of the box: the biggest person in it
                points = np.c_[xy @ onto[:, :2].T + onto[:, 2], conf]  # in the pixels of the picture
                patch, turned = torso(image, points)
            turns.append(turned)
            patches.append(
                np.zeros((PATCH, PATCH), np.uint8) if patch is None else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            )
        with torch.no_grad():
            answers = self.reader(normalise(torch.from_numpy(np.array(patches)).to(self.device)))
            count, first, second = (torch.softmax(a.float(), dim=1).cpu().numpy() for a in answers)
        number, sure = said(count, first, second)
        return [
            (int(n) if t > BACK else -1, float(s) if t > BACK else 0.0, float(t))
            for n, s, t in zip(number, sure, turns)
        ]

    def _people(self, crops: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """For each view: the people's boxes (n, 4) and their 17 points (n, 17, 3), in the view's pixels."""
        if self.rfdetr:
            from nitobad.detectors import PERSON

            return [(seen.xyxy, seen.points) for seen in self.pose.find(crops, 0.2, (PERSON,))]
        out = []
        for result in self.pose.predict(crops, imgsz=CROP, conf=0.2, verbose=False, device=self.device):
            if result.keypoints is None or not len(result.boxes):
                out.append((np.zeros((0, 4)), np.zeros((0, 17, 3))))
                continue
            xy = result.keypoints.xy.cpu().numpy()
            conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else np.ones(xy.shape[:2])
            out.append((result.boxes.xyxy.cpu().numpy(), np.concatenate([xy, conf[..., None]], axis=2)))
        return out


def pose_model() -> str:
    """The pose model of the detector family chosen (NITOMATCH_DETECTOR)."""
    from nitobad.detectors import chosen

    return RFDETR_POSE if chosen() == "rfdetr" else POSE


def reader_path() -> Path:
    from nitobad.config import MODELS_DIR

    return MODELS_DIR / NUMBERS


def views(rows: np.ndarray, frames: dict, width: int, height: int, on: set[int] | None = None) -> np.ndarray:
    """The views of a track to read: its rows (frame, time, x1, y1, x2, y2) STEP_S apart at least, tall enough,
    seen whole (not cut by the edge of the picture, nobody over it). `on`: the frames to take them from
    (frames.grid), shared by every track; None: any frame. A track with no view on the grid (shorter than its step,
    or hidden there) takes them from its own frames, as without it."""
    from .frames import GRID_S
    from .identify import whole

    def taken(on):
        out, last = [], -1e9
        soon = STEP_S - (GRID_S / 2 if on is not None else 0.01)  # on the grid, a frame or so short is fine
        for row in rows:
            if (
                row[1] - last >= soon
                and (on is None or int(row[0]) in on)
                and row[5] - row[3] >= MIN_PX
                and whole(row[2:6], frames[int(row[0])], width, height)
            ):
                out.append(row)
                last = row[1]
        return np.array(out, float).reshape(-1, 6)

    found = taken(on)
    return found if len(found) or on is None else taken(None)


def read_video(video: Path, plan: dict[int, list], reading: Reading, log=None) -> dict:
    """Reads the video once, in order; plan = frame -> [(key, box)]; returns key -> (number, sure, turned). Only the
    planned frames become pictures (frames.py)."""
    from .frames import frames

    out = {}
    done = 0
    for frame_no, image in frames(video, plan, seek=SEEK_FRAMES):
        for (key, _), answer in zip(plan[frame_no], reading.read(image, [box for _, box in plan[frame_no]])):
            out[key] = answer
        done += 1
        if log and done % 500 == 0:
            log(f"  shirt numbers: {done} of {len(plan)} pictures")
    return out


def stamp(weights: Path, pose: str = POSE) -> str:
    """What tells one reader from another: the version of this file, the weights themselves and the pose model
    (named only when it is not YOLO's, the one of the first readings)."""
    import hashlib

    reader = f"{VERSION}:{hashlib.sha1(weights.read_bytes()).hexdigest()[:12]}" if weights.exists() else f"{VERSION}:"
    return reader if pose == POSE else f"{reader}:{pose}"


def save(path: Path, read: dict, reader: str = "") -> Path:
    keys = np.array(list(read), int).reshape(-1, 2)
    values = np.array(list(read.values()), float).reshape(-1, 3)
    np.savez_compressed(path, reader=reader, keys=keys, values=values)
    return path


def load(path: Path, tracks_csv: Path, reader: str = "") -> dict:
    """What numbers.npz holds: (track, frame) -> (number, sure, turned); nothing when it is older than tracks.csv
    (the tracks were made again: their numbers are others) or was read by another reader (`stamp`)."""
    if not path.exists() or path.stat().st_mtime < tracks_csv.stat().st_mtime:
        return {}
    try:
        data = np.load(path)
        if str(data["reader"]) != reader:
            return {}
        return {
            (int(t), int(f)): (int(n), float(s), float(turned))
            for (t, f), (n, s, turned) in zip(data["keys"], data["values"])
        }
    except (OSError, KeyError, ValueError):
        return {}


def vote(readings: list[tuple[int, float]]) -> tuple[int | None, float, float]:
    """The number of a piece from what its views said, each (number, sure): the number, the weight of the views
    that said it and its share of all that was said. None when no view said a number firmly."""
    tally = Counter()
    for number, sure in readings:
        if number >= 0 and sure >= SURE:
            tally[int(number)] += float(sure)
    if not tally:
        return None, 0.0, 0.0
    # 15 half hidden reads 5 or 1: one digit said less often than a number that holds it counts for that number
    for one in sorted(n for n in tally if n < 10):
        holders = [n for n in tally if n >= 10 and one in (n // 10, n % 10) and tally[n] >= tally[one]]
        if holders:
            two = max(holders, key=lambda n: tally[n])
            tally[two] += PART * tally[one]
            del tally[one]
    best, weight = max(tally.items(), key=lambda item: item[1])
    return best, weight, weight / sum(tally.values())


def number_of(readings: list[tuple[int, float]]) -> int | None:
    """The number a piece can be given: said enough, and little else said."""
    number, weight, share = vote(readings)
    return number if number is not None and weight >= MIN_WEIGHT and share >= MIN_SHARE else None


def run(
    tracks_csv: Path, video: Path | None, pieces: list, rows: dict, frames: dict, width: int, height: int, log=None
) -> dict:
    """Gives `number` to the pieces whose shirt number can be read, and returns what was done. pieces = the pieces
    of `identify` (of a team); rows, frames = teams.load_people. Reads in the video only the views numbers.npz does
    not hold. Without the reader's weights, nothing is read."""
    from .frames import grid as frames_grid

    cache = tracks_csv.with_name(CACHE)
    weights = reader_path()
    reader = stamp(weights, pose_model())
    read = load(cache, tracks_csv, reader)
    mine = defaultdict(list)  # id(piece) -> the keys of its views
    plan = defaultdict(list)
    on = frames_grid(rows)  # every view from the same frames: only these become pictures (and go to the card together)
    grid = {}
    for piece in pieces:
        if piece.track_id not in rows:
            continue
        if piece.track_id not in grid:
            grid[piece.track_id] = views(rows[piece.track_id], frames, width, height, on)
        seen = grid[piece.track_id]
        for row in seen[(seen[:, 0] >= piece.first_frame) & (seen[:, 0] <= piece.last_frame)]:
            key = (piece.track_id, int(row[0]))
            mine[id(piece)].append(key)
            if key not in read:
                plan[int(row[0])].append((key, row[2:6]))
    if plan and video and weights.exists():
        if log:
            log(
                f"shirt numbers to read in the video: {sum(len(v) for v in plan.values())} views "
                f"({len(read)} read before, in {cache.name})"
            )
        read.update(read_video(video, plan, Reading(weights), log))
        save(cache, read, reader)
    elif plan and video and log:
        log(f"shirt numbers are not read: {weights} is missing (make it with `football numbers-train`)")
    given = 0
    for piece in pieces:
        answers = [read[key][:2] for key in mine.get(id(piece), []) if key in read]
        piece.number = number_of(answers)
        given += piece.number is not None
    return {"views": sum(len(v) for v in mine.values()), "read": len(read), "pieces": len(pieces), "numbered": given}
