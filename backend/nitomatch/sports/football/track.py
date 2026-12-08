"""Follows each player from one frame to the next (ByteTrack), from the raw boxes written by `detect`.

Kept apart from the detection, so the tracking can be redone in seconds, without a GPU, with other settings:
    football track runs/test/cam1/detections.csv -o runs/test/cam1/tracks.csv --lost 4
The ball is not tracked: ByteTrack rarely follows a small, fast ball, and the boxes it does not follow used to be
dropped. Every ball box is now kept, with track_id -1, and so is every person box the tracker did not follow.

Settings measured on the test clips: waiting longer for a hidden player
(4 or 8 s) or letting weak boxes extend a track did not give fewer track pieces, only more impossible jumps. So the
defaults are ByteTrack's own (30 frames at 25 fps, boxes of 0.25 and more); `identify` joins the pieces instead.

A camera that follows play moves the whole picture from one frame to the next, by more than a far player is wide
when it turns fast: the tracker, which expects each player near where he was, loses everybody at once (on the
first full-size match, 1063 pieces of track for 5 minutes, half of them shorter than a second). The movement of
the camera is known for every frame (drift.py, `measure_following`): before each frame, every track the tracker
holds is moved to where the new frame shows it (`carry`), and only the players' own movement is left to follow.
"""

import csv
import math
from collections import defaultdict
from functools import reduce
from pathlib import Path
from types import SimpleNamespace

import numpy as np

DETECTION_FIELDS = ["frame", "time", "kind", "conf", "x1", "y1", "x2", "y2"]
TRACK_FIELDS = ["frame", "time", "track_id", "kind", "conf", "x1", "y1", "x2", "y2"]
DETECT_MIN_CONF = 0.1  # detect keeps boxes down to this score in detections.csv (the ball, later experiments)
KEEP_CONF = 0.25  # score needed to start a track, or to be written alone (ball, person not followed)
WEAK_CONF = KEEP_CONF  # boxes from this score may only extend a track (ByteTrack's second pass); off, see above
LOST_S = 1.2  # how long a hidden player's track waits to be found again (ByteTrack: 30 frames at 25 fps)
MATCH_THRESH = 0.8  # ByteTrack default: a box joins a track when 1 - IoU (with the score) is below this


class Boxes:
    """The person boxes of one frame, as ByteTrack reads them: `conf`, `cls`, `xywh` and boolean indexing."""

    def __init__(self, rows: np.ndarray):
        self.rows = np.asarray(rows, float).reshape(-1, 5)  # x1, y1, x2, y2, conf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return Boxes(self.rows[index])

    @property
    def conf(self) -> np.ndarray:
        return self.rows[:, 4]

    @property
    def cls(self) -> np.ndarray:
        return np.zeros(len(self.rows))

    @property
    def xywh(self) -> np.ndarray:
        x1, y1, x2, y2 = self.rows[:, :4].T
        return np.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], axis=1)


def bytetrack(lost_frames: int, keep_conf: float = KEEP_CONF, weak_conf: float = WEAK_CONF):
    """Ultralytics' ByteTrack, set up for players."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(
        track_high_thresh=keep_conf,
        track_low_thresh=weak_conf,
        new_track_thresh=keep_conf,
        track_buffer=lost_frames,
        match_thresh=MATCH_THRESH,
        fuse_score=True,
    )
    try:
        return BYTETracker(args, frame_rate=30)  # Ultralytics 8.3: frames kept = frame_rate / 30 * track_buffer
    except TypeError:
        return BYTETracker(args)  # Ultralytics 8.4: frames kept = track_buffer


def read_detections(path: Path) -> tuple[dict[int, list[tuple]], float, int]:
    """Boxes per frame (time, kind, conf, x1, y1, x2, y2), the video frame rate and the stride (1 frame out of N)."""
    frames = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frames[int(row["frame"])].append(
                (
                    float(row["time"]),
                    row["kind"],
                    float(row["conf"]),
                    float(row["x1"]),
                    float(row["y1"]),
                    float(row["x2"]),
                    float(row["y2"]),
                )
            )
    last = max(frames, default=0)
    fps = last / frames[last][0][0] if last and frames[last][0][0] > 0 else 25.0
    stride = reduce(math.gcd, frames, 0) or 1
    return dict(frames), fps, stride


def carry(tracker, step: np.ndarray):
    """The camera moved between two frames: every track the tracker holds (followed or waiting) goes to where the
    new frame shows it. `step`: the 3x3 map from the frame before to this one. A track is the middle of a box, its
    shape, its height and how fast they change (ByteTrack's Kalman filter): the middle goes through the map, the
    speed and the height follow how the map stretches and turns the picture around that place."""
    for track in [*tracker.tracked_stracks, *tracker.lost_stracks]:
        mean = getattr(track, "mean", None)
        if mean is None:
            continue
        sent = step @ np.array([mean[0], mean[1], 1.0])
        if sent[2] <= 1e-9:
            continue
        there = sent[:2] / sent[2]
        local = (step[:2, :2] - np.outer(there, step[2, :2])) / sent[2]
        grow = float(np.sqrt(abs(np.linalg.det(local))))
        move = np.eye(8)
        move[:2, :2] = move[4:6, 4:6] = local
        move[3, 3] = move[7, 7] = grow
        moved = mean.copy()
        moved[:2], moved[4:6] = there, local @ mean[4:6]
        moved[3], moved[7] = mean[3] * grow, mean[7] * grow
        track.mean, track.covariance = moved, move @ track.covariance @ move.T


def follow(
    frames: dict[int, list[tuple]],
    stride: int,
    lost_frames: int,
    keep_conf: float = KEEP_CONF,
    weak_conf: float = WEAK_CONF,
    tracker=None,
    motion=None,
    fps: float = 25.0,
) -> list[list]:
    """tracks.csv rows. Persons the tracker follows get their track id; balls, and persons it does not follow, are
    kept with track_id -1 when their score is at least keep_conf. Frames without any box still go through the
    tracker, so a hidden player's waiting time runs on. `motion`: how a camera that follows play moved (a
    drift.Drift with maps), `fps` giving the time of each frame: the tracks follow the camera (`carry`)."""
    tracker = tracker or bytetrack(lost_frames, keep_conf, weak_conf)
    out = []
    if not frames:
        return out
    before = None
    for frame in range(min(frames), max(frames) + 1, stride):
        if motion is not None:
            now = motion.map_at([frame / fps])[0]
            if before is not None:
                carry(tracker, np.linalg.inv(now) @ before)
            before = now
        boxes = frames.get(frame, [])
        people = [b for b in boxes if b[1] == "person"]
        tracks = np.asarray(tracker.update(Boxes([(*b[3:], b[2]) for b in people])), float).reshape(-1, 8)
        followed = set()
        for x1, y1, x2, y2, track_id, score, _cls, index in tracks:
            followed.add(int(index))
            out.append(
                [
                    frame,
                    people[int(index)][0],
                    int(track_id),
                    "person",
                    round(float(score), 3),
                    round(float(x1), 1),
                    round(float(y1), 1),
                    round(float(x2), 1),
                    round(float(y2), 1),
                ]
            )
        person = 0
        for time, kind, conf, x1, y1, x2, y2 in boxes:
            alone = True
            if kind == "person":
                alone, person = person not in followed, person + 1
            if alone and conf >= keep_conf:
                out.append([frame, time, -1, kind, conf, x1, y1, x2, y2])
    return out


def camera_motion(folder: Path):
    """How the camera of this folder moved, when it follows play and that was measured (drift.json); else None."""
    from .drift import FILE, Drift

    try:
        found = Drift.load(Path(folder) / FILE)
    except (OSError, ValueError, KeyError, IndexError):
        return None
    return found if found.follows else None


def track_file(
    detections_csv: Path,
    tracks_csv: Path,
    lost_s: float = LOST_S,
    keep_conf: float = KEEP_CONF,
    weak_conf: float = WEAK_CONF,
    tracker=None,
) -> dict:
    """Reads detections.csv, writes tracks.csv; returns what was done (frames, tracks, frames a track waits, and
    whether the tracks followed a camera that follows play: its drift.json next to the detections)."""
    frames, fps, stride = read_detections(detections_csv)
    lost_frames = max(1, round(lost_s * fps / stride))
    motion = camera_motion(detections_csv.parent)
    rows = follow(frames, stride, lost_frames, keep_conf, weak_conf, tracker, motion, fps)
    tracks_csv.parent.mkdir(parents=True, exist_ok=True)
    part = tracks_csv.with_name(tracks_csv.name + ".part")  # renamed at the end: a stopped run leaves the old file
    with part.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRACK_FIELDS)
        writer.writerows(rows)
    part.replace(tracks_csv)
    ids = {r[2] for r in rows if r[2] >= 0}
    return {
        "frames": len(range(min(frames, default=0), max(frames, default=0) + 1, stride)),
        "fps": fps,
        "stride": stride,
        "lost_frames": lost_frames,
        "tracks": len(ids),
        "followed": motion is not None,
        "balls": sum(r[3] == "ball" for r in rows),
    }
