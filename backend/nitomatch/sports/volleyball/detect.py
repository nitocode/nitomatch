"""What the analysis reads in the video, written once: everyone's posture, the ball, the camera's moves.

The slow step, and the only one that needs the video and a graphics card. Everything after it (who plays, where
the ball flies, the rallies, the score, the statistics) is computed from its file in seconds: calibrating the
court again or correcting a point never costs another reading of the video.

On every frame read (one out of two above 40 frames a second: about 30 a second are enough):

- the people and the ball, in one look of the stock detector at the whole frame (YOLO11m, or RF-DETR Large with
  NITOMATCH_DETECTOR=rfdetr: `models`). The ball is kept at a low
  score: on a wide amateur video a volleyball is a dozen pixels wide and often blurred, so every weak box is
  kept and the path through them is found later (ball.py). The largest people are kept: in a full hall the
  detector also finds the first rows of the public;
- the posture of each person kept (17 points), read by the pose model on a zoom of that person: read on the
  whole frame it misses half of the players of a wide shot, who are 80 pixels tall;
- the colour of their shirt (the middle of the chest), to tell the two teams and the liberos apart later;
- where the frame falls on the reference picture of its view (motion.py): the camera may pan, zoom or tremble.

Written as detections.npz (see `write`), under a temporary name until it is complete.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .motion import OVERLAY_SAMPLES, Follower, overlays

PERSON, BALL = 0, 32  # COCO classes, in YOLO's numbering
MODEL = "yolo11m.pt"
POSE_MODEL = "yolo11m-pose.pt"
SIZE = 1920  # people and ball are looked for on the frame at this size (long side) at most
RFDETR_MODEL = "rfdetr-large"
RFDETR_SIZE = 1280  # RF-DETR sees a square: the whole frame squeezed into it
RFDETR_POSE = "rfdetr-keypoint"
RFDETR_POSE_SIZE = 192
PERSON_CONF = 0.25
PEOPLE = 28  # per frame, the largest ones
POSED = 18  # of them, those whose posture is read (the largest again)
POSE_EVERY = 2  # the posture is read on one frame read out of this many: the boxes follow everyone in between
BALL_CONF = 0.03
BALLS = 12  # per frame, the surest ones
POSE_CONF = 0.15
POSE_SIZE = 192  # the zoom of one person, as the pose model sees it
POSE_BATCH = 64  # zooms read at once
ZOOM_MARGIN = 0.15  # of the person's box, kept around it
BATCH = 8
FAST_FPS = 40.0  # above this frame rate, frames are skipped to read about 30 a second
QUEUED = 64  # frames waiting for the camera's moves at most: past it the card waits, rather than the video piling
# up in memory (the follower is slower than the card: on a 20-minute video the frames waiting filled 24 GB)
CHEST = 0.4  # a shoulder or a hip is trusted from this score to place the chest


def models(family: str | None = None) -> tuple[str, str]:
    """The detector of people and ball and the pose model, of the family NITOMATCH_DETECTOR picks."""
    from nitobad.detectors import chosen

    return (RFDETR_MODEL, RFDETR_POSE) if (family or chosen()) == "rfdetr" else (MODEL, POSE_MODEL)


def stride_for(fps: float) -> int:
    """One frame out of this many is analysed: every one up to FAST_FPS, about 30 a second above."""
    return max(1, int(round(fps / 30.0))) if fps > FAST_FPS else 1


def shirt(frame: np.ndarray, box, points) -> tuple[float, float, float]:
    """The colour (B, G, R) of the middle of someone's chest: between the shoulders and the hips when they are
    seen, else the upper middle of the box. NaN when there is nothing to read."""
    h, w = frame.shape[:2]
    chest = points[[5, 6, 11, 12]]
    if (chest[:, 2] >= CHEST).all():
        x1, x2 = chest[:, 0].min(), chest[:, 0].max()
        y1, y2 = chest[:2, 1].mean(), chest[2:, 1].mean()
        if y2 < y1:
            y1, y2 = y2, y1
        dx, dy = 0.2 * (x2 - x1), 0.2 * (y2 - y1)
        x1, x2, y1, y2 = x1 + dx, x2 - dx, y1 + dy, y2 - dy
    else:
        bw, bh = box[2] - box[0], box[3] - box[1]
        x1, x2, y1, y2 = box[0] + 0.3 * bw, box[2] - 0.3 * bw, box[1] + 0.2 * bh, box[1] + 0.5 * bh
    x1, x2 = int(max(0, x1)), int(min(w, np.ceil(x2)))
    y1, y2 = int(max(0, y1)), int(min(h, np.ceil(y2)))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return (np.nan, np.nan, np.nan)
    b, g, r = np.median(frame[y1:y2, x1:x2].reshape(-1, 3), axis=0)
    return (float(b), float(g), float(r))


PEOPLE_KEYS = ("p_frame", "p_box", "p_conf", "p_points", "p_shirt")
BALL_KEYS = ("b_frame", "b_box", "b_conf")


def zoom(image: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """The part of the picture around one person (their box and a margin), and where its corner is in the
    picture: the posture is read there, the person filling the model's eye whatever their size in the frame."""
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * ZOOM_MARGIN, (y2 - y1) * ZOOM_MARGIN
    left, top = int(max(0, x1 - mx)), int(max(0, y1 - my))
    right, bottom = int(min(image.shape[1], x2 + mx)) + 1, int(min(image.shape[0], y2 + my)) + 1
    return image[top:bottom, left:right], np.array([left, top], np.float32)


def centred(boxes: np.ndarray, points: np.ndarray, shape) -> np.ndarray | None:
    """Of the postures read on a zoom (`boxes` (n, 4), `points` (n, 17, 3)), the one of the person it was made
    for: the one nearest its middle."""
    if not len(boxes):
        return None
    middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    off = np.abs(middle - [shape[1] / 2, shape[0] / 2]) / [shape[1], shape[0]]
    best = int(np.argmin(off.sum(axis=1)))
    if off[best].max() > 0.3:
        return None
    return np.asarray(points[best], np.float32)


def write(path: Path, found: dict, meta: dict) -> Path:
    """detections.npz: `frame` (the frames read), the people (`p_frame`, `p_box`, `p_conf`, `p_points` (17 x
    (x, y, score)), `p_shirt` (B, G, R)), the ball boxes (`b_frame`, `b_box`, `b_conf`), the camera's moves
    (`m_*` per frame and `k_*` per keyframe, see motion.Follower.result), the small things that move (`d_*`,
    same place) and `meta` (fps, size, stride, models) as
    JSON. Positions are pixels of the video, as it was filmed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part.npz")
    np.savez_compressed(
        part,
        frame=np.asarray(found["frame"], np.int32),
        p_frame=np.asarray(found["p_frame"], np.int32),
        p_box=np.asarray(found["p_box"], np.float32).reshape(-1, 4),
        p_conf=np.asarray(found["p_conf"], np.float32),
        p_points=np.asarray(found["p_points"], np.float32).reshape(-1, 17, 3),
        p_shirt=np.asarray(found["p_shirt"], np.float32).reshape(-1, 3),
        b_frame=np.asarray(found["b_frame"], np.int32),
        b_box=np.asarray(found["b_box"], np.float32).reshape(-1, 4),
        b_conf=np.asarray(found["b_conf"], np.float32),
        **{key: found[key] for key in found if key[:2] in ("m_", "k_", "d_")},
        meta=np.array(json.dumps(meta)),
    )
    part.replace(path)
    return path


def read(path: Path) -> dict:
    """detections.npz as a dict of arrays, `meta` as a dict."""
    with np.load(path, allow_pickle=False) as data:
        found = {key: data[key] for key in data.files}
    found["meta"] = json.loads(str(found["meta"]))
    return found


class _Eyes:
    """The two models of one detector family, with the same answers whichever it is: `look` gives the boxes, scores
    and classes (YOLO's numbering) of each frame, `pose` the boxes and 17 points of each zoom."""

    def __init__(self, size: int):
        from nitobad import device
        from nitobad.detectors import family, fetch

        self.model, self.pose_model = models()
        self.rfdetr = family(self.model) == "rfdetr"
        if self.rfdetr:
            from nitobad.detectors.rfdetr import Detector

            self.eye = Detector.shared(self.model, min(RFDETR_SIZE, size))
            self.poser = Detector.shared(self.pose_model, RFDETR_POSE_SIZE)
            self.size, self.pose_size = self.eye.size, self.poser.size
            return
        from nitobad.detectors.yolo import device_name, precision
        from ultralytics import YOLO

        chosen = device.current()
        self.eye, self.poser = YOLO(str(fetch(self.model))), YOLO(str(fetch(self.pose_model)))
        self.size, self.pose_size = size, POSE_SIZE
        self.common = {"device": device_name(chosen), "verbose": False, **precision(chosen.half)}

    def look(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if self.rfdetr:
            found = self.eye.find(frames, BALL_CONF, classes=(PERSON, BALL))
            return [(f.xyxy, f.conf, f.cls) for f in found]
        seen = self.eye.predict(
            frames, conf=BALL_CONF, imgsz=self.size, classes=[PERSON, BALL], max_det=300, **self.common
        )
        return [
            (r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int))
            for r in seen
        ]

    def pose(self, crops: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.rfdetr:
            return [(f.xyxy, f.points) for f in self.poser.find(crops, POSE_CONF)]
        read = self.poser.predict(
            crops, conf=POSE_CONF, imgsz=self.pose_size, classes=[PERSON], max_det=4, **self.common
        )
        return [
            (
                r.boxes.xyxy.cpu().numpy(),
                np.zeros((0, 17, 3)) if r.keypoints is None else r.keypoints.data.cpu().numpy(),
            )
            for r in read
        ]


def detect(video: Path, out: Path, start_s: float | None = None, end_s: float | None = None, say=print) -> Path:
    """Reads the video (between `start_s` and `end_s` when given) and writes what is seen to `out`
    (detections.npz)."""
    import cv2
    from nitobad import device

    chosen = device.current()
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot read the video {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = stride_for(fps)
    first = max(0, int(round((start_s or 0.0) * fps)))
    last = total if end_s is None else min(total, int(round(end_s * fps)))
    size = int(min(SIZE, round(max(width, height) / 32) * 32))
    eyes = _Eyes(size)
    found = {k: [] for k in ("frame",) + PEOPLE_KEYS + BALL_KEYS}
    pictures = []
    for number in np.linspace(first, max(first, last - 1), OVERLAY_SAMPLES).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(number))
        ok, image = capture.read()
        if ok:
            pictures.append(cv2.resize(image, (width // 4, height // 4), interpolation=cv2.INTER_AREA))
    overlay = overlays(pictures)
    if overlay is not None:
        overlay = cv2.resize(overlay.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        say(f"  broadcast overlays left out: {100 * overlay.mean():.1f}% of the picture")
    follower = Follower(width, height, overlay)
    # the camera's moves are worked out on the processor while the card reads the next frames: one thread, so
    # the frames reach the follower in order
    side = ThreadPoolExecutor(max_workers=1)
    placing = []

    def flush(frames: list[np.ndarray], numbers: list[int]):
        if not frames:
            return
        posing = [(number - first) // stride % POSE_EVERY == 0 for number in numbers]
        crops, owner, kept = [], [], []
        for index, (image, (boxes, scores, kinds)) in enumerate(zip(frames, eyes.look(frames))):
            people = np.flatnonzero((kinds == PERSON) & (scores >= PERSON_CONF))
            people = people[np.argsort(-(boxes[people, 3] - boxes[people, 1]))][:PEOPLE]
            balls = np.flatnonzero(kinds == BALL)[:BALLS]
            kept.append((boxes[people], scores[people], boxes[balls], scores[balls]))
            for k, box in enumerate(boxes[people][:POSED] if posing[index] else ()):
                crop, origin = zoom(image, box)
                crops.append(crop)
                owner.append((index, k, origin))
        postures = [np.zeros((len(k[0]), 17, 3), np.float32) for k in kept]
        for at in range(0, len(crops), POSE_BATCH):
            part = crops[at : at + POSE_BATCH]
            for (index, k, origin), crop, (boxes, points) in zip(owner[at : at + POSE_BATCH], part, eyes.pose(part)):
                points = centred(boxes, points, crop.shape)
                if points is not None:
                    points[:, :2] += origin
                    postures[index][k] = points
        for image, number, (boxes, scores, balls, ball_scores), points in zip(frames, numbers, kept, postures):
            for k in range(len(boxes)):
                found["p_frame"].append(number)
                found["p_box"].append(boxes[k])
                found["p_conf"].append(scores[k])
                found["p_points"].append(points[k])
                found["p_shirt"].append(shirt(image, boxes[k], points[k]))
            for box, score in zip(balls, ball_scores):
                found["b_frame"].append(number)
                found["b_box"].append(box)
                found["b_conf"].append(score)
            placing.append(side.submit(follower.add, number, image, boxes))
            if len(placing) > QUEUED:
                placing[-QUEUED - 1].result()

    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    frames, numbers, said = [], [], None
    for number in range(first, last):
        if not capture.grab():
            break
        if (number - first) % stride:
            continue
        ok, image = capture.retrieve()
        if not ok:
            break
        found["frame"].append(number)
        frames.append(image)
        numbers.append(number)
        if len(frames) == BATCH:
            flush(frames, numbers)
            frames, numbers = [], []
        if said is None or number - said >= 250:
            said = number
            say(f"  frame {number} ({number / fps:.0f} s)")
    flush(frames, numbers)
    capture.release()
    for placed in placing:
        placed.result()  # an error of the follower is the step's error
    side.shutdown()
    found.update(follower.result())
    meta = {
        "fps": float(fps),
        "width": width,
        "height": height,
        "frames": total,
        "stride": stride,
        "first": first,
        "device": chosen.name,
        "model": eyes.model,
        "pose_model": eyes.pose_model,
        "size": eyes.size,
        "pose_size": eyes.pose_size,
    }
    return write(out, found, meta)
