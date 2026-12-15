"""What the analysis reads in the video, written once: everyone's posture, the ball, the camera's jolts.

The slow step, and the only one that needs the video and a graphics card. Everything after it (who the goalkeeper
is, the dives, the shots, the measures) is computed from its file in seconds, so marking the goal or correcting an
action never costs another reading of the video.

On every frame of the sequences kept:

- the people and their posture (17 points each: shoulders, hips, knees, wrists...), with the pose model of the
  detector family (YOLO pose, or RF-DETR's keypoint model when the profile runs RF-DETR);
- the colour of their shirt (the middle of the chest), to tell the two teams apart later;
- the ball, with the stock detector at a low score (the path through the boxes is found later, as in football's
  ball.py). The image is enlarged for it (BALL_ZOOM): a ball 30 m from a goal camera is a few pixels wide, and
  twice as many of them were found on our test videos at one and a half times the size;
- how much the whole picture moved since the frame before (`shake`): a camera clipped to the net jumps when the
  ball hits the net or a post;
- how much each part of the picture changed since the frame before, once that jolt is taken out (`stir`, a grid
  of STIR_CELLS): the net moves where a ball hits it, which tells a goal from a ball gone past the post.

Written as detections.npz (see `write`), under a temporary name until it is complete.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PERSON, BALL = 0, 32  # COCO classes
POSE_MODEL = {"cpu": "yolo11n-pose.pt", "gpu-small": "yolo11s-pose.pt", "gpu": "yolo11m-pose.pt"}
POSE_CONF = 0.25
POSE_SIZE = 960  # the goalkeeper is the nearest person: their posture needs no more (12 ms a frame against 20)
RFDETR_POSE = "rfdetr-keypoint"  # RF-DETR has one keypoint model, for every profile...
RFDETR_POSE_SIZE = 576  # ...at the size it was trained at
RFDETR_POSE_CONF = 0.15  # its scores run lower than YOLO's (badminton truth jobs)
PEOPLE = 24  # per frame, the largest ones
BALL_CONF = 0.05
BALL_ZOOM = 1.5  # the ball is looked for on the image enlarged this much...
BALL_SIZE = 1920  # ...up to this size (long side)
BALLS = 12  # per frame, the surest ones
BATCH = 8
SHAKE_SIZE = (160, 90)  # the jolts are measured on pictures this small
STIR_SIZE = (320, 180)  # what changed is measured on pictures this small...
STIR_CELLS = (16, 9)  # ...in this many squares (across, down)...
STIR_UNIT = 4.0  # ...and kept as whole numbers: grey levels times this, at most 255
FAST_FPS = 40.0  # above this frame rate, one frame out of two is read
CHEST = 0.4  # a shoulder or a hip is trusted from this score to place the chest


def stride_for(fps: float, profile_stride: int = 1) -> int:
    """One frame out of this many is analysed: every one up to FAST_FPS, about 30 a second above."""
    return max(profile_stride, int(round(fps / 30.0)) if fps > FAST_FPS else 1)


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


class Shake:
    """How far the whole picture moved between two frames in a row (pixels of the video, x and y), and how much
    each part of it changed once that move is taken out (`stir`: the last frame's grid of STIR_CELLS)."""

    def __init__(self, width: int, height: int):
        self.scale = (width / SHAKE_SIZE[0], height / SHAKE_SIZE[1])
        self.window = None
        self.last = None
        self.last_fine = None
        self.stir = np.zeros(STIR_CELLS[::-1], np.uint8)

    def __call__(self, frame: np.ndarray, fresh: bool) -> tuple[float, float]:
        import cv2

        small = cv2.cvtColor(cv2.resize(frame, SHAKE_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        small = small.astype(np.float32)
        fine = cv2.cvtColor(cv2.resize(frame, STIR_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        fine = fine.astype(np.float32)
        if self.window is None:
            self.window = cv2.createHanningWindow(SHAKE_SIZE, cv2.CV_32F)
        moved = (0.0, 0.0)
        self.stir = np.zeros(STIR_CELLS[::-1], np.uint8)
        if self.last is not None and not fresh:
            (dx, dy), _ = cv2.phaseCorrelate(self.last, small, self.window)
            moved = (dx * self.scale[0], dy * self.scale[1])
            step = np.float32([[1, 0, dx * STIR_SIZE[0] / SHAKE_SIZE[0]], [0, 1, dy * STIR_SIZE[1] / SHAKE_SIZE[1]]])
            before = cv2.warpAffine(self.last_fine, step, STIR_SIZE, borderMode=cv2.BORDER_REPLICATE)
            changed = cv2.resize(cv2.absdiff(fine, before), STIR_CELLS, interpolation=cv2.INTER_AREA)
            self.stir = np.clip(np.rint(changed * STIR_UNIT), 0, 255).astype(np.uint8)
        self.last, self.last_fine = small, fine
        return moved


def write(path: Path, found: dict, meta: dict) -> Path:
    """detections.npz: `frame` (the frames read), `shake` (dx, dy of each), `stir` (what changed on each, a grid of
    STIR_CELLS, in STIR_UNIT), the people (`p_frame`, `p_box`, `p_conf`, `p_points` (17 x (x, y, score)),
    `p_shirt` (B, G, R)), the ball boxes (`b_frame`, `b_box`, `b_conf`) and `meta` (fps, size, stride, models)
    as JSON. Files written before `stir` have none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part.npz")
    np.savez_compressed(
        part,
        frame=np.asarray(found["frame"], np.int32),
        shake=np.asarray(found["shake"], np.float32).reshape(-1, 2),
        stir=np.asarray(found.get("stir", []), np.uint8).reshape(-1, STIR_CELLS[1], STIR_CELLS[0]),
        p_frame=np.asarray(found["p_frame"], np.int32),
        p_box=np.asarray(found["p_box"], np.float32).reshape(-1, 4),
        p_conf=np.asarray(found["p_conf"], np.float32),
        p_points=np.asarray(found["p_points"], np.float32).reshape(-1, 17, 3),
        p_shirt=np.asarray(found["p_shirt"], np.float32).reshape(-1, 3),
        b_frame=np.asarray(found["b_frame"], np.int32),
        b_box=np.asarray(found["b_box"], np.float32).reshape(-1, 4),
        b_conf=np.asarray(found["b_conf"], np.float32),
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


def detect(video: Path, out: Path, sequences: list[dict], profile: str = "auto", say=print) -> Path:
    """Reads the frames of `sequences` (their `start` and `end`, those marked `skip` left out) and writes what is
    seen on them to `out` (detections.npz)."""
    import cv2
    from nitobad.detectors import family

    from ..hardware import resolve, weights

    chosen = resolve(profile)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot read the video {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = stride_for(fps, chosen.stride)
    long = max(width, height)
    pose_size = min(chosen.imgsz, POSE_SIZE)
    ball_size = int(min(BALL_SIZE, max(chosen.imgsz, round(long * BALL_ZOOM / 32) * 32)))
    if chosen.name == "cpu":  # quick tests: the size the profile gives, no enlarging
        ball_size = chosen.imgsz
    rfdetr = family(chosen.model) == "rfdetr"
    if rfdetr:  # RF-DETR sees the ball at the profile's size: enlarged as YOLO's, it would not fit an 8 GB card
        from nitobad.detectors.rfdetr import Detector

        pose_name = RFDETR_POSE
        pose = Detector.shared(RFDETR_POSE, RFDETR_POSE_SIZE)
        pose_size = pose.size
        ball = Detector.shared(chosen.model, chosen.imgsz)
        ball_size = ball.size
    else:
        from ultralytics import YOLO

        from nitobad.detectors.yolo import on_card_predictor, precision

        pose_name = POSE_MODEL.get(chosen.name, POSE_MODEL["gpu"])
        pose = YOLO(weights(pose_name))
        ball = YOLO(weights(chosen.model))
        common = {"device": chosen.device, "verbose": False, **precision(chosen.half)}
        # the enlarged frames are resized on the card (see football's detect.py): 36 ms a frame against 45
        on_card = {"predictor": on_card_predictor(), "channels_last": chosen.half} if chosen.name != "cpu" else {}
    wanted = sorted((int(s["start"]), int(s["end"])) for s in sequences if not s.get("skip"))
    found = {k: [] for k in ("frame", "shake", "stir", "p_frame", "p_box", "p_conf", "p_points", "p_shirt")}
    found.update({k: [] for k in ("b_frame", "b_box", "b_conf")})
    shake = Shake(width, height)

    def flush(frames: list[np.ndarray], numbers: list[int]):
        if not frames:
            return
        if rfdetr:
            people = [(seen.xyxy, seen.conf, seen.points) for seen in pose.find(frames, RFDETR_POSE_CONF, (PERSON,))]
            balls = []
            for seen in ball.find(frames, BALL_CONF, classes=(BALL,)):
                surest = np.argsort(-seen.conf, kind="stable")[:BALLS]
                balls.append((seen.xyxy[surest], seen.conf[surest]))
        else:
            people = [
                (
                    seen.boxes.xyxy.cpu().numpy(),
                    seen.boxes.conf.cpu().numpy(),
                    seen.keypoints.data.cpu().numpy() if seen.keypoints is not None else np.zeros((0, 17, 3)),
                )
                for seen in pose.predict(frames, conf=POSE_CONF, imgsz=pose_size, classes=[PERSON], **common)
            ]
            balls = [
                (seen.boxes.xyxy.cpu().numpy(), seen.boxes.conf.cpu().numpy())
                for seen in ball.predict(
                    frames, conf=BALL_CONF, imgsz=ball_size, classes=[BALL], max_det=BALLS, **common, **on_card
                )
            ]
        for image, number, (boxes, scores, points), (ball_boxes, ball_scores) in zip(frames, numbers, people, balls):
            order = np.argsort(-(boxes[:, 3] - boxes[:, 1]))[:PEOPLE] if len(boxes) else []
            for k in order:
                found["p_frame"].append(number)
                found["p_box"].append(boxes[k])
                found["p_conf"].append(scores[k])
                found["p_points"].append(points[k])
                found["p_shirt"].append(shirt(image, boxes[k], points[k]))
            for box, score in zip(ball_boxes, ball_scores):
                found["b_frame"].append(number)
                found["b_box"].append(box)
                found["b_conf"].append(score)

    said = None
    for start, end in wanted:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        frames, numbers = [], []
        for number in range(start, end):
            if not capture.grab():
                break
            if (number - start) % stride:
                continue
            ok, image = capture.retrieve()
            if not ok:
                break
            found["frame"].append(number)
            found["shake"].append(shake(image, fresh=number == start))
            found["stir"].append(shake.stir)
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
    meta = {
        "fps": float(fps),
        "width": width,
        "height": height,
        "stride": stride,
        "profile": chosen.name,
        "pose_model": pose_name,
        "ball_model": chosen.model,
        "pose_size": pose_size,
        "ball_size": ball_size,
        "stir_unit": STIR_UNIT,
    }
    return write(out, found, meta)
