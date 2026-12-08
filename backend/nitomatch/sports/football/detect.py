"""Detects players and the ball on every frame, locally (Ultralytics YOLO). The tracking is done by track.py.

Runs on the graphics card when there is one PyTorch can use, or on the CPU for quick tests: see hardware.py.
"""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .track import DETECT_MIN_CONF, DETECTION_FIELDS

PERSON, BALL = 0, 32  # COCO classes


def _precision(half: bool) -> dict:
    """Half precision option: `quantize=16` in recent Ultralytics, `half=True` in older ones."""
    if not half:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT

    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def _on_card_predictor():
    """Ultralytics' detection predictor, resizing and padding the frames on the graphics card.

    The stock predictor letterboxes every frame on the processor (OpenCV: about 5 ms for a 1080p frame) while the
    card waits. This one sends the decoded frame as it is and letterboxes it there, with the geometry of Ultralytics'
    LetterBox (its own parameters), so the boxes are scaled back as before; the pixels differ only by OpenCV's
    rounding. On an RTX 4060 laptop, two minutes of 1080p at 60 fps (7193 frames): 188 s -> 151 to 163 s (the card
    heats up), 108361 boxes against 108432. Frames of different sizes, or the processor, go the stock way."""
    import torch
    import torch.nn.functional as F
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.detect import DetectionPredictor

    class OnCardPredictor(DetectionPredictor):
        def preprocess(self, im):
            if isinstance(im, torch.Tensor) or self.device.type == "cpu" or len({x.shape for x in im}) != 1:
                return super().preprocess(im)
            # the stock pre_transform's choice: the smallest rectangle when the frames have one size
            auto = bool(self.args.rect) and not self.scale_fill and self.model.format == "pt"
            p = LetterBox(self.imgsz, auto=auto, scale_fill=self.scale_fill, stride=self.model.stride).get_params(
                {"img": im[0]}
            )
            h, w = im[0].shape[:2]
            x = torch.empty((len(im), h, w, 3), dtype=torch.uint8, device=self.device)
            for i, frame in enumerate(im):
                x[i].copy_(torch.from_numpy(frame))
            x = x.permute(0, 3, 1, 2).flip(1).float()  # BHWC BGR -> BCHW RGB
            new_w, new_h = p["new_unpad"]
            if (new_h, new_w) != (h, w):
                x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            x = F.pad(x, (p["left"], p["right"], p["top"], p["bottom"]), value=114.0).div_(255)
            x = x.half() if self.model.fp16 else x
            if self.args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            return x

    return OnCardPredictor


def people(video: Path, frames: int = 24, conf: float = 0.4) -> list[list[float]]:
    """Person boxes (x1, y1, x2, y2) on a few frames spread over the video: `calibrate` measures the pitch
    with the players' height. Uses the detection profile of this PC (see hardware.py)."""
    import cv2
    from ultralytics import YOLO

    from .hardware import resolve, weights

    profile = resolve("auto")
    detector = YOLO(weights(profile.model))
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    boxes = []
    for index in np.linspace(0.03 * total, 0.97 * total, frames).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        result = detector.predict(
            frame,
            classes=[PERSON],
            conf=conf,
            imgsz=profile.imgsz,
            device=profile.device,
            verbose=False,
            **_precision(profile.half),
        )[0]
        boxes.extend(result.boxes.xyxy.tolist())
    capture.release()
    return boxes


def frame_count(video: Path) -> int:
    import cv2

    capture = cv2.VideoCapture(str(video))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return count


def detect(
    video,
    out_csv: Path,
    model: str = "yolo11m.pt",
    conf: float = DETECT_MIN_CONF,
    imgsz: int = 1280,
    stride: int = 1,
    device: str | None = None,
    half: bool = False,
) -> Path:
    """Writes every person and ball box scoring at least `conf` to out_csv (detections.csv), without tracking.
    stride = analyse 1 frame out of `stride` (2 halves the time; `frame` and `time` stay those of the video).
    video = one video, or the pieces of one recording in order (the chapters of an action camera, or their
    folder): `frame` and `time` go on from one piece to the next, as in the copy `prepare` joins them into.
    Detecting on the camera's own files while they are there sees more of the ball than on the lighter copy."""
    import cv2
    from ultralytics import YOLO

    from .video import pieces

    videos = pieces(video)
    from .hardware import weights

    detector = YOLO(weights(model))  # downloaded on first use, into NitoMatch's models folder
    # frames letterboxed on the card named (the profiles name one); channels-last memory, the layout its tensor cores
    # read best, only where half precision is proven (CUDA, ROCm)
    on_card = {"predictor": _on_card_predictor(), "channels_last": half} if device not in (None, "cpu") else {}
    fps = cv2.VideoCapture(str(videos[0])).get(cv2.CAP_PROP_FPS) or 25.0
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    part = out_csv.with_name(out_csv.name + ".part")  # renamed at the end: a stopped run leaves the old file
    with part.open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(DETECTION_FIELDS)
        first, said = 0, None
        for piece in videos:
            if len(videos) > 1:
                print(f"  {piece.name}: from frame {first}", flush=True)
            results = detector.predict(
                source=str(piece),
                stream=True,
                classes=[PERSON, BALL],
                conf=conf,
                imgsz=imgsz,
                vid_stride=stride,
                device=device,
                verbose=False,
                **_precision(half),
                **on_card,
            )
            read = 0
            for n, result in enumerate(results):
                read = n + 1
                frame_no = first + n * stride
                boxes = result.boxes
                for (x1, y1, x2, y2), cls, score in zip(
                    boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist()
                ):
                    rows.writerow(
                        [
                            frame_no,
                            round(frame_no / fps, 3),
                            "ball" if cls == BALL else "person",
                            round(score, 3),
                            round(x1, 1),
                            round(y1, 1),
                            round(x2, 1),
                            round(y2, 1),
                        ]
                    )
                if said is None or frame_no - said >= 250 * stride:
                    said = frame_no
                    print(f"  frame {frame_no} ({frame_no / fps:.0f} s)", flush=True)
            # the next piece goes on where this one ends: the frames really read, when every one of them was
            first += read if stride == 1 else frame_count(piece)
    part.replace(out_csv)
    return out_csv


def preview(video: Path, tracks_csv: Path, out_video: Path, label=None) -> Path:
    """Annotated video: each followed player with their track id (or `label(track_id, frame)`, e.g. their name),
    the ball in yellow, people not followed in grey."""
    import cv2

    boxes = defaultdict(list)
    with tracks_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            boxes[int(row["frame"])].append(
                (int(row["track_id"]), row["kind"], *(int(float(row[k])) for k in ("x1", "y1", "x2", "y2")))
            )
    stride = (int(np.gcd.reduce(list(boxes))) if boxes else 1) or 1  # tracks.csv only has the analysed frames
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    writer, frame_no = None, -1
    while True:
        ok, image = capture.read()
        frame_no += 1
        if not ok:
            break
        if frame_no % stride:
            continue
        for track_id, kind, x1, y1, x2, y2 in boxes.get(frame_no, []):
            if kind == "ball":
                cv2.circle(image, ((x1 + x2) // 2, (y1 + y2) // 2), max(6, (x2 - x1)), (0, 220, 255), 2)
            elif track_id < 0:
                cv2.rectangle(image, (x1, y1), (x2, y2), (150, 150, 150), 1)
            else:
                colour = tuple(int(c) for c in np.random.default_rng(track_id).integers(60, 256, 3))
                cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
                text = label(track_id, frame_no) if label else str(track_id)
                cv2.putText(image, text, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        if writer is None:
            out_video.parent.mkdir(parents=True, exist_ok=True)
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))
        writer.write(image)
    capture.release()
    if writer:
        writer.release()
    return out_video
