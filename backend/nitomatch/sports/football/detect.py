"""Detects players and the ball on every frame, locally: Ultralytics YOLO, or RF-DETR when the model is one of its
(NITOMATCH_DETECTOR=rfdetr picks them, see hardware.py). The tracking is done by track.py.

Runs on the graphics card when there is one PyTorch can use, or on the CPU for quick tests: see hardware.py.
"""

import csv
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np

from .track import DETECT_MIN_CONF, DETECTION_FIELDS

PERSON, BALL = 0, 32  # COCO classes


# RF-DETR scores people on another scale than YOLO: its 0.5 is about YOLO's 0.25 (below, spectators and shadows
# come in). Its people under this score are not written; its balls are, down to `conf`, as YOLO's.
RFDETR_PERSON_CONF = 0.5


def _rfdetr(model: str, imgsz: int):
    from nitobad.detectors.rfdetr import Detector

    return Detector.shared(model, imgsz)


def _kept(found, conf: float):
    """The people and balls of one RF-DETR frame worth writing: (xyxy, class, score) rows."""
    for box, cls, score in zip(found.xyxy.tolist(), found.cls.tolist(), found.conf.tolist()):
        if score >= (RFDETR_PERSON_CONF if cls == PERSON else conf):
            yield box, cls, score


def people(video: Path, frames: int = 24, conf: float = 0.4) -> list[list[float]]:
    """Person boxes (x1, y1, x2, y2) on a few frames spread over the video: `calibrate` measures the pitch
    with the players' height. Uses the detection profile of this PC (see hardware.py)."""
    import cv2

    from nitobad.detectors import family

    from .hardware import resolve, weights

    profile = resolve("auto")
    rfdetr = family(profile.model) == "rfdetr"
    if rfdetr:
        detector = _rfdetr(profile.model, profile.imgsz)
    else:
        from ultralytics import YOLO

        from nitobad.detectors.yolo import precision

        detector = YOLO(weights(profile.model))
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    boxes = []
    for index in np.linspace(0.03 * total, 0.97 * total, frames).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            continue
        if rfdetr:
            found = detector.find([frame], max(conf, RFDETR_PERSON_CONF), classes=(PERSON,))[0]
            boxes.extend(found.xyxy.tolist())
            continue
        result = detector.predict(
            frame,
            classes=[PERSON],
            conf=conf,
            imgsz=profile.imgsz,
            device=profile.device,
            verbose=False,
            **precision(profile.half),
        )[0]
        boxes.extend(result.boxes.xyxy.tolist())
    capture.release()
    return boxes


def read_frames(video: Path, stride: int = 1, ahead: int = 16):
    """(number, BGR frame) of 1 frame out of `stride`, from the first one, decoded in a thread of its own while
    the card works on the frames before."""
    import queue
    import threading

    import cv2

    frames: queue.Queue = queue.Queue(maxsize=ahead)
    stop = threading.Event()

    def read():
        capture = cv2.VideoCapture(str(video))
        n = 0
        try:
            while not stop.is_set():
                ok, frame = capture.read()
                if not ok:
                    break
                frames.put((n, frame))
                for _ in range(stride - 1):
                    if not capture.grab():
                        return
                n += stride
        finally:
            capture.release()
            frames.put(None)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    try:
        while (item := frames.get()) is not None:
            yield item
    finally:
        stop.set()
        while thread.is_alive():  # let the reader see `stop` if it waits on a full queue
            try:
                frames.get_nowait()
            except queue.Empty:
                thread.join(0.05)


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
    tiles: tuple[int, int] | None = None,
) -> Path:
    """Writes every person and ball box scoring at least `conf` to out_csv (detections.csv), without tracking.
    stride = analyse 1 frame out of `stride` (2 halves the time; `frame` and `time` stay those of the video).
    video = one video, or the pieces of one recording in order (the chapters of an action camera, or their
    folder): `frame` and `time` go on from one piece to the next, as in the copy `prepare` joins them into.
    Detecting on the camera's own files while they are there sees more of the ball than on the lighter copy.
    tiles = (columns, rows): RF-DETR looks at each picture tile by tile, each at the size the model was trained
    at (`imgsz` is then not used). For a full-size pitch (formats.py says which matches): its players far away
    are too small for RF-DETR on the whole picture. YOLO keeps the picture's shape and finds them: not used."""
    import cv2

    from nitobad.config import settings
    from nitobad.detectors import family

    from .video import pieces

    videos = pieces(video)
    if family(model) == "rfdetr":
        batch = max(1, settings.batch_size)
        if tiles:
            from nitobad.detectors.rfdetr import trained_size

            detector = _rfdetr(model, trained_size(model))

            def find(frames):
                return detector.find_in_tiles(
                    frames, conf, classes=(PERSON, BALL), across=tiles, least={PERSON: RFDETR_PERSON_CONF}, batch=batch
                )
        else:
            detector = _rfdetr(model, imgsz)

            def find(frames):
                return detector.find(frames, conf, classes=(PERSON, BALL))

        def boxes_of(piece: Path):
            """(index of the frame read, [(xyxy, class, score)]) for each frame analysed."""
            numbers, frames = [], []
            for number, frame in chain(read_frames(piece, stride), [(None, None)]):  # None: flush the rest
                if frame is not None:
                    numbers.append(number // stride)
                    frames.append(frame)
                if frames and (len(frames) == batch or frame is None):
                    for n, found in zip(numbers, find(frames)):
                        yield n, list(_kept(found, conf))
                    numbers, frames = [], []
    else:
        from ultralytics import YOLO

        from nitobad.detectors.yolo import on_card_predictor, precision

        from .hardware import weights

        detector = YOLO(weights(model))  # downloaded on first use, into NitoMatch's models folder
        # frames letterboxed on the card named (the profiles name one); channels-last memory, the layout its tensor
        # cores read best, only where half precision is proven (CUDA, ROCm)
        on_card = {"predictor": on_card_predictor(), "channels_last": half} if device not in (None, "cpu") else {}

        def boxes_of(piece: Path):
            results = detector.predict(
                source=str(piece),
                stream=True,
                classes=[PERSON, BALL],
                conf=conf,
                imgsz=imgsz,
                vid_stride=stride,
                device=device,
                verbose=False,
                **precision(half),
                **on_card,
            )
            for n, result in enumerate(results):
                boxes = result.boxes
                yield n, zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(), boxes.conf.tolist())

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
            read = 0
            for n, found in boxes_of(piece):
                read = n + 1
                frame_no = first + n * stride
                for (x1, y1, x2, y2), cls, score in found:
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
