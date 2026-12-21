"""RF-DETR (Roboflow, Apache-2.0): people and ball boxes, and the people's 17 COCO keypoints with its keypoint model.

The weights are downloaded on first use into NitoMatch's models folder (MODELS_DIR), each checked against the
checksum RF-DETR publishes for it. The model runs on the device every sport uses (nitobad.device), in half precision
where it is proven (CUDA, ROCm). Frames come in as OpenCV gives them (BGR); boxes go out in the frame's pixels.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from . import COCO_IDS

# name -> (RF-DETR class, weights file, input size it was trained at; any multiple of `patch` works)
MODELS = {
    "rfdetr-nano": ("RFDETRNano", "rf-detr-nano.pth", 384, 32),
    "rfdetr-small": ("RFDETRSmall", "rf-detr-small.pth", 512, 32),
    "rfdetr-medium": ("RFDETRMedium", "rf-detr-medium.pth", 576, 32),
    "rfdetr-large": ("RFDETRLarge", "rf-detr-large-2026.pth", 704, 32),
    "rfdetr-keypoint": ("RFDETRKeypointPreview", "rf-detr-keypoint-preview-xlarge.pth", 576, 24),
}
YOLO_CLASS = {coco: index for index, coco in enumerate(COCO_IDS)}  # COCO category id -> YOLO's class number
DUPLICATE_IOU = 0.7  # a second box of the same class covering this much of a better one is the same object

# RF-DETR resizes every picture to its square input without keeping its shape: a 16:9 picture is squeezed to 56 % of
# its width. People far away, a few pixels wide, then score under what a person needs: on a wide 4K view of an
# eleven-a-side match, 241 of the 897 people on the pitch had no box (49 pictures counted by eye), and a larger
# input (1600, 1920 px) changed nothing. Looked at in tiles about as wide as tall, each at the size the model was
# trained at, all of them have one: see `Detector.find_in_tiles`.
TILE_SHARE = 1 / 12  # neighbouring tiles share this much of the picture's width (and as many pixels in height)
TILE_CUT = 0.01  # a box ending this close to an inner edge of its tile (share of the tile's longer side) is cut by it
SAME_IOU = 0.6  # two boxes of one class found in two tiles, sharing this much (IoU), are the same thing
SAME_BALL_IOU = 0.3  # ...a ball is a few pixels wide: one pixel of difference takes a lot of its box away
PIECE_INSIDE = 0.7  # a cut box this much inside a whole one is a piece of what the whole one shows
PIECES_SHARED = 0.5  # two boxes cut by two tiles, one this much inside the other, are two pieces of one thing


@dataclass
class Found:
    """What one frame shows: boxes (n, 4) x1 y1 x2 y2, classes (n,) in YOLO's numbering (person 0, ball 32),
    scores (n,), and for the keypoint model points (n, 17, 3): x, y, confidence."""

    xyxy: np.ndarray
    cls: np.ndarray
    conf: np.ndarray
    points: np.ndarray | None = None


def size_for(model: str, wanted: int) -> int:
    """The input size RF-DETR accepts nearest to `wanted` (a multiple of its patch grid)."""
    patch = MODELS[model][3]
    return max(patch, int(round(wanted / patch)) * patch)


def trained_size(model: str) -> int:
    """The input size a model was trained at: what a tile is looked at with."""
    return MODELS[model][2]


def tiles(
    width: int, height: int, across: tuple[int, int], share: float = TILE_SHARE
) -> list[tuple[int, int, int, int]]:
    """`across` = (columns, rows) tiles of one size (x0, y0, x1, y1) covering a picture, row by row, neighbours
    sharing a band at least `share` of the picture's width wide."""
    columns, rows = across
    band = round(share * width)
    wide = min(width, -(-(width + (columns - 1) * band) // columns))
    tall = min(height, -(-(height + (rows - 1) * band) // rows))
    lefts = [round(c * (width - wide) / max(columns - 1, 1)) for c in range(columns)]
    tops = [round(r * (height - tall) / max(rows - 1, 1)) for r in range(rows)]
    return [(x, y, x + wide, y + tall) for y in tops for x in lefts]


def joined(parts: list[tuple[Found, tuple[int, int, int, int]]], width: int, height: int) -> Found:
    """What a picture shows, from what each of its tiles shows (`parts`: the boxes found in a tile, in the tile's
    own pixels, and where the tile is). Something standing in the band two tiles share is found twice: the whole
    boxes are kept first, the best first, and a box is left out when a kept one of its class is the same thing, or
    when it is cut by its tile and mostly inside a whole one. Two boxes cut by two tiles, one mostly inside the
    other, are the two pieces of something wider than the band: one box around both."""
    from . import BALL

    if not parts:
        return Found(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0))
    places = np.array([place for _, place in parts], float).reshape(-1, 4)
    tile = np.concatenate([np.full(len(found.conf), k) for k, (found, _) in enumerate(parts)]).astype(int)
    own = places[tile]
    boxes = np.concatenate([np.asarray(found.xyxy, float).reshape(-1, 4) for found, _ in parts]) + own[:, [0, 1, 0, 1]]
    cls = np.concatenate([np.asarray(found.cls, int).reshape(-1) for found, _ in parts])
    conf = np.concatenate([np.asarray(found.conf, float).reshape(-1) for found, _ in parts])
    edge = TILE_CUT * np.maximum(own[:, 2] - own[:, 0], own[:, 3] - own[:, 1])
    cut = (
        ((own[:, 0] > 0) & (boxes[:, 0] <= own[:, 0] + edge))
        | ((own[:, 1] > 0) & (boxes[:, 1] <= own[:, 1] + edge))
        | ((own[:, 2] < width) & (boxes[:, 2] >= own[:, 2] - edge))
        | ((own[:, 3] < height) & (boxes[:, 3] >= own[:, 3] - edge))
    )
    # only what reaches into another tile can have been found twice
    reach = (
        (boxes[:, None, 0] < places[None, :, 2])
        & (boxes[:, None, 2] > places[None, :, 0])
        & (boxes[:, None, 1] < places[None, :, 3])
        & (boxes[:, None, 3] > places[None, :, 1])
    )
    reach[np.arange(len(boxes)), tile] = False
    twice = reach.any(axis=1)
    kept = []
    for i in np.lexsort((-conf, cut)):
        if not twice[i]:
            continue
        for j in kept:
            if cls[j] != cls[i]:
                continue
            w = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            h = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if w <= 0 or h <= 0:
                continue
            both = w * h
            areas = [(boxes[k, 2] - boxes[k, 0]) * (boxes[k, 3] - boxes[k, 1]) for k in (i, j)]
            if cut[i] and cut[j] and tile[i] != tile[j] and both > PIECES_SHARED * min(areas):
                boxes[j] = [*np.minimum(boxes[i, :2], boxes[j, :2]), *np.maximum(boxes[i, 2:], boxes[j, 2:])]
                break
            if both / (areas[0] + areas[1] - both) > (SAME_BALL_IOU if cls[i] == BALL else SAME_IOU):
                break
            if cut[i] and not cut[j] and both > PIECE_INSIDE * areas[0]:
                break
        else:
            kept.append(i)
    keep = np.sort(np.r_[np.flatnonzero(~twice), np.array(kept, int)])
    return Found(boxes[keep], cls[keep], conf[keep])


class Detector:
    """One RF-DETR model, loaded once per (model, size) and shared between threads: `shared(model, size)`."""

    _shared: dict = {}
    _shared_lock = threading.Lock()

    def __init__(self, model: str, size: int | None = None, device: str | None = None, half: bool | None = None):
        import rfdetr
        import torch

        from ..config import MODELS_DIR
        from ..device import current

        if model not in MODELS:
            raise SystemExit(f"unknown RF-DETR model {model!r}: {', '.join(MODELS)}")
        kind, weights, trained, _patch = MODELS[model]
        chosen = current()
        self.model = model
        self.size = size_for(model, size or trained)
        self.device = device or chosen.spec
        self.half = chosen.half if half is None else half
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        source = getattr(rfdetr, kind)(
            resolution=self.size, pretrain_weights=str(MODELS_DIR / weights), device=self.device
        )
        # an inference copy of the weights, any batch size; the source model is let go
        self.predictor = source.inference(compile=False, dtype=torch.float16 if self.half else torch.float32)
        del source
        self.points = model == "rfdetr-keypoint"
        self.lock = threading.Lock()

    @classmethod
    def shared(cls, model: str, size: int | None = None) -> Detector:
        key = (model, size_for(model, size or MODELS[model][2]))
        with cls._shared_lock:
            if key not in cls._shared:
                cls._shared[key] = cls(model, size)
            return cls._shared[key]

    def find(
        self,
        frames: list[np.ndarray],
        threshold: float,
        classes: tuple[int, ...] | None = None,
        duplicates: float = DUPLICATE_IOU,
    ) -> list[Found]:
        """What each BGR frame shows, scoring above `threshold`; `classes` (YOLO's numbering) keeps only those.
        Boxes of one class overlapping a better one by more than `duplicates` (IoU) are dropped."""
        import cv2

        if not frames:
            return []
        rgb = [cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2RGB) for f in frames]
        with self.lock:
            results = self.predictor.predict(rgb, threshold=threshold, include_source_image=False)
        if not isinstance(results, list):
            results = [results]
        return [self._read(r, classes, duplicates) for r in results]

    def find_in_tiles(
        self,
        frames: list[np.ndarray],
        threshold: float,
        classes: tuple[int, ...] | None = None,
        across: tuple[int, int] = (3, 2),
        least: dict[int, float] | None = None,
        batch: int = 8,
    ) -> list[Found]:
        """As `find`, each frame looked at tile by tile (`across` = columns, rows: see `tiles`) and its boxes put
        together again (`joined`): for pictures whose people are small, see TILE_SHARE. The model should be loaded
        at the size it was trained at (`trained_size`). `least` = the score a class needs when it is more than
        `threshold` ({class: score}): said here, because a piece of somebody is left out for a whole box of them,
        which must be one that stays. `batch` tiles go through the model at once. Boxes only: no keypoints."""
        if self.points:
            raise ValueError("tiles are for boxes: the keypoint model looks at whole pictures")
        cuts = [(n, place) for n, frame in enumerate(frames) for place in tiles(frame.shape[1], frame.shape[0], across)]
        parts: list[list] = [[] for _ in frames]
        for at in range(0, len(cuts), max(1, batch)):
            some = cuts[at : at + max(1, batch)]
            images = [frames[n][y0:y1, x0:x1] for n, (x0, y0, x1, y1) in some]
            for (n, place), found in zip(some, self.find(images, threshold, classes)):
                if least:
                    needed = np.array([least.get(int(c), threshold) for c in found.cls], float)
                    enough = found.conf >= needed
                    found = Found(found.xyxy[enough], found.cls[enough], found.conf[enough])
                parts[n].append((found, place))
        return [joined(p, frame.shape[1], frame.shape[0]) for p, frame in zip(parts, frames)]

    def _read(self, result, classes, duplicates: float) -> Found:
        import torch
        from torchvision.ops import batched_nms

        points = None
        if self.points:  # the keypoint model finds people only
            n = 0 if result is None or result.xy is None else len(result.xy)
            if not n:
                return Found(np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros((0, 17, 3), np.float32))
            xyxy = np.asarray(result.data["xyxy"], float).reshape(-1, 4)
            conf = np.asarray(result.detection_confidence, float).reshape(-1)
            cls = np.zeros(len(xyxy), int)
            xy = np.asarray(result.xy, np.float32)
            sure = result.keypoint_confidence
            sure = np.ones(xy.shape[:2], np.float32) if sure is None else np.asarray(sure, np.float32)
            points = np.concatenate([xy, sure[..., None]], axis=2)
        else:
            xyxy = np.asarray(result.xyxy, float).reshape(-1, 4)
            conf = np.asarray(result.confidence, float).reshape(-1)
            cls = np.array([YOLO_CLASS.get(int(c), -1) for c in np.asarray(result.class_id).reshape(-1)], int)
        keep = cls >= 0 if classes is None else np.isin(cls, classes)
        if len(keep):
            kept = np.flatnonzero(keep)
            best = batched_nms(
                torch.from_numpy(xyxy[kept]).float(),
                torch.from_numpy(conf[kept]).float(),
                torch.from_numpy(cls[kept]),
                duplicates,
            ).numpy()
            keep = np.sort(kept[best])
        else:
            keep = np.zeros(0, int)
        return Found(xyxy[keep], cls[keep], conf[keep], None if points is None else points[keep])
