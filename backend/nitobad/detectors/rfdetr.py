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
