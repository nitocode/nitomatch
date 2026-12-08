"""Person + pose detection (YOLO pose, runs locally on the graphics card when there is one)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import MODELS_DIR, settings

# COCO keypoint indices
NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 5, 6, 11, 12, 13, 14, 15, 16
LEG_TORSO = 1.85  # hip-to-floor over shoulder-to-hip, standing
SKELETON = [
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 5),
    (0, 6),
]


@dataclass
class Detection:
    bbox: np.ndarray  # (4,) x1, y1, x2, y2 in pixels
    conf: float
    kpts: np.ndarray  # (17, 3) x, y, confidence
    foot_img: np.ndarray = field(default_factory=lambda: np.zeros(2))  # ground contact point (px)
    court: np.ndarray = field(default_factory=lambda: np.zeros(2))  # ground contact point (m)
    app: np.ndarray | None = None  # appearance descriptor (colour histogram)

    def to_json(self) -> dict:
        return {
            "bbox": [round(float(v), 1) for v in self.bbox],
            "conf": round(float(self.conf), 3),
            "court": [round(float(v), 3) for v in self.court],
        }


def foot_point(bbox: np.ndarray, kpts: np.ndarray, kpt_conf: float = 0.35) -> np.ndarray:
    """Best estimate of where the player stands on the floor, in image pixels."""
    x1, y1, x2, y2 = bbox
    h = y2 - y1
    ank = kpts[[L_ANK, R_ANK]]
    good = ank[:, 2] > kpt_conf
    if good.all():
        # midpoint of both ankles, pushed down a little: ankles sit ~8 cm above the floor
        x = float(ank[:, 0].mean())
        y = float(max(ank[:, 1].max(), ank[:, 1].mean() + 0.03 * h))
        return np.array([x, min(y + 0.02 * h, y2)])
    if good.any():
        a = ank[good][0]
        return np.array([float(a[0]), float(min(a[1] + 0.04 * h, y2))])
    # No ankle seen: the legs are hidden (a partner, the net, the edge of the picture) and the
    # bottom of the box may be the waist, which would put the player metres too far on the
    # floor. The legs are then measured from what is seen: the shin is about as long as the
    # thigh, the legs about LEG_TORSO torsos. Never above the bottom of the box.
    hip, knee, sho = kpts[[L_HIP, R_HIP]], kpts[[L_KNEE, R_KNEE]], kpts[[L_SHO, R_SHO]]
    if (hip[:, 2] > 0.5).all():
        hp = hip[:, :2].mean(axis=0)
        if (knee[:, 2] > 0.5).all():
            kn = knee[:, :2].mean(axis=0)
            thigh = float(np.linalg.norm(kn - hp))
            if thigh > 2:
                return np.array([float(kn[0]), float(max(kn[1] + 1.05 * thigh, y2))])
        if (sho[:, 2] > 0.5).all():
            torso = float(np.linalg.norm(hp - sho[:, :2].mean(axis=0)))
            if torso > 4:
                return np.array([float(hp[0]), float(max(hp[1] + LEG_TORSO * torso, y2))])
    return np.array([(x1 + x2) / 2, y2])


def appearance(frame: np.ndarray, bbox: np.ndarray, kpts: np.ndarray) -> np.ndarray | None:
    """HSV colour histogram of the torso and shorts: a cheap re-identification cue."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    if w < 6 or h < 12:
        return None
    sho, hip, knee = kpts[[L_SHO, R_SHO]], kpts[[L_HIP, R_HIP]], kpts[[L_KNEE, R_KNEE]]
    if (sho[:, 2] > 0.4).all() and (hip[:, 2] > 0.4).all():
        tx1 = min(sho[:, 0].min(), hip[:, 0].min())
        tx2 = max(sho[:, 0].max(), hip[:, 0].max())
        ty1, ty2 = sho[:, 1].mean(), hip[:, 1].mean()
        ly2 = knee[:, 1].mean() if (knee[:, 2] > 0.4).all() else ty2 + 0.5 * (ty2 - ty1)
    else:
        tx1, tx2 = x1 + 0.25 * w, x2 - 0.25 * w
        ty1, ty2 = y1 + 0.2 * h, y1 + 0.5 * h
        ly2 = y1 + 0.68 * h
    hists = []
    for ax1, ay1, ax2, ay2 in ((tx1, ty1, tx2, ty2), (tx1, ty2, tx2, ly2)):
        ix1, iy1 = int(max(0, ax1)), int(max(0, ay1))
        ix2, iy2 = int(min(W, ax2)), int(min(H, ay2))
        if ix2 - ix1 < 3 or iy2 - iy1 < 3:
            hists.append(np.full(72, 1 / 72, dtype=np.float32))
            continue
        hsv = cv2.cvtColor(frame[iy1:iy2, ix1:ix2], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 3], [0, 180, 0, 256, 0, 256]).flatten()
        hists.append(hist / max(hist.sum(), 1e-6))
    return np.concatenate([hists[0] * 0.6, hists[1] * 0.4]).astype(np.float32)


def appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Hellinger distance in [0, 1]; 0.5 when unknown."""
    if a is None or b is None:
        return 0.5
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))) / max(np.sqrt(a.sum() * b.sum()), 1e-9))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


def _letterbox_on_device_predictor():
    """Ultralytics' pose predictor, letterboxing a batch on the graphics card.

    The stock predictor resizes and pads every image on the processor (OpenCV), then sends
    the result to the card: a few milliseconds a frame for a 1080p picture, during which the
    card waits. This one sends the decoded frames as they are (bytes, the smallest form) and
    resizes and pads them there. Same geometry as Ultralytics' LetterBox (its own parameters
    are used), so the boxes and keypoints are scaled back by Ultralytics as before; the
    pixels differ only by OpenCV's rounding to whole values. Images of different sizes, or no
    graphics card, go the stock way.

    Built on first use: importing Ultralytics costs a second."""
    import torch
    import torch.nn.functional as F
    from ultralytics.data.augment import LetterBox
    from ultralytics.models.yolo.pose import PosePredictor

    class OnDevicePosePredictor(PosePredictor):
        def preprocess(self, im):
            if isinstance(im, torch.Tensor) or self.device.type == "cpu" or len({x.shape for x in im}) != 1:
                return super().preprocess(im)
            # the stock pre_transform's choice: the smallest rectangle when the batch has one size
            auto = bool(self.args.rect) and not self.scale_fill and self.model.format == "pt"
            p = LetterBox(self.imgsz, auto=auto, scale_fill=self.scale_fill, stride=self.model.stride).get_params(
                {"img": im[0]}
            )
            h, w = im[0].shape[:2]
            x = torch.empty((len(im), h, w, 3), dtype=torch.uint8, device=self.device)
            for i, frame in enumerate(im):
                x[i].copy_(torch.from_numpy(frame))  # a crop is a strided view: torch copies what it needs
            x = x.permute(0, 3, 1, 2).flip(1).float()  # BHWC BGR -> BCHW RGB
            new_w, new_h = p["new_unpad"]
            if (new_h, new_w) != (h, w):
                x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)
            x = F.pad(x, (p["left"], p["right"], p["top"], p["bottom"]), value=114.0).div_(255)
            x = x.half() if self.model.fp16 else x
            if self.args.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            return x

    return OnDevicePosePredictor


class PoseDetector:
    """Thin wrapper around an Ultralytics YOLO pose model (shared, thread-safe)."""

    _instance: "PoseDetector | None" = None
    _lock = threading.Lock()

    def __init__(self, model_name: str | None = None, imgsz: int | None = None, conf: float | None = None):
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        from . import device

        model_name = model_name or settings.pose_model
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        weights = Path(attempt_download_asset(MODELS_DIR / model_name))
        self.model = YOLO(str(weights))
        chosen = device.current()
        self.device = chosen.ultralytics
        self.half = chosen.half
        # channels-last memory: the layout the card's tensor cores read best (12 to 20 % faster
        # on an RTX 4060); only where half precision is proven (CUDA, ROCm)
        self.channels_last = chosen.half
        self.predictor = _letterbox_on_device_predictor() if chosen.accelerated else None
        self.imgsz = imgsz or settings.pose_imgsz
        self.conf = conf or settings.pose_conf
        self.infer_lock = threading.Lock()

    @classmethod
    def shared(cls) -> "PoseDetector":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def detect(self, frames: list[np.ndarray]) -> list[list[Detection]]:
        with self.infer_lock:
            # quantize=16: half precision (Ultralytics' name for it since `half` was deprecated)
            results = self.model.predict(
                frames,
                imgsz=self.imgsz,
                conf=self.conf,
                device=self.device,
                quantize=16 if self.half else None,
                channels_last=self.channels_last,
                classes=[0],
                verbose=False,
                predictor=self.predictor,
            )
        out: list[list[Detection]] = []
        for frame, res in zip(frames, results):
            dets: list[Detection] = []
            if res.boxes is not None and len(res.boxes):
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                if res.keypoints is not None and res.keypoints.data is not None:
                    kpts = res.keypoints.data.cpu().numpy()
                else:
                    kpts = np.zeros((len(boxes), 17, 3), dtype=np.float32)
                for b, c, k in zip(boxes, confs, kpts):
                    d = Detection(bbox=b.astype(np.float64), conf=float(c), kpts=k.astype(np.float32))
                    d.foot_img = foot_point(d.bbox, d.kpts)
                    d.app = appearance(frame, d.bbox, d.kpts)
                    dets.append(d)
            out.append(dets)
        return out
