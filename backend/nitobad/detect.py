"""Person + pose detection, on the graphics card when there is one.

The pose model is settings.pose_model: Ultralytics' YOLO pose (`yolo11m-pose.pt`, the default) or RF-DETR's keypoint
model (`rfdetr-keypoint`, the default with NITOMATCH_DETECTOR=rfdetr); see nitobad/detectors. Both give the 17 COCO
keypoints, so everything after the detection is the same."""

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
    shoes: np.ndarray | None = None  # colour histogram of the shoes, for partners in the same kit (tracker.fix_swaps)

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


def shoes(frame: np.ndarray, bbox: np.ndarray, kpts: np.ndarray) -> np.ndarray | None:
    """HSV colour histogram around the ankles seen: what tells two partners in the same kit apart."""
    H, W = frame.shape[:2]
    h = bbox[3] - bbox[1]
    total = np.zeros(72, np.float32)
    for x, y, conf in kpts[[L_ANK, R_ANK]]:
        if conf < 0.4:
            continue
        x1, x2 = int(max(0, x - 0.05 * h)), int(min(W, x + 0.05 * h))
        y1, y2 = int(max(0, y - 0.02 * h)), int(min(H, y + 0.07 * h))
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
        total += cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 3], [0, 180, 0, 256, 0, 256]).flatten()
    return total / total.sum() if total.sum() > 0 else None


def appearance_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Hellinger distance in [0, 1]; 0.5 when unknown."""
    if a is None or b is None:
        return 0.5
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))) / max(np.sqrt(a.sum() * b.sum()), 1e-9))
    return float(np.sqrt(max(0.0, 1.0 - bc)))


# RF-DETR's keypoint model gives the same person twice now and then (YOLO's own step removes them): a second box
# covering this much of a better one (IoU) is dropped
RFDETR_DUPLICATES = 0.7


class PoseDetector:
    """The pose model, YOLO or RF-DETR by its name (shared, thread-safe)."""

    _instance: "PoseDetector | None" = None
    _lock = threading.Lock()

    def __init__(
        self,
        model_name: str | None = None,
        imgsz: int | None = None,
        conf: float | None = None,
        half: bool | None = None,
    ):
        """`half`: half precision for YOLO, whatever the device's own choice (None)."""
        from . import device
        from .detectors import family

        self.model_name = model_name or settings.pose_model
        self.imgsz = imgsz or settings.pose_imgsz
        self.conf = conf or settings.pose_conf
        self.rfdetr = family(self.model_name) == "rfdetr"
        self.infer_lock = threading.Lock()
        if self.rfdetr:
            from .detectors.rfdetr import Detector

            self.model = Detector.shared(self.model_name, self.imgsz)
            return
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset

        from .detectors.yolo import device_name, on_card_predictor

        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        weights = Path(attempt_download_asset(MODELS_DIR / self.model_name))
        self.model = YOLO(str(weights))
        chosen = device.current()
        self.device = device_name(chosen)
        self.half = chosen.half if half is None else half
        # channels-last memory: the layout the card's tensor cores read best (12 to 20 % faster
        # on an RTX 4060); only where half precision is proven (CUDA, ROCm)
        self.channels_last = chosen.half
        # the frames letterboxed on the card rather than by OpenCV while the card waits
        self.predictor = on_card_predictor(pose=True) if chosen.accelerated else None

    @classmethod
    def shared(cls) -> "PoseDetector":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _found(
        self, frames: list[np.ndarray], imgsz: int | None = None, small: int | None = None
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """For each frame: the people's boxes (n, 4), scores (n,) and keypoints (n, 17, 3)."""
        if self.rfdetr:
            from .detectors import PERSON
            from .detectors.rfdetr import Detector

            model = Detector.shared(self.model_name, small) if small else self.model
            found = model.find(frames, self.conf, (PERSON,), duplicates=RFDETR_DUPLICATES)
            return [(seen.xyxy, seen.conf, seen.points) for seen in found]
        with self.infer_lock:
            # quantize=16: half precision (Ultralytics' name for it since `half` was deprecated)
            results = self.model.predict(
                frames,
                imgsz=imgsz or self.imgsz,
                conf=self.conf,
                device=self.device,
                quantize=16 if self.half else None,
                channels_last=self.channels_last,
                classes=[0],
                verbose=False,
                predictor=self.predictor,
            )
        out = []
        for res in results:
            if res.boxes is None or not len(res.boxes):
                out.append((np.zeros((0, 4)), np.zeros(0), np.zeros((0, 17, 3), np.float32)))
                continue
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            if res.keypoints is not None and res.keypoints.data is not None:
                kpts = res.keypoints.data.cpu().numpy()
            else:
                kpts = np.zeros((len(boxes), 17, 3), dtype=np.float32)
            out.append((boxes, confs, kpts))
        return out

    def detect(
        self, frames: list[np.ndarray], imgsz: int | None = None, small: int | None = None
    ) -> list[list[Detection]]:
        """The people of each frame. `imgsz`: the size YOLO reads small pictures at (zooms on a player), when the
        model's own would only enlarge them more; `small`: the same for RF-DETR, which otherwise reads everything at
        its own (another copy of the model on the card, for that size)."""
        out: list[list[Detection]] = []
        for frame, (boxes, confs, kpts) in zip(frames, self._found(frames, imgsz, small)):
            dets: list[Detection] = []
            for b, c, k in zip(boxes, confs, kpts):
                d = Detection(bbox=np.asarray(b, np.float64), conf=float(c), kpts=np.asarray(k, np.float32))
                d.foot_img = foot_point(d.bbox, d.kpts)
                d.app = appearance(frame, d.bbox, d.kpts)
                d.shoes = shoes(frame, d.bbox, d.kpts)
                dets.append(d)
            out.append(dets)
        return out
