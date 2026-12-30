"""The racket itself, found on zooms of the hitter around each contact.

The wrists alone do not tell which hand plays: a stretched forehand throws the other arm out just as far, and the
players carry the racket in either hand between the shots. The racket does: the hand that holds it when the ball is
met is the racket hand, and the side of the body it is on is the side the ball is met on. The object detector of the
chosen family (YOLO or RF-DETR, COCO's "tennis racket") finds it on a zoom, even at the far end of the court.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from nitobad.cancel import checkpoint
from nitobad.video import Capture

MODELS = {"yolo": "yolo11m.pt", "rfdetr": "rfdetr-large"}
RACKET = 38  # COCO's tennis racket, in YOLO's numbering
AT_S = (-0.2, -0.13, -0.065, 0.0, 0.065)  # looked at, seconds from the contact
ZOOM = 640  # pixels of a zoom
AROUND = 1.9  # of the player's height: the zoom's side
LEAST = 0.15
REACH = 0.22  # body heights between a wrist and the racket it holds
SAME = 0.04  # body heights: boxes this close, of the same size, are the same thing
STILL = 3  # other boxes at the same place of the picture, at any time: a chair, a fence post
L_SHO, R_SHO, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12


@dataclass
class Seen:
    """A racket in a hitter's hands."""

    dt: float  # seconds from the contact
    out: float  # its middle, to the player's right of the body, in body heights
    hold: float  # how much closer to the right wrist than to the left one it is (body heights)
    conf: float


class Finder:
    """The object detector of the family in use: rackets' boxes and scores on zooms."""

    def __init__(self):
        from nitobad import device
        from nitobad.detectors import chosen, family, fetch

        self.model = MODELS[chosen()]
        self.rfdetr = family(self.model) == "rfdetr"
        if self.rfdetr:
            from nitobad.detectors.rfdetr import Detector

            self.net = Detector.shared(self.model)
            return
        from ultralytics import YOLO

        from nitobad.detectors.yolo import device_name

        self.net = YOLO(str(fetch(self.model)))
        self.device, self.half = device_name(device.current()), device.current().half

    def __call__(self, zooms: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        if self.rfdetr:
            return [(r.xyxy, r.conf) for r in self.net.find(zooms, LEAST, (RACKET,))]
        got = self.net.predict(zooms, imgsz=ZOOM, conf=LEAST, classes=[RACKET], device=self.device,
                               quantize=16 if self.half else None, verbose=False)  # fmt: skip
        return [(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) for r in got]


def _still(found: list[tuple[np.ndarray, float]]) -> list[bool]:
    """For every box found in the video ((4,) of the picture, the player's height): whether the same box is there
    again and again. A racket around a contact never is."""
    if not found:
        return []
    b = np.array([f[0] for f in found])
    tol = SAME * np.array([f[1] for f in found])
    return [bool((np.abs(b - b[i]).max(axis=1) < tol[i]).sum() > STILL) for i in range(len(b))]


def held(boxes: np.ndarray, conf: np.ndarray, kpts: np.ndarray, tall: float, right: float) -> Seen | None:
    """The racket the player holds among the boxes found (same picture as `kpts`): the surest one a wrist touches.
    `right`: 1 when the player's right is the picture's right (back to the camera), -1 when it is its left."""
    body = [kpts[j, :2] for j in (L_SHO, R_SHO, L_HIP, R_HIP) if kpts[j, 2] > 0.3]
    if len(body) < 2 or max(kpts[L_WR, 2], kpts[R_WR, 2]) < 0.3:
        return None
    mid = np.mean(body, axis=0)
    best = None
    for b, c in zip(boxes, conf):
        d = [
            float(np.hypot(*(np.clip(kpts[w, :2], b[:2], b[2:]) - kpts[w, :2]))) / tall if kpts[w, 2] > 0.2 else 1.0
            for w in (L_WR, R_WR)
        ]
        if min(d) > REACH or (b[2] - b[0]) > 1.1 * tall:
            continue
        if best is None or c > best.conf:
            best = Seen(0.0, right * (float(b[0] + b[2]) / 2 - float(mid[0])) / tall, d[0] - d[1], float(c))
    return best


def look(video: Path, hits: list, players, shake, sps: float, step: int, finder=None, progress=None) -> None:
    """Sets hit.rackets for every hit: the rackets seen in the hitter's hands around the contact."""
    want: dict[int, list] = {}
    n = players.bbox.shape[1]
    for h in hits:
        h.rackets = []
        for dt in AT_S:
            f = int(round(h.f + dt * sps))
            if 0 <= f < n and np.isfinite(players.bbox[h.slot, f, 0]) and np.isfinite(players.kpts[h.slot, f]).all():
                want.setdefault(f, []).append((h, (f - h.f) / sps))
    if not want:
        return
    finder = finder or Finder()
    cap = Capture(video)
    cur, zooms, about = -1, [], []
    seen, places = [], []  # every zoom's boxes, and where they are in the (steadied) picture

    def flush():
        checkpoint()
        for (boxes, conf), (*who, M) in zip(finder(zooms), about):
            seen.append((boxes, conf, who))
            a = M[0, 0]
            places.extend((((b.reshape(2, 2) - M[:, 2]) / a).ravel(), who[3] / a) for b in np.asarray(boxes, float))
        zooms.clear()
        about.clear()

    try:
        for i, f in enumerate(sorted(want)):
            at = f * step
            if cur < 0 or at < cur or at - cur > 90:  # a jump costs a few dozen pictures read
                cap.set(cv2.CAP_PROP_POS_FRAMES, at)
                cur = at
            while cur < at:
                cap.grab()
                cur += 1
            ok, frame = cap.read()
            cur += 1
            if not ok:
                cur = -1
                continue
            for h, dt in want[f]:
                b = players.bbox[h.slot, f].astype(np.float64)
                k = players.kpts[h.slot, f].astype(np.float64).copy()
                if shake is not None and shake.moving:
                    if not shake.ok(f):
                        continue
                    b = np.asarray(shake.to_frame(f, b.reshape(2, 2))).ravel()
                    k[:, :2] = shake.to_frame(f, k[:, :2])
                tall = float(b[3] - b[1])
                side = max(tall, float(b[2] - b[0])) * AROUND
                a = ZOOM / max(side, 8.0)
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2 - 0.1 * side  # the arms go up more than down
                M = np.array([[a, 0, ZOOM / 2 - cx * a], [0, a, ZOOM / 2 - cy * a]])
                how = cv2.INTER_AREA if a < 1 else cv2.INTER_CUBIC
                zooms.append(cv2.warpAffine(frame, M, (ZOOM, ZOOM), flags=how, borderValue=(114, 114, 114)))
                k[:, :2] = k[:, :2] @ M[:, :2].T + M[:, 2]
                about.append((h, dt, k, tall * a, 1.0 if h.end == 0 else -1.0, M))
                if len(zooms) >= 16:
                    flush()
            if progress is not None and i % 50 == 0:
                progress(i / len(want))
        if zooms:
            flush()
    finally:
        cap.release()
    # a moving camera moves the chairs too
    still = iter(_still(places) if shake is None or not shake.moving else [False] * len(places))
    for boxes, conf, (h, dt, k, tall, right) in seen:
        keep = np.array([not next(still) for _ in range(len(boxes))], bool)
        got = held(boxes[keep], conf[keep], k, tall, right) if len(boxes) else None
        if got is not None:
            got.dt = dt
            h.rackets.append(got)
