"""The 3D camera of a tennis video, from the court calibration (badminton's camera.py with the tennis court).

Square pixels, principal point in the middle: the focal length is the one unknown of K. It comes from the court
homography (Zhang's planar calibration, one view), then is refined on the net's white tape (0.914 m in the middle,
1.07 m at the posts), the brightest thin ridge of the median picture where the net should be. With K, R, t any
point of the court (metres, z up) projects to the picture: what the ball's 3D flights need.
"""

from __future__ import annotations

import cv2
import numpy as np

from nitobad.camera import Camera as _BadmintonCamera
from nitobad.camera import background_image  # noqa: F401  (re-exported for the pipeline)

from .court import CORNERS, NET_CENTRE_H, NET_POST_H, NET_Y, POST_OUT, WIDTH, Court


def net_height(x):
    """Height of the tape across the court, posts 0.914 m outside the doubles sidelines (sag in the middle)."""
    half = WIDTH / 2 + POST_OUT
    u = (np.asarray(x, dtype=np.float64) - WIDTH / 2) / half
    return NET_CENTRE_H + (NET_POST_H - NET_CENTRE_H) * u**2


class Camera(_BadmintonCamera):
    @classmethod
    def from_focal(cls, court: Court, width: int, height: int, f: float, source: str = "homography") -> Camera:
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        obj = np.hstack([CORNERS, np.zeros((4, 1))])
        img = court.image_corners.astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError("camera pose failed")
        R = cv2.Rodrigues(rvec)[0]
        t = tvec.ravel().astype(np.float64)
        if (-R.T @ t)[2] < 0:
            R = R.copy()
            R[:, 2] = -R[:, 2]
        cam = cls(K=K, R=R, t=t, width=width, height=height, source=source)
        cam.corner_error = float(np.mean(np.linalg.norm(cam.project(obj) - img, axis=1)))
        return cam

    def net_polyline(self, n: int = 24) -> dict:
        x = np.linspace(-POST_OUT, WIDTH + POST_OUT, n)
        tape = np.stack([x, np.full(n, NET_Y), net_height(x)], axis=1)
        posts = [
            np.array([[-POST_OUT, NET_Y, 0], [-POST_OUT, NET_Y, NET_POST_H]]),
            np.array([[WIDTH + POST_OUT, NET_Y, 0], [WIDTH + POST_OUT, NET_Y, NET_POST_H]]),
        ]
        return {"tape": self.project(tape).tolist(), "posts": [self.project(p).tolist() for p in posts]}

    @classmethod
    def _fit_net(cls, court: Court, width: int, height: int, background: np.ndarray, f0: float) -> float | None:
        gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY).astype(np.float32) if background.ndim == 3 else background
        gray = cv2.GaussianBlur(np.asarray(gray, np.float32), (3, 3), 0)
        d = max(2, int(round(height / 300)))
        ridge = np.minimum(gray - np.roll(gray, d, axis=0), gray - np.roll(gray, -d, axis=0))
        ridge = cv2.dilate(ridge, np.ones((3, 1), np.uint8))
        x = np.linspace(0.05 * WIDTH, 0.95 * WIDTH, 80)
        tape = np.stack([x, np.full_like(x, NET_Y), net_height(x)], axis=1)

        def score(f: float) -> float:
            cam = cls.from_focal(court, width, height, f)
            uv = np.round(cam.project(tape)).astype(int)
            ok = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= d) & (uv[:, 1] < height - d)
            if ok.sum() < 0.6 * len(uv):
                return -np.inf
            vals = ridge[uv[ok, 1], uv[ok, 0]]
            return float(np.mean(np.sort(vals)[len(vals) // 4 :])) - 0.5 * cam.corner_error

        fs = f0 * np.exp(np.linspace(np.log(0.5), np.log(2.0), 161))
        sc = np.array([score(f) for f in fs])
        if not np.isfinite(sc).any():
            return None
        i = int(np.nanargmax(sc))
        finite = sc[np.isfinite(sc)]
        if sc[i] < 10 or sc[i] < np.median(finite) + 3 * (np.median(np.abs(finite - np.median(finite))) + 1e-3):
            return None
        lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
        fine = np.linspace(lo, hi, 21)
        return float(fine[int(np.argmax([score(f) for f in fine]))])
