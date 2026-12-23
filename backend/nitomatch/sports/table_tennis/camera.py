"""The 3D camera, from the table's corners and its net.

Square pixels, principal point in the middle: the focal length is the one unknown. The table is small in the picture,
so its homography alone gives a rough focal length; the net's tape, 15.25 cm above the surface, gives the vertical
scale and settles it. With K, R, t any point (metres, z up from the surface) projects to the picture.

The two ends look alike in a picture: which pair of opposite sides are the end lines is told by the same measures
(`orient`), so the corners may be clicked in any order.
"""

from __future__ import annotations

import cv2
import numpy as np

from nitobad.camera import Camera as _Camera

from .table import CORNERS, LENGTH, NET_H, NET_Y, POST_OUT, WIDTH, Table, in_order

F_LO, F_HI = 0.45, 9.0  # focal length, in picture widths: a phone's wide angle .. a television lens


class Camera(_Camera):
    @classmethod
    def from_focal(cls, table: Table, width: int, height: int, f: float, source: str = "homography") -> Camera:
        K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
        obj = np.hstack([CORNERS, np.zeros((4, 1))])
        img = table.image_corners.astype(np.float64)
        best = None
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        for rvec, tvec in zip(rvecs, tvecs):  # a small plane has two poses: the one above the table that fits best
            R, t = cv2.Rodrigues(rvec)[0], tvec.ravel().astype(np.float64)
            if (-R.T @ t)[2] < 0:
                R = R.copy()
                R[:, 2] = -R[:, 2]
            cam = cls(K=K, R=R, t=t, width=width, height=height, source=source)
            cam.corner_error = float(np.mean(np.linalg.norm(cam.project(obj) - img, axis=1)))
            if best is None or cam.corner_error < best.corner_error:
                best = cam
        if best is None:
            raise ValueError("camera pose failed")
        return best

    def net_polyline(self, n: int = 12) -> dict:
        x = np.linspace(-POST_OUT, WIDTH + POST_OUT, n)
        tape = np.stack([x, np.full(n, NET_Y), np.full(n, NET_H)], axis=1)
        foot = tape * [1, 1, 0]
        posts = [np.array([foot[i], tape[i]]) for i in (0, -1)]
        return {"tape": self.project(tape).tolist(), "posts": [self.project(p).tolist() for p in posts]}

    @classmethod
    def calibrate(
        cls, table: Table, width: int, height: int, background: np.ndarray | None = None, focal: float | None = None
    ) -> Camera:
        if focal:
            return cls.from_focal(table, width, height, float(focal), "manual")
        fs = width * np.exp(np.linspace(np.log(F_LO), np.log(F_HI), 90))
        cams = [cls.from_focal(table, width, height, f) for f in fs]
        miss = np.array([c.corner_error for c in cams])
        # the corners are placed to a pixel or two: how much worse than the best focal length each one is
        cost = np.minimum((miss - miss.min()) / (0.0012 * width), 6.0)
        source = "homography"
        if background is not None:
            tape = _tape_score(cams, background)
            if tape is not None:
                cost = cost - 4.0 * tape
                source = "net"
        # nothing settles it: a lens is rarely extreme
        cost = cost + 0.15 * np.abs(np.log(fs / (1.6 * width)))
        k = int(np.argmin(cost))
        lo, hi = fs[max(0, k - 1)], fs[min(len(fs) - 1, k + 1)]
        fine = np.linspace(lo, hi, 9)
        near = [cls.from_focal(table, width, height, f, source) for f in fine]
        if source == "net":
            t = _tape_score(near, background)
            if t is not None:
                return near[int(np.argmax(4.0 * t - [c.corner_error / (0.0012 * width) for c in near]))]
        return near[int(np.argmin([c.corner_error for c in near]))]


def _tape_score(cams: list[Camera], background: np.ndarray, out_only: bool = False) -> np.ndarray | None:
    """0..1 per camera: how well the net's tape (a thin line brighter than both its sides) falls where the camera puts
    it. None when no camera finds one. `out_only`: judged on the parts that go past the sidelines."""
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY) if background.ndim == 3 else background
    gray = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    h, w = gray.shape
    x = np.linspace(-0.9 * POST_OUT, WIDTH + 0.9 * POST_OUT, 60)
    if out_only:
        x = np.r_[np.linspace(-0.9 * POST_OUT, -0.03, 12), np.linspace(WIDTH + 0.03, WIDTH + 0.9 * POST_OUT, 12)]
    tape = np.stack([x, np.full_like(x, NET_Y), np.full_like(x, NET_H)], axis=1)
    out = np.zeros(len(cams))
    for i, cam in enumerate(cams):
        uv = cam.project(tape)
        along = uv[-1] - uv[0]
        size = float(np.hypot(*along))
        if size < 8:  # the tape seen end-on is a point
            continue
        nrm = np.array([-along[1], along[0]]) / size
        d = 0.25 * float(np.linalg.norm(cam.project([0, NET_Y, NET_H]) - cam.project([0, NET_Y, 0])))
        d = min(max(3.0, d), 0.004 * w + 1)

        def at(p):
            u, v = np.clip(np.round(p[:, 0]).astype(int), 0, w - 1), np.clip(np.round(p[:, 1]).astype(int), 0, h - 1)
            return gray[v, u]

        ridge = np.max([np.minimum(at(uv + s * nrm) - at(uv + (s + d) * nrm), at(uv + s * nrm) - at(uv + (s - d) * nrm))
                        for s in (-2.0, -1.0, 0.0, 1.0, 2.0)], axis=0)  # fmt: skip
        out[i] = float(np.clip(np.sort(ridge)[len(ridge) // 4 :], 0, 40).mean()) / 40.0
    return out if out.max() > 0.12 else None


def orient(points, width: int, height: int, background: np.ndarray | None = None) -> np.ndarray:
    """Four corners in any order -> CORNERS' order. Which sides are the end lines: under a camera with square pixels the
    table must be longer than wide, and the net crosses it in the middle and goes on past the sidelines (the centre
    line, the other way, stops there). End 0 is then the end nearest the camera; from the side of the table, the one on
    the left of the picture."""
    p = in_order(points)
    p = Table(p).image_corners
    fs = width * np.exp(np.linspace(np.log(F_LO), np.log(F_HI), 60))
    options = []
    for r in (0, 1):
        c = np.roll(p, -r, axis=0)
        cams = [Camera.from_focal(Table(c), width, height, f) for f in fs]
        miss = np.array([cam.corner_error for cam in cams])
        good = miss <= miss.min() + 0.0024 * width
        cost = miss.min() / (0.0012 * width)
        if background is not None:
            for weight, only_out in ((6.0, True), (2.0, False)):
                got = _tape_score(cams, background, only_out)
                cost -= weight * float(got[good].max()) if got is not None else 0.0
        options.append((cost, r, c))
    c = min(options, key=lambda o: o[:2])[2]
    eye = Camera.calibrate(Table(c), width, height, background).center
    along, across = eye[1] - NET_Y, eye[0] - WIDTH / 2
    if abs(along) > 0.6 * abs(across):
        turn = along > 0
    else:
        ends = Table(c).to_image([[WIDTH / 2, 0.0], [WIDTH / 2, LENGTH]])
        turn = ends[0, 0] > ends[1, 0]
    return np.roll(c, -2, axis=0) if turn else c
