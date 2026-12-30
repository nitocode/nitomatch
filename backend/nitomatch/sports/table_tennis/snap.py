"""The table's corners placed by hand, put exactly on its white border.

Each side of the table is a white line whose outer edge is where the table stops. The edge is looked for across each
side, near where the clicks put it; a straight line is fitted through what was found (a player may hide a part), and
the corners are where the lines meet.
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera import orient
from .table import Table

NEAR = 0.007  # of the picture's width: how far a click may be from the corner
MOST_PX = 14


def snap(img: np.ndarray, corners) -> dict:
    """{corners: in CORNERS' order, how: "lines" | "given", error_px, ends: the middle of each end line}."""
    h, w = img.shape[:2]
    given = np.asarray(corners, dtype=float).reshape(4, 2)
    p = orient(given, w, h, img)
    got, how, error = on_lines(img, p, float(np.clip(NEAR * w, 5, MOST_PX))), "given", None
    if got is not None:
        p, how, error = got[0], "lines", round(got[1], 2)
    p = Table(p).image_corners
    return {
        "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in p],
        "how": how,
        "error_px": error,
        "ends": [((p[a] + p[b]) / 2).round(1).tolist() for a, b in ((0, 1), (2, 3))],
    }


def on_lines(img: np.ndarray, p: np.ndarray, near: float) -> tuple[np.ndarray, float, float] | None:
    """(the corners where the table's border is, in the order of `p`; the error in pixels, the share of the side least
    seen that is), None when it is not seen within `near` pixels of `p`."""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), 0)
    middle = p.mean(axis=0)
    lines, rest, seen = [], [], []
    for i in range(4):
        a, b = p[i], p[(i + 1) % 4]
        along = b - a
        size = float(np.hypot(*along))
        if size < 25:
            return None
        n = np.array([-along[1], along[0]]) / size
        n = n if (a - middle) @ n > 0 else -n  # outwards
        s = np.linspace(0.06, 0.94, 60)
        base = a + s[:, None] * along
        off = np.arange(-near, near + 0.01, 0.5)
        q = base[:, None] + off[None, :, None] * n
        v = cv2.remap(gray, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
        drop = v[:, :-4] - v[:, 4:]  # bright inside, darker outside
        k = drop.argmax(axis=1)
        ok = drop[np.arange(len(k)), k] > 12
        if ok.sum() < 20:
            return None
        pts = (base + (off[k] + 1.0)[:, None] * n)[ok].astype(np.float32)
        best = None
        for c in range(0, len(pts), 3):
            for d in range(c + 8, len(pts), 5):
                t = pts[d] - pts[c]
                m = np.array([-t[1], t[0]]) / max(float(np.hypot(*t)), 1e-6)
                far = np.abs((pts - pts[c]) @ m)
                score = float(np.minimum(far, 2.0).sum())
                if best is None or score < best[0]:
                    best = (score, far < 1.2)
        if best is None or best[1].sum() < max(15, 0.4 * len(pts)):
            return None
        vx, vy, x0, y0 = cv2.fitLine(pts[best[1]], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append(np.array([vy, -vx, vx * y0 - vy * x0], float))
        seen.append(float(best[1].sum()) / len(s))
        rest.append(float(np.abs(pts[best[1]] @ lines[-1][:2] + lines[-1][2]).mean()))
    out = []
    for i in range(4):
        x = np.cross(lines[i - 1], lines[i])
        if abs(x[2]) < 1e-9:
            return None
        out.append(x[:2] / x[2])
    out = np.array(out)
    if np.hypot(*(out - p).T).max() > 1.6 * near:
        return None
    return out, float(np.mean(rest)), min(seen)
