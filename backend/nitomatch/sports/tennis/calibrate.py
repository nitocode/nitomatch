"""Court calibration helper: snap the 4 corners the user placed onto the painted lines (badminton's court_detect, with
the tennis line set). The lines are found as thin bright low-saturation strokes (morphological top-hat); the court
model drawn through the corners is nudged, corner by corner and coarse to fine, until most of its points land on them.
"""

from __future__ import annotations

import cv2
import numpy as np

from nitobad.court_detect import line_mask, plausible

from .court import (
    ALLEY,
    CORNERS,
    LENGTH,
    NET_CENTRE_H,
    NET_POST_H,
    NET_Y,
    POST_OUT,
    SERVICE_FROM_NET,
    WIDTH,
    Court,
    lines,
)


def white_lines(frame: np.ndarray) -> np.ndarray:
    """Painted lines: thin, brighter than the ground around them (top-hat) and white (low saturation). Clay and
    artificial grass are textured: the thresholds rise until the mask covers a few per cent of the picture."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    k = max(9, (frame.shape[0] // 60) | 1)
    hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    mask = None
    for top, sat in ((30, 70), (40, 60), (50, 50), (65, 45)):
        mask = (hat > top) & (hsv[..., 1] < sat) & (hsv[..., 2] > 120)
        if mask.mean() < 0.08:
            break
    return mask.astype(np.uint8)


def _samples(court: Court, step_m: float = 0.1) -> np.ndarray:
    pts = []
    for p0, p1 in lines():
        p0, p1 = np.array(p0, float), np.array(p1, float)
        n = max(2, int(np.linalg.norm(p1 - p0) / step_m))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(p0 + (p1 - p0) * t)
    return court.to_image(np.concatenate(pts))


def net_tape(court: Court) -> np.ndarray:
    """Where the net's white tape roughly is in the image: the ground under the net raised by the net's height,
    in pixels at that distance (a vertical metre and a metre across look alike at the same depth)."""
    xs = np.linspace(-POST_OUT, WIDTH + POST_OUT, 25)
    ground = court.to_image(np.stack([xs, np.full_like(xs, NET_Y)], 1))
    sag = NET_POST_H - (NET_POST_H - NET_CENTRE_H) * (1 - ((xs - WIDTH / 2) / (WIDTH / 2 + POST_OUT)) ** 2)
    scale = np.array([court.scale_at((min(max(x, 0.0), WIDTH), NET_Y)) for x in xs])
    return np.stack([ground[:, 0], ground[:, 1] - sag * scale], 1)


def score(corners: np.ndarray, soft: np.ndarray, inside_min: float = 0.6) -> float:
    if not plausible(corners, soft.shape):
        return 0.0
    try:
        pts = _samples(Court(corners))
    except Exception:
        return 0.0
    h, w = soft.shape
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    if inside.mean() < inside_min:  # a camera close to a baseline cuts its corners out of the picture
        return 0.0
    return float(soft[yi[inside], xi[inside]].mean())


def refine(corners, soft, radius=8, iters=3, origin=None, max_shift=None) -> np.ndarray:
    best = np.asarray(corners, float).copy()
    best_s = score(best, soft)
    for step in (4, 2, 1):
        for _ in range(iters):
            improved = False
            for k in range(4):
                for dx in range(-radius, radius + 1, step):
                    for dy in range(-radius, radius + 1, step):
                        if dx == 0 and dy == 0:
                            continue
                        cand = best.copy()
                        cand[k] += (dx, dy)
                        if max_shift is not None and np.linalg.norm(cand[k] - origin[k]) > max_shift:
                            continue
                        s = score(cand, soft)
                        if s > best_s:
                            best, best_s, improved = cand, s, True
            if not improved:
                break
        radius = max(2, radius // 2)
    return best


def snap_corners(frame: np.ndarray, corners, max_shift_frac: float = 0.035) -> dict:
    """The corners moved onto the lines, with the share of the model on painted pixels before and after."""
    H, W = frame.shape[:2]
    scale = 1280 / max(H, W) if max(H, W) > 1280 else 1.0
    small = cv2.resize(frame, (int(W * scale), int(H * scale))) if scale != 1.0 else frame
    c0 = np.asarray(corners, float) * scale
    max_shift = max_shift_frac * max(small.shape[:2])

    # the net's tape is a long bright line close to the far baseline on a low camera: keep the snap off it
    try:
        tape = net_tape(Court(c0)).round().astype(np.int32)
    except Exception:
        tape = None

    def fit(mask):
        if tape is not None:
            mask = mask.copy()
            cv2.polylines(mask, [tape], False, 0, thickness=max(5, int(0.006 * max(small.shape[:2]))))
        c = c0.copy()
        before = None
        for sigma, radius in ((4.0, 16), (2.0, 8), (1.2, 4)):
            soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
            soft = soft / max(soft.max(), 1e-6)
            if before is None:
                before = score(c, soft)
            c = refine(c, soft, radius=radius, iters=2, origin=c0, max_shift=max_shift)
        after = score(c, soft)
        return after / max(float(soft.mean()), 1e-6), c, before, after

    _, c, before, after = max(
        (fit(m) for m in (white_lines(small), line_mask(small, tophat_min=14, sat_max=110, dark=True))),
        key=lambda r: r[0],
    )
    return {"corners": (c / scale).round(1).tolist(), "score": round(after, 3), "score_before": round(before, 3)}


# ------------------------------------------------------------------ line fitting
# the lines whose crossings pin the court: (name, end 0, end 1) on the ground
_FIT_LINES = {
    "base_a": ((0.0, 0.0), (WIDTH, 0.0)),
    "base_b": ((0.0, LENGTH), (WIDTH, LENGTH)),
    "side_l": ((0.0, 0.0), (0.0, LENGTH)),
    "side_r": ((WIDTH, 0.0), (WIDTH, LENGTH)),
    "single_l": ((ALLEY, 0.0), (ALLEY, LENGTH)),
    "single_r": ((WIDTH - ALLEY, 0.0), (WIDTH - ALLEY, LENGTH)),
    "serv_a": ((ALLEY, NET_Y - SERVICE_FROM_NET), (WIDTH - ALLEY, NET_Y - SERVICE_FROM_NET)),
    "serv_b": ((ALLEY, NET_Y + SERVICE_FROM_NET), (WIDTH - ALLEY, NET_Y + SERVICE_FROM_NET)),
    "centre": ((WIDTH / 2, NET_Y - SERVICE_FROM_NET), (WIDTH / 2, NET_Y + SERVICE_FROM_NET)),
}
_CROSSINGS = [
    (h, v)
    for h in ("base_a", "base_b", "serv_a", "serv_b")
    for v in ("side_l", "side_r", "single_l", "single_r", "centre")
    if not (h.startswith("base") and v == "centre") and not (h.startswith("serv") and v.startswith("side"))
]


def _fit_line(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """A point and a unit direction of the straight line through image points (total least squares)."""
    if len(pts) < 12:
        return None
    m = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - m, full_matrices=False)
    return m, vt[0]


def _cross(a, b) -> np.ndarray | None:
    (p, d), (q, e) = a, b
    m = np.array([d, -e]).T
    if abs(np.linalg.det(m)) < 1e-6:
        return None
    t = np.linalg.solve(m, q - p)
    return p + t[0] * d


def fit_lines(frame: np.ndarray, corners, band_px: float = 10.0, rounds: int = 3) -> dict:
    """Corners placed roughly, made exact from the painted lines themselves: around where each line of the court
    should be, its pixels are fitted with a straight line; the lines' crossings, and the corners, give the court's
    homography by least squares. Repeated with a narrower band each round. The net's tape is kept out."""
    corners = np.asarray(corners, float)
    h, w = frame.shape[:2]
    mask = white_lines(frame)
    ys, xs = np.nonzero(mask)
    pix = np.stack([xs, ys], 1).astype(float)
    used = {}
    for r in range(rounds):
        court = Court(corners)
        tape = net_tape(court)
        tape_y = (
            np.interp(pix[:, 0], tape[:, 0], tape[:, 1])
            if tape[0, 0] < tape[-1, 0]
            else np.interp(pix[:, 0], tape[::-1, 0], tape[::-1, 1])
        )
        off_tape = np.abs(pix[:, 1] - tape_y) > 4
        band = band_px * (0.6**r) + 2
        fitted = {}
        for name, (p0, p1) in _FIT_LINES.items():
            a, b = court.to_image(np.array([p0, p1], float))
            d = b - a
            length = np.linalg.norm(d)
            if length < 20:
                continue
            d = d / length
            rel = pix - a
            along = rel @ d
            dist = np.abs(rel @ np.array([-d[1], d[0]]))
            sel = (dist < band) & (along > -0.02 * length) & (along < 1.02 * length) & off_tape
            f = _fit_line(pix[sel])
            if f is not None:
                fitted[name] = f
                used[name] = int(sel.sum())
        img, ground = [], []
        kp = {**{f"{a}|{b}": None for a, b in _CROSSINGS}}
        for a, b in _CROSSINGS:
            if a in fitted and b in fitted:
                p = _cross(fitted[a], fitted[b])
                if p is not None and -0.5 * w < p[0] < 1.5 * w and -0.5 * h < p[1] < 1.5 * h:
                    x = _FIT_LINES[b][0][0]
                    y = _FIT_LINES[a][0][1]
                    img.append(p)
                    ground.append((x, y))
                    kp[f"{a}|{b}"] = p.tolist()
        if len(img) < 4:
            break
        H, _ = cv2.findHomography(np.array(ground, np.float32), np.array(img, np.float32), 0)
        if H is None:
            break
        new = Court._apply(H, CORNERS)
        if not plausible(new, frame.shape):
            break
        corners = new
    err = None
    if len(img) >= 4:
        proj = Court(corners).to_image(np.array(ground, float))
        err = float(np.median(np.linalg.norm(proj - np.array(img), axis=1)))
    return {"corners": np.round(corners, 1).tolist(), "lines": used, "crossings": len(img), "error_px": err}
