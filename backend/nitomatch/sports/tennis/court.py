"""The tennis court (ITF Rules of Tennis, rule 1) and the image <-> court homography.

Court frame, in metres: x across the court, 0 on the left doubles sideline seen from end A, 10.97 on the right one;
y along it, 0 on end A's baseline (the end whose corners are clicked first, usually the camera's), 23.77 on end B's;
the net stands above y = 11.885; z up from the ground.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

SPORT = __package__.rsplit(".", 1)[-1]
PADEL = SPORT == "padel"
LENGTH = 20.0 if PADEL else 23.77
WIDTH = 10.0 if PADEL else 10.97  # doubles
SINGLES_WIDTH = WIDTH if PADEL else 8.23
ALLEY = (WIDTH - SINGLES_WIDTH) / 2  # 1.37 m
NET_Y = LENGTH / 2
SERVICE_FROM_NET = 6.95 if PADEL else 6.40
NET_CENTRE_H = 0.88 if PADEL else 0.914
NET_POST_H = 0.92 if PADEL else 1.07
POST_OUT = 0.0 if PADEL else 0.914  # the doubles net posts stand this far outside the doubles sidelines
CENTRE_MARK = 0.10
BALL_DIAMETER = 0.067

# the 4 outer (doubles) corners as the user clicks them: end A's baseline left then right, end B's right then left
CORNERS = np.array([[0.0, 0.0], [WIDTH, 0.0], [WIDTH, LENGTH], [0.0, LENGTH]], dtype=np.float64)


def lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Every painted line, as segments on the ground in court metres."""
    w, ln, a = WIDTH, LENGTH, ALLEY
    sa, sb = NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET
    cx = w / 2
    return [
        ((0, 0), (w, 0)),
        ((0, ln), (w, ln)),  # baselines
        ((0, 0), (0, ln)),
        ((w, 0), (w, ln)),  # doubles sidelines
        ((a, 0), (a, ln)),
        ((w - a, 0), (w - a, ln)),  # singles sidelines
        ((a, sa), (w - a, sa)),
        ((a, sb), (w - a, sb)),  # service lines
        ((cx, sa), (cx, sb)),  # centre service line
        ((cx, 0), (cx, CENTRE_MARK)),
        ((cx, ln), (cx, ln - CENTRE_MARK)),  # centre marks
    ]


def keypoints() -> dict[str, tuple[float, float]]:
    """Named crossings of the lines, on the ground."""
    w, ln, a = WIDTH, LENGTH, ALLEY
    sa, sb = NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET
    return {
        "a_left": (0, 0), "a_right": (w, 0), "b_right": (w, ln), "b_left": (0, ln),
        "a_singles_left": (a, 0), "a_singles_right": (w - a, 0),
        "b_singles_left": (a, ln), "b_singles_right": (w - a, ln),
        "a_service_left": (a, sa), "a_service_right": (w - a, sa), "a_service_centre": (w / 2, sa),
        "b_service_left": (a, sb), "b_service_right": (w - a, sb), "b_service_centre": (w / 2, sb),
    }  # fmt: skip


def side_of(y: float) -> int:
    """0 for end A (y < net), 1 for end B."""
    return 0 if y < NET_Y else 1


def in_singles(x: float, y: float, margin: float = 0.0) -> bool:
    """A bounce at (x, y) is in the singles court (a ball touching a line is in: `margin` about half a ball)."""
    return ALLEY - margin <= x <= WIDTH - ALLEY + margin and -margin <= y <= LENGTH + margin


def in_doubles(x: float, y: float, margin: float = 0.0) -> bool:
    return -margin <= x <= WIDTH + margin and -margin <= y <= LENGTH + margin


def service_box(server_end: int, deuce: bool) -> tuple[float, float, float, float]:
    """The box (x0, x1, y0, y1) a serve from `server_end` (0 = end A) must land in. The server stands right of the
    centre mark on the deuce side (even point count in the game) and serves across: seen from end A, the right of
    the court is high x, so a deuce serve from A lands on the left of B's half (low x), and from B on high x."""
    cx = WIDTH / 2
    if server_end == 0:
        y0, y1 = NET_Y, NET_Y + SERVICE_FROM_NET
        x0, x1 = (ALLEY, cx) if deuce else (cx, WIDTH - ALLEY)
    else:
        y0, y1 = NET_Y - SERVICE_FROM_NET, NET_Y
        x0, x1 = (cx, WIDTH - ALLEY) if deuce else (ALLEY, cx)
    return x0, x1, y0, y1


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class Court:
    """Homography between image pixels and court metres, from the 4 outer corners (CORNERS' order)."""

    image_corners: np.ndarray
    mirrored: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        c = np.asarray(self.image_corners, dtype=np.float64).reshape(4, 2)
        # clicked the other way round: swap the corners of each baseline (as badminton's court.py does), so that x
        # runs to the right of a player standing at end A and facing the net
        if _signed_area(c) > 0:
            c = c[[1, 0, 3, 2]]
            self.mirrored = True
        self.image_corners = c
        self.H_court_to_img = cv2.getPerspectiveTransform(CORNERS.astype(np.float32), c.astype(np.float32))
        self.H_img_to_court = np.linalg.inv(self.H_court_to_img)

    @staticmethod
    def _apply(H: np.ndarray, pts) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        single = pts.ndim == 1
        pts = pts.reshape(-1, 2)
        homo = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
        w = homo[:, 2:3]
        w = np.where(np.abs(w) < 1e-9, 1e-9, w)
        out = homo[:, :2] / w
        return out[0] if single else out

    def to_court(self, pts_img) -> np.ndarray:
        return self._apply(self.H_img_to_court, pts_img)

    def to_image(self, pts_court) -> np.ndarray:
        return self._apply(self.H_court_to_img, pts_court)

    def scale_at(self, court_pt) -> float:
        """Pixels per metre on the ground around a court point."""
        p = np.asarray(court_pt, dtype=np.float64)
        a = self.to_image(np.array([p - [0.5, 0], p + [0.5, 0], p - [0, 0.5], p + [0, 0.5]]))
        return float((np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[3] - a[2])) / 2)

    def image_polygon(self, margin: float = 0.0) -> np.ndarray:
        m = margin
        pts = np.array([[-m, -m], [WIDTH + m, -m], [WIDTH + m, LENGTH + m], [-m, LENGTH + m]])
        return self.to_image(pts)

    def to_json(self) -> list[list[float]]:
        return self.image_corners.tolist()
