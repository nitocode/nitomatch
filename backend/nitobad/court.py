"""Badminton court model and image <-> court homography.

Court coordinate system (metres, BWF dimensions):
    x : across the court, 0 .. 6.10 (doubles width)
    y : along the court,  0 .. 13.40 (baseline of side A -> baseline of side B)
The net is at y = 6.70. Side A (y < 6.70) is the half whose baseline was
clicked first during calibration (usually the camera side).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

COURT_LENGTH = 13.40
COURT_WIDTH = 6.10
NET_Y = COURT_LENGTH / 2
SINGLES_INSET = 0.46  # singles sideline is 0.46 m inside the doubles one
SHORT_SERVICE_FROM_NET = 1.98
LONG_SERVICE_DOUBLES = 0.76  # doubles long service line, from the back boundary

# Order expected from the UI: the 4 outer corners, going around the court,
# starting with the two corners of side A's baseline.
COURT_CORNERS = np.array(
    [[0.0, 0.0], [COURT_WIDTH, 0.0], [COURT_WIDTH, COURT_LENGTH], [0.0, COURT_LENGTH]],
    dtype=np.float64,
)


def court_lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """All painted lines of a badminton court, as segments in court metres."""
    w, l = COURT_WIDTH, COURT_LENGTH
    si = SINGLES_INSET
    ss_a = NET_Y - SHORT_SERVICE_FROM_NET
    ss_b = NET_Y + SHORT_SERVICE_FROM_NET
    ls_a = LONG_SERVICE_DOUBLES
    ls_b = l - LONG_SERVICE_DOUBLES
    cx = w / 2
    return [
        ((0, 0), (w, 0)),
        ((0, l), (w, l)),  # baselines
        ((0, 0), (0, l)),
        ((w, 0), (w, l)),  # doubles sidelines
        ((si, 0), (si, l)),
        ((w - si, 0), (w - si, l)),  # singles sidelines
        ((0, ls_a), (w, ls_a)),
        ((0, ls_b), (w, ls_b)),  # doubles long service lines
        ((0, ss_a), (w, ss_a)),
        ((0, ss_b), (w, ss_b)),  # short service lines
        ((cx, 0), (cx, ss_a)),
        ((cx, ss_b), (cx, l)),  # centre lines
    ]


def _signed_area(pts: np.ndarray) -> float:
    """Shoelace area of a polygon in image pixels (y down): < 0 when it runs clockwise on screen."""
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class Court:
    """Homography between image pixels and court metres."""

    image_corners: np.ndarray  # (4, 2) pixels, same order as COURT_CORNERS
    # the corners were clicked the other way round (and swapped back): the order in which
    # the user saw the players (left to right) is the reverse of court x
    mirrored: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        c = np.asarray(self.image_corners, dtype=np.float64).reshape(4, 2)
        # Corners clicked the other way round give a mirror image of the court (left
        # and right swapped): the court map, the 3D camera and the 3D replay would all
        # be mirrored. Seen from a camera above the floor, a true court frame (x to the
        # right of a side-A player facing the net) runs clockwise in the image (y down),
        # so swap the two corners of each baseline when it runs anticlockwise.
        if _signed_area(c) > 0:
            c = c[[1, 0, 3, 2]]
            self.mirrored = True
        self.image_corners = c
        self.H_court_to_img = cv2.getPerspectiveTransform(
            COURT_CORNERS.astype(np.float32), self.image_corners.astype(np.float32)
        )
        self.H_img_to_court = np.linalg.inv(self.H_court_to_img)

    # ------------------------------------------------------------------ mapping
    @staticmethod
    def _apply(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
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

    # ------------------------------------------------------------------ helpers
    def circle(self, center, radius: float, n: int = 48, a0: float = 0.0, a1: float = 2 * np.pi) -> np.ndarray:
        """Image polyline of a circle (or arc) lying flat on the court."""
        a = np.linspace(a0, a1, n)
        pts = np.stack([center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)], axis=1)
        return self.to_image(pts)

    def scale_at(self, court_pt) -> float:
        """Approximate pixels-per-metre on the floor at a court position."""
        p = np.asarray(court_pt, dtype=np.float64)
        a = self.to_image(np.array([p - [0.5, 0], p + [0.5, 0], p - [0, 0.5], p + [0, 0.5]]))
        return float((np.linalg.norm(a[1] - a[0]) + np.linalg.norm(a[3] - a[2])) / 2)

    @staticmethod
    def side_of(y: float) -> int:
        """0 for side A (y < net), 1 for side B."""
        return 0 if y < NET_Y else 1

    @staticmethod
    def inside(pos, margin: float = 0.0) -> bool:
        x, y = pos
        return -margin <= x <= COURT_WIDTH + margin and -margin <= y <= COURT_LENGTH + margin

    def image_polygon(self, margin: float = 0.0) -> np.ndarray:
        m = margin
        pts = np.array([[-m, -m], [COURT_WIDTH + m, -m], [COURT_WIDTH + m, COURT_LENGTH + m], [-m, COURT_LENGTH + m]])
        return self.to_image(pts)

    def to_json(self) -> list[list[float]]:
        return self.image_corners.tolist()
