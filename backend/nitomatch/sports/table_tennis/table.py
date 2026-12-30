"""The table (ITTF Laws of Table Tennis, 2.1 and 2.2), the picture <-> table homography and the zones coaches name.

Table frame, in metres: x across the table, 0 on the left sideline of a player at end 0 facing the net, 1.525 on the
right one; y along it, 0 on end 0's end line (the end whose corners come first), 2.74 on end 1's; the net stands above
y = 1.37; z up from the PLAYING SURFACE (the floor is at z = -0.76).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LENGTH = 2.74
WIDTH = 1.525
HEIGHT = 0.76
FLOOR_Z = -HEIGHT
NET_Y = LENGTH / 2
NET_H = 0.1525
POST_OUT = 0.1525  # the net goes on this far outside each sideline
BALL_R = 0.02

# the 4 corners, going round the table: end 0's (its player's left, then right), end 1's
CORNERS = np.array([[0.0, 0.0], [WIDTH, 0.0], [WIDTH, LENGTH], [0.0, LENGTH]], dtype=np.float64)

# where a ball lands, from the net to the end line. A short ball bounces twice on the table if left alone, a half-long
# one would leave it around its second bounce, a long one leaves it at once
SHORT_M, HALF_LONG_M = 0.50, 0.95
DEPTHS = ("short", "half_long", "long")
LANES = ("left", "middle", "right")  # as the receiver sees them


def lines() -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The painted lines, as segments on the surface."""
    w, ln = WIDTH, LENGTH
    return [
        ((0, 0), (w, 0)),
        ((w, 0), (w, ln)),
        ((w, ln), (0, ln)),
        ((0, ln), (0, 0)),
        ((w / 2, 0), (w / 2, ln)),  # the centre line (doubles' service courts)
    ]


def half_of(y: float) -> int:
    """The half a point lies in: 0 for end 0's."""
    return 0 if y < NET_Y else 1


def on_table(x: float, y: float, margin: float = BALL_R) -> bool:
    """The ball touches the playing surface (the edges count)."""
    return -margin <= x <= WIDTH + margin and -margin <= y <= LENGTH + margin


def zone(x: float, y: float) -> tuple[str, str]:
    """(depth, lane) of a bounce, as the player whose half it is in sees it."""
    end = half_of(y)
    deep = abs(y - NET_Y)
    depth = DEPTHS[0] if deep < SHORT_M else DEPTHS[1] if deep < HALF_LONG_M else DEPTHS[2]
    across = x if end == 0 else WIDTH - x  # from the player's left
    lane = LANES[min(2, max(0, int(across / (WIDTH / 3))))]
    return depth, lane


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


@dataclass
class Table:
    """Homography between picture pixels and the playing surface, from its 4 corners (CORNERS' order)."""

    image_corners: np.ndarray
    mirrored: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        c = np.asarray(self.image_corners, dtype=np.float64).reshape(4, 2)
        # going round the other way: swap the corners of each end, so that x runs to the right of end 0's player
        if _signed_area(c) > 0:
            c = c[[1, 0, 3, 2]]
            self.mirrored = True
        self.image_corners = c
        self.H_table_to_img = cv2.getPerspectiveTransform(CORNERS.astype(np.float32), c.astype(np.float32))
        self.H_img_to_table = np.linalg.inv(self.H_table_to_img)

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

    def to_table(self, pts_img) -> np.ndarray:
        return self._apply(self.H_img_to_table, pts_img)

    def to_image(self, pts_table) -> np.ndarray:
        return self._apply(self.H_table_to_img, pts_table)

    def scale(self) -> float:
        """Pixels per metre, on average over the table."""
        c = self.image_corners
        sides = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]
        return float((sides[0] + sides[2]) / (2 * WIDTH) + (sides[1] + sides[3]) / (2 * LENGTH)) / 2

    def to_json(self) -> list[list[float]]:
        return self.image_corners.tolist()


def in_order(points) -> np.ndarray:
    """Four corners clicked in any order, put going round the table (clockwise in the picture)."""
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    c = p.mean(axis=0)
    a = np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0])
    return p[np.argsort(-a)]
