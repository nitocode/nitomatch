"""From image pixels to the pitch in metres, for one camera.

The pitch frame is shared by every camera of a match, so their positions can be compared and merged:
x runs along the length, from the goal line x = 0 (the goal on the LEFT of the map shown by
`football calibrate`) to x = length; y runs across, from the touchline y = 0 (TOP of the map) to y = width.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lens import CameraModel

FORMAT = "nitofoot.calibration"


# Where the standard marks and lines are, as coefficients on (length, width, goal width, 1): the same table
# gives their position for a known size, and lets `calibrate` find an unknown size.
_HALF, _MID, _TOP_POST, _BOTTOM_POST = (0.5, 0, 0, 0), (0, 0.5, 0, 0), (0, 0.5, -0.5, 0), (0, 0.5, 0.5, 0)
_ZERO, _LENGTH, _WIDTH = (0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)
MARKS = {
    "top-left corner": (_ZERO, _ZERO), "top-right corner": (_LENGTH, _ZERO),
    "bottom-left corner": (_ZERO, _WIDTH), "bottom-right corner": (_LENGTH, _WIDTH),
    "left goal, top post": (_ZERO, _TOP_POST), "left goal, bottom post": (_ZERO, _BOTTOM_POST),
    "right goal, top post": (_LENGTH, _TOP_POST), "right goal, bottom post": (_LENGTH, _BOTTOM_POST),
    "halfway line, top end": (_HALF, _ZERO), "halfway line, bottom end": (_HALF, _WIDTH),
    "centre spot": (_HALF, _MID),
}
LINES = {"top touchline": ("y", _ZERO), "bottom touchline": ("y", _WIDTH), "left goal line": ("x", _ZERO),
         "right goal line": ("x", _LENGTH), "halfway line": ("x", _HALF)}


def landmarks(length: float, width: float, goal_width: float) -> dict[str, tuple[float, float]]:
    """Points of every pitch whose position follows from its size, named as they appear on the map."""
    size = np.array([length, width, goal_width, 1.0])
    return {name: (float(np.dot(x, size)), float(np.dot(y, size))) for name, (x, y) in MARKS.items()}


def lines(length: float, width: float) -> dict[str, tuple[str, float]]:
    """Straight lines of every pitch: name -> (axis, value), the line being axis = value."""
    size = np.array([length, width, 0.0, 1.0])
    return {name: (axis, float(np.dot(terms, size))) for name, (axis, terms) in LINES.items()}


def parse_line(text: str) -> tuple[str, float | None]:
    """'y=20' -> ('y', 20.0); 'x=?' -> ('x', None): a straight line parallel to an axis, position unknown."""
    axis, _, value = str(text).replace(" ", "").partition("=")
    if axis not in ("x", "y") or not value:
        raise ValueError(f"line '{text}': write it as x=<metres> or y=<metres> (x=? if unknown)")
    return axis, None if value == "?" else float(value)


@dataclass
class Calibration:
    camera: str
    length_m: float
    width_m: float
    model: CameraModel
    rms_px: float | None = None     # how far the clicked points are from the fitted model, in pixels
    points_file: str | None = None  # the clicks it was fitted from
    goal_width_m: float = 3.0
    estimate: dict | None = None    # when the pitch size was not given: what this camera found, and how
    at_s: float | None = None       # the second of the video the marks were clicked on (None: older files)
    drift: object | None = None     # how the camera turned since that frame (drift.Drift), once measured

    def still(self, times, pixels) -> np.ndarray:
        """Pixels (N, 2) or boxes (N, 4) seen at `times` (seconds of the video) -> where the calibration frame
        would show them: the camera may have turned since (a ball in its net), see drift.py. As they are when
        its drift was not measured."""
        pixels = np.asarray(pixels, float)
        if self.drift is None or times is None or not pixels.size:
            return pixels
        return self.drift.still(self.model, times, pixels)

    def to_pitch(self, pixels, times=None) -> np.ndarray:
        """Pixels (N, 2) -> pitch metres (N, 2). NaN above the horizon. `times` = when each pixel was seen
        (seconds of the video): needed once the camera has moved (`still`)."""
        return self.model.to_ground(self.still(times, pixels))

    def to_image(self, points) -> np.ndarray:
        return self.model.to_image(points)

    def save(self, path: Path):
        data = {"format": FORMAT, "version": 2, "camera": self.camera, "length_m": self.length_m,
                "width_m": self.width_m, "goal_width_m": self.goal_width_m, "rms_px": self.rms_px,
                "points_file": self.points_file, "estimate": self.estimate, "at_s": self.at_s,
                "model": self.model.to_dict()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Calibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: old or unknown calibration file, run `football calibrate` again")
        return Calibration(data["camera"], data["length_m"], data["width_m"], CameraModel.from_dict(data["model"]),
                           data.get("rms_px"), data.get("points_file"), data.get("goal_width_m", 3.0),
                           data.get("estimate"), data.get("at_s"))

