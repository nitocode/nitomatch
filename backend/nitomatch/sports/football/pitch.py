"""From image pixels to the pitch in metres, for one camera.

The pitch frame is shared by every camera of a match, so their positions can be compared and merged:
x runs along the length, from the goal line x = 0 (the goal on the LEFT of the map shown by
`football calibrate`) to x = length; y runs across, from the touchline y = 0 (TOP of the map) to y = width.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .formats import FULL, PITCHES, PitchKind, pitch_of
from .lens import CameraModel

FORMAT = "nitofoot.calibration"


# Where the standard marks and lines are, as coefficients on (length, width, goal width, 1): the same table
# gives their position for a known size, and lets `calibrate` find an unknown size.
_HALF, _MID, _TOP_POST, _BOTTOM_POST = (0.5, 0, 0, 0), (0, 0.5, 0, 0), (0, 0.5, -0.5, 0), (0, 0.5, 0.5, 0)
_ZERO, _LENGTH, _WIDTH = (0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)
MARKS = {
    "top-left corner": (_ZERO, _ZERO),
    "top-right corner": (_LENGTH, _ZERO),
    "bottom-left corner": (_ZERO, _WIDTH),
    "bottom-right corner": (_LENGTH, _WIDTH),
    "left goal, top post": (_ZERO, _TOP_POST),
    "left goal, bottom post": (_ZERO, _BOTTOM_POST),
    "right goal, top post": (_LENGTH, _TOP_POST),
    "right goal, bottom post": (_LENGTH, _BOTTOM_POST),
    "halfway line, top end": (_HALF, _ZERO),
    "halfway line, bottom end": (_HALF, _WIDTH),
    "centre spot": (_HALF, _MID),
}
LINES = {
    "top touchline": ("y", _ZERO),
    "bottom touchline": ("y", _WIDTH),
    "left goal line": ("x", _ZERO),
    "right goal line": ("x", _LENGTH),
    "halfway line": ("x", _HALF),
}


# A bigger pitch has more marks, at distances its kind of game sets whatever its size (formats.PITCHES): the areas
# in front of each goal, the penalty spots and their arcs, the centre circle. A camera that follows play never
# shows the four corners at once: these marks are what it shows. The marks of two kinds never share a name, so a
# clicked mark keeps its place whatever the match file says later.
def _marks_of(kind: PitchKind):
    marks, straight = {}, {}
    for side, at, sign in (("left", 0, 1.0), ("right", 1, -1.0)):

        def x(depth, at=at, sign=sign):
            return (at, 0, 0, sign * depth)

        for area in kind.areas:
            top, bottom = (0, 0.5, -0.5, -area.beyond_m), (0, 0.5, 0.5, area.beyond_m)  # this far from each post
            marks[f"{side} {area.name}, top corner"] = (x(area.depth_m), top)
            marks[f"{side} {area.name}, bottom corner"] = (x(area.depth_m), bottom)
            marks[f"{side} {area.name}, top end"] = (x(0), top)  # where it meets the goal line
            marks[f"{side} {area.name}, bottom end"] = (x(0), bottom)
            straight[f"{side} {area.name} line"] = ("x", x(area.depth_m))
            straight[f"{side} {area.name}, top side"] = ("y", top)
            straight[f"{side} {area.name}, bottom side"] = ("y", bottom)
        if kind.spot:
            marks[f"{side} {kind.spot[0]}"] = (x(kind.spot[1]), _MID)
        if kind.arc:
            half = arc_half(kind)
            marks[f"{side} penalty arc, top end"] = (x(kind.areas[0].depth_m), (0, 0.5, 0, -half))
            marks[f"{side} penalty arc, bottom end"] = (x(kind.areas[0].depth_m), (0, 0.5, 0, half))
    if kind.circle:
        name, radius = kind.circle
        marks[f"{name}, top"] = (_HALF, (0, 0.5, 0, -radius))
        marks[f"{name}, bottom"] = (_HALF, (0, 0.5, 0, radius))
        marks[f"{name}, left"] = ((0.5, 0, 0, -radius), _MID)
        marks[f"{name}, right"] = ((0.5, 0, 0, radius), _MID)
    return marks, straight


def arc_half(kind: PitchKind) -> float:
    """Half the width of the penalty arc, where it meets the penalty area."""
    return float(np.sqrt(kind.circle[1] ** 2 - (kind.areas[0].depth_m - kind.spot[1]) ** 2))


OWN = {name: _marks_of(kind) for name, kind in PITCHES.items()}  # kind of pitch -> its own marks, its own lines
FULL_MARKS, FULL_LINES = OWN[FULL]


def full_size(goal_width: float | None) -> bool:
    """Is this the pitch of 11-a-side football? Its goals tell: 7.32 m, against 6 m and less for smaller games."""
    return pitch_of(None, goal_width).name == FULL


def _kind(full) -> str | None:
    """`full` as the functions below take it: False or None (the marks of every pitch only), True (a full-size
    pitch), or the name of a kind of pitch (formats.py), "any" for the marks of every kind."""
    return FULL if full is True else (full or None)


def _tables(full, index: int, base: dict) -> dict:
    kind = _kind(full)
    if kind == "any":
        return {**base, **{k: v for own in OWN.values() for k, v in own[index].items()}}
    return {**base, **OWN[kind][index]} if kind else base


def mark_terms(name: str):
    """Where a named mark is, as coefficients on (length, width, goal width, 1); None for a name of no mark."""
    return _tables("any", 0, MARKS).get(name)


def line_terms(name: str):
    """(axis, coefficients) of a named line; None for a name of no line."""
    return _tables("any", 1, LINES).get(name)


def landmarks(length: float, width: float, goal_width: float, full=False) -> dict[str, tuple[float, float]]:
    """Points of every pitch whose position follows from its size, named as they appear on the map. `full`: those
    of a full-size pitch too (True), or of the kind of pitch named ("reduced", "full"; "any": of every kind)."""
    size = np.array([length, width, goal_width, 1.0])
    return {name: (float(np.dot(x, size)), float(np.dot(y, size))) for name, (x, y) in _tables(full, 0, MARKS).items()}


def lines(length: float, width: float, goal_width: float = 0.0, full=False) -> dict[str, tuple[str, float]]:
    """Straight lines of every pitch: name -> (axis, value), the line being axis = value. `full`: those of a
    full-size pitch too, or of the kind of pitch named (their place depends on the goal width)."""
    size = np.array([length, width, goal_width, 1.0])
    return {name: (axis, float(np.dot(terms, size))) for name, (axis, terms) in _tables(full, 1, LINES).items()}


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
    rms_px: float | None = None  # how far the clicked points are from the fitted model, in pixels
    points_file: str | None = None  # the clicks it was fitted from
    goal_width_m: float = 3.0
    estimate: dict | None = None  # when the pitch size was not given: what this camera found, and how
    at_s: float | None = None  # the second of the video the marks were clicked on (None: older files)
    drift: object | None = None  # how the camera turned since that frame (drift.Drift), once measured
    # a camera that follows play: `model` is then no frame of the video but a camera at the same place looking level
    # at the middle of the pitch (calibrate.level), and this 3x3 map sends the first frame onto its picture
    reference: list | None = None
    # the kind of pitch (formats.py: "small", "reduced", "full") when the match file says how many play; None: told
    # by the goals, as before
    kind: str | None = None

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
        data = {
            "format": FORMAT,
            "version": 2,
            "camera": self.camera,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "goal_width_m": self.goal_width_m,
            "rms_px": self.rms_px,
            "points_file": self.points_file,
            "estimate": self.estimate,
            "at_s": self.at_s,
            "model": self.model.to_dict(),
        }
        if self.reference is not None:
            data["reference"] = np.round(np.asarray(self.reference, float), 10).tolist()
        if self.kind is not None:
            data["pitch"] = self.kind
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Calibration":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: old or unknown calibration file, run `football calibrate` again")
        return Calibration(
            data["camera"],
            data["length_m"],
            data["width_m"],
            CameraModel.from_dict(data["model"]),
            data.get("rms_px"),
            data.get("points_file"),
            data.get("goal_width_m", 3.0),
            data.get("estimate"),
            data.get("at_s"),
            reference=data.get("reference"),
            kind=data.get("pitch"),
        )
