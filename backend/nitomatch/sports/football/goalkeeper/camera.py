"""The camera behind a goal, fitted on the goal itself.

A goalkeeper's camera sees no pitch to be calibrated on: it sits in the net or behind it, a metre or three from
the posts. What it does see, large and with known measures, is the goal: the foot of each post, the two top
corners, and the posts and the bar along their length. The camera is fitted on those (football's camera model:
a pinhole with a division model for the lens), then any pixel on the ground maps to metres from the goal line
(`to_ground`), and the goal plane tells where a ball crosses it (`on_goal_plane`).

Four marks of one plane leave two things open, which is why the fit takes a hint:

- **the lens**: an action camera bends straight lines, a phone hardly does. Marks alone cannot tell; points
  clicked along the posts and the bar can (three lines clicked along their length). Without them the lens is
  the one of the kind of camera said (`LENSES`);
- **how far the camera is**: a goal seen square on looks the same from 2 m with a wide lens and from 3 m with a
  longer one. The focal length is fitted, but pulled towards the one of the kind of camera said, weakly: seen
  at an angle (a camera in a top corner), the goal decides; seen square on, the hint does.

The camera is taken to be behind the goal line, above the ground: that is what tells the two mirror answers
of a flat target apart.

Pure numpy: runs in the tests, without GPU or OpenCV.
"""

from dataclasses import dataclass, field

import numpy as np

from ..lens import CameraModel, _least_squares, look_at, rodrigues, undistort
from .goal import Goal

# The kinds of camera the interface offers: (focal length over the half diagonal, lens term k1). An action camera
# in its wide mode (GoPro "Wide", 16:9: 118° across, 134° on the diagonal) is 0.79 and -0.45; in "linear" mode,
# or the ultra-wide lens of a phone, about 0.6 with straight lines; the main lens of a phone, about 1.2.
LENSES = {
    "action": (0.79, -0.45),
    "wide": (0.6, 0.0),
    "phone": (1.2, 0.0),
}
DEFAULT_LENS = "action"
FOCAL_PULL_PX = 40.0  # the hint on the focal length: a focal e times the hint's costs this many pixels
LENS_PULL_PX = 60.0  # ...and a lens term 1 away from the hint's, this many (only when the lens is fitted)
LONG_LINE = 0.2  # a line clicked over this share of the image diagonal at least tells how the lens bends
MIN_EQUATIONS = 7  # two per mark, one per point on a line: fewer cannot place a camera


@dataclass
class Mark:
    name: str
    xyz: tuple[float, float, float]  # goal frame, metres
    pixel: tuple[float, float]  # may lie outside the picture (a corner out of frame, placed by eye)


@dataclass
class Line:
    """Pixels clicked along one straight line of the goal (a post, the bar) or of the ground."""

    name: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    pixels: list = field(default_factory=list)


@dataclass
class Fit:
    model: CameraModel
    rms_px: float
    mark_errors: list  # (name, pixels) per mark
    line_errors: list  # (name, rms pixels) per line
    lens_fitted: bool  # False: the lens of the kind of camera said was used as it is

    @property
    def position(self) -> np.ndarray:
        """Where the camera is in the goal frame: x across, y (negative: behind the goal line), z its height."""
        return self.model.position()


class _Problem:
    """Unknowns: log focal, k1, k2 (kept at 0), small rotation (on top of base_rotation), translation."""

    def __init__(
        self,
        marks: list[Mark],
        lines: list[Line],
        width: int,
        height: int,
        lens: tuple[float, float],
        front: bool = False,
    ):
        self.width, self.height = width, height
        self.scale = np.hypot(width, height) / 2
        centre = np.array([width / 2, height / 2])
        self.world = np.array([m.xyz for m in marks], float).reshape(-1, 3)
        self.q_marks = (np.array([m.pixel for m in marks], float).reshape(-1, 2) - centre) / self.scale
        self.lines = [ln for ln in lines if ln.pixels]
        self.q_lines = [(np.array(ln.pixels, float).reshape(-1, 2) - centre) / self.scale for ln in self.lines]
        self.ends = [np.array([ln.start, ln.end], float) for ln in self.lines]
        radii = [np.linalg.norm(q, axis=1) for q in [self.q_marks] + self.q_lines if len(q)]
        farthest = max((float(r.max()) for r in radii), default=0.0)
        self.reach = float(np.clip(1.02 * farthest, 1.02, 3.0))
        self.focal0, self.k0 = lens
        self.front = front  # the camera is on the pitch, in front of the goal line, not behind it
        self.base_rotation = np.eye(3)

    def unpack(self, x):
        return np.exp(x[0]), x[1], x[2], rodrigues(x[3:6]) @ self.base_rotation, x[6:9]

    def residuals(self, x) -> np.ndarray:
        focal, k1, k2, rotation, t = self.unpack(x)
        out = []
        undistorted, stretch = undistort(self.q_marks, k1, k2)
        cam = self.world @ rotation.T + t
        depth = np.maximum(cam[:, 2], 1e-6)
        err = (undistorted / focal - cam[:, :2] / depth[:, None]) * (focal * self.scale * stretch)[:, None]
        behind = cam[:, 2] <= 1e-6
        err[behind] = 1e3 * (1 - cam[behind, 2:3])
        out.append(err.ravel())
        for q, ends in zip(self.q_lines, self.ends):
            a, b = ends @ rotation.T + t
            image_line = np.cross(a, b)  # through both ends' projections, in the normalised image
            norm = np.hypot(image_line[0], image_line[1])
            und, stretch = undistort(q, k1, k2)
            rays = np.c_[und / focal, np.ones(len(q))]
            if norm < 1e-12:  # the line seen end-on: no direction to measure from
                out.append(np.full(len(q), 1e3))
                continue
            out.append(rays @ image_line / norm * focal * self.scale * stretch)
        # physical sense: the lens stays one-to-one over the image and every click; the camera is above the
        # ground and on its side of the goal line; the focal and the lens stay near the hint
        r = np.linspace(0, self.reach, 18)
        slope, lens_stretch = 1 - k1 * r**2 - 3 * k2 * r**4, 1 + k1 * r**2 + k2 * r**4
        out.append(1e3 * (np.maximum(0, 0.05 - slope) + np.maximum(0, 0.05 - lens_stretch)))
        place = -rotation.T @ t
        wrong_side = 0.02 - place[1] if self.front else place[1] + 0.02
        out.append([300 * max(0.0, 0.03 - place[2]), 300 * max(0.0, wrong_side)])
        out.append([FOCAL_PULL_PX * (x[0] - np.log(self.focal0)), LENS_PULL_PX * (k1 - self.k0)])
        res = np.concatenate([np.ravel(part) for part in out])
        return np.where(np.isfinite(res), res, 1e6)

    def start(self, place, target, focal: float, k1: float) -> np.ndarray:
        rotation, t = look_at(place, target)
        self.base_rotation = rotation
        return np.r_[np.log(focal), k1, 0.0, np.zeros(3), t]


def lens_told(lines: list[Line], width: int, height: int) -> bool:
    """Can the clicks tell how the lens bends? What shows it is a line clicked along its length, not marks: two
    long lines at least (a post and the bar, or both posts), three points or more on each."""
    diagonal = np.hypot(width, height)
    long = 0
    for ln in lines:
        p = np.array(ln.pixels, float).reshape(-1, 2)
        if len(p) >= 3 and np.linalg.norm(p.max(axis=0) - p.min(axis=0)) >= LONG_LINE * diagonal:
            long += 1
    return long >= 2


def check(marks: list[Mark], lines: list[Line]):
    """Raises ValueError (with what to do) when the clicks cannot place the camera."""
    equations = 2 * len(marks) + sum(len(ln.pixels) for ln in lines)
    if equations < MIN_EQUATIONS or len(marks) < 2:
        raise ValueError(
            "not enough clicks to place the camera: mark the foot of both posts and the two top corners "
            "(a corner out of the picture can be placed where it would be), or points along the posts and the bar"
        )
    world = np.array([m.xyz for m in marks], float)
    spread = np.linalg.svd(world - world.mean(axis=0), compute_uv=False)
    if len(marks) >= 3 and spread[1] < 0.03 * spread[0] and not any(ln.pixels for ln in lines):
        raise ValueError("the marks are almost in a row: add one away from that line (a top corner)")


def fit(
    goal: Goal,
    marks: list[Mark],
    lines: list[Line],
    width: int,
    height: int,
    lens: str = DEFAULT_LENS,
    fit_lens: bool | None = None,
    side: str = "behind",
) -> Fit:
    """Fits the camera on the clicks. lens = the kind of camera (LENSES). fit_lens = whether the lens term is
    fitted too (None: when the clicked lines can tell it, `lens_told`). side = where the camera is: "behind" the
    goal line (in the net, behind the goal) or in "front" of it (on the pitch, looking at the goal). Several first
    guesses (a camera at places on that side, low and high, near and far) are refined with the lens fixed, the
    best ones then with the lens free when it is fitted."""
    check(marks, lines)
    lines = [ln for ln in lines if ln.pixels]
    focal0, k0 = LENSES.get(lens, LENSES[DEFAULT_LENS])
    front = side == "front"
    problem = _Problem(marks, lines, width, height, (focal0, k0), front)
    if fit_lens is None:
        fit_lens = lens_told(lines, width, height)
    free_fixed = np.array([True, False, False, True, True, True, True, True, True])
    free_lens = np.array([True, True, False, True, True, True, True, True, True])
    target = (0.0, 0.0, 1.0) if front else (0.0, 6.0, 1.0)
    guesses = []
    for x in (-0.45 * goal.width, 0.0, 0.45 * goal.width) if not front else (-goal.width, 0.0, goal.width):
        for y in (2.0, 6.0, 14.0) if front else (-0.3, -1.5, -4.0):
            for z in (0.25, 0.9 * goal.height, goal.height + 1.0):
                for focal in (focal0, 0.7 * focal0, 1.5 * focal0):
                    start = problem.start((x, y, z), target, focal, k0)
                    found, cost = _least_squares(problem.residuals, start, free_fixed, iterations=40)
                    guesses.append((cost, found, problem.base_rotation))
    best = None
    for _, x, base in sorted(guesses, key=lambda g: g[0])[:4]:
        problem.base_rotation = base
        x, cost = _least_squares(problem.residuals, x, free_lens if fit_lens else free_fixed, iterations=300)
        if best is None or cost < best[0]:
            best = (cost, x, base)
    problem.base_rotation = best[2]
    focal, k1, k2, rotation, t = problem.unpack(best[1])
    model = CameraModel(width, height, float(focal), float(k1), float(k2), rotation, np.asarray(t, float))
    return _report(model, marks, lines, fit_lens)


def _report(model: CameraModel, marks: list[Mark], lines: list[Line], lens_fitted: bool) -> Fit:
    errors, mark_errors, line_errors = [], [], []
    for m in marks:
        px = float(np.linalg.norm(model.to_image([m.xyz])[0] - m.pixel))
        mark_errors.append((m.name, px))
        errors.append(px)
    for line in lines:
        a, b = np.array([line.start, line.end], float) @ model.rotation.T + model.translation
        image_line = np.cross(a, b)
        q = (np.array(line.pixels, float).reshape(-1, 2) - model.centre) / model.scale
        und, stretch = undistort(q, model.k1, model.k2)
        rays = np.c_[und / model.focal, np.ones(len(q))]
        with np.errstate(divide="ignore", invalid="ignore"):
            off = np.abs(rays @ image_line) / np.hypot(image_line[0], image_line[1]) * model.focal * model.scale
        off = off * stretch
        seen = np.isfinite(off)
        line_errors.append((line.name, float(np.sqrt(np.mean(off[seen] ** 2))) if seen.any() else float("nan")))
        errors.extend(off[seen])
    rms = float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0
    return Fit(model, rms, mark_errors, line_errors, lens_fitted)


def from_clicks(goal: Goal, clicks: dict, width: int, height: int) -> Fit:
    """The fit of what the interface saves: {"lens": kind, "side": "behind" | "front", "marks": {name: [x, y]},
    "lines": {name: [[x, y], ...]}}. Unknown names are left out."""
    known, straight = goal.marks(), goal.lines()
    marks = [
        Mark(name, known[name], (float(p[0]), float(p[1])))
        for name, p in (clicks.get("marks") or {}).items()
        if name in known and p
    ]
    lines = [
        Line(name, *straight[name], [(float(p[0]), float(p[1])) for p in pixels])
        for name, pixels in (clicks.get("lines") or {}).items()
        if name in straight and pixels
    ]
    side = "front" if clicks.get("side") == "front" else "behind"
    return fit(goal, marks, lines, width, height, str(clicks.get("lens") or DEFAULT_LENS), side=side)


# ---- what the fitted camera tells --------------------------------------------------------------------------


def sights(model: CameraModel, pixels) -> tuple[np.ndarray, np.ndarray]:
    """The camera's place and the line of sight of each pixel (N, 3, unit), in the goal frame."""
    rays = model.rays(pixels) @ model.rotation
    return model.position(), rays / np.linalg.norm(rays, axis=1)[:, None]


def on_goal_plane(model: CameraModel, pixels) -> np.ndarray:
    """Where the line of sight of each pixel crosses the goal plane (y = 0): (N, 2) as (x across, z up). NaN when
    it does not (the camera looks along the plane)."""
    eye, rays = sights(model, pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        along = -eye[1] / rays[:, 1]
    out = np.c_[eye[0] + along * rays[:, 0], eye[2] + along * rays[:, 2]]
    out[~(along > 0)] = np.nan
    return out


def at_distance(model: CameraModel, pixels, far) -> np.ndarray:
    """The point of each pixel's line of sight that is `far` metres from the camera: (N, 3) in the goal frame."""
    eye, rays = sights(model, pixels)
    return eye + rays * np.asarray(far, float).reshape(-1, 1)


def at_height(model: CameraModel, pixels, z) -> np.ndarray:
    """The point of each pixel's line of sight that is `z` metres above the ground: (N, 3). NaN when it never is
    in front of the camera."""
    eye, rays = sights(model, pixels)
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (np.asarray(z, float) - eye[2]) / rays[:, 2]
    out = eye + rays * np.asarray(along, float).reshape(-1, 1)
    out[~(along > 0)] = np.nan
    return out


def metres_per_pixel(model: CameraModel, pixel, far: float) -> float:
    """What one pixel is worth, in metres, at `far` metres from the camera around that pixel (across the line of
    sight)."""
    pixel = np.asarray(pixel, float).reshape(1, 2)
    a, b = at_distance(model, np.r_[pixel, pixel + [[1.0, 0.0]]], [far, far])
    return float(np.linalg.norm(a - b))


def ground_trust(model: CameraModel, far: float) -> float:
    """How much the ground can be trusted to place somebody standing `far` metres from the camera, 0 to 1: it is
    read from where their feet are in the picture, which a low camera sees at a grazing angle (a camera 20 cm up
    sees feet 5 m away 2 degrees under the horizon: grass hides them, and a pixel is half a metre). From 12
    degrees down on, fully; under 3, not at all."""
    height = abs(float(model.position()[2]))
    down = np.degrees(np.arctan2(height, max(far, 1e-6)))
    return float(np.clip((down - 3.0) / 9.0, 0.0, 1.0))


def outline(model: CameraModel, goal: Goal, step: float = 0.25) -> dict[str, list]:
    """The goal and the ground in front of it as the camera sees them, for the interface to draw over the
    picture: polylines of pixels (a lens bends them). The posts and the bar, the goal line, then a grid on the
    ground every metre, as deep as the penalty area (or 12 m) and as wide past the posts."""
    w, h = goal.half, goal.height
    depth = (goal.box_m or (goal.arc_m or 12.0, 0.0))[0]
    side = w + min(depth, (goal.box_m or (0.0, depth / 2))[1] or depth / 2)

    def line(a, b) -> list:
        n = max(2, int(np.linalg.norm(np.subtract(b, a)) / step) + 1)
        points = np.linspace(a, b, n)
        pixels = model.to_image(points)
        return [[round(float(x), 1), round(float(y), 1)] for x, y in pixels if np.isfinite(x) and np.isfinite(y)]

    frame = [line((-w, 0, 0), (-w, 0, h)), line((-w, 0, h), (w, 0, h)), line((w, 0, h), (w, 0, 0))]
    grid = []
    for y in np.arange(0.0, depth + 1e-6, 1.0):
        grid.append(line((-side, y, 0), (side, y, 0)))
    for x in np.arange(-np.floor(side), np.floor(side) + 1e-6, 1.0):
        grid.append(line((x, 0, 0), (x, depth, 0)))
    return {"frame": [p for p in frame if len(p) > 1], "grid": [p for p in grid if len(p) > 1]}


def to_json(fit_: Fit, goal: Goal) -> dict:
    """What is kept of a fit: the model, how close it passes to the clicks, where the camera is."""
    x, y, z = (float(v) for v in fit_.position)
    return {
        "model": fit_.model.to_dict(),
        "rms_px": round(fit_.rms_px, 2),
        "marks": [{"name": n, "px": round(e, 1)} for n, e in fit_.mark_errors],
        "lines": [{"name": n, "px": None if not np.isfinite(e) else round(e, 1)} for n, e in fit_.line_errors],
        "lens_fitted": fit_.lens_fitted,
        "camera": {"x_m": round(x, 2), "behind_m": round(-y, 2), "height_m": round(z, 2)},
        "field_of_view_deg": round(fit_.model.field_of_view(), 1),
        "goal": goal.to_json(),
    }
