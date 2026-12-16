"""Camera model of one fixed camera: where it is, where it looks, and how its lens bends the image.

Fitted from a few points of the pitch whose position is known (corners, goal posts...) and from points
clicked along straight pitch lines. Then any pixel on the ground maps to metres on the pitch.

Model: pinhole camera + one-or-two-parameter division model for the lens (Fitzgibbon 2001). Zero means a
perfect linear lens (action cam in "linear" mode); negative values straighten barrel distortion, up to the
strong fisheye of venue cameras. Principal point at the image centre and square pixels: true enough for
these cameras, and it keeps the unknowns few, so a handful of clicks is enough.

Pure numpy: runs in the tests, without GPU or OpenCV.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CameraModel:
    width: int  # image size the model was fitted on (calibrate on the working copy)
    height: int
    focal: float  # focal length / half image diagonal (about 0.7 for a 100° wide lens)
    k1: float  # lens distortion (division model), 0 = straight lines stay straight
    k2: float
    rotation: np.ndarray  # 3x3, pitch frame -> camera frame (x right, y down, z forward)
    translation: np.ndarray  # 3, pitch frame -> camera frame

    @property
    def scale(self) -> float:
        return float(np.hypot(self.width, self.height) / 2)

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.width / 2, self.height / 2])

    def rays(self, pixels) -> np.ndarray:
        """Viewing direction of each pixel, in the camera frame (N, 3), z = 1."""
        q = (np.asarray(pixels, float).reshape(-1, 2) - self.centre) / self.scale
        undistorted, _ = undistort(q, self.k1, self.k2)
        return np.c_[undistorted / self.focal, np.ones(len(q))]

    def to_ground(self, pixels) -> np.ndarray:
        """Pixels (N, 2) -> pitch metres (N, 2), on the ground plane. NaN above the horizon."""
        rays = self.rays(pixels) @ self.rotation  # = R^T d, in the pitch frame
        origin = self.position()
        with np.errstate(divide="ignore", invalid="ignore"):
            along = -origin[2] / rays[:, 2]
        ground = origin[:2] + along[:, None] * rays[:, :2]
        ground[~(along > 0)] = np.nan
        return ground

    def to_image(self, points) -> np.ndarray:
        """Pitch points (N, 2) on the ground, or (N, 3) -> pixels (N, 2). NaN when the camera cannot see them."""
        points = np.asarray(points, float)
        points = points.reshape(-1, points.shape[-1])
        if points.shape[1] == 2:
            points = np.c_[points, np.zeros(len(points))]
        return self.to_pixels(points @ self.rotation.T + self.translation)

    def to_pixels(self, rays) -> np.ndarray:
        """Viewing directions in the camera frame (N, 3) -> pixels (N, 2): the inverse of `rays`. NaN for what is
        behind the camera."""
        rays = np.asarray(rays, float).reshape(-1, 3)
        with np.errstate(divide="ignore", invalid="ignore"):
            normal = rays[:, :2] / rays[:, 2:3]
        q = distort(normal * self.focal, self.k1, self.k2)
        q[rays[:, 2] <= 1e-9] = np.nan
        return self.centre + q * self.scale

    def position(self) -> np.ndarray:
        """Camera centre in the pitch frame (x, y, z): |z| is its height above the ground."""
        return -self.rotation.T @ self.translation

    def field_of_view(self) -> float:
        """Horizontal field of view in degrees."""
        left, right = self.rays([[0, self.height / 2], [self.width, self.height / 2]])
        cos = left @ right / (np.linalg.norm(left) * np.linalg.norm(right))
        return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "focal": self.focal,
            "k1": self.k1,
            "k2": self.k2,
            "rotation": np.round(self.rotation, 10).tolist(),
            "translation": np.round(self.translation, 10).tolist(),
        }

    @staticmethod
    def from_dict(data: dict) -> "CameraModel":
        return CameraModel(
            int(data["width"]),
            int(data["height"]),
            float(data["focal"]),
            float(data["k1"]),
            float(data["k2"]),
            np.array(data["rotation"], float),
            np.array(data["translation"], float),
        )


def undistort(q: np.ndarray, k1: float, k2: float) -> tuple[np.ndarray, np.ndarray]:
    """Distorted -> undistorted image points (normalised by the half diagonal). Also returns the local
    stretch factor D: an error of e on the undistorted side is about e * D pixels on the real image."""
    r2 = (q**2).sum(axis=1)
    d = 1 + k1 * r2 + k2 * r2**2
    with np.errstate(divide="ignore", invalid="ignore"):
        return q / d[:, None], d


def fold_radius(k1: float, k2: float, limit: float = 3.0) -> float:
    """Distance from the centre where the lens model stops being one-to-one (beyond it, it means nothing)."""
    r = np.linspace(0, limit, 3001)
    bad = (1 - k1 * r**2 - 3 * k2 * r**4 <= 0) | (1 + k1 * r**2 + k2 * r**4 <= 0)
    return float(r[np.argmax(bad)]) if bad.any() else limit


def distort(q_undistorted: np.ndarray, k1: float, k2: float) -> np.ndarray:
    """Undistorted -> distorted image points: inverse of `undistort`, by bisection on the radius."""
    ru = np.linalg.norm(q_undistorted, axis=1)
    if k1 == 0 and k2 == 0:
        return q_undistorted.copy()
    top = fold_radius(k1, k2)
    lo, hi = np.zeros_like(ru), np.full_like(ru, top)
    for _ in range(50):
        mid = (lo + hi) / 2
        below = mid / (1 + k1 * mid**2 + k2 * mid**4) < ru
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    rd = (lo + hi) / 2
    r = np.linspace(0, top, 3001)[:-1]
    reachable = np.max(r / (1 + k1 * r**2 + k2 * r**4))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = q_undistorted * np.where(ru > 0, rd / ru, 1.0)[:, None]
    q[~(ru < reachable)] = np.nan
    return q


def rodrigues(v: np.ndarray) -> np.ndarray:
    """Rotation vector -> 3x3 rotation matrix."""
    theta = float(np.linalg.norm(v))
    k = np.zeros(3) if theta < 1e-12 else v / theta
    cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * cross + (1 - np.cos(theta)) * cross @ cross


def turned(vectors: np.ndarray, turns: np.ndarray) -> np.ndarray:
    """Each row of `vectors` (N, 3) turned by the rotation vector of the same row of `turns` (N, 3, radians): what
    `rodrigues` does, for many small rotations at once (a camera that moves a little during a match, drift.py)."""
    vectors, turns = np.asarray(vectors, float).reshape(-1, 3), np.asarray(turns, float).reshape(-1, 3)
    theta = np.linalg.norm(turns, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        axis = np.where(theta > 1e-12, turns / theta, 0.0)
    return (
        vectors * np.cos(theta)
        + np.cross(axis, vectors) * np.sin(theta)
        + axis * (axis * vectors).sum(axis=1, keepdims=True) * (1 - np.cos(theta))
    )


def look_at(position, target, up=(0.0, 0.0, 1.0)) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation of a camera at `position` looking at `target` (used by the tests)."""
    position, target = np.asarray(position, float), np.asarray(target, float)
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.array([right, down, forward])
    return rotation, -rotation @ position


# ---------------------------------------------------------------------------------------------- fitting
# Pitch size: a vector (length, width, goal width, 1). A standard mark or line knows its position as
# coefficients on it ("on_size"), so an unknown size can be fitted along with the camera.


def nominal_size(goal_width: float | None = None, kind: str | None = None) -> tuple:
    """The typical size to start from when a pitch's is not known: of its kind of pitch (formats.py) when the
    match file says the game, else of the game its goals are made for (5-a-side, goals 3 m; 11-a-side)."""
    from .formats import PITCHES, pitch_of

    return (PITCHES[kind] if kind else pitch_of(None, goal_width)).size


SIZE_NAMES = ("length_m", "width_m", "goal_width_m")


@dataclass
class KnownPoint:
    name: str
    pitch: tuple[float, float]  # metres, on the ground (at the nominal size when on_size is set)
    pixel: tuple[float, float]
    on_size: tuple | None = None  # ((x coefficients), (y coefficients)) on (length, width, goal, 1)
    at_s: float | None = None  # a camera that follows play: the second of the video it was clicked on


@dataclass
class LinePoints:
    """Pixels clicked along one straight line of the pitch: x = value or y = value (value None = unknown:
    the line is only known to be straight and parallel to that axis, like a turf stripe)."""

    name: str
    axis: str  # "x" or "y"
    value: float | None
    pixels: list = field(default_factory=list)
    on_size: tuple | None = None  # coefficients of the value on (length, width, goal, 1)
    at_s: float | None = None  # a camera that follows play: the second of the video they were clicked on


@dataclass
class Fit:
    model: CameraModel
    rms_px: float
    point_errors: list  # (name, pixels, metres) per known point
    line_errors: list  # (name, rms pixels, max metres) per line
    line_values: dict  # fitted position of the lines given as unknown
    size: tuple | None = None  # pitch (length, width, goal width) used or found, in metres
    estimated: tuple = ()  # which of SIZE_NAMES were found by the fit rather than given
    scale_known: bool = True  # False: shape found, but the whole pitch could be bigger or smaller

    def scaled(self, factor: float) -> "Fit":
        """Same camera and pitch, everything `factor` times bigger (once the real scale is known)."""
        model = CameraModel(
            self.model.width,
            self.model.height,
            self.model.focal,
            self.model.k1,
            self.model.k2,
            self.model.rotation,
            self.model.translation * factor,
        )
        return Fit(
            model,
            self.rms_px,
            [(n, px, m * factor) for n, px, m in self.point_errors],
            [(n, px, m * factor) for n, px, m in self.line_errors],
            {n: v * factor for n, v in self.line_values.items()},
            tuple(v * factor for v in self.size) if self.size else None,
            self.estimated,
            True,
        )


def _normaliser(p: np.ndarray) -> np.ndarray:
    """Hartley normalisation: points centred, at sqrt(2) from the centre on average."""
    mean = p.mean(axis=0)
    spread = np.sqrt(((p - mean) ** 2).sum(axis=1).mean() / 2) or 1.0
    return np.array([[1 / spread, 0, -mean[0] / spread], [0, 1 / spread, -mean[1] / spread], [0, 0, 1]])


def _ground_homography(world: np.ndarray, image: np.ndarray, line_world: list, line_image: list) -> np.ndarray:
    """Linear first guess of the ground -> image homography, from the known points (2 equations each) and the
    points on known lines (1 equation each), so that marks nearly in a row are still enough."""
    tw = _normaliser(world)
    ti = _normaliser(np.concatenate([image] + line_image))
    rows = []
    for (x, y, _), m in zip(np.c_[world, np.ones(len(world))] @ tw.T, np.c_[image, np.ones(len(image))] @ ti.T):
        rows.append(np.r_[-m, np.zeros(3), x * m])
        rows.append(np.r_[np.zeros(3), -m, y * m])
    for line, pixels in zip(line_world, line_image):
        a, b, c = np.linalg.inv(tw).T @ line
        for m in np.c_[pixels, np.ones(len(pixels))] @ ti.T:
            rows.append(np.r_[a * m, b * m, c * m])
    to_ground = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)  # image -> ground, normalised
    return np.linalg.inv(np.linalg.inv(tw) @ to_ground @ ti)


def _pose_from_homography(h: np.ndarray, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plane-to-camera homography (normalised camera) -> rotation, translation, with the points in front."""
    scale = 2 / (np.linalg.norm(h[:, 0]) + np.linalg.norm(h[:, 1]))
    r1, r2, t = h[:, 0] * scale, h[:, 1] * scale, h[:, 2] * scale
    if np.mean(world @ np.c_[r1, r2].T[:, 2] + t[2]) < 0:
        r1, r2, t = -r1, -r2, -t
    u, _, vt = np.linalg.svd(np.c_[r1, r2, np.cross(r1, r2)])
    return u @ vt, t


def _least_squares(fun, x: np.ndarray, free: np.ndarray, iterations: int = 100) -> tuple[np.ndarray, float]:
    """Levenberg-Marquardt with a numerical Jacobian, on the unknowns marked free: plenty for a dozen."""
    x, index = x.copy(), np.flatnonzero(free)

    def at(values):
        moved = x.copy()
        moved[index] = values
        return fun(moved)

    v = x[index]
    r = at(v)
    cost, damping = float(r @ r), 1e-3
    for _ in range(iterations):
        step = 1e-6 * (1 + np.abs(v))
        jac = np.empty((len(r), len(v)))
        for j in range(len(v)):
            moved = v.copy()
            moved[j] += step[j]
            jac[:, j] = (at(moved) - r) / step[j]
        a, g = jac.T @ jac, jac.T @ r
        gain = 0.0
        while damping < 1e12:
            dv = -np.linalg.solve(a + damping * np.diag(np.diag(a) + 1e-9), g)
            r_new = at(v + dv)
            cost_new = float(r_new @ r_new)
            if np.isfinite(cost_new) and cost_new < cost:
                gain, v, r, cost, damping = cost - cost_new, v + dv, r_new, cost_new, max(damping / 3, 1e-9)
                break
            damping *= 4
        if gain <= 1e-10 * (1 + cost):
            break
    x[index] = v
    return x, cost


class _Problem:
    """Unknowns: log focal, k1, k2, small rotation, translation, the position of each unknown line, then the
    log of each unknown pitch size."""

    def __init__(
        self,
        points: list[KnownPoint],
        lines: list[LinePoints],
        width: int,
        height: int,
        size: tuple | None,
        nominal: tuple | None = None,
    ):
        self.width, self.height = width, height
        self.scale = np.hypot(width, height) / 2
        centre = np.array([width / 2, height / 2])
        self.q_points = (np.array([p.pixel for p in points], float).reshape(-1, 2) - centre) / self.scale
        self.lines = [ln for ln in lines if ln.pixels]
        self.q_lines = [(np.array(ln.pixels, float).reshape(-1, 2) - centre) / self.scale for ln in self.lines]
        # clicks may lie outside the picture (a corner out of frame, placed by eye): the lens must stay one-to-one
        # out to the farthest of them, not only over the image (radius 1 = image corner)
        radii = [np.linalg.norm(q, axis=1) for q in [self.q_points] + self.q_lines if len(q)]
        farthest = max((float(r.max()) for r in radii), default=0.0)
        self.reach = float(np.clip(1.02 * farthest, 1.02, 3.0))
        self.unknown = [i for i, ln in enumerate(self.lines) if ln.value is None]
        # pitch size: given values stay fixed, missing ones are fitted
        self.sized = size is not None
        size = size or (None, None, None)
        nominal = nominal or nominal_size(size[2])
        self.size0 = np.array([v if v is not None else nominal[i] for i, v in enumerate(size)] + [1.0])
        self.fixed = np.array([p.pitch for p in points], float).reshape(-1, 2)
        self.terms = np.array(
            [p.on_size if (self.sized and p.on_size is not None) else np.zeros((2, 4)) for p in points], float
        ).reshape(-1, 2, 4)
        self.has_terms = np.array([self.sized and p.on_size is not None for p in points], bool)
        self.line_terms = [
            np.array(ln.on_size, float) if self.sized and ln.on_size is not None else None for ln in self.lines
        ]
        used = np.zeros(3, bool)
        for t in list(self.terms[self.has_terms]) + [t[None] for t in self.line_terms if t is not None]:
            used |= np.abs(t[..., :3]).reshape(-1, 3).sum(axis=0) > 0
        self.free_size = [i for i in range(3) if size[i] is None and used[i]]
        # a mark or a line at a set distance from a goal line, a post or the centre (the areas, the penalty spots,
        # the centre circle of a bigger pitch) is in metres too
        set_distance = any(
            np.abs(t[..., 3]).sum() > 0
            for t in list(self.terms[self.has_terms]) + [t for t in self.line_terms if t is not None]
        )
        metres_given = (
            any(size[i] is not None and used[i] for i in range(3))
            or set_distance
            or np.abs(self.fixed[~self.has_terms]).sum() > 0
            or any(t is None and ln.value not in (None, 0) for ln, t in zip(self.lines, self.line_terms))
        )
        self.gauge = None
        if self.free_size and not metres_given:  # nothing in metres: only the shape can be found
            self.gauge = self.free_size.pop(0)
        world0 = self.world(self.size0)
        self.middle = world0.mean(axis=0)
        self.extent = max(10.0, float(np.ptp(world0, axis=0).max()))
        self.base = 9 + len(self.unknown)
        self.base_rotation = np.eye(3)

    def world(self, size: np.ndarray) -> np.ndarray:
        world = self.fixed.copy()
        world[self.has_terms] = self.terms[self.has_terms] @ size
        return world

    def free(self, lens_terms: int) -> np.ndarray:
        mask = np.ones(self.base + len(self.free_size), bool)
        mask[1] = lens_terms >= 1
        mask[2] = lens_terms >= 2
        return mask

    def unpack(self, x):
        rotation = rodrigues(x[3:6]) @ self.base_rotation
        size = self.size0.copy()
        for j, i in enumerate(self.free_size):
            size[i] = np.exp(x[self.base + j])
        values = [ln.value if t is None else float(t @ size) for ln, t in zip(self.lines, self.line_terms)]
        for i, v in zip(self.unknown, x[9 : self.base]):
            values[i] = v
        return np.exp(x[0]), x[1], x[2], rotation, x[6:9], values, size

    def residuals(self, x) -> np.ndarray:
        focal, k1, k2, rotation, t, values, size = self.unpack(x)
        world = self.world(size)
        out = []
        undistorted, stretch = undistort(self.q_points, k1, k2)
        cam = np.c_[world, np.zeros(len(world))] @ rotation.T + t
        depth = np.maximum(cam[:, 2], 1e-6)
        err = (undistorted / focal - cam[:, :2] / depth[:, None]) * (focal * self.scale * stretch)[:, None]
        behind = cam[:, 2] <= 1e-6
        err[behind] = 1e3 * (1 - cam[behind, 2:3])
        out.append(err.ravel())
        plane = np.c_[rotation[:, 0], rotation[:, 1], t]
        if abs(np.linalg.det(plane)) < 1e-12:
            return np.full(self.size(), 1e6)
        to_plane = np.linalg.inv(plane)
        for line, q, value in zip(self.lines, self.q_lines, values):
            world_line = np.array([1.0, 0, -value]) if line.axis == "x" else np.array([0, 1.0, -value])
            image_line = to_plane.T @ world_line
            und, stretch = undistort(q, k1, k2)
            rays = np.c_[und / focal, np.ones(len(q))]
            out.append(rays @ image_line / np.hypot(image_line[0], image_line[1]) * focal * self.scale * stretch)
        # physical sense: the lens stays one-to-one over the image and every click, the camera is above the
        # ground, unknown lines stay near the pitch, the pitch keeps the shape of a pitch
        r = np.linspace(0, self.reach, 18)
        slope, stretch = 1 - k1 * r**2 - 3 * k2 * r**4, 1 + k1 * r**2 + k2 * r**4
        out.append(1e3 * (np.maximum(0, 0.05 - slope) + np.maximum(0, 0.05 - stretch)))
        height = abs((rotation.T @ t)[2])
        out.append([100 * max(0.0, 0.5 * size[0] / 30 - height)])
        out.append(
            [
                10 * max(0.0, abs(v - self.middle[0 if self.lines[i].axis == "x" else 1]) - 2 * self.extent)
                for i, v in zip(self.unknown, x[9 : self.base])
            ]
        )
        ratio, goal = size[1] / size[0], size[2] / size[1]
        out.append(
            [
                1e3 * (max(0.0, 0.3 - ratio) + max(0.0, ratio - 1.0)),
                1e3 * (max(0.0, 0.08 - goal) + max(0.0, goal - 0.45)),
            ]
        )
        res = np.concatenate(out)
        return np.where(np.isfinite(res), res, 1e6)

    def size(self) -> int:
        return 2 * len(self.q_points) + sum(len(q) for q in self.q_lines) + 21 + len(self.unknown)

    def start(self, focal: float, k1: float) -> np.ndarray | None:
        """First guess for a given focal length and lens: linear fit of the ground homography, then the pose."""
        undistorted, _ = undistort(self.q_points, k1, 0.0)
        _, _, _, _, _, values, size = self.unpack(
            np.r_[0.0, 0, 0, np.zeros(6), np.zeros(len(self.unknown)), np.log(self.size0[self.free_size])]
        )
        known = [i for i in range(len(self.lines)) if i not in self.unknown]
        line_world = [
            np.array([1.0, 0, -values[i]]) if self.lines[i].axis == "x" else np.array([0, 1.0, -values[i]])
            for i in known
        ]
        line_image = [undistort(self.q_lines[i], k1, 0.0)[0] / focal for i in known]
        if not (np.isfinite(undistorted).all() and all(np.isfinite(m).all() for m in line_image)):
            return None
        world = self.world(size)
        h = _ground_homography(world, undistorted / focal, line_world, line_image)
        rotation, t = _pose_from_homography(h, world)
        self.base_rotation = rotation
        x = np.r_[
            np.log(focal), k1, 0.0, np.zeros(3), t, np.zeros(len(self.unknown)), np.log(self.size0[self.free_size])
        ]
        model = CameraModel(self.width, self.height, focal, k1, 0.0, rotation, t)
        for j, i in enumerate(self.unknown):  # unknown lines: where their pixels land on the ground
            axis = 0 if self.lines[i].axis == "x" else 1
            found = np.nanmedian(model.to_ground(self.lines[i].pixels)[:, axis])
            x[9 + j] = found if np.isfinite(found) else self.middle[axis]
        return x if np.isfinite(x).all() else None


def check_geometry(points: list[KnownPoint]):
    """Raises ValueError (with what to do) when the known points cannot fix the camera."""
    if len(points) < 4:
        raise ValueError(
            f"{len(points)} known points: at least 4 are needed (corners, goal posts, halfway line "
            "ends, centre spot...), spread over the pitch"
        )
    world = np.array([p.pitch for p in points], float)
    spread = np.linalg.svd(world - world.mean(axis=0), compute_uv=False)
    if spread[1] < 0.05 * spread[0]:
        raise ValueError("the known points are almost on one line: add one away from that line")


def fit(
    points: list[KnownPoint],
    lines: list[LinePoints],
    width: int,
    height: int,
    terms: int | None = None,
    size: tuple | None = None,
    nominal: tuple | None = None,
) -> Fit:
    """Fits the camera model. terms = number of lens distortion terms (0, 1, 2); None = as many as the
    number of clicks allows. size = (length, width, goal width) of the pitch with None for what is unknown:
    the fit then finds it from the marks and lines that depend on it (only its shape when no length at all is
    given: see Fit.scale_known). size None = take the points' coordinates as they are. nominal = the usual size
    of this kind of pitch, where the search for what is unknown starts (default: told by the goals).
    Several first guesses (focal length, lens) are tried with the lens fixed, the best ones are then refined
    with the lens free."""
    check_geometry(points)
    lines = [ln for ln in lines if ln.pixels]
    problem = _Problem(points, lines, width, height, size, nominal)
    if terms is None:
        constraints = (
            2 * len(points) + sum(len(ln.pixels) for ln in lines) - len(problem.unknown) - len(problem.free_size)
        )
        terms = 2 if constraints >= 16 else 1 if constraints >= 11 else 0
    guesses = []
    for k1 in (0.0, -0.2, -0.4, -0.6) if terms else (0.0,):
        for focal in (0.4, 0.55, 0.75, 1.0, 1.4):
            x = problem.start(focal, k1)
            if x is not None:
                x, cost = _least_squares(problem.residuals, x, problem.free(0), iterations=40)
                guesses.append((cost, x, problem.base_rotation))
    if not guesses:
        raise ValueError("could not fit the camera: check the clicked points")
    best = None
    for _, x, base in sorted(guesses, key=lambda g: g[0])[:3]:
        problem.base_rotation = base
        x, cost = _least_squares(problem.residuals, x, problem.free(terms), iterations=300)
        if best is None or cost < best[0]:
            best = (cost, x, base)
    problem.base_rotation = best[2]
    focal, k1, k2, rotation, t, values, found = problem.unpack(best[1])
    model = CameraModel(width, height, float(focal), float(k1), float(k2), rotation, np.asarray(t, float))
    world = problem.world(found)
    points = [KnownPoint(p.name, tuple(w), p.pixel, p.on_size) for p, w in zip(points, world)]
    result = _report(model, points, lines, values)
    if problem.sized:
        estimated = problem.free_size + ([problem.gauge] if problem.gauge is not None else [])
        result.size = tuple(float(v) for v in found[:3])
        result.estimated = tuple(SIZE_NAMES[i] for i in sorted(estimated))
        result.scale_known = problem.gauge is None
    return result


class _SightProblem(_Problem):
    """The same unknowns for a camera that follows play, whose clicks were made on many frames. A click is then no
    pixel of one picture but a line of sight from the camera: `sights` (N, 3), the direction (x, y, z) of each
    click in the frame of the camera at one chosen moment, x and y still to be divided by the focal length (that
    is what a map between two frames gives without knowing the lens, see calibrate.sights). Lines of sight can be
    a quarter turn apart and more (the two near corners of a pitch seen from its touchline): no picture holds
    them all, so the fit compares directions, in pixels at the middle of a picture (an angle times the focal)."""

    def __init__(self, points, lines, sights, line_sights, width, height, size, nominal=None):
        blank = [KnownPoint(p.name, p.pitch, (width / 2, height / 2), p.on_size) for p in points]
        kept = [i for i, ln in enumerate(lines) if ln.pixels]
        super().__init__(
            blank,
            [
                LinePoints(
                    lines[i].name,
                    lines[i].axis,
                    lines[i].value,
                    [(width / 2, height / 2)] * len(lines[i].pixels),
                    lines[i].on_size,
                )
                for i in kept
            ],
            width,
            height,
            size,
            nominal,
        )
        self.sights = np.asarray(sights, float).reshape(-1, 3)
        self.line_sights = [np.asarray(line_sights[i], float).reshape(-1, 3) for i in kept]

    @staticmethod
    def directions(sights: np.ndarray, focal: float) -> np.ndarray:
        rays = np.c_[sights[:, :2] / focal, sights[:, 2]]
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)

    @staticmethod
    def two_points(axis: str, value: float) -> np.ndarray:
        """Two points of the line axis = value, on the ground."""
        return np.array(
            [[value, -50.0, 0.0], [value, 50.0, 0.0]] if axis == "x" else [[-50.0, value, 0.0], [50.0, value, 0.0]]
        )

    def residuals(self, x) -> np.ndarray:
        focal, _, _, rotation, t, values, size = self.unpack(x)
        gain = self.scale  # an angle, in pixels of a picture whose focal is 1: one that grew with the focal
        world = self.world(size)  # would let the fit shrink the focal to nothing, and every error with it
        cam = np.c_[world, np.zeros(len(world))] @ rotation.T + t
        cam = cam / np.maximum(np.linalg.norm(cam, axis=1, keepdims=True), 1e-9)
        out = [((self.directions(self.sights, focal) - cam) * gain).ravel()]
        for line, sights, value in zip(self.lines, self.line_sights, values):
            a, b = self.two_points(line.axis, value) @ rotation.T + t
            across = np.cross(a, b)  # the plane through the camera and the line: a sight on the line lies in it
            out.append(self.directions(sights, focal) @ (across / max(np.linalg.norm(across), 1e-9)) * gain)
        height = abs((rotation.T @ t)[2])
        out.append([100 * max(0.0, 0.5 * size[0] / 30 - height)])
        out.append(
            [
                10 * max(0.0, abs(v - self.middle[0 if self.lines[i].axis == "x" else 1]) - 2 * self.extent)
                for i, v in zip(self.unknown, x[9 : self.base])
            ]
        )
        ratio, goal = size[1] / size[0], size[2] / size[1]
        out.append(
            [
                1e3 * (max(0.0, 0.3 - ratio) + max(0.0, ratio - 1.0)),
                1e3 * (max(0.0, 0.08 - goal) + max(0.0, goal - 0.45)),
            ]
        )
        res = np.concatenate([np.ravel(part) for part in out])
        return np.where(np.isfinite(res), res, 1e6)

    def start_at(self, model: "CameraModel", size: tuple) -> np.ndarray | None:
        """A first guess given: the camera `model` (its focal, where it is and looks) on a pitch of `size`."""
        self.base_rotation = np.asarray(model.rotation, float)
        x = np.r_[
            np.log(model.focal),
            0.0,
            0.0,
            np.zeros(3),
            np.asarray(model.translation, float),
            [self.middle[0 if self.lines[i].axis == "x" else 1] for i in self.unknown],
            np.log([max(float(size[i]), 1e-3) for i in self.free_size]),
        ]
        return x if np.isfinite(x).all() else None

    def start(self, focal: float, k1: float = 0.0) -> np.ndarray | None:
        """First guess for a focal length: a picture is made up, looking where the sights look on average, and
        the ground homography fitted in it from the sights it holds (less than 75 degrees from its middle)."""
        _, _, _, _, _, values, size = self.unpack(
            np.r_[0.0, 0, 0, np.zeros(6), np.zeros(len(self.unknown)), np.log(self.size0[self.free_size])]
        )
        rays = self.directions(self.sights, focal)
        every = np.concatenate([rays] + [self.directions(s, focal) for s in self.line_sights])
        ahead = every.sum(axis=0)
        ahead /= np.linalg.norm(ahead)
        right = np.cross([0.0, 1.0, 0.0], ahead)
        right /= np.linalg.norm(right)
        turn = np.array([right, np.cross(ahead, right), ahead])  # the camera frame -> the made-up picture
        seen = rays @ turn.T
        front = seen[:, 2] > 0.25
        if front.sum() < 4:
            return None
        world = self.world(size)
        known = [i for i in range(len(self.lines)) if i not in self.unknown]
        line_world, line_image = [], []
        for i in known:
            there = self.directions(self.line_sights[i], focal) @ turn.T
            there = there[there[:, 2] > 0.25]
            if len(there):
                line_world.append(
                    np.array([1.0, 0, -values[i]]) if self.lines[i].axis == "x" else np.array([0, 1.0, -values[i]])
                )
                line_image.append(there[:, :2] / there[:, 2:3])
        try:
            h = _ground_homography(world[front], seen[front, :2] / seen[front, 2:3], line_world, line_image)
            rotation, t = _pose_from_homography(h, world[front])
        except np.linalg.LinAlgError:
            return None
        self.base_rotation = turn.T @ rotation
        x = np.r_[
            np.log(focal),
            0.0,
            0.0,
            np.zeros(3),
            turn.T @ t,
            [self.middle[0 if self.lines[i].axis == "x" else 1] for i in self.unknown],
            np.log(self.size0[self.free_size]),
        ]
        return x if np.isfinite(x).all() else None


def _far_off(problem: "_SightProblem", x) -> bool:
    """A fit gone to nothing: a lens zoomed without end on a camera ever further away (from far enough, every
    sight looks the same way), rather than a camera near the pitch."""
    focal, _, _, rotation, t, _, size = problem.unpack(x)
    place = -rotation.T @ np.asarray(t, float)
    return bool(focal > 20 or np.hypot(*(place[:2] - problem.middle)) > 5 * max(size[0], size[1], problem.extent))


def fit_sights(
    points: list[KnownPoint],
    lines: list[LinePoints],
    sights,
    line_sights,
    width: int,
    height: int,
    size: tuple | None = None,
    nominal: tuple | None = None,
    start: tuple | None = None,
) -> Fit:
    """Fits a camera that follows play from lines of sight (see `_SightProblem`): `sights` for the known points,
    `line_sights` for the points of each line, in the frame of the camera at the moment its model is wanted for.
    No lens terms. The errors of the result are in pixels at the middle of a picture. `start`: a camera already
    near (a CameraModel of that frame, and the pitch's (length, width, goal width)), tried as well as the
    guesses made from the clicks."""
    check_geometry(points)
    problem = _SightProblem(points, lines, sights, line_sights, width, height, size, nominal)
    best = None
    for focal in (0.4, 0.55, 0.75, 1.0, 1.4, 2.0, 2.8, None):
        x = problem.start(focal) if focal is not None else (problem.start_at(*start) if start else None)
        if x is None:
            continue
        base = problem.base_rotation
        x, cost = _least_squares(problem.residuals, x, problem.free(0), iterations=300)
        if (best is None or cost < best[0]) and not _far_off(problem, x):
            best = (cost, x, base)
    if best is None:
        raise ValueError("could not fit the camera: check the clicked points")
    problem.base_rotation = best[2]
    focal, _, _, rotation, t, values, found = problem.unpack(best[1])
    model = CameraModel(width, height, float(focal), 0.0, 0.0, rotation, np.asarray(t, float))
    gain, place = focal * problem.scale, model.position()

    def ground(sights):
        """Where each sight meets the ground (N, 2); NaN for those that do not."""
        rays = problem.directions(sights, focal) @ rotation
        with np.errstate(divide="ignore", invalid="ignore"):
            along = -place[2] / rays[:, 2]
        out = place[:2] + along[:, None] * rays[:, :2]
        out[~(along > 0)] = np.nan
        return out

    world = problem.world(found)
    cam = np.c_[world, np.zeros(len(world))] @ rotation.T + t
    off = (
        np.linalg.norm(
            problem.directions(problem.sights, focal) - cam / np.linalg.norm(cam, axis=1, keepdims=True), axis=1
        )
        * gain
    )
    metres = np.linalg.norm(ground(problem.sights) - world, axis=1)
    point_errors = [(p.name, float(px), float(m)) for p, px, m in zip(points, off, metres)]
    errors, line_errors = list(off), []
    for line, sights, value in zip(problem.lines, problem.line_sights, values):
        a, b = problem.two_points(line.axis, value) @ rotation.T + t
        across = np.cross(a, b)
        px = np.abs(problem.directions(sights, focal) @ (across / np.linalg.norm(across))) * gain
        away = np.abs(ground(sights)[:, 0 if line.axis == "x" else 1] - value)
        line_errors.append(
            (
                line.name,
                float(np.sqrt(np.mean(px**2))),
                float(np.nanmax(away)) if np.isfinite(away).any() else float("nan"),
            )
        )
        errors.extend(px)
    unknown = {ln.name: float(v) for ln, v in zip(problem.lines, values) if ln.value is None}
    result = Fit(model, float(np.sqrt(np.mean(np.square(errors)))), point_errors, line_errors, unknown)
    if problem.sized:
        estimated = problem.free_size + ([problem.gauge] if problem.gauge is not None else [])
        result.size = tuple(float(v) for v in found[:3])
        result.estimated = tuple(SIZE_NAMES[i] for i in sorted(estimated))
        result.scale_known = problem.gauge is None
    return result


def _report(model: CameraModel, points: list[KnownPoint], lines: list[LinePoints], values: list) -> Fit:
    errors, point_errors, line_errors = [], [], []
    for p in points:
        px = float(np.linalg.norm(model.to_image([p.pitch])[0] - p.pixel))
        metres = float(np.linalg.norm(model.to_ground([p.pixel])[0] - p.pitch))
        point_errors.append((p.name, px, metres))
        errors.append(px)
    for line, value in zip(lines, values):
        ground = model.to_ground(line.pixels)
        axis = 0 if line.axis == "x" else 1
        off_m = np.abs(ground[:, axis] - value)
        snapped = ground.copy()
        snapped[:, axis] = value
        off_px = np.linalg.norm(model.to_image(snapped) - np.array(line.pixels, float), axis=1)
        seen = np.isfinite(off_px)
        line_errors.append(
            (
                line.name,
                float(np.sqrt(np.mean(off_px[seen] ** 2))) if seen.any() else float("nan"),
                float(np.max(off_m[seen])) if seen.any() else float("nan"),
            )
        )
        errors.extend(off_px)
    rms = float(np.sqrt(np.nanmean(np.square(errors)))) if errors else 0.0
    unknown = {ln.name: float(v) for ln, v in zip(lines, values) if ln.value is None}
    return Fit(model, rms, point_errors, line_errors, unknown)


# ------------------------------------------------------------------------------------------ the pitch scale

PERSON_HEIGHT_M = 1.75  # median height of a detection box around an adult player (standing or running)


def heights(model: CameraModel, boxes) -> np.ndarray:
    """Height of people standing on the pitch, in the model's unit, from their boxes (x1, y1, x2, y2): the
    feet (bottom centre) are on the ground, the head (top centre) straight above them."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    middle = (boxes[:, 0] + boxes[:, 2]) / 2
    feet = np.c_[model.to_ground(np.c_[middle, boxes[:, 3]]), np.zeros(len(boxes))]
    rays = model.rays(np.c_[middle, boxes[:, 1]]) @ model.rotation  # head directions, pitch frame
    origin = model.position()
    # closest points between the head ray (origin + s * ray) and the vertical through the feet (feet + z * up)
    w = origin - feet
    a, b = (rays**2).sum(axis=1), rays[:, 2]
    d, e = (rays * w).sum(axis=1), w[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (a * e - b * d) / (a - b**2)
    return z * np.sign(origin[2])
