"""Camera model of one fixed camera, fitted on the marks and lines of a volleyball court (court.py).

Copied from football's lens.py, as agreed in nitocode/nitomatch#33 (a sport never imports another sport's code):
the same pinhole camera with a division model for the lens (Fitzgibbon 2001), principal point at the image
centre and square pixels, fitted by Levenberg-Marquardt from several first guesses. What changed for volleyball:

- the court's size is set by the rules, so nothing of it is fitted;
- marks and lines may stand above the floor: the top of the net and the antennas sit at a set height over the
  sidelines, and tell the camera's height and tilt better than the floor alone does from a low phone;
- a line is any straight segment of the court, on the floor or in the air, given by its two ends.

The first guess comes from the floor: at least 4 floor marks not in a row (corners may be placed outside the
picture). Then any pixel on the floor maps to court metres (to_ground), and any court point to its pixel
(to_image).

Pure numpy: runs in the tests, without GPU or OpenCV.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class CameraModel:
    width: int  # image size the model was fitted on
    height: int
    focal: float  # focal length / half image diagonal (about 0.7 for a 100° wide lens)
    k1: float  # lens distortion (division model), 0 = straight lines stay straight
    k2: float
    rotation: np.ndarray  # 3x3, court frame -> camera frame (x right, y down, z forward)
    translation: np.ndarray  # 3, court frame -> camera frame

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
        """Pixels (N, 2) -> court metres (N, 2), on the floor. NaN above the horizon."""
        rays = self.rays(pixels) @ self.rotation  # = R^T d, in the court frame
        origin = self.position()
        with np.errstate(divide="ignore", invalid="ignore"):
            along = -origin[2] / rays[:, 2]
        ground = origin[:2] + along[:, None] * rays[:, :2]
        ground[~(along > 0)] = np.nan
        return ground

    def to_image(self, points) -> np.ndarray:
        """Court points (N, 2) on the floor, or (N, 3) -> pixels (N, 2). NaN when the camera cannot see them."""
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
        """Camera centre in the court frame (x, y, z): z is its height above the floor."""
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


@dataclass
class KnownPoint:
    name: str
    court: tuple  # (x, y) on the floor or (x, y, z), metres (Court.marks)
    pixel: tuple[float, float]

    @property
    def xyz(self) -> np.ndarray:
        p = np.asarray(self.court, float)
        return np.r_[p, 0.0] if len(p) == 2 else p


@dataclass
class LinePoints:
    """Pixels clicked along one straight line of the court, on the floor or in the air (Court.lines): the line
    through `start` and `end`, each (x, y, z) in metres. The pixels may fall anywhere along it, even beyond its
    ends (a sideline seen past the corner)."""

    name: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    pixels: list = field(default_factory=list)

    @property
    def on_floor(self) -> bool:
        return self.start[2] == 0 and self.end[2] == 0


@dataclass
class Fit:
    model: CameraModel
    rms_px: float
    point_errors: list  # (name, pixels, metres) per known point; metres on the floor, NaN for a point in the air
    line_errors: list  # (name, rms pixels) per line


def _normaliser(p: np.ndarray) -> np.ndarray:
    """Hartley normalisation: points centred, at sqrt(2) from the centre on average."""
    mean = p.mean(axis=0)
    spread = np.sqrt(((p - mean) ** 2).sum(axis=1).mean() / 2) or 1.0
    return np.array([[1 / spread, 0, -mean[0] / spread], [0, 1 / spread, -mean[1] / spread], [0, 0, 1]])


def _floor_line(line: LinePoints) -> np.ndarray:
    """(a, b, c) with a x + b y + c = 0 on the floor."""
    (x0, y0, _), (x1, y1, _) = line.start, line.end
    return np.array([y0 - y1, x1 - x0, x0 * y1 - x1 * y0], float)


def _ground_homography(world: np.ndarray, image: np.ndarray, line_world: list, line_image: list) -> np.ndarray:
    """Linear first guess of the floor -> image homography, from the floor marks (2 equations each) and the
    points on floor lines (1 equation each)."""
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
    to_ground = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)  # image -> floor, normalised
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
    """Unknowns: log focal, k1, k2, small rotation (on top of base_rotation), translation."""

    def __init__(self, points: list[KnownPoint], lines: list[LinePoints], width: int, height: int):
        self.points, self.lines = points, [ln for ln in lines if ln.pixels]
        self.width, self.height = width, height
        self.scale = np.hypot(width, height) / 2
        centre = np.array([width / 2, height / 2])
        self.world = np.array([p.xyz for p in points], float).reshape(-1, 3)
        self.q_points = (np.array([p.pixel for p in points], float).reshape(-1, 2) - centre) / self.scale
        self.q_lines = [(np.array(ln.pixels, float).reshape(-1, 2) - centre) / self.scale for ln in self.lines]
        self.ends = [np.array([ln.start, ln.end], float) for ln in self.lines]
        # clicks may lie outside the picture (a corner out of frame, placed by eye): the lens must stay one-to-one
        # out to the farthest of them, not only over the image (radius 1 = image corner)
        radii = [np.linalg.norm(q, axis=1) for q in [self.q_points] + self.q_lines if len(q)]
        farthest = max((float(r.max()) for r in radii), default=0.0)
        self.reach = float(np.clip(1.02 * farthest, 1.02, 3.0))
        self.base_rotation = np.eye(3)

    def free(self, lens_terms: int) -> np.ndarray:
        mask = np.ones(9, bool)
        mask[1] = lens_terms >= 1
        mask[2] = lens_terms >= 2
        return mask

    def unpack(self, x):
        return np.exp(x[0]), x[1], x[2], rodrigues(x[3:6]) @ self.base_rotation, x[6:9]

    def residuals(self, x) -> np.ndarray:
        focal, k1, k2, rotation, t = self.unpack(x)
        out = []
        undistorted, stretch = undistort(self.q_points, k1, k2)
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
        # physical sense: the lens stays one-to-one over the image and every click, the camera is above the floor
        r = np.linspace(0, self.reach, 18)
        slope, lens_stretch = 1 - k1 * r**2 - 3 * k2 * r**4, 1 + k1 * r**2 + k2 * r**4
        out.append(1e3 * (np.maximum(0, 0.05 - slope) + np.maximum(0, 0.05 - lens_stretch)))
        out.append([100 * max(0.0, 0.2 - (-rotation.T @ t)[2])])
        res = np.concatenate(out)
        return np.where(np.isfinite(res), res, 1e6)

    def start(self, focal: float, k1: float) -> np.ndarray | None:
        """First guess for a given focal length and lens: linear fit of the floor homography, then the pose."""
        floor = np.abs(self.world[:, 2]) < 1e-9
        undistorted, _ = undistort(self.q_points[floor], k1, 0.0)
        flat = [i for i, ln in enumerate(self.lines) if ln.on_floor]
        line_world = [_floor_line(self.lines[i]) for i in flat]
        line_image = [undistort(self.q_lines[i], k1, 0.0)[0] / focal for i in flat]
        if not (np.isfinite(undistorted).all() and all(np.isfinite(m).all() for m in line_image)):
            return None
        world = self.world[floor, :2]
        h = _ground_homography(world, undistorted / focal, line_world, line_image)
        rotation, t = _pose_from_homography(h, world)
        self.base_rotation = rotation
        x = np.r_[np.log(focal), k1, 0.0, np.zeros(3), t]
        return x if np.isfinite(x).all() else None


def check_geometry(points: list[KnownPoint]):
    """Raises ValueError (with what to do) when the floor marks cannot give a first guess of the camera."""
    floor = np.array([p.xyz[:2] for p in points if p.xyz[2] == 0], float).reshape(-1, 2)
    if len(floor) < 4:
        raise ValueError(
            f"{len(floor)} marks on the floor: at least 4 are needed (corners, ends of the centre or attack "
            "lines), spread over the court; a corner out of the picture can be placed where it would be"
        )
    spread = np.linalg.svd(floor - floor.mean(axis=0), compute_uv=False)
    if spread[1] < 0.05 * spread[0]:
        raise ValueError("the marks on the floor are almost in a row: add one away from that line")


LONG_LINE = 0.2  # a line clicked over this share of the image diagonal at least tells how the lens bends


def lens_terms(lines: list[LinePoints], width: int, height: int) -> int:
    """How many lens terms the clicks can tell: what shows the bending of a lens is a long line clicked along
    its length, not marks. One term from 3 long lines on (the second only on request: a phone's lens rarely
    needs it, and it soaks up the noise of the clicks). Measured on synthetic phone cameras: with the 4
    corners and the net alone, a free lens made the floor worse, not better."""
    diagonal = np.hypot(width, height)
    long = 0
    for ln in lines:
        p = np.array(ln.pixels, float).reshape(-1, 2)
        if len(p) >= 3 and np.linalg.norm(p.max(axis=0) - p.min(axis=0)) >= LONG_LINE * diagonal:
            long += 1
    return 1 if long >= 3 else 0


def fit(points: list[KnownPoint], lines: list[LinePoints], width: int, height: int, terms: int | None = None) -> Fit:
    """Fits the camera model. terms = number of lens distortion terms (0, 1, 2); None = what the clicked lines
    can tell (lens_terms). Several first guesses (focal length, lens) are tried with the lens fixed, the best ones
    are then refined with the lens free."""
    check_geometry(points)
    lines = [ln for ln in lines if ln.pixels]
    problem = _Problem(points, lines, width, height)
    if terms is None:
        terms = lens_terms(lines, width, height)
    guesses = []
    for k1 in (0.0, -0.2, -0.4) if terms else (0.0,):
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
    focal, k1, k2, rotation, t = problem.unpack(best[1])
    model = CameraModel(width, height, float(focal), float(k1), float(k2), rotation, np.asarray(t, float))
    return _report(model, points, lines)


def _report(model: CameraModel, points: list[KnownPoint], lines: list[LinePoints]) -> Fit:
    errors, point_errors, line_errors = [], [], []
    for p in points:
        px = float(np.linalg.norm(model.to_image([p.xyz])[0] - p.pixel))
        metres = float(np.linalg.norm(model.to_ground([p.pixel])[0] - p.xyz[:2])) if p.xyz[2] == 0 else float("nan")
        point_errors.append((p.name, px, metres))
        errors.append(px)
    for line in lines:
        # distance to the line as the lens bends it: measured straight on the undistorted side, then in pixels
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
        errors.extend(off)
    rms = float(np.sqrt(np.nanmean(np.square(errors)))) if errors else 0.0
    return Fit(model, rms, point_errors, line_errors)
