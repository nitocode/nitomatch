"""Calibration of a match: from the marks clicked on a reference picture to the camera model, and what the
interface shows to check it.

The clicks of one picture are plain JSON:

    {"image": {"width": 1920, "height": 1080},
     "points": [{"name": "corner_a_left", "px": [431, 549]}, ...],     names of Court.marks
     "lines":  [{"name": "sideline_left", "px": [[x, y], ...]}, ...]}  names of Court.lines, 2 clicks at least

`solve` answers with the fitted model, how far each mark falls from where the model puts it, where the camera
stands, and the court's lines drawn through the model (the outline laid over the picture). A video whose camera
turns or cuts has several views (motion.views); each view is calibrated on its own reference picture, and a
`Calibration` holds them all."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import lens
from .court import ATTACK_LINE_M, BEACH, INDOOR, Court

GOOD_PX, FAIR_PX = 4.0, 10.0  # the fit's error, on a picture 1920 wide; over FAIR_PX the clicks are to be redone
NET_HEIGHTS = {"men": 2.43, "women": 2.24, "mixed": 2.35}
FREE_ZONE_M = 3.0  # around the court: where a player still plays the ball (5 m and more in the big halls)
SERVICE_DEPTH_M = 9.0  # how far behind the end line a server may start


def court_of(setup: dict | None) -> Court:
    """The court of a match's settings: {"kind": "indoor" | "beach", "net": "men" | "women" | "mixed" or a height
    in metres}."""
    setup = setup or {}
    base = BEACH if setup.get("kind") == "beach" else INDOOR
    net = setup.get("net", "men")
    height = NET_HEIGHTS.get(net) if isinstance(net, str) else float(net)
    if height is None or not 1.5 <= height <= 2.6:
        raise ValueError("net: men, women, mixed or a height between 1.5 and 2.6 m")
    return Court(base.length, base.width, height, base.attack_lines)


def court_dict(court: Court) -> dict:
    return {
        "length": court.length,
        "width": court.width,
        "net_height": court.net_height,
        "attack_line": ATTACK_LINE_M if court.attack_lines else None,
    }


def _clicked(clicks: dict, court: Court) -> tuple[list, list, int, int]:
    image = clicks.get("image") or {}
    width, height = int(image.get("width", 0)), int(image.get("height", 0))
    if width < 16 or height < 16:
        raise ValueError("image: the size of the picture the marks were clicked on")
    marks, lines = court.marks(), court.lines()
    points, seen = [], set()
    for item in clicks.get("points") or []:
        name, px = item.get("name"), item.get("px")
        if name not in marks:
            raise ValueError(f"unknown mark: {name}")
        if name in seen or px is None:
            continue
        seen.add(name)
        points.append(lens.KnownPoint(name, marks[name], (float(px[0]), float(px[1]))))
    drawn = []
    for item in clicks.get("lines") or []:
        name = item.get("name")
        if name not in lines:
            raise ValueError(f"unknown line: {name}")
        pixels = [(float(x), float(y)) for x, y in item.get("px") or []]
        if len(pixels) >= 2:
            drawn.append(lens.LinePoints(name, lines[name][0], lines[name][1], pixels))
    return points, drawn, width, height


def outline(model: lens.CameraModel, court: Court, step: float = 0.5) -> list[dict]:
    """The court's lines as the camera sees them: [{"name", "px": [[x, y], ...]}], each line cut in short pieces
    so a bent lens draws a curve. The net is drawn whole: tape, lower edge, both posts."""
    w, net, top = court.width, court.net_y, court.net_height
    wanted = dict(court.lines())
    wanted["net_bottom"] = ((0.0, net, top - 1.0), (w, net, top - 1.0))
    wanted["post_left"] = ((0.0, net, 0.0), (0.0, net, top))
    wanted["post_right"] = ((w, net, 0.0), (w, net, top))
    out = []
    for name, (a, b) in wanted.items():
        a, b = np.asarray(a, float), np.asarray(b, float)
        pieces = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        along = a + (b - a) * np.linspace(0, 1, pieces)[:, None]
        px = model.to_image(along)
        keep = np.isfinite(px).all(axis=1)
        if keep.sum() >= 2:
            out.append({"name": name, "px": np.round(px[keep], 1).tolist()})
    return out


def solve(clicks: dict, court: Court) -> dict:
    """The camera of one reference picture. Raises ValueError (a message for the user) when the clicks cannot
    give one: fewer than four marks on the floor, marks in a row, a camera that ends under the floor."""
    points, lines, width, height = _clicked(clicks, court)
    fit = lens.fit(points, lines, width, height)
    model = fit.model
    place = model.position()
    if not np.isfinite(place).all() or place[2] <= 0.2:
        raise ValueError("the camera ends under the floor: check the marks' names")
    rms = fit.rms_px * 1920.0 / width
    quality = "good" if rms <= GOOD_PX else "fair" if rms <= FAIR_PX else "poor"
    return {
        "model": model.to_dict(),
        "rms_px": round(fit.rms_px, 2),
        "quality": quality,
        "points": [
            {"name": name, "error_px": round(px, 1), "error_m": None if np.isnan(m) else round(m, 2)}
            for name, px, m in fit.point_errors
        ],
        "lines": [{"name": name, "rms_px": None if np.isnan(px) else round(px, 1)} for name, px in fit.line_errors],
        "camera": {
            "position": [round(float(v), 2) for v in place],
            "fov_deg": round(float(model.field_of_view()), 1),
        },
        "outline": outline(model, court),
    }


@dataclass
class Calibration:
    """The cameras of a match: one model per calibrated view (the view's number is the index of its first
    keyframe, see motion.views)."""

    court: Court
    models: dict[int, lens.CameraModel] = field(default_factory=dict)
    clicks: dict[int, dict] = field(default_factory=dict)

    def has(self, view: int) -> bool:
        return int(view) in self.models

    def floor(self, view: int, pixels) -> np.ndarray:
        """Pixels of the view's reference picture -> metres on the floor (NaN above the horizon)."""
        return self.models[int(view)].to_ground(np.asarray(pixels, float).reshape(-1, 2))

    def image(self, view: int, points) -> np.ndarray:
        """Court points (x, y) or (x, y, z) -> pixels of the view's reference picture."""
        return self.models[int(view)].to_image(np.asarray(points, float))

    def to_dict(self) -> dict:
        return {
            "court": court_dict(self.court),
            "views": {
                str(view): {"clicks": self.clicks.get(view), "model": model.to_dict()}
                for view, model in sorted(self.models.items())
            },
        }

    @staticmethod
    def from_dict(data: dict) -> "Calibration":
        c = data.get("court") or {}
        court = Court(
            float(c.get("length", 18.0)),
            float(c.get("width", 9.0)),
            float(c.get("net_height", 2.43)),
            c.get("attack_line") is not None,
        )
        out = Calibration(court)
        for view, item in (data.get("views") or {}).items():
            out.models[int(view)] = lens.CameraModel.from_dict(item["model"])
            if item.get("clicks"):
                out.clicks[int(view)] = item["clicks"]
        return out


def calibrate(views: dict, court: Court) -> tuple[Calibration, dict]:
    """Solves every view's clicks ({view: clicks}); returns the calibration and each view's report (`solve`, or
    {"error": message} for a view whose clicks give no camera)."""
    out, reports = Calibration(court), {}
    for view, clicks in views.items():
        try:
            report = solve(clicks, court)
        except ValueError as error:
            reports[str(view)] = {"error": str(error)}
            continue
        out.models[int(view)] = lens.CameraModel.from_dict(report["model"])
        out.clicks[int(view)] = clicks
        reports[str(view)] = report
    return out, reports


def read(path: Path) -> Calibration:
    return Calibration.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def write(path: Path, calibration: Calibration) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(calibration.to_dict(), indent=1), encoding="utf-8")
    return path
