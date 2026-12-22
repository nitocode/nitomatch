"""`football calibrate`: click pitch marks on a frame of the video, fit the camera, check the result.

When the pitch size is not in the match file, it is estimated: its shape (length / width / goals) from the
clicked marks and lines, its size in metres from the camera height when the match file gives it, otherwise
from the players' height (about 1.75 m). Every camera of a match then shares the same estimated size.

The clicks are kept in a small YAML file next to the calibration (`<camera>.points.yaml`): editable by hand,
reloaded by the next `calibrate`, so a wrong click is fixed without starting again. Two images come out
with the calibration: the pitch lines drawn over the video (they must lie on the real lines) and the
pitch seen from above (it must look like a straight rectangle).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from .formats import PITCHES, SMALL
from .i18n import tr
from . import pitch as pitch_marks
from .lens import PERSON_HEIGHT_M, CameraModel, Fit, KnownPoint, LinePoints, fit, fit_sights, heights, nominal_size
from .pitch import Calibration, parse_line


@dataclass
class PitchSize:
    """Pitch size in metres; None = unknown, estimated by calibrate."""

    length_m: float | None = None
    width_m: float | None = None
    goal_width_m: float | None = None
    # the kind of pitch (formats.py: "small", "reduced", "full") when the match file says how many play; None: told
    # by the goals (full-size from 7 m, small otherwise), as before
    kind: str | None = None

    def values(self) -> tuple:
        return self.length_m, self.width_m, self.goal_width_m

    def known(self) -> bool:
        return None not in self.values()

    def typical(self) -> tuple:
        """The usual size of this kind of pitch: where the search for what is unknown starts."""
        return nominal_size(self.goal_width_m, self.kind)

    def nominal(self) -> "PitchSize":
        """Unknown values replaced by a typical pitch of that game: 5-a-side, or full-size when the goals are (for
        the map, before anything is estimated)."""
        return PitchSize(*(v if v is not None else d for v, d in zip(self.values(), self.typical())), kind=self.kind)

    def sized(self, length_m, width_m, goal_width_m) -> "PitchSize":
        """The same kind of pitch with another size."""
        return PitchSize(length_m, width_m, goal_width_m, self.kind)

    @staticmethod
    def of(calibration: Calibration) -> "PitchSize":
        return PitchSize(
            calibration.length_m, calibration.width_m, calibration.goal_width_m, getattr(calibration, "kind", None)
        )

    @staticmethod
    def of_match(config) -> "PitchSize":
        """The pitch of a match file: its size as far as it is given, its kind when the file says how many play."""
        from .formats import of

        game = of(config)
        return PitchSize(
            config.pitch.length_m,
            config.pitch.width_m,
            config.pitch.goal_width_m,
            game.pitch.name if game.said else None,
        )

    def layout(self):
        """What is marked on this pitch (formats.PitchKind)."""
        from .formats import PITCHES, pitch_of

        return PITCHES[self.kind] if self.kind else pitch_of(None, self.goal_width_m)

    def full(self) -> bool:
        """Is this a full-size pitch (11-a-side)? Its kind tells, or its goals (pitch.full_size)."""
        return self.layout().name == "full"

    def marked(self) -> bool:
        """Has this pitch marks of its own (areas, penalty spots, centre circle)?"""
        return self.layout().marked

    def offers(self, follows: bool) -> bool:
        """Are the pitch's own marks offered at calibration? To a camera that follows play (it never shows the
        four corners at once), and to any camera once the match file says how many play; a fixed camera of a match
        file that does not say is clicked on the marks of every pitch, as before."""
        return self.marked() and (follows or self.kind is not None)

    def landmarks(self, full=False):
        """The marks of every pitch; `full`: with those of this kind of pitch (True), or of every kind ("any":
        to place a mark clicked before the match file changed)."""
        return pitch_marks.landmarks(*self.nominal().values(), full=self.layout().name if full is True else full)

    def lines(self, full=False):
        size = self.nominal()
        return pitch_marks.lines(
            size.length_m, size.width_m, size.goal_width_m, full=self.layout().name if full is True else full
        )


@dataclass
class Clicks:
    """Pixels clicked on one camera and where they are on the pitch."""

    camera: str
    width: int
    height: int
    video: str | None = None
    at_s: float = 5.0
    points: list[KnownPoint] = field(default_factory=list)
    lines: list[LinePoints] = field(default_factory=list)

    def line(self, name: str, axis: str, value: float | None) -> LinePoints:
        for ln in self.lines:
            if ln.name == name:
                return ln
        self.lines.append(LinePoints(name, axis, value, []))
        return self.lines[-1]

    def count(self) -> int:
        return len(self.points) + sum(len(ln.pixels) for ln in self.lines)

    def save(self, path: Path):
        out = [
            "# Points clicked by `football calibrate`: px = pixel in the video, pitch = metres on the pitch",
            "# (x along the length from the left goal of the map, y across from its top touchline).",
            "# Editable: fix a pixel, delete a wrong point, then run `football calibrate ... --no-window`.",
            f"camera: {json.dumps(self.camera)}",
            f"video: {json.dumps(self.video)}" if self.video else "video:",
            f"at_s: {self.at_s:g}",
            f"image: [{self.width}, {self.height}]",
            "points:" if self.points else "points: []",
        ]
        for p in self.points:
            when = "" if p.at_s is None else f", at_s: {p.at_s:g}"
            out.append(
                f"  - {{name: {json.dumps(p.name)}, pitch: [{p.pitch[0]:g}, {p.pitch[1]:g}], "
                f"px: [{p.pixel[0]:.1f}, {p.pixel[1]:.1f}]{when}}}"
            )
        lines = [ln for ln in self.lines if ln.pixels]
        out.append("lines:" if lines else "lines: []")
        for ln in lines:
            where = "?" if ln.value is None else f"{ln.value:g}"
            pixels = ", ".join(f"[{u:.1f}, {v:.1f}]" for u, v in ln.pixels)
            when = "" if ln.at_s is None else f", at_s: {ln.at_s:g}"
            out.append(f'  - {{name: {json.dumps(ln.name)}, line: "{ln.axis}={where}", px: [{pixels}]{when}}}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path, size: PitchSize) -> "Clicks":
        """Standard marks (corners, posts...) take their position from the current pitch size, so fixing the
        size in match.yaml and running calibrate again is enough."""
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        width, height = data.get("image") or (0, 0)
        clicks = Clicks(
            str(data.get("camera") or path.stem),
            int(width),
            int(height),
            data.get("video"),
            float(data.get("at_s") or 5.0),
        )
        marks, known_lines = size.landmarks(full="any"), size.lines(full="any")

        def when(entry):  # a camera that follows play: each click says which second of the video it was made on
            return None if entry.get("at_s") is None else float(entry["at_s"])

        for i, p in enumerate(data.get("points") or []):
            try:
                name = str(p.get("name") or f"point {i + 1}")
                where = marks.get(name) or tuple(float(v) for v in p["pitch"])
                clicks.points.append(KnownPoint(name, where, tuple(float(v) for v in p["px"]), at_s=when(p)))
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{path}: points[{i}] needs pitch: [x, y] and px: [u, v]") from None
        for i, ln in enumerate(data.get("lines") or []):
            name = str(ln.get("name") or f"line {i + 1}")
            axis, value = known_lines[name] if name in known_lines else parse_line(ln.get("line", ""))
            pixels = [tuple(float(v) for v in px) for px in ln.get("px") or []]
            clicks.lines.append(LinePoints(name, axis, value, pixels, at_s=when(ln)))
        return clicks


def fit_clicks(clicks: Clicks, size: PitchSize | None = None, terms: int | None = None) -> Fit:
    """Fits the camera. With a size, the standard marks and lines follow it, and what it leaves unknown is
    found by the fit; without, the clicks' pitch coordinates are taken as they are."""
    if size is None:
        return fit(clicks.points, clicks.lines, clicks.width, clicks.height, terms)
    points = [KnownPoint(p.name, p.pitch, p.pixel, pitch_marks.mark_terms(p.name)) for p in clicks.points]
    lines = [
        LinePoints(
            ln.name,
            ln.axis,
            ln.value,
            ln.pixels,
            pitch_marks.line_terms(ln.name)[1] if pitch_marks.line_terms(ln.name) else None,
        )
        for ln in clicks.lines
    ]
    return fit(points, lines, clicks.width, clicks.height, terms, size.values(), size.typical())


# ------------------------------------------------------------------------------------------------ drawing


def _segments(size: PitchSize, step: float = 0.25) -> list[np.ndarray]:
    """Pitch lines as lists of ground points (metres), dense enough to show the lens curve."""
    length, width, goal = size.length_m, size.width_m, size.goal_width_m

    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        return np.linspace(a, b, n)

    out = [
        seg((0, 0), (length, 0)),
        seg((length, 0), (length, width)),
        seg((length, width), (0, width)),
        seg((0, width), (0, 0)),
        seg((length / 2, 0), (length / 2, width)),
    ]
    for x, depth in ((0, -0.8), (length, 0.8)):  # goals, drawn behind the goal line
        top, bottom = width / 2 - goal / 2, width / 2 + goal / 2
        out.append(np.array([(x, top), (x + depth, top), (x + depth, bottom), (x, bottom)], float))
    kind, middle = size.layout(), width / 2  # a bigger pitch: its areas, its arcs and its centre circle
    if kind.circle:
        turn = np.linspace(0, 2 * np.pi, 120)
        out.append(np.c_[length / 2 + kind.circle[1] * np.cos(turn), middle + kind.circle[1] * np.sin(turn)])
    for x, sign in ((0.0, 1.0), (length, -1.0)):
        for area in kind.areas:
            top, bottom = middle - goal / 2 - area.beyond_m, middle + goal / 2 + area.beyond_m
            line = x + sign * area.depth_m
            out += [seg((x, top), (line, top)), seg((line, top), (line, bottom)), seg((line, bottom), (x, bottom))]
        if kind.arc:
            reach = np.arccos((kind.areas[0].depth_m - kind.spot[1]) / kind.circle[1])
            arc = np.linspace(-reach, reach, 40)
            spot = x + sign * kind.spot[1]
            out.append(np.c_[spot + sign * kind.circle[1] * np.cos(arc), middle + kind.circle[1] * np.sin(arc)])
    return out


def _polyline(image, pixels: np.ndarray, colour, thickness: int):
    import cv2

    run = []
    h, w = image.shape[:2]
    for p in list(pixels) + [np.array([np.nan, np.nan])]:
        if np.isfinite(p).all() and -w < p[0] < 2 * w and -h < p[1] < 2 * h:
            run.append(p)
            continue
        if len(run) > 1:
            cv2.polylines(image, [np.round(np.array(run)).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)
        run = []


def draw_pitch(
    image,
    calibration: Calibration,
    size: PitchSize | None = None,
    colour=(255, 0, 255),
    thickness: int = 2,
    grid: float | None = 5.0,
):
    """Pitch lines (and a light grid every `grid` metres) as the camera should see them."""
    size = size or PitchSize.of(calibration)
    if grid:
        faint = tuple(int(c * 0.5) for c in colour)
        for x in np.arange(grid, size.length_m, grid):
            _polyline(image, calibration.to_image(np.c_[np.full(60, x), np.linspace(0, size.width_m, 60)]), faint, 1)
        for y in np.arange(grid, size.width_m, grid):
            _polyline(image, calibration.to_image(np.c_[np.linspace(0, size.length_m, 90), np.full(90, y)]), faint, 1)
    for segment in _segments(size):
        _polyline(image, calibration.to_image(segment), colour, thickness)
    return image


def overlay(frame, calibration: Calibration, size: PitchSize | None = None, clicks: Clicks | None = None):
    """Check image: fitted pitch lines in magenta over the video; clicks in green, joined to where the model
    puts them (red) when they are off."""
    import cv2

    image = draw_pitch(frame.copy(), calibration, size)
    if clicks:
        for p in clicks.points:
            target = calibration.to_image([PitchSize.of(calibration).landmarks(full="any").get(p.name, p.pitch)])[0]
            clicked = tuple(int(round(v)) for v in p.pixel)
            if np.isfinite(target).all():
                cv2.line(image, clicked, tuple(int(round(v)) for v in target), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(image, clicked, 5, (0, 220, 0), -1, cv2.LINE_AA)
        for ln in clicks.lines:
            for u, v in ln.pixels:
                cv2.circle(image, (int(round(u)), int(round(v))), 3, (255, 255, 0), -1, cv2.LINE_AA)
    return image


def top_view(
    frame, calibration: Calibration, size: PitchSize | None = None, px_per_m: float = 20.0, margin: float = 3.0
):
    """The video seen from above: what the calibration believes is on the ground, pitch lines on top."""
    import cv2

    size = size or PitchSize.of(calibration)
    xs = np.arange(-margin, size.length_m + margin, 1 / px_per_m)
    ys = np.arange(-margin, size.width_m + margin, 1 / px_per_m)
    gx, gy = np.meshgrid(xs, ys)
    pixels = calibration.to_image(np.c_[gx.ravel(), gy.ravel()]).reshape(len(ys), len(xs), 2)
    pixels = np.where(np.isfinite(pixels), pixels, -1).astype(np.float32)
    image = cv2.remap(frame, pixels[..., 0], pixels[..., 1], cv2.INTER_LINEAR, borderValue=(40, 40, 40))
    for segment in _segments(size):
        pts = np.round((segment + margin) * px_per_m).astype(np.int32)
        cv2.polylines(image, [pts], False, (255, 0, 255), 1, cv2.LINE_AA)
    return image


# ------------------------------------------------------------------------------------- interactive window

HELP = [
    "1. click a mark on the video",
    "2. click the same mark on the map",
    "   (or a line: several points per line)",
    "right-click: one more point on the same line",
    "f: show the fit   z: undo",
    "+ / -: video bigger / smaller",
    "w: save and quit   q: quit",
]
FRAME_PX = (30, 60)  # a window's borders and title bar, about (width, height)


def screen_size() -> tuple[int, int]:
    """The usable part of the screen (without the taskbar), in the pixels OpenCV windows use. An OpenCV window
    cannot scroll: what does not fit is out of reach."""
    try:
        import ctypes
        from ctypes import wintypes

        area = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0):  # SPI_GETWORKAREA
            return area.right - area.left, area.bottom - area.top
    except (AttributeError, OSError, ImportError, ValueError):  # not Windows
        pass
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight() - 50
        root.destroy()
        return size
    except Exception:  # no screen at all (tests, a server): a small laptop's
        return 1280, 680


class _Window:
    """Video on the left, pitch map on the right, the whole window inside the screen. Every change is saved to the
    points file at once."""

    MIN_H = 480  # the map and the help need this much height, even beside a small video

    def __init__(
        self, frame, clicks: Clicks, size: PitchSize, points_path: Path, screen: tuple[int, int] | None = None
    ):
        self.frame, self.clicks, self.points_path = frame, clicks, points_path
        self.given, self.size = size, size.nominal()  # fit with what is known, draw the map anyway
        self.screen = screen or screen_size()
        sw, sh = self.screen
        self.map_w = int(np.clip(0.28 * sw, 300, 440))
        h, w = frame.shape[:2]
        self.fit_zoom = min(1.0, (sw - FRAME_PX[0] - self.map_w) / w, (sh - FRAME_PX[1]) / h)
        self.set_zoom(self.fit_zoom)
        self.origin = np.array([35.0, 45.0])
        self.pending = None  # pixel clicked on the video, waiting for its place on the map
        self.last_line = None
        self.history = []
        self.preview = None  # Calibration shown after `f`
        self.message = "click a pitch mark on the video"

    def set_zoom(self, zoom: float):
        """The video's size in the window (the map beside it keeps its own)."""
        h, w = self.frame.shape[:2]
        self.zoom = float(np.clip(zoom, 0.2, 2.0))
        self.view_w, self.view_h = int(w * self.zoom), int(h * self.zoom)
        self.height = max(self.view_h, self.MIN_H)
        room = self.height - 45 - 20 * (len(HELP) + 2) - 40  # above the help, with the camera's line under it
        self.ppm = min((self.map_w - 70) / self.size.length_m, max(room, 60) / self.size.width_m)

    # map <-> metres
    def to_map(self, xy):
        return tuple(int(round(v)) for v in self.origin + np.asarray(xy, float) * self.ppm + [self.view_w, 0])

    def from_map(self, x, y):
        return (np.array([x - self.view_w, y], float) - self.origin) / self.ppm

    def on_mouse(self, event, x, y, *_):
        import cv2

        if event not in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            return
        if x < self.view_w:
            if y >= self.view_h:  # below a small video: nothing there
                return
            pixel = (x / self.zoom, y / self.zoom)
            if event == cv2.EVENT_RBUTTONDOWN:
                if self.last_line is None:
                    self.message = "right-click adds to a line: put a first point on a line of the map"
                else:
                    self.last_line.pixels.append(pixel)
                    self.history.append(("line", self.last_line))
                    self.changed(f"{self.last_line.name}: {len(self.last_line.pixels)} points")
                return
            self.pending = pixel
            self.message = "now click the same place on the map"
            return
        if self.pending is None:
            self.message = "click the video first, then the map"
            return
        where = self.from_map(x, y)
        name, distance = min(
            ((n, np.hypot(*(np.array(p) - where))) for n, p in self.size.landmarks().items()), key=lambda item: item[1]
        )
        if distance <= 1.5:
            old = next((p for p in self.clicks.points if p.name == name), None)
            if old:
                self.clicks.points.remove(old)
            self.clicks.points.append(KnownPoint(name, self.size.landmarks()[name], self.pending))
            self.history.append(("point", name, old))
            self.pending = None
            self.changed(name)
            return
        name, (axis, value), distance = min(
            ((n, line, abs(where[0 if line[0] == "x" else 1] - line[1])) for n, line in self.size.lines().items()),
            key=lambda item: item[2],
        )
        inside = -1 <= where[0] <= self.size.length_m + 1 and -1 <= where[1] <= self.size.width_m + 1
        if distance <= 1.0 and inside:
            self.last_line = self.clicks.line(name, axis, value)
            self.last_line.pixels.append(self.pending)
            self.history.append(("line", self.last_line))
            self.pending = None
            self.changed(f"{name}: {len(self.last_line.pixels)} points (right-click on the video for more)")
            return
        self.message = "click closer to a mark (dot) or a line of the map"

    def changed(self, message: str):
        self.clicks.save(self.points_path)
        if self.preview is not None:
            self.refit()
            message = f"{message} - {self.message}"
        self.message = message

    def undo(self):
        if not self.history:
            return
        action = self.history.pop()
        if action[0] == "point":
            _, name, old = action
            self.clicks.points = [p for p in self.clicks.points if p.name != name] + ([old] if old else [])
        else:
            action[1].pixels.pop()
        self.changed("undone")

    def refit(self):
        try:
            result = fit_clicks(self.clicks, self.given)
        except ValueError as error:
            self.preview, self.message = None, str(error)
            return
        length, width, goal = result.size
        self.preview = Calibration(self.clicks.camera, length, width, result.model, result.rms_px, goal_width_m=goal)
        self.message = f"fit: clicks {result.rms_px:.1f} px from the model (aim for < 3)"

    def render(self):
        import cv2

        video = overlay(self.frame, self.preview, clicks=self.clicks) if self.preview else self.frame.copy()
        if not self.preview:
            for p in self.clicks.points:
                cv2.circle(video, tuple(int(v) for v in p.pixel), 5, (0, 220, 0), -1, cv2.LINE_AA)
            for ln in self.clicks.lines:
                for u, v in ln.pixels:
                    cv2.circle(video, (int(u), int(v)), 4, (255, 255, 0), -1, cv2.LINE_AA)
        if self.pending:
            u, v = (int(c) for c in self.pending)
            cv2.drawMarker(video, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
        video = cv2.resize(
            video, (self.view_w, self.view_h), interpolation=cv2.INTER_AREA if self.zoom < 1 else cv2.INTER_LINEAR
        )
        canvas = np.full((self.height, self.view_w + self.map_w, 3), 30, np.uint8)
        canvas[: self.view_h, : self.view_w] = video
        top_left, bottom_right = self.to_map((0, 0)), self.to_map((self.size.length_m, self.size.width_m))
        cv2.rectangle(canvas, top_left, bottom_right, (40, 110, 40), -1)
        used_lines = {ln.name for ln in self.clicks.lines if ln.pixels}
        for name, (axis, value) in self.size.lines().items():
            a = (value, 0) if axis == "x" else (0, value)
            b = (value, self.size.width_m) if axis == "x" else (self.size.length_m, value)
            colour = (255, 255, 0) if name in used_lines else (230, 230, 230)
            cv2.line(
                canvas,
                self.to_map(a),
                self.to_map(b),
                colour,
                3 if self.last_line and self.last_line.name == name else 1,
                cv2.LINE_AA,
            )
        used = {p.name for p in self.clicks.points}
        for name, xy in self.size.landmarks().items():
            cv2.circle(
                canvas,
                self.to_map(xy),
                6,
                (0, 220, 0) if name in used else (230, 230, 230),
                -1 if name in used else 1,
                cv2.LINE_AA,
            )
        font = cv2.FONT_HERSHEY_SIMPLEX
        x0 = self.view_w + 12
        cv2.putText(
            canvas,
            f"{self.size.length_m:g} x {self.size.width_m:g} m   left goal: x = 0",
            (x0, 25),
            font,
            0.45,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        if self.preview:  # where the fit puts the camera: it must be where it was filmed from
            cam = self.preview.model.position() * self.size.length_m / self.preview.length_m
            spot = self.to_map(np.clip(cam[:2], [-2, -2], [self.size.length_m + 2, self.size.width_m + 2]))
            cv2.drawMarker(canvas, spot, (255, 0, 255), cv2.MARKER_TRIANGLE_UP, 16, 2, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"camera {abs(cam[2]):.1f} m high",
                (x0, int(self.to_map((0, self.size.width_m))[1]) + 40),
                font,
                0.45,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
        y = self.height - 20 * (len(HELP) + 2)
        for line in HELP:
            cv2.putText(canvas, line, (x0, y), font, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
            y += 20
        cv2.putText(canvas, self.message[:60], (x0, y + 10), font, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def run(self) -> bool:
        """True when the user saved (w), False when they quit (q)."""
        import cv2

        title = f"football calibrate - {self.clicks.camera}"
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(title, 0, 0)  # in the top left corner: all of it on the screen
        cv2.setMouseCallback(title, self.on_mouse)
        try:
            while True:
                cv2.imshow(title, self.render())
                key = cv2.waitKey(30) & 0xFF
                if key == ord("f"):
                    self.refit() if self.preview is None else setattr(self, "preview", None)
                elif key == ord("z"):
                    self.undo()
                elif key in (ord("+"), ord("="), ord("-"), ord("_")):
                    self.set_zoom(self.zoom * (1.25 if key in (ord("+"), ord("=")) else 0.8))
                    wide = (
                        self.view_w + self.map_w + FRAME_PX[0] > self.screen[0]
                        or self.height + FRAME_PX[1] > self.screen[1]
                    )
                    self.message = f"video at {self.zoom:.0%}" + (
                        " - wider than the screen: - to come back" if wide else ""
                    )
                elif key == ord("w"):
                    self.refit()
                    if self.preview is not None:
                        return True
                elif key in (ord("q"), 27):
                    return False
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    return False
        finally:
            cv2.destroyAllWindows()


def read_frame(video: Path, at_s: float):
    import cv2

    capture = cv2.VideoCapture(str(video))
    capture.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"could not read {video} at {at_s:g} s")
    return frame


def level(model: CameraModel, towards: tuple[float, float]) -> tuple[CameraModel, np.ndarray]:
    """For a camera that follows play: a camera at the same place and with the same lens as `model`, looking level
    towards a place of the pitch (its middle), and the 3x3 map that sends the picture of `model` onto its own.
    Every frame of the video is then a part of that one picture, redrawn (drift.py). Level, because what stands
    upright on the pitch is then upright in the picture wherever the camera was looking: a player's box keeps its
    feet under its head."""
    place = model.position()
    down = np.array([0.0, 0.0, -1.0 if place[2] > 0 else 1.0])
    ahead = np.array([towards[0] - place[0], towards[1] - place[1], 0.0])
    ahead /= np.linalg.norm(ahead)
    rotation = np.array([np.cross(down, ahead), down, ahead])
    flat = CameraModel(model.width, model.height, model.focal, 0.0, 0.0, rotation, -rotation @ place)
    lens = np.array(
        [
            [model.focal * model.scale, 0.0, model.width / 2],
            [0.0, model.focal * model.scale, model.height / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    return flat, lens @ rotation @ model.rotation.T @ np.linalg.inv(lens)


@dataclass
class Seen:
    """The calibration of a camera that follows play as one frame of its video shows it (`at_s`): the pitch drawn
    on that frame, for the check images."""

    calibration: Calibration
    at_s: float

    def __getattr__(self, name):
        return getattr(self.calibration, name)

    def to_image(self, points) -> np.ndarray:
        found = self.calibration
        return found.drift.moved(found.model, [self.at_s], found.model.to_image(points))


def click_times(clicks: Clicks) -> list[float]:
    """The seconds of the video the clicks of a camera that follows play were made on, in order."""
    return sorted(
        {
            clicks.at_s if t is None else t
            for t in [p.at_s for p in clicks.points] + [ln.at_s for ln in clicks.lines if ln.pixels]
        }
    )


def fit_following(clicks: Clicks, size: PitchSize, motion, start: tuple | None = None) -> Fit:
    """The camera of a camera that follows play as it was on the first frame of its video, from marks and lines
    clicked on any frames (each click with its second, `at_s`): `motion` (drift.py) turns every click into a line
    of sight from the camera as it was on the first frame, and the camera is fitted on those (lens.fit_sights),
    without lens terms (a picture redrawn from another must keep its straight lines: a lens that bends them is
    told by the movement itself, `motion.bend`, settle.py). `start`: a camera of the first frame already near, and
    its pitch size (lens.fit_sights)."""
    centre = np.array([[1.0, 0.0, -clicks.width / 2], [0.0, 1.0, -clicks.height / 2], [0.0, 0.0, 1.0]])
    half = float(np.hypot(clicks.width, clicks.height) / 2)

    def sights(pixels, at):
        """The clicks of one moment as lines of sight in the first frame: (x, y, z), x and y still to be divided
        by the focal length (the first frame's, in half diagonals)."""
        at = clicks.at_s if at is None else at
        pixels = motion.straight(np.array(pixels, float).reshape(-1, 2))  # the maps take them without the lens's bend
        seen = np.c_[pixels, np.ones(len(pixels))] @ (centre @ motion.map_at([at])[0]).T
        return np.c_[seen[:, :2] / half, seen[:, 2]]

    points = [KnownPoint(p.name, p.pitch, p.pixel, pitch_marks.mark_terms(p.name)) for p in clicks.points]
    lines = [
        LinePoints(
            ln.name,
            ln.axis,
            ln.value,
            ln.pixels,
            pitch_marks.line_terms(ln.name)[1] if pitch_marks.line_terms(ln.name) else None,
        )
        for ln in clicks.lines
    ]
    seen = [sights([p.pixel], p.at_s) for p in clicks.points]
    result = fit_sights(
        points,
        lines,
        np.concatenate(seen) if seen else np.zeros((0, 3)),
        [sights(ln.pixels, ln.at_s) if ln.pixels else np.zeros((0, 3)) for ln in clicks.lines],
        clicks.width,
        clicks.height,
        size.values(),
        size.typical(),
        start,
    )
    if not np.isfinite(result.rms_px):  # a few marks on one part of the pitch: the camera and the size both float
        raise ValueError(
            "these clicks do not hold the camera yet: marks and lines are needed on frames that show "
            "other parts of the pitch"
        )
    return result


def following(
    camera: str,
    result: Fit,
    motion,
    points_file: str | None = None,
    estimate: dict | None = None,
    kind: str | None = None,
) -> tuple[Calibration, Calibration]:
    """The calibration kept for a camera that follows play, from its fit (`fit_following`): the level camera at
    the same place (`level`), as it is saved, and the same following the camera (its drift set), to draw with."""
    from dataclasses import replace

    length, width, goal = result.size
    model, onto = level(result.model, (length / 2, width / 2))
    calibration = Calibration(
        camera,
        round(length, 3),
        round(width, 3),
        model,
        round(result.rms_px, 2),
        points_file,
        round(goal, 3),
        estimate,
        at_s=0.0,
        reference=onto.tolist(),
        kind=kind,
    )
    return calibration, replace(calibration, drift=motion.through(onto))


def calibrate_following(
    video: Path, camera: str, output: Path, size: PitchSize, clicks: Clicks, motion, points_path: Path
) -> tuple[Calibration, Fit, list[str]]:
    """The calibration of a camera that follows play, from marks and lines clicked on any frames of its video
    (each click with its second, `at_s`): the camera is fitted on them (`fit_following`) and kept as the level
    camera at the same place (`level`)."""
    import cv2

    result = fit_following(clicks, size, motion)
    notes, estimate = [], None
    if result.estimated:
        estimate = {
            "length_m": round(result.size[0], 2),
            "width_m": round(result.size[1], 2),
            "goal_width_m": round(result.size[2], 2),
            "estimated": list(result.estimated),
            "scale_from": "the match file" if result.scale_known else "nothing (typical size assumed)",
            "people": 0,
        }
        notes.append(_estimate_note(estimate))
    calibration, moving = following(camera, result, motion, points_path.name, estimate, size.kind)
    calibration.save(output)
    # check images: the pitch drawn on each frame that was clicked (the first as <camera>.check.jpg), and all of
    # them seen from above in one picture: the lines of frames seconds apart must meet
    above, written = None, set()
    for n, at in enumerate(click_times(clicks)):
        frame = read_frame(video, at)
        seen = Seen(moving, at)
        here = Clicks(
            camera,
            clicks.width,
            clicks.height,
            None,
            at,
            [p for p in clicks.points if (clicks.at_s if p.at_s is None else p.at_s) == at],
            [ln for ln in clicks.lines if (clicks.at_s if ln.at_s is None else ln.at_s) == at],
        )
        name = output.stem + (".check.jpg" if n == 0 else f".check-{n + 1}.jpg")
        written.add(name)
        cv2.imwrite(str(output.with_name(name)), overlay(frame, seen, clicks=here))
        top = top_view(frame, seen, px_per_m=8.0)
        above = top if above is None else np.where((above == 40).all(axis=2, keepdims=True), top, above)
    if above is not None:
        cv2.imwrite(str(output.with_name(output.stem + ".top.jpg")), above)
    for old in output.parent.glob(output.stem + ".check-*.jpg"):  # of an earlier calibration, on more frames
        if old.name not in written:
            old.unlink()
    return calibration, result, notes


def calibrate(
    video: Path,
    camera: str,
    output: Path,
    size: PitchSize,
    at_s: float = 5.0,
    points_path: Path | None = None,
    window: bool = True,
    camera_height: float | None = None,
    people: list | None = None,
    motion=None,
) -> tuple[Calibration, Fit, list[str]] | None:
    """Clicks (or reuses the clicks of) one camera, fits it, writes the calibration and its two check
    images. Returns the calibration, the fit and notes about the pitch size; None when the window was
    closed without saving. people = person boxes to measure the pitch with (default: detected on the video).
    motion = how a camera that follows play moved (drift.py): see `calibrate_following`."""
    import cv2

    points_path = points_path or output.with_name(output.stem + ".points.yaml")
    if motion is not None and getattr(motion, "follows", False):
        if not points_path.exists():
            raise ValueError(
                f"this camera follows play: its marks are clicked on several frames, each with its "
                f"second (at_s), in {points_path}"
            )
        return calibrate_following(video, camera, output, size, Clicks.load(points_path, size), motion, points_path)
    if points_path.exists():
        clicks = Clicks.load(points_path, size)
        at_s = clicks.at_s
    else:
        clicks = None
    frame = read_frame(video, at_s)
    h, w = frame.shape[:2]
    if clicks is None:
        clicks = Clicks(camera, w, h, str(Path(video).resolve()), at_s)
    elif (clicks.width, clicks.height) != (w, h):
        raise ValueError(
            f"{points_path} was clicked on a {clicks.width}x{clicks.height} video, this one is "
            f"{w}x{h}: calibrate on the same working copy as `detect`"
        )
    if window:
        try:
            saved = _Window(frame, clicks, size, points_path).run()
        except cv2.error:
            raise ValueError(
                "cannot open a window here (OpenCV without display): click on a PC with a screen, "
                f"or fill {points_path} by hand and use --no-window"
            ) from None
        if not saved:
            return None
    result = fit_clicks(clicks, size)
    notes, estimate = [], None
    if result.estimated:
        source, count = "the match file", 0
        if not result.scale_known:
            factor, source, count = pitch_scale(result, video, camera_height, people)
            result = result.scaled(factor)
        estimate = {
            "length_m": round(result.size[0], 2),
            "width_m": round(result.size[1], 2),
            "goal_width_m": round(result.size[2], 2),
            "estimated": list(result.estimated),
            "scale_from": source,
            "people": count,
        }
        notes.append(_estimate_note(estimate))
        shared = shared_size(output.parent, camera, estimate)
        if max(abs(a - b) for a, b in zip(shared, result.size)) > 0.01:
            notes.append(
                f"pitch    shared by the cameras of this match: {shared[0]:.1f} x {shared[1]:.1f} m, "
                f"goals {shared[2]:.1f} m"
            )
            result = fit_clicks(clicks, size.sized(*shared))
    length, width, goal = result.size
    calibration = Calibration(
        camera,
        round(length, 3),
        round(width, 3),
        result.model,
        round(result.rms_px, 2),
        points_path.name,
        round(goal, 3),
        estimate,
        at_s=float(clicks.at_s),
        kind=size.kind,
    )
    _write(calibration, output, frame, clicks)
    if estimate:
        for other in refit_others(output.parent, camera, (length, width, goal)):
            notes.append(f"pitch    {other} refitted with the shared size")
    return calibration, result, notes


def _write(calibration: Calibration, output: Path, frame, clicks: Clicks):
    import cv2

    calibration.save(output)
    if frame is not None:
        cv2.imwrite(str(output.with_name(output.stem + ".check.jpg")), overlay(frame, calibration, clicks=clicks))
        cv2.imwrite(str(output.with_name(output.stem + ".top.jpg")), top_view(frame, calibration))


def player_heights(result: Fit, boxes, width: int, height: int) -> np.ndarray:
    """Heights (in the fit's unit) of the people standing well inside the pitch, from their boxes; people of
    neighbouring pitches, cut by the image border or lying down are left out."""
    boxes = np.asarray(boxes, float).reshape(-1, 4)
    tall = boxes[:, 3] - boxes[:, 1]
    keep = (
        (tall >= 30)
        & (tall >= 1.2 * (boxes[:, 2] - boxes[:, 0]))
        & (boxes[:, 0] > 2)
        & (boxes[:, 1] > 2)
        & (boxes[:, 2] < width - 2)
        & (boxes[:, 3] < height - 2)
    )
    boxes = boxes[keep]
    length, wide = result.size[:2]
    feet = result.model.to_ground(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    inside = (
        (feet[:, 0] > 0.03 * length)
        & (feet[:, 0] < 0.97 * length)
        & (feet[:, 1] > 0.03 * wide)
        & (feet[:, 1] < 0.97 * wide)
    )
    found = heights(result.model, boxes[inside])
    return found[np.isfinite(found) & (found > 0)]


def pitch_scale(result: Fit, video: Path, camera_height: float | None, people: list | None) -> tuple:
    """How many times bigger the fitted pitch really is: (factor, what it comes from, people measured)."""
    if camera_height:
        return camera_height / abs(result.model.position()[2]), "the camera height", 0
    if people is None:
        try:
            from .detect import people as detect_people

            people = detect_people(video)
        except ImportError:  # detection not installed (vision extra)
            people = []
    found = player_heights(result, people, result.model.width, result.model.height)
    if len(found) >= 10:
        return PERSON_HEIGHT_M / float(np.median(found)), "the players", len(found)
    return 1.0, "nothing (typical size assumed)", len(found)


def _estimate_note(estimate: dict) -> str:
    if estimate["scale_from"].startswith("nothing"):
        how = "!! nothing to measure it with (no camera height, too few players seen): a typical size is assumed"
    elif estimate["scale_from"] == "the players":
        how = f"size from {estimate['people']} people seen on the pitch ({PERSON_HEIGHT_M:g} m tall on average)"
    else:
        how = f"size from {estimate['scale_from']} in the match file"
    return (
        f"pitch    estimated {estimate['length_m']:.1f} x {estimate['width_m']:.1f} m, goals "
        f"{estimate['goal_width_m']:.1f} m: shape from the clicks, {how}. Measure it to be sure, then put it "
        "in match.yaml"
    )


def _calibrations(folder: Path) -> dict[str, tuple[Path, Calibration]]:
    out = {}
    for path in sorted(folder.glob("*.json")):
        try:
            calibration = Calibration.load(path)
        except (ValueError, KeyError):
            continue
        out[calibration.camera] = (path, calibration)
    return out


def shared_size(folder: Path, camera: str, estimate: dict) -> tuple[float, float, float]:
    """One pitch for every camera of the match: the mean of their estimates (this camera's included)."""
    estimates = [c.estimate for name, (_, c) in _calibrations(folder).items() if c.estimate and name != camera]
    estimates.append(estimate)
    return tuple(float(np.mean([e[k] for e in estimates])) for k in ("length_m", "width_m", "goal_width_m"))


def refit_others(folder: Path, camera: str, size: tuple) -> list[str]:
    """Refits, from their clicks, the other cameras whose estimated pitch size differs from the shared one."""
    done = []
    for name, (path, calibration) in _calibrations(folder).items():
        same = max(abs(a - b) for a, b in zip(size, PitchSize.of(calibration).values())) <= 0.01
        points = path.with_name(calibration.points_file or "")
        if name == camera or not calibration.estimate or same or not points.is_file():
            continue
        shared = PitchSize(*size, kind=calibration.kind)
        clicks = Clicks.load(points, shared)
        result = fit_clicks(clicks, shared)
        refitted = Calibration(
            name,
            size[0],
            size[1],
            result.model,
            round(result.rms_px, 2),
            points.name,
            size[2],
            calibration.estimate,
            at_s=float(clicks.at_s),
            kind=calibration.kind,
        )
        try:
            frame = read_frame(Path(clicks.video), clicks.at_s) if clicks.video else None
        except ValueError:
            frame = None
        _write(refitted, path, frame, clicks)
        done.append(name)
    return done


def verdict(rms_px: float, follows: bool = False) -> str:
    """How good a fit is, from how far its clicks are from the model on average: good, fair or poor.
    A camera that follows play is fitted without lens terms, through a movement known to a few pixels, on the
    lines of a pitch that are not painted exactly where the laws put them: the careful clicks of the first test
    are 7 px from the model, so more is allowed there."""
    good, fair = (10.0, 15.0) if follows else (3.0, 6.0)
    return "good" if rms_px < good else "fair" if rms_px < fair else "poor"


def report(
    result: Fit, expected_height: float | None = None, notes: list[str] = (), follows: bool = False
) -> list[str]:
    """What to tell the user after a fit: camera position, quality, suspicious clicks.
    follows: of a camera that follows play (see `verdict`)."""
    model = result.model
    cam = model.position()
    quality = verdict(result.rms_px, follows)
    lines = [
        f"camera   {abs(cam[2]):.1f} m above the pitch, at x = {cam[0]:.1f} m, y = {cam[1]:.1f} m; "
        f"field of view {model.field_of_view():.0f} deg; lens correction {model.k1:+.2f} {model.k2:+.2f}",
        f"fit      clicks are {result.rms_px:.1f} px from the model on average "
        f"({quality + ': check the clicks' if quality == 'poor' else quality})",
    ]
    errors = [e[1] for e in result.point_errors]
    limit = max(5.0, 3 * float(np.median(errors))) if errors else 5.0
    for name, px, metres in result.point_errors:
        flag = "  <- probably a wrong click" if px > limit else ""
        lines.append(f"  {name:<28} {px:5.1f} px  {metres:5.2f} m{flag}")
    for name, px, metres in result.line_errors:
        lines.append(f"  {name:<28} {px:5.1f} px  {metres:5.2f} m max")
    for name, value in result.line_values.items():
        lines.append(f"  {name:<28} found at {value:.2f} m")
    lines.extend(notes)
    if expected_height:
        gap = abs(abs(cam[2]) - expected_height)
        if gap > max(0.5, 0.25 * expected_height):
            lines.append(f"!! the match file says {expected_height:g} m high: check the pitch size and the clicks")
    if not result.line_errors:
        lines.append("!! no line points: click a few points along the lines so the lens can be corrected")
    return lines


# ------------------------------------------------------------------------------------------- the web page

# French labels of the marks and lines; in English their name is the label ("top-left corner")
MARK_LABELS = {
    "top-left corner": "Coin haut gauche",
    "top-right corner": "Coin haut droit",
    "bottom-left corner": "Coin bas gauche",
    "bottom-right corner": "Coin bas droit",
    "left goal, top post": "But gauche, poteau du haut",
    "left goal, bottom post": "But gauche, poteau du bas",
    "right goal, top post": "But droit, poteau du haut",
    "right goal, bottom post": "But droit, poteau du bas",
    "halfway line, top end": "Ligne médiane, bout du haut",
    "halfway line, bottom end": "Ligne médiane, bout du bas",
    "centre spot": "Point central",
}
LINE_LABELS = {
    "top touchline": "Ligne de touche du haut",
    "bottom touchline": "Ligne de touche du bas",
    "left goal line": "Ligne de but gauche",
    "right goal line": "Ligne de but droite",
    "halfway line": "Ligne médiane",
}


def _own_labels():
    """The French labels of the marks and lines a kind of pitch has of its own (formats.PITCHES, pitch.OWN)."""
    from .formats import PITCHES

    marks, lines = {}, {}
    where = {"top": "du haut", "bottom": "du bas"}
    french = {
        "penalty area": "Surface de réparation",
        "goal area": "Surface de but",
        "13 m area": "Surface de réparation (13 m)",
        "penalty spot": "Point de penalty",
        "9 m spot": "Point de penalty (9 m)",
        "centre circle": "Rond central",
        "centre circle (6 m)": "Rond central (6 m)",
    }
    for kind in PITCHES.values():
        for side, cote in (("left", "gauche"), ("right", "droite")):
            for area in kind.areas:
                surface = french[area.name]
                for end, bout in where.items():
                    marks[f"{side} {area.name}, {end} corner"] = f"{surface} {cote}, coin {bout}"
                    marks[f"{side} {area.name}, {end} end"] = f"{surface} {cote}, bout {bout} (sur la ligne de but)"
                    lines[f"{side} {area.name}, {end} side"] = f"{surface} {cote}, côté {bout}"
                lines[f"{side} {area.name} line"] = f"{surface} {cote}, ligne face au but"
            if kind.spot:
                marks[f"{side} {kind.spot[0]}"] = f"{french[kind.spot[0]]} {cote.replace('droite', 'droit')}"
            if kind.arc:
                for end, bout in where.items():
                    marks[f"{side} penalty arc, {end} end"] = f"Arc de la surface {cote}, bout {bout}"
        if kind.circle:
            for end, bout in (("top", "haut"), ("bottom", "bas"), ("left", "gauche"), ("right", "droite")):
                marks[f"{kind.circle[0]}, {end}"] = f"{french[kind.circle[0]]}, {bout}"
    return marks, lines


for _labels, _more in zip((MARK_LABELS, LINE_LABELS), _own_labels()):
    _labels.update(_more)
# what the fit says when it cannot be made (part of its message), then what the page says: English, French
_REFUSALS = [
    (
        "at least 4 are needed",
        "At least 4 marks are needed (corners, posts, ends of the halfway line, centre spot), well spread over "
        "the pitch.",
        "Il faut au moins 4 repères (coins, poteaux, bouts de la ligne médiane, point central), bien répartis "
        "sur le terrain.",
    ),
    (
        "almost on one line",
        "The marks are almost on one line: add one far from that line.",
        "Les repères sont presque alignés : ajoutes-en un loin de cette ligne.",
    ),
    (
        "do not hold the camera yet",
        "These clicks are not enough to fit the camera yet: go on with marks and lines on frames that show "
        "other parts of the pitch (each goal, the centre circle).",
        "Ces clics ne suffisent pas encore pour caler la caméra : continue avec des repères et des lignes sur "
        "des images qui montrent d’autres parties du terrain (chaque but, le rond central).",
    ),
    (
        "could not fit",
        "The camera cannot be fitted with these points: check them (a mark put in the wrong place?).",
        "Impossible de caler la caméra avec ces points : vérifie-les (un repère mis au mauvais endroit ?).",
    ),
]


def label_of(labels: dict, name: str) -> str:
    """The label of a mark or a line in the language of who asks."""
    return tr(name[:1].upper() + name[1:], labels.get(name, name))


def clicks_from(
    data: dict, camera: str, width: int, height: int, video: str | None, size: PitchSize, several: bool = False
) -> Clicks:
    """The clicks sent by the web page: {at_s, points: [{name, px}], lines: [{name, px: [[u, v]...]}]}; only the
    standard marks and lines (their place on the pitch follows its size). A pixel may lie outside the picture
    (negative, or beyond width / height: a corner out of frame, placed by eye in the page's margin): it is kept
    as it is, the fit uses it like any other.
    `several`: a camera that follows play, clicked on several frames: each point and each line then comes with
    its own second (`at_s`; a line clicked on two frames is sent twice). A reduced or a full-size pitch has its
    own marks and lines too (areas, penalty spots, centre circle), taken when they are offered
    (`PitchSize.offers`)."""
    full = size.offers(several)
    marks, known = size.landmarks(full), size.lines(full)
    clicks = Clicks(camera, width, height, video, float(data.get("at_s") or (0.0 if several else 5.0)))

    def when(entry):
        return float(entry["at_s"]) if several and entry.get("at_s") is not None else None

    for p in data.get("points") or []:
        if p.get("name") in marks and len(p.get("px") or []) == 2:
            clicks.points.append(
                KnownPoint(p["name"], marks[p["name"]], tuple(float(v) for v in p["px"]), at_s=when(p))
            )
    for ln in data.get("lines") or []:
        if ln.get("name") in known and ln.get("px"):
            axis, value = known[ln["name"]]
            clicks.lines.append(
                LinePoints(ln["name"], axis, value, [tuple(float(v) for v in px) for px in ln["px"]], at_s=when(ln))
            )
    return clicks


def line_spans(size: PitchSize) -> dict[str, tuple[float, float]]:
    """The lines of a pitch that do not cross it from side to side (those of its areas): from where to where each
    one runs, along the other axis, in metres. For the plan of the web page."""
    marks, out = size.landmarks(full=True), {}
    for side in ("left", "right"):
        for area in (a.name for a in size.layout().areas):
            top, bottom = marks[f"{side} {area}, top corner"], marks[f"{side} {area}, bottom corner"]
            ends = tuple(sorted((marks[f"{side} {area}, top end"][0], top[0])))
            out[f"{side} {area} line"] = (top[1], bottom[1])
            out[f"{side} {area}, top side"] = out[f"{side} {area}, bottom side"] = ends
    return out


OUTSIDE = 1.0  # how far beyond each edge of the picture the page can show (its widest margin), in picture sizes


def _image_runs(calibration: Calibration, points: np.ndarray, width: int, height: int) -> list[list]:
    """A pitch line as the camera sees it: runs of image points (rounded), cut where it leaves the picture and the
    margin the page shows around it."""
    pixels = calibration.to_image(points)
    runs, run = [], []
    lo, hi = -OUTSIDE, 1 + OUTSIDE
    for p in list(pixels) + [np.array([np.nan, np.nan])]:
        if np.isfinite(p).all() and lo * width < p[0] < hi * width and lo * height < p[1] < hi * height:
            run.append([round(float(p[0]), 1), round(float(p[1]), 1)])
            continue
        if len(run) > 1:
            runs.append(run)
        run = []
    return runs


def refusal(error: ValueError) -> ValueError:
    """Why a fit cannot be made, as the web page says it (in the language of who asks)."""
    text = str(error)
    return ValueError(next((tr(en, fr) for part, en, fr in _REFUSALS if part in text), text))


def preview(
    clicks: Clicks, size: PitchSize, motion=None, view_s: float | None = None, result: Fit | None = None
) -> dict:
    """A quick fit for the web page (no file written, no players measured): how close the clicks are, the pitch
    lines as the fitted camera sees them (to lay over the picture), and where the camera stands, relative to the
    pitch (x / length, y / width: right even when the size is only a shape).
    `motion`: a camera that follows play (drift.py), its clicks made on several frames (`fit_following`); the
    lines are then drawn as the frame at `view_s` shows them. `result`: that fit, when it is already made."""
    try:
        result = result or (fit_clicks(clicks, size) if motion is None else fit_following(clicks, size, motion))
    except ValueError as error:
        raise refusal(error) from None
    found = size.sized(*result.size) if result.size else size.nominal()
    if motion is None:
        calibration = Calibration(
            clicks.camera, found.length_m, found.width_m, result.model, goal_width_m=found.goal_width_m
        )
    else:
        calibration = Seen(following(clicks.camera, result, motion)[1], clicks.at_s if view_s is None else view_s)
    w, h = clicks.width, clicks.height
    lines = [run for segment in _segments(found) for run in _image_runs(calibration, segment, w, h)]
    # the centre circle of a small pitch (a bigger one has its own, drawn with its lines); also, as before, for a
    # fixed camera of a match file that does not say the game
    if not found.layout().circle or (motion is None and found.kind is None):
        angle, radius = np.linspace(0, 2 * np.pi, 72), PITCHES[SMALL].circle_drawn_m
        circle = np.c_[found.length_m / 2 + radius * np.cos(angle), found.width_m / 2 + radius * np.sin(angle)]
        lines += _image_runs(calibration, circle, w, h)
    grid = []
    for x in np.arange(5.0, found.length_m, 5.0):
        grid += _image_runs(calibration, np.c_[np.full(40, x), np.linspace(0, found.width_m, 40)], w, h)
    for y in np.arange(5.0, found.width_m, 5.0):
        grid += _image_runs(calibration, np.c_[np.linspace(0, found.length_m, 60), np.full(60, y)], w, h)
    cam = result.model.position()
    rms = float(result.rms_px)
    # a mark this far from the fit is shown as probably misplaced; with a camera that follows play, where marks
    # are 10 px away when well clicked, one that stands out from the others
    errors = [float(px) for _, px, _ in result.point_errors if np.isfinite(px)]
    far = 6.0 if motion is None else max(15.0, 3 * float(np.median(errors))) if errors else 15.0
    return {
        "rms_px": round(rms, 2),
        "verdict": verdict(rms, motion is not None),
        "far_px": round(far, 1),
        "points": [
            {"name": n, "error_px": round(float(px), 1) if np.isfinite(px) else None}
            for n, px, _ in result.point_errors
        ],
        "lines": [
            {"name": n, "error_px": None if not np.isfinite(px) else round(float(px), 1)}
            for n, px, _ in result.line_errors
        ],
        "camera": {
            "x": round(float(cam[0] / found.length_m), 3),
            "y": round(float(cam[1] / found.width_m), 3),
            "height_m": round(float(abs(cam[2])), 1) if result.scale_known else None,
        },
        "size": {
            "length_m": round(found.length_m, 2),
            "width_m": round(found.width_m, 2),
            "goal_width_m": round(found.goal_width_m, 2),
            "estimated": list(result.estimated),
            "scale_known": bool(result.scale_known),
        },
        "overlay": {"lines": lines, "grid": grid},
    }
