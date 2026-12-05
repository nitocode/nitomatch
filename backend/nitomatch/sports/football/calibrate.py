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

from .i18n import tr
from . import pitch as pitch_marks
from .lens import NOMINAL_SIZE, PERSON_HEIGHT_M, Fit, KnownPoint, LinePoints, fit, heights
from .pitch import Calibration, parse_line


@dataclass
class PitchSize:
    """Pitch size in metres; None = unknown, estimated by calibrate."""
    length_m: float | None = None
    width_m: float | None = None
    goal_width_m: float | None = None

    def values(self) -> tuple:
        return self.length_m, self.width_m, self.goal_width_m

    def known(self) -> bool:
        return None not in self.values()

    def nominal(self) -> "PitchSize":
        """Unknown values replaced by a typical 5-a-side pitch (for the map, before anything is estimated)."""
        return PitchSize(*(v if v is not None else d for v, d in zip(self.values(), NOMINAL_SIZE)))

    @staticmethod
    def of(calibration: Calibration) -> "PitchSize":
        return PitchSize(calibration.length_m, calibration.width_m, calibration.goal_width_m)

    def landmarks(self):
        return pitch_marks.landmarks(*self.nominal().values())

    def lines(self):
        size = self.nominal()
        return pitch_marks.lines(size.length_m, size.width_m)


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
        out = ["# Points clicked by `football calibrate`: px = pixel in the video, pitch = metres on the pitch",
               "# (x along the length from the left goal of the map, y across from its top touchline).",
               "# Editable: fix a pixel, delete a wrong point, then run `football calibrate ... --no-window`.",
               f"camera: {json.dumps(self.camera)}",
               f"video: {json.dumps(self.video)}" if self.video else "video:",
               f"at_s: {self.at_s:g}",
               f"image: [{self.width}, {self.height}]",
               "points:" if self.points else "points: []"]
        for p in self.points:
            out.append(f"  - {{name: {json.dumps(p.name)}, pitch: [{p.pitch[0]:g}, {p.pitch[1]:g}], "
                       f"px: [{p.pixel[0]:.1f}, {p.pixel[1]:.1f}]}}")
        lines = [ln for ln in self.lines if ln.pixels]
        out.append("lines:" if lines else "lines: []")
        for ln in lines:
            where = "?" if ln.value is None else f"{ln.value:g}"
            pixels = ", ".join(f"[{u:.1f}, {v:.1f}]" for u, v in ln.pixels)
            out.append(f"  - {{name: {json.dumps(ln.name)}, line: \"{ln.axis}={where}\", px: [{pixels}]}}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(out) + "\n", encoding="utf-8")

    @staticmethod
    def load(path: Path, size: PitchSize) -> "Clicks":
        """Standard marks (corners, posts...) take their position from the current pitch size, so fixing the
        size in match.yaml and running calibrate again is enough."""
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        width, height = data.get("image") or (0, 0)
        clicks = Clicks(str(data.get("camera") or path.stem), int(width), int(height), data.get("video"),
                        float(data.get("at_s") or 5.0))
        marks, known_lines = size.landmarks(), size.lines()
        for i, p in enumerate(data.get("points") or []):
            try:
                name = str(p.get("name") or f"point {i + 1}")
                where = marks.get(name) or tuple(float(v) for v in p["pitch"])
                clicks.points.append(KnownPoint(name, where, tuple(float(v) for v in p["px"])))
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"{path}: points[{i}] needs pitch: [x, y] and px: [u, v]") from None
        for i, ln in enumerate(data.get("lines") or []):
            name = str(ln.get("name") or f"line {i + 1}")
            axis, value = known_lines[name] if name in known_lines else parse_line(ln.get("line", ""))
            pixels = [tuple(float(v) for v in px) for px in ln.get("px") or []]
            clicks.lines.append(LinePoints(name, axis, value, pixels))
        return clicks


def fit_clicks(clicks: Clicks, size: PitchSize | None = None, terms: int | None = None) -> Fit:
    """Fits the camera. With a size, the standard marks and lines follow it, and what it leaves unknown is
    found by the fit; without, the clicks' pitch coordinates are taken as they are."""
    if size is None:
        return fit(clicks.points, clicks.lines, clicks.width, clicks.height, terms)
    points = [KnownPoint(p.name, p.pitch, p.pixel, pitch_marks.MARKS.get(p.name)) for p in clicks.points]
    lines = [LinePoints(ln.name, ln.axis, ln.value, ln.pixels,
                        pitch_marks.LINES[ln.name][1] if ln.name in pitch_marks.LINES else None)
             for ln in clicks.lines]
    return fit(points, lines, clicks.width, clicks.height, terms, size.values())


# ------------------------------------------------------------------------------------------------ drawing

def _segments(size: PitchSize, step: float = 0.25) -> list[np.ndarray]:
    """Pitch lines as lists of ground points (metres), dense enough to show the lens curve."""
    length, width, goal = size.length_m, size.width_m, size.goal_width_m

    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        return np.linspace(a, b, n)
    out = [seg((0, 0), (length, 0)), seg((length, 0), (length, width)), seg((length, width), (0, width)),
           seg((0, width), (0, 0)), seg((length / 2, 0), (length / 2, width))]
    for x, depth in ((0, -0.8), (length, 0.8)):   # goals, drawn behind the goal line
        top, bottom = width / 2 - goal / 2, width / 2 + goal / 2
        out.append(np.array([(x, top), (x + depth, top), (x + depth, bottom), (x, bottom)], float))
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


def draw_pitch(image, calibration: Calibration, size: PitchSize | None = None, colour=(255, 0, 255),
               thickness: int = 2, grid: float | None = 5.0):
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
            target = calibration.to_image([PitchSize.of(calibration).landmarks().get(p.name, p.pitch)])[0]
            clicked = tuple(int(round(v)) for v in p.pixel)
            if np.isfinite(target).all():
                cv2.line(image, clicked, tuple(int(round(v)) for v in target), (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(image, clicked, 5, (0, 220, 0), -1, cv2.LINE_AA)
        for ln in clicks.lines:
            for u, v in ln.pixels:
                cv2.circle(image, (int(round(u)), int(round(v))), 3, (255, 255, 0), -1, cv2.LINE_AA)
    return image


def top_view(frame, calibration: Calibration, size: PitchSize | None = None, px_per_m: float = 20.0,
             margin: float = 3.0):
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

HELP = ["1. click a mark on the video", "2. click the same mark on the map",
        "   (or a line: several points per line)", "right-click: one more point on the same line",
        "f: show the fit   z: undo", "+ / -: video bigger / smaller", "w: save and quit   q: quit"]
FRAME_PX = (30, 60)   # a window's borders and title bar, about (width, height)


def screen_size() -> tuple[int, int]:
    """The usable part of the screen (without the taskbar), in the pixels OpenCV windows use. An OpenCV window
    cannot scroll: what does not fit is out of reach."""
    try:
        import ctypes
        from ctypes import wintypes
        area = wintypes.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0):   # SPI_GETWORKAREA
            return area.right - area.left, area.bottom - area.top
    except (AttributeError, OSError, ImportError, ValueError):   # not Windows
        pass
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight() - 50
        root.destroy()
        return size
    except Exception:   # no screen at all (tests, a server): a small laptop's
        return 1280, 680


class _Window:
    """Video on the left, pitch map on the right, the whole window inside the screen. Every change is saved to the
    points file at once."""
    MIN_H = 480   # the map and the help need this much height, even beside a small video

    def __init__(self, frame, clicks: Clicks, size: PitchSize, points_path: Path,
                 screen: tuple[int, int] | None = None):
        self.frame, self.clicks, self.points_path = frame, clicks, points_path
        self.given, self.size = size, size.nominal()     # fit with what is known, draw the map anyway
        self.screen = screen or screen_size()
        sw, sh = self.screen
        self.map_w = int(np.clip(0.28 * sw, 300, 440))
        h, w = frame.shape[:2]
        self.fit_zoom = min(1.0, (sw - FRAME_PX[0] - self.map_w) / w, (sh - FRAME_PX[1]) / h)
        self.set_zoom(self.fit_zoom)
        self.origin = np.array([35.0, 45.0])
        self.pending = None          # pixel clicked on the video, waiting for its place on the map
        self.last_line = None
        self.history = []
        self.preview = None          # Calibration shown after `f`
        self.message = "click a pitch mark on the video"

    def set_zoom(self, zoom: float):
        """The video's size in the window (the map beside it keeps its own)."""
        h, w = self.frame.shape[:2]
        self.zoom = float(np.clip(zoom, 0.2, 2.0))
        self.view_w, self.view_h = int(w * self.zoom), int(h * self.zoom)
        self.height = max(self.view_h, self.MIN_H)
        room = self.height - 45 - 20 * (len(HELP) + 2) - 40   # above the help, with the camera's line under it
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
            if y >= self.view_h:   # below a small video: nothing there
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
        name, distance = min(((n, np.hypot(*(np.array(p) - where))) for n, p in self.size.landmarks().items()),
                             key=lambda item: item[1])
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
            key=lambda item: item[2])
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
        self.preview = Calibration(self.clicks.camera, length, width, result.model, result.rms_px,
                                   goal_width_m=goal)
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
        video = cv2.resize(video, (self.view_w, self.view_h),
                           interpolation=cv2.INTER_AREA if self.zoom < 1 else cv2.INTER_LINEAR)
        canvas = np.full((self.height, self.view_w + self.map_w, 3), 30, np.uint8)
        canvas[:self.view_h, :self.view_w] = video
        top_left, bottom_right = self.to_map((0, 0)), self.to_map((self.size.length_m, self.size.width_m))
        cv2.rectangle(canvas, top_left, bottom_right, (40, 110, 40), -1)
        used_lines = {ln.name for ln in self.clicks.lines if ln.pixels}
        for name, (axis, value) in self.size.lines().items():
            a = (value, 0) if axis == "x" else (0, value)
            b = (value, self.size.width_m) if axis == "x" else (self.size.length_m, value)
            colour = (255, 255, 0) if name in used_lines else (230, 230, 230)
            cv2.line(canvas, self.to_map(a), self.to_map(b), colour, 3 if self.last_line and
                     self.last_line.name == name else 1, cv2.LINE_AA)
        used = {p.name for p in self.clicks.points}
        for name, xy in self.size.landmarks().items():
            cv2.circle(canvas, self.to_map(xy), 6, (0, 220, 0) if name in used else (230, 230, 230),
                       -1 if name in used else 1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        x0 = self.view_w + 12
        cv2.putText(canvas, f"{self.size.length_m:g} x {self.size.width_m:g} m   left goal: x = 0", (x0, 25),
                    font, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        if self.preview:   # where the fit puts the camera: it must be where it was filmed from
            cam = self.preview.model.position() * self.size.length_m / self.preview.length_m
            spot = self.to_map(np.clip(cam[:2], [-2, -2], [self.size.length_m + 2, self.size.width_m + 2]))
            cv2.drawMarker(canvas, spot, (255, 0, 255), cv2.MARKER_TRIANGLE_UP, 16, 2, cv2.LINE_AA)
            cv2.putText(canvas, f"camera {abs(cam[2]):.1f} m high", (x0, int(self.to_map((0, self.size.width_m))[1])
                        + 40), font, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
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
        cv2.moveWindow(title, 0, 0)   # in the top left corner: all of it on the screen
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
                    wide = self.view_w + self.map_w + FRAME_PX[0] > self.screen[0] or \
                        self.height + FRAME_PX[1] > self.screen[1]
                    self.message = f"video at {self.zoom:.0%}" + (" - wider than the screen: - to come back"
                                                                 if wide else "")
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


def calibrate(video: Path, camera: str, output: Path, size: PitchSize, at_s: float = 5.0,
              points_path: Path | None = None, window: bool = True, camera_height: float | None = None,
              people: list | None = None) -> tuple[Calibration, Fit, list[str]] | None:
    """Clicks (or reuses the clicks of) one camera, fits it, writes the calibration and its two check
    images. Returns the calibration, the fit and notes about the pitch size; None when the window was
    closed without saving. people = person boxes to measure the pitch with (default: detected on the video)."""
    import cv2
    points_path = points_path or output.with_name(output.stem + ".points.yaml")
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
        raise ValueError(f"{points_path} was clicked on a {clicks.width}x{clicks.height} video, this one is "
                         f"{w}x{h}: calibrate on the same working copy as `detect`")
    if window:
        try:
            saved = _Window(frame, clicks, size, points_path).run()
        except cv2.error:
            raise ValueError("cannot open a window here (OpenCV without display): click on a PC with a screen, "
                             f"or fill {points_path} by hand and use --no-window") from None
        if not saved:
            return None
    result = fit_clicks(clicks, size)
    notes, estimate = [], None
    if result.estimated:
        source, count = "the match file", 0
        if not result.scale_known:
            factor, source, count = pitch_scale(result, video, camera_height, people)
            result = result.scaled(factor)
        estimate = {"length_m": round(result.size[0], 2), "width_m": round(result.size[1], 2),
                    "goal_width_m": round(result.size[2], 2), "estimated": list(result.estimated),
                    "scale_from": source, "people": count}
        notes.append(_estimate_note(estimate))
        shared = shared_size(output.parent, camera, estimate)
        if max(abs(a - b) for a, b in zip(shared, result.size)) > 0.01:
            notes.append(f"pitch    shared by the cameras of this match: {shared[0]:.1f} x {shared[1]:.1f} m, "
                         f"goals {shared[2]:.1f} m")
            result = fit_clicks(clicks, PitchSize(*shared))
    length, width, goal = result.size
    calibration = Calibration(camera, round(length, 3), round(width, 3), result.model, round(result.rms_px, 2),
                              points_path.name, round(goal, 3), estimate, at_s=float(clicks.at_s))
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
    keep = (tall >= 30) & (tall >= 1.2 * (boxes[:, 2] - boxes[:, 0])) & (boxes[:, 0] > 2) & (boxes[:, 1] > 2) & \
        (boxes[:, 2] < width - 2) & (boxes[:, 3] < height - 2)
    boxes = boxes[keep]
    length, wide = result.size[:2]
    feet = result.model.to_ground(np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]])
    inside = (feet[:, 0] > 0.03 * length) & (feet[:, 0] < 0.97 * length) & \
        (feet[:, 1] > 0.03 * wide) & (feet[:, 1] < 0.97 * wide)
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
        except ImportError:   # detection not installed (vision extra)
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
    return (f"pitch    estimated {estimate['length_m']:.1f} x {estimate['width_m']:.1f} m, goals "
            f"{estimate['goal_width_m']:.1f} m: shape from the clicks, {how}. Measure it to be sure, then put it "
            "in match.yaml")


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
        shared = PitchSize(*size)
        clicks = Clicks.load(points, shared)
        result = fit_clicks(clicks, shared)
        refitted = Calibration(name, size[0], size[1], result.model, round(result.rms_px, 2), points.name,
                               size[2], calibration.estimate, at_s=float(clicks.at_s))
        try:
            frame = read_frame(Path(clicks.video), clicks.at_s) if clicks.video else None
        except ValueError:
            frame = None
        _write(refitted, path, frame, clicks)
        done.append(name)
    return done


def report(result: Fit, expected_height: float | None = None, notes: list[str] = ()) -> list[str]:
    """What to tell the user after a fit: camera position, quality, suspicious clicks."""
    model = result.model
    cam = model.position()
    lines = [f"camera   {abs(cam[2]):.1f} m above the pitch, at x = {cam[0]:.1f} m, y = {cam[1]:.1f} m; "
             f"field of view {model.field_of_view():.0f} deg; lens correction {model.k1:+.2f} {model.k2:+.2f}",
             f"fit      clicks are {result.rms_px:.1f} px from the model on average "
             f"({'good' if result.rms_px < 3 else 'fair' if result.rms_px < 6 else 'poor: check the clicks'})"]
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
    "top-left corner": "Coin haut gauche", "top-right corner": "Coin haut droit",
    "bottom-left corner": "Coin bas gauche", "bottom-right corner": "Coin bas droit",
    "left goal, top post": "But gauche, poteau du haut", "left goal, bottom post": "But gauche, poteau du bas",
    "right goal, top post": "But droit, poteau du haut", "right goal, bottom post": "But droit, poteau du bas",
    "halfway line, top end": "Ligne médiane, bout du haut", "halfway line, bottom end": "Ligne médiane, bout du bas",
    "centre spot": "Point central",
}
LINE_LABELS = {"top touchline": "Ligne de touche du haut", "bottom touchline": "Ligne de touche du bas",
               "left goal line": "Ligne de but gauche", "right goal line": "Ligne de but droite",
               "halfway line": "Ligne médiane"}
# what the fit says when it cannot be made (part of its message), then what the page says: English, French
_REFUSALS = [("at least 4 are needed",
              "At least 4 marks are needed (corners, posts, ends of the halfway line, centre spot), well spread over "
              "the pitch.",
              "Il faut au moins 4 repères (coins, poteaux, bouts de la ligne médiane, point central), bien répartis "
              "sur le terrain."),
             ("almost on one line",
              "The marks are almost on one line: add one far from that line.",
              "Les repères sont presque alignés : ajoutes-en un loin de cette ligne."),
             ("could not fit",
              "The camera cannot be fitted with these points: check them (a mark put in the wrong place?).",
              "Impossible de caler la caméra avec ces points : vérifie-les (un repère mis au mauvais endroit ?).")]


def label_of(labels: dict, name: str) -> str:
    """The label of a mark or a line in the language of who asks."""
    return tr(name[:1].upper() + name[1:], labels.get(name, name))


def clicks_from(data: dict, camera: str, width: int, height: int, video: str | None, size: PitchSize) -> Clicks:
    """The clicks sent by the web page: {at_s, points: [{name, px}], lines: [{name, px: [[u, v]...]}]}; only the
    standard marks and lines (their place on the pitch follows its size). A pixel may lie outside the picture
    (negative, or beyond width / height: a corner out of frame, placed by eye in the page's margin): it is kept
    as it is, the fit uses it like any other."""
    marks, known = size.landmarks(), size.lines()
    clicks = Clicks(camera, width, height, video, float(data.get("at_s") or 5.0))
    for p in data.get("points") or []:
        if p.get("name") in marks and len(p.get("px") or []) == 2:
            clicks.points.append(KnownPoint(p["name"], marks[p["name"]], tuple(float(v) for v in p["px"])))
    for ln in data.get("lines") or []:
        if ln.get("name") in known and ln.get("px"):
            axis, value = known[ln["name"]]
            clicks.lines.append(LinePoints(ln["name"], axis, value, [tuple(float(v) for v in px) for px in ln["px"]]))
    return clicks


OUTSIDE = 1.0   # how far beyond each edge of the picture the page can show (its widest margin), in picture sizes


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


def preview(clicks: Clicks, size: PitchSize) -> dict:
    """A quick fit for the web page (no file written, no players measured): how close the clicks are, the pitch
    lines as the fitted camera sees them (to lay over the picture), and where the camera stands, relative to the
    pitch (x / length, y / width: right even when the size is only a shape)."""
    try:
        result = fit_clicks(clicks, size)
    except ValueError as error:
        text = str(error)
        raise ValueError(next((tr(en, fr) for part, en, fr in _REFUSALS if part in text), text)) from None
    found = PitchSize(*result.size) if result.size else size.nominal()
    calibration = Calibration(clicks.camera, found.length_m, found.width_m, result.model, goal_width_m=found.goal_width_m)
    w, h = clicks.width, clicks.height
    lines = [run for segment in _segments(found) for run in _image_runs(calibration, segment, w, h)]
    angle = np.linspace(0, 2 * np.pi, 72)
    circle = np.c_[found.length_m / 2 + 3 * np.cos(angle), found.width_m / 2 + 3 * np.sin(angle)]
    lines += _image_runs(calibration, circle, w, h)
    grid = []
    for x in np.arange(5.0, found.length_m, 5.0):
        grid += _image_runs(calibration, np.c_[np.full(40, x), np.linspace(0, found.width_m, 40)], w, h)
    for y in np.arange(5.0, found.width_m, 5.0):
        grid += _image_runs(calibration, np.c_[np.linspace(0, found.length_m, 60), np.full(60, y)], w, h)
    cam = result.model.position()
    rms = float(result.rms_px)
    return {"rms_px": round(rms, 2), "verdict": "good" if rms < 3 else "fair" if rms < 6 else "poor",
            "points": [{"name": n, "error_px": round(float(px), 1) if np.isfinite(px) else None}
                       for n, px, _ in result.point_errors],
            "lines": [{"name": n, "error_px": None if not np.isfinite(px) else round(float(px), 1)}
                      for n, px, _ in result.line_errors],
            "camera": {"x": round(float(cam[0] / found.length_m), 3), "y": round(float(cam[1] / found.width_m), 3),
                       "height_m": round(float(abs(cam[2])), 1) if result.scale_known else None},
            "size": {"length_m": round(found.length_m, 2), "width_m": round(found.width_m, 2),
                     "goal_width_m": round(found.goal_width_m, 2), "estimated": list(result.estimated),
                     "scale_known": bool(result.scale_known)},
            "overlay": {"lines": lines, "grid": grid}}
