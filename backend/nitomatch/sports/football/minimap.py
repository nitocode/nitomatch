"""The pitch seen from above, in the bottom right corner of a camera's video (step `minimap`).

Every frame of the video gets a small top view of the match on a see-through panel (the video shows behind it):
the pitch in thin lines, each player as a dot in their team's colour with their first name (or id) in a small
label, the goalkeepers with a second ring, the ball in white with a fading trail, and the actions as they happen
(passes and shots as arrows, "GOAL!" after a goal, from events.json when `events` was run). Positions come from
positions.csv (`fuse`), 10 times a second, smoothed between two instants. The view is turned so that the camera's
side of the pitch is at the bottom, as on the video. Written as H.264 (plays on phones and in WhatsApp) when ffmpeg
is there. The web interface draws the same view live over the video (web/src/lib/pitch.js).
"""

import json
from pathlib import Path

import numpy as np

from .i18n import tr
from .fuse import BALL, read_positions

PANEL = (34, 62, 30)  # BGR, the grass of the top view...
PANEL_ALPHA = 0.5  # ...see-through: the video shows behind it
STRIPE = (44, 78, 38)  # every other band of the mowed grass
LINES = (240, 240, 240)
LINES_ALPHA = 0.7
BALL_COLOUR = (245, 245, 245)
TRAIL = (90, 210, 255)  # warm yellow
SPARE = [(57, 57, 229), (0, 140, 255), (200, 80, 220), (60, 200, 60)]  # a team without a colour: red, orange...
SHIFT = 4  # drawing with 1/16 pixel precision (smooth movements)
ONE = 1 << SHIFT


def bgr(colour: str | None) -> tuple[int, int, int] | None:
    """BGR of a colour name of the match file ('white', 'jaune', '#ff8800'); None when unknown."""
    from .teams import NAMED

    if not colour:
        return None
    text = str(colour).strip().lower()
    if text.startswith("#") and len(text) == 7:
        return tuple(int(text[i : i + 2], 16) for i in (5, 3, 1))
    rgb = NAMED.get(text)
    return None if rgb is None else (rgb[2], rgb[1], rgb[0])


def team_colours(config) -> dict:
    """Dot colour per team and per goalkeeper: the shirt colour of the match file; a team without one gets a colour
    unlike the other team's."""
    out = {}
    taken = [bgr(t.colour) for t in config.teams if bgr(t.colour)]
    spare = [c for c in SPARE if all(np.linalg.norm(np.subtract(c, t)) > 120 for t in taken)] or SPARE
    for team in config.teams:
        out[team.id] = bgr(team.colour) or spare.pop(0)
        out[f"{team.id}-goalkeeper"] = bgr(team.goalkeeper_colour) or out[team.id]
    return out


class Layer:
    """A picture with its transparency, painted shape by shape (each shape: a white mask drawn with OpenCV, laid
    over what is there with its own opacity). Colours are kept multiplied by their opacity: laying the layer over
    the video is then video * (1 - alpha) + colour."""

    def __init__(self, width: int, height: int):
        self.colour = np.zeros((height, width, 3), np.float32)
        self.alpha = np.zeros((height, width), np.float32)

    def copy(self) -> "Layer":
        out = Layer.__new__(Layer)
        out.colour, out.alpha = self.colour.copy(), self.alpha.copy()
        return out

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.colour.shape

    def paint(self, draw, colour, opacity: float, box):
        """draw(mask, (x0, y0)) draws in 255 on a mask covering box = (x0, y0, x1, y1) in pixels."""
        h, w = self.alpha.shape
        x0, y0 = max(0, int(box[0]) - 1), max(0, int(box[1]) - 1)
        x1, y1 = min(w, int(box[2]) + 2), min(h, int(box[3]) + 2)
        if x1 <= x0 or y1 <= y0 or opacity <= 0:
            return
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        draw(mask, (x0, y0))
        m = mask.astype(np.float32) * (opacity / 255.0)
        c, a = self.colour[y0:y1, x0:x1], self.alpha[y0:y1, x0:x1]
        c *= (1 - m)[..., None]
        c += m[..., None] * np.asarray(colour, np.float32)
        a *= 1 - m
        a += m

    def over(self, region: np.ndarray) -> np.ndarray:
        """The layer laid over a piece of video of its size."""
        out = region.astype(np.float32) * (1 - self.alpha[..., None]) + self.colour
        return np.clip(out, 0, 255).astype(np.uint8)


def _fixed(point, offset=(0, 0)) -> tuple[int, int]:
    return int(round((point[0] - offset[0]) * ONE)), int(round((point[1] - offset[1]) * ONE))


def _moved(points: np.ndarray, offset) -> np.ndarray:
    """Fixed-point polyline points, in the coordinates of a mask that starts at `offset`."""
    return (points - np.array(_fixed(offset), np.int32)).astype(np.int32)


def _ascii(text: str) -> str:
    """The video's font has no accents: Léo -> Leo."""
    import unicodedata

    return (
        "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
        .encode("ascii", "replace")
        .decode()
    )


def rounded(mask, x0, y0, x1, y1, r, offset=(0, 0)):
    """A filled rectangle with rounded corners, on a mask."""
    import cv2

    x0, y0, x1, y1 = x0 - offset[0], y0 - offset[1], x1 - offset[0], y1 - offset[1]
    r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
    cv2.rectangle(mask, (int(x0 + r), int(y0)), (int(x1 - r), int(y1)), 255, -1)
    cv2.rectangle(mask, (int(x0), int(y0 + r)), (int(x1), int(y1 - r)), 255, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(mask, _fixed((cx, cy)), int(r * ONE), 255, -1, cv2.LINE_AA, SHIFT)


class TopView:
    """Draws the top view: pitch size in metres, size in pixels, turned so that `camera_y` is at the bottom."""

    def __init__(
        self,
        length_m: float,
        width_m: float,
        width_px: int,
        goal_width_m: float = 3.0,
        camera_xy: tuple[float, float] | None = None,
    ):
        import cv2

        self.length, self.width, self.goal = length_m, width_m, goal_width_m
        self.margin = max(8, width_px // 30)
        self.scale = (width_px - 2 * self.margin) / length_m
        self.size = (width_px, int(round(width_m * self.scale + 2 * self.margin)))
        self.turn = camera_xy is not None and camera_xy[1] < width_m / 2  # camera on the y = 0 side: turn 180°
        w, h = self.size
        self.thin = max(1, int(round(width_px / 300)))
        base = Layer(w, h)
        base.paint(lambda m, o: rounded(m, 0, 0, w - 1, h - 1, self.margin * 0.9, o), PANEL, PANEL_ALPHA, (0, 0, w, h))
        corners = np.array([self.px_f(0, 0), self.px_f(length_m, width_m)])
        (ax, ay), (bx, by) = corners.min(axis=0), corners.max(axis=0)
        bands = 8  # mowed grass: every other band a little lighter, just as see-through
        for k in range(0, bands, 2):
            x0, x1 = int(round(ax + (bx - ax) * k / bands)), int(round(ax + (bx - ax) * (k + 1) / bands))
            y0, y1 = int(round(ay)), int(round(by))
            base.colour[y0:y1, x0:x1] = base.alpha[y0:y1, x0:x1, None] * np.asarray(STRIPE, np.float32)

        def stroke(points, closed=False):
            pts = np.array([_fixed(p) for p in points], np.int32)
            box = (
                pts[:, 0].min() / ONE - 2,
                pts[:, 1].min() / ONE - 2,
                pts[:, 0].max() / ONE + 2,
                pts[:, 1].max() / ONE + 2,
            )
            base.paint(
                lambda m, o: cv2.polylines(m, [_moved(pts, o)], closed, 255, self.thin, cv2.LINE_AA, SHIFT),
                LINES,
                LINES_ALPHA,
                box,
            )

        stroke([(ax, ay), (bx, ay), (bx, by), (ax, by)], closed=True)
        stroke([self.px_f(length_m / 2, 0), self.px_f(length_m / 2, width_m)])
        cx, cy = self.px_f(length_m / 2, width_m / 2)
        circle = [
            (cx + 3 * self.scale * np.cos(a), cy + 3 * self.scale * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 48)
        ]
        stroke(circle, closed=True)
        spot = max(1.5, self.scale * 0.15)
        base.paint(
            lambda m, o: cv2.circle(m, _fixed((cx, cy), o), int(spot * ONE), 255, -1, cv2.LINE_AA, SHIFT),
            LINES,
            LINES_ALPHA,
            (cx - spot, cy - spot, cx + spot, cy + spot),
        )
        for x, out in ((0.0, -0.8), (length_m, length_m + 0.8)):  # goals, just behind the line: a light net
            a, b = self.px_f(x, width_m / 2 - goal_width_m / 2), self.px_f(out, width_m / 2 + goal_width_m / 2)
            (gx0, gy0), (gx1, gy1) = np.minimum(a, b), np.maximum(a, b)
            base.paint(
                lambda m, o, g=(gx0, gy0, gx1, gy1): cv2.rectangle(
                    m, (int(g[0] - o[0]), int(g[1] - o[1])), (int(g[2] - o[0]), int(g[3] - o[1])), 255, -1
                ),
                LINES,
                0.3,
                (gx0, gy0, gx1, gy1),
            )
            stroke([(gx0, gy0), (gx1, gy0), (gx1, gy1), (gx0, gy1)], closed=True)
        if camera_xy is not None:  # where this camera stands: a small triangle on its side
            tx, ty = self.px_f(float(np.clip(camera_xy[0], 0, length_m)), width_m)
            tip = ty + self.margin - 2
            tri = np.array([_fixed((tx, tip - 6)), _fixed((tx - 5, tip)), _fixed((tx + 5, tip))], np.int32)
            base.paint(
                lambda m, o: cv2.fillPoly(m, [_moved(tri, o)], 255, cv2.LINE_AA, SHIFT),
                LINES,
                LINES_ALPHA,
                (tx - 6, tip - 7, tx + 6, tip + 1),
            )
        self.base = base

    def px_f(self, x: float, y: float) -> tuple[float, float]:
        if self.turn:
            x, y = self.length - x, self.width - y
        return self.margin + x * self.scale, self.margin + y * self.scale

    def px(self, x: float, y: float) -> tuple[int, int]:
        fx, fy = self.px_f(x, y)
        return int(round(fx)), int(round(fy))

    def _dot(self, layer, centre, r, colour, opacity=1.0):
        import cv2

        layer.paint(
            lambda m, o: cv2.circle(m, _fixed(centre, o), int(r * ONE), 255, -1, cv2.LINE_AA, SHIFT),
            colour,
            opacity,
            (centre[0] - r, centre[1] - r, centre[0] + r, centre[1] + r),
        )

    def _ring(self, layer, centre, r, colour, thickness, opacity=1.0):
        import cv2

        layer.paint(
            lambda m, o: cv2.circle(m, _fixed(centre, o), int(r * ONE), 255, thickness, cv2.LINE_AA, SHIFT),
            colour,
            opacity,
            (
                centre[0] - r - thickness,
                centre[1] - r - thickness,
                centre[0] + r + thickness,
                centre[1] + r + thickness,
            ),
        )

    def _label(self, layer, text, centre, fill=(18, 18, 18), opacity=0.62, scale=None):
        """Text in white on a small rounded label, centred on `centre`."""
        import cv2

        text = _ascii(text)
        scale = scale or 0.3 + 0.00035 * self.size[0]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        pad = max(2, th // 3)
        x0, y0 = centre[0] - tw / 2 - pad, centre[1] - th / 2 - pad
        x1, y1 = centre[0] + tw / 2 + pad, centre[1] + th / 2 + pad
        layer.paint(lambda m, o: rounded(m, x0, y0, x1, y1, (y1 - y0) / 2, o), fill, opacity, (x0, y0, x1, y1))
        org = (int(round(centre[0] - tw / 2)), int(round(centre[1] + th / 2)))
        ink = (20, 20, 20) if sum(fill) > 380 else (255, 255, 255)  # readable on a light label too
        layer.paint(
            lambda m, o: cv2.putText(
                m,
                text,
                (org[0] - o[0], org[1] - o[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                255,
                1 if scale < 0.6 else 2,
                cv2.LINE_AA,
            ),
            ink,
            1.0,
            (x0, y0, x1, y1),
        )

    def _arrow(self, layer, start, end, colour, opacity):
        import cv2

        a, b = self.px_f(*start), self.px_f(*end)
        length = max(1.0, float(np.hypot(b[0] - a[0], b[1] - a[1])))
        tip = min(0.4, 7.0 / length)
        layer.paint(
            lambda m, o: cv2.arrowedLine(
                m, _fixed(a, o), _fixed(b, o), 255, max(1, self.thin + 1), cv2.LINE_AA, SHIFT, tip
            ),
            colour,
            opacity,
            (min(a[0], b[0]) - 8, min(a[1], b[1]) - 8, max(a[0], b[0]) + 8, max(a[1], b[1]) + 8),
        )

    def draw(
        self, players: list[tuple], ball: tuple | None, trail: list[tuple], actions: list[dict] | None = None
    ) -> Layer:
        """players = [(x, y, BGR, label, goalkeeper[, lost])]; ball = (x, y) or None; trail = recent ball positions (oldest
        first); actions = [{"kind": pass/shot/goal/save, "start", "end" (x, y), "colour", "age" 0..1}]."""
        import cv2

        layer = self.base.copy()
        r = max(4.0, 0.5 * self.scale)
        for act in actions or []:  # under the players: arrows fading out
            fade = 0.85 * (1 - act["age"])
            if act["kind"] in ("pass", "shot") and act.get("start") and act.get("end"):
                colour = (245, 245, 245) if act["kind"] == "shot" else act["colour"]
                self._arrow(layer, act["start"], act["end"], colour, fade)
        for k in range(1, len(trail)):  # the ball's trail, stronger near the ball
            a, b = self.px_f(*trail[k - 1]), self.px_f(*trail[k])
            seg = np.array([_fixed(a), _fixed(b)], np.int32)
            layer.paint(
                lambda m, o, s=seg: cv2.polylines(m, [_moved(s, o)], False, 255, 2, cv2.LINE_AA, SHIFT),
                TRAIL,
                0.85 * k / len(trail),
                (min(a[0], b[0]) - 3, min(a[1], b[1]) - 3, max(a[0], b[0]) + 3, max(a[1], b[1]) + 3),
            )
        for x, y, colour, label, keeper, *lost in players:
            c = self.px_f(x, y)
            seen = 0.45 if lost and lost[0] else 1.0  # not seen right now: where he most likely is, lighter
            self._dot(layer, (c[0] + 1, c[1] + 1.5), r + 1, (0, 0, 0), 0.35 * seen)  # a soft shadow
            self._dot(layer, c, r, colour, seen)
            light = sum(colour) > 380
            self._ring(layer, c, r, (30, 30, 30) if light else (245, 245, 245), 1, 0.9 * seen)
            if keeper:
                self._ring(layer, c, r + 2.5, (245, 245, 245), 1, 0.9 * seen)
            if label:
                self._label(layer, label, (c[0], c[1] - r - 7 - (2 if keeper else 0)))
        if ball is not None:
            c = self.px_f(*ball)
            rb = max(2.5, 0.3 * self.scale)
            self._dot(layer, c, rb + 2.5, BALL_COLOUR, 0.25)  # a glow
            self._dot(layer, c, rb, BALL_COLOUR)
            self._ring(layer, c, rb, (20, 20, 20), 1, 0.9)
        for act in actions or []:  # on top: what just happened
            if act["kind"] in ("goal", "save"):
                # the video's font has no accents
                text = tr("GOAL!", "BUT !") if act["kind"] == "goal" else tr("SAVE", "ARRET")
                fill = act["colour"] if act["kind"] == "goal" else (18, 18, 18)
                self._label(
                    layer,
                    text,
                    (self.size[0] / 2, self.margin + 10),
                    fill=fill,
                    opacity=0.9 * (1 - act["age"] / 2),
                    scale=0.45 + 0.0006 * self.size[0],
                )
        return layer


def track(rows: np.ndarray, t: float, hold: float = 0.25) -> tuple | None:
    """Position at time t from rows (time, x, y): between the two instants around it when both are close, else
    the nearest one within `hold` seconds."""
    if not len(rows):
        return None
    i = int(np.searchsorted(rows[:, 0], t))
    before = rows[i - 1] if i > 0 else None
    after = rows[i] if i < len(rows) else None
    if before is not None and after is not None and after[0] - before[0] <= 2 * hold:
        w = (t - before[0]) / max(after[0] - before[0], 1e-9)
        return tuple(before[1:3] + w * (after[1:3] - before[1:3]))
    near = min((r for r in (before, after) if r is not None), key=lambda r: abs(r[0] - t))
    return tuple(near[1:3]) if abs(near[0] - t) <= hold else None


def place(rows: np.ndarray, t: float, hold: float = 0.25, bridge: float = 8.0, keep: float = 3.0):
    """A player at time t, never blinking (as the web interface, web/src/lib/pitch.js placeAt): seen then ->
    between the two instants around t; lost for a while -> on the way from where last seen to where seen again
    (eased, when the move is possible: 2 m + 8 m/s at most), else held where last seen for a few seconds.
    Returns (x, y, lost) or None."""
    if not len(rows):
        return None
    i = int(np.searchsorted(rows[:, 0], t))
    before = rows[i - 1] if i > 0 else None
    after = rows[i] if i < len(rows) else None
    if before is not None and after is not None:
        gap = after[0] - before[0]
        w = (t - before[0]) / max(gap, 1e-9)
        if gap <= 2 * hold or (gap <= bridge and np.hypot(*(after[1:3] - before[1:3])) <= 2 + 8 * gap):
            e = w if gap <= 2 * hold else w * w * (3 - 2 * w)
            x, y = before[1:3] + e * (after[1:3] - before[1:3])
            return float(x), float(y), bool(gap > 2 * hold)
    if before is not None and t - before[0] <= keep:
        return float(before[1]), float(before[2]), bool(t - before[0] > hold)
    if after is not None and after[0] - t <= 1:
        return float(after[1]), float(after[2]), bool(after[0] - t > hold)
    return None


def short_labels(players: list[dict]) -> dict[str, str]:
    """A short label per player: the first name when given, else the team and a number (A1, A2... B5), G and the
    team for a goalkeeper (GA). players = entries of players.json (id, name, team, role), in order."""
    out, count = {}, {}
    for p in players:
        if p.get("name"):
            out[p["id"]] = p["name"][:7]
        elif p.get("role") == "goalkeeper":
            out[p["id"]] = f"G{p.get('team') or ''}"
        else:
            team = p.get("team") or "?"
            count[team] = count.get(team, 0) + 1
            out[p["id"]] = f"{team}{count[team]}"
    return out


def render(
    run_dir: Path,
    config,
    camera_id: str,
    out: Path | None = None,
    size: float = 0.32,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> Path:
    """The camera's video with the top view in the bottom right corner: run_dir/<camera>/minimap.mp4 by default."""
    import cv2

    from .pitch import Calibration
    from .video import VideoOut

    camera = next((c for c in config.cameras if c.id == camera_id), None)
    if camera is None:
        raise ValueError(f"camera {camera_id!r} is not in the match file")
    calib = Calibration.load(camera.calibration or Path(config.path).parent / "calib" / f"{camera_id}.json")
    positions = read_positions(run_dir / "positions.csv", ball=True)
    found = (
        json.loads((run_dir / "players.json").read_text(encoding="utf-8"))
        if (run_dir / "players.json").exists()
        else {"players": []}
    )
    roles = {p["id"]: p.get("role") for p in found.get("players", [])}
    labels = short_labels(
        sorted(found.get("players", []), key=lambda p: (p.get("team") or "~", "-" in p["id"], p["id"]))
    )
    colours = team_colours(config)
    capture = cv2.VideoCapture(str(camera.file))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    view = TopView(calib.length_m, calib.width_m, int(w * size), calib.goal_width_m, tuple(calib.model.position()[:2]))
    iw, ih = view.size
    x0, y0 = w - iw - int(0.015 * w), h - ih - int(0.06 * h)  # bottom right, above a score banner
    first = int(round(start_s * fps))
    last = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if duration_s is None else first + int(round(duration_s * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = out or run_dir / camera_id / "minimap.mp4"
    writer = VideoOut(out, fps, (w, h))
    ball_rows = positions.get(BALL, {}).get("rows", np.zeros((0, 3)))
    actions = (
        json.loads((run_dir / "events.json").read_text(encoding="utf-8")).get("events", [])
        if (run_dir / "events.json").exists()
        else []
    )
    shown_s = {"pass": 1.2, "shot": 1.2, "goal": 4.0, "save": 2.0}
    for frame_no in range(first, last):
        ok, frame = capture.read()
        if not ok:
            break
        if (frame_no - first) % 250 == 0:  # progress, read by the web interface
            print(f"  frame {frame_no - first} ({(frame_no - first) / fps:.0f} s)")
        t = frame_no / fps + camera.offset_s
        dots = []
        for pid, p in positions.items():
            if pid == BALL:
                continue
            found = place(p["rows"], t)
            if found is not None:
                x, y, lost = found
                keeper = roles.get(pid) == "goalkeeper"
                colour = colours.get(f"{p['team']}-goalkeeper" if keeper else p["team"], (180, 180, 180))
                dots.append((x, y, colour, p["name"][:7] if p["name"] else labels.get(pid, pid[:4]), keeper, lost))
        ball = track(ball_rows, t, hold=0.15)
        trail = [xy for dt in np.arange(-1.0, 0.0, 0.1) if (xy := track(ball_rows, t + dt, hold=0.15)) is not None]
        now = [
            {
                "kind": e["type"],
                "start": (e.get("x_m"), e.get("y_m")) if e.get("x_m") is not None else None,
                "end": (e.get("x_to_m"), e.get("y_to_m")) if e.get("x_to_m") is not None else None,
                "colour": colours.get(e.get("team"), (180, 180, 180)),
                "age": (t - e["t"]) / shown_s[e["type"]],
            }
            for e in actions
            if e["type"] in shown_s and 0 <= t - e["t"] < shown_s[e["type"]]
        ]
        inset = view.draw(dots, ball, trail + ([ball] if ball else []), now)
        frame[y0 : y0 + ih, x0 : x0 + iw] = inset.over(frame[y0 : y0 + ih, x0 : x0 + iw])
        writer.write(frame)
    capture.release()
    return writer.close()
