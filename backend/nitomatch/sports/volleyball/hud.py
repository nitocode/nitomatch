"""A video of the match with the analysis drawn over it: the score, a plan of the court with the players and
the ball, each player marked in their team's colour with their name, the ball and its trail, what each touch
is (with its speed), and on the plan the ball's path of the rally, touch after touch.

Three videos can be asked (`scope`): the whole match, the rallies only (the waits cut), the highlights. What
is drawn (each layer and its details), how big, how opaque, in which corners, in which style (THEMES: esport
corners, broadcast rounded panels with a title band, minimal), in which colours, with the club's name and logo,
are options (OPTIONS, as badminton's HUD); `preview` draws one picture with them, to choose while looking. The players are drawn on their steady tracks (smooth.py), moved part of the
way to the next frame read when the video has more pictures than were read: nothing jumps nor blinks.
Everything drawn comes from what the analysis kept (match.json, engine.npz, the camera's moves of
detections.npz): the video is only read, nothing is detected again."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import analyse, motion
from .i18n import tr

FONTS = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
OPTIONS = {
    "lang": "en",
    "scope": "match",
    "score": True,
    "court": True,
    "players": True,
    "names": True,
    "ball_trail": True,
    "arrows": False,
    "touches": True,
    "speed": True,
    "titles": True,  # the rally's or the highlight's title, at its start
    # the details of the layers above
    "sets": True,
    "serving": True,
    "rings": True,
    "numbers": True,
    "trail": True,
    "plan_players": True,
    "plan_ball": True,
    # where and how: the size of everything drawn, its opacity over the picture, the corners of the
    # scoreboard, of the plan of the court and of the club (TL, TR, BL, BR)
    "scale": 1.0,
    "opacity": 1.0,
    "score_pos": "TL",
    "plan_pos": "BR",
    "logo_pos": "TR",
    # the style: the panels' shape, their colours, the text's, the ball's; the teams' colours (empty: the match's)
    "theme": "esport",
    "accent": "#4fd8ff",
    "panel": "#0e1822",
    "text": "#f5f5f5",
    "ball_color": "#ffdc3c",
    "team_colors": ["", ""],
    # the club: its name and its logo (an asset sent once, as badminton's HUD keeps them)
    "club_name": "",
    "logo": "",
}
THEMES = ("esport", "broadcast", "minimal")
WORDS = {
    "serve": {"en": "Serve", "fr": "Service"},
    "reception": {"en": "Reception", "fr": "Réception"},
    "set": {"en": "Set", "fr": "Passe"},
    "attack": {"en": "Attack", "fr": "Attaque"},
    "block": {"en": "Block", "fr": "Contre"},
    "dig": {"en": "Dig", "fr": "Défense"},
    "free": {"en": "Free ball", "fr": "Balle facile"},
    "rally": {"en": "Rally {n}", "fr": "Échange {n}"},
    "sets": {"en": "Sets", "fr": "Sets"},
}
BEFORE_S, AFTER_S = 1.0, 1.5  # kept around a rally when the waits are cut
TRAIL_S = 0.7
LABEL_S = 1.1  # how long a touch's name stays
TITLE_S = 3.0
MARGIN_M = 2.5  # of floor drawn around the court on the plan (a server stands there)
WHITE, DARK = (255, 255, 255), (24, 20, 18)


def _bgr(colour: str | None, default=(200, 200, 200)) -> tuple[int, int, int]:
    try:
        value = str(colour).lstrip("#")
        return int(value[4:6], 16), int(value[2:4], 16), int(value[0:2], 16)
    except (ValueError, IndexError):
        return default


def _ink(colour) -> tuple[int, int, int]:
    """Black or white, whichever reads on this colour."""
    b, g, r = colour
    return DARK if 0.114 * b + 0.587 * g + 0.299 * r > 150 else WHITE


class Pen:
    """Text with accents (OpenCV writes none), each label drawn once and stamped."""

    def __init__(self):
        from PIL import ImageFont

        self.path = next((path for path in FONTS if Path(path).is_file()), None)
        self.loader = ImageFont
        self.fonts: dict[int, object] = {}
        self.stamps: dict[tuple, np.ndarray] = {}

    def _stamp(self, text: str, size: int) -> np.ndarray:
        key = (text, size)
        if key not in self.stamps:
            from PIL import Image, ImageDraw

            if size not in self.fonts:
                self.fonts[size] = (
                    self.loader.truetype(self.path, size) if self.path else self.loader.load_default(size=size)
                )
            font = self.fonts[size]
            left, top, right, bottom = font.getbbox(text or " ")
            image = Image.new("L", (max(1, right - left + 2), max(1, int(size * 1.3))), 0)
            ImageDraw.Draw(image).text((1 - left, int(size * 0.02)), text, fill=255, font=font)
            if len(self.stamps) > 4000:
                self.stamps.clear()
            self.stamps[key] = np.asarray(image, np.float32) / 255.0
        return self.stamps[key]

    def size(self, text: str, size: int) -> tuple[int, int]:
        stamp = self._stamp(text, size)
        return stamp.shape[1], stamp.shape[0]

    def write(
        self, frame: np.ndarray, text: str, x: float, y: float, size: int, colour=WHITE, anchor: str = "l"
    ) -> None:
        """`x, y`: the left (anchor "l"), middle ("m") or right ("r") of the text's top."""
        stamp = self._stamp(text, size)
        h, w = stamp.shape
        x = int(round(x - (w / 2 if anchor == "m" else w if anchor == "r" else 0)))
        y = int(round(y))
        x0, y0, x1, y1 = max(0, x), max(0, y), min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        alpha = stamp[y0 - y : y1 - y, x0 - x : x1 - x, None]
        region = frame[y0:y1, x0:x1]
        region[:] = (region * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)


def panel(frame: np.ndarray, x0: float, y0: float, x1: float, y1: float, colour=DARK, alpha: float = 0.72) -> None:
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(frame.shape[1], int(x1)), min(frame.shape[0], int(y1))
    if x1 > x0 and y1 > y0:
        region = frame[y0:y1, x0:x1]
        region[:] = (region * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)


def spans(document: dict, options: dict, fps: float, frames: int) -> list[tuple[int, int, dict | None]]:
    """The pieces of the video to write, in order: (first frame, one past the last, the highlight shown)."""
    scope = options.get("scope", "match")
    if scope == "match":
        return [(0, frames, None)]
    pieces = []
    if scope == "highlights":
        chosen = list(document.get("highlights") or [])
        most = options.get("highlights_max")
        if most:
            chosen = sorted(chosen, key=lambda h: -h.get("score", 0))[: int(most)]
        pieces = [(float(h["t"]), float(h["end_t"]), h) for h in chosen]
    else:
        for event in document["events"]:
            if event["type"] == "rally" and not event.get("ignored"):
                pieces.append((event["t"] - BEFORE_S, event["end_t"] + AFTER_S, None))
    out: list[tuple[int, int, dict | None]] = []
    for start, end, shown in sorted(pieces, key=lambda piece: piece[0]):
        a, b = max(0, int(start * fps)), min(frames, int(np.ceil(end * fps)) + 1)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2] or shown)
        elif b > a:
            out.append((a, b, shown))
    return out


CORNERS = ("TL", "TR", "BL", "BR")
SCALE = (0.6, 1.6)
OPACITY = (0.2, 1.0)


def layout(options: dict) -> dict:
    """The options of the drawing, whole and within bounds: what is shown, where, how big, how opaque."""
    out = {**OPTIONS, **(options or {})}
    for key, (low, high) in (("scale", SCALE), ("opacity", OPACITY)):
        try:
            out[key] = float(np.clip(float(out[key]), low, high))
        except (TypeError, ValueError):
            out[key] = OPTIONS[key]
    for key in ("plan_pos", "score_pos", "logo_pos"):
        out[key] = out[key] if out[key] in CORNERS else OPTIONS[key]
    out["theme"] = out["theme"] if out["theme"] in THEMES else OPTIONS["theme"]
    for key in ("accent", "panel", "text", "ball_color"):
        out[key] = out[key] if _hex(out[key]) else OPTIONS[key]
    teams = out.get("team_colors")
    out["team_colors"] = (
        [c if _hex(c) else "" for c in (list(teams) + ["", ""])[:2]] if isinstance(teams, list) else ["", ""]
    )
    return out


def _hex(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 7
        and value[0] == "#"
        and all(c in "0123456789abcdefABCDEF" for c in value[1:])
    )


def _mix(a, b, share: float) -> tuple[int, int, int]:
    return tuple(int(round(x * (1 - share) + y * share)) for x, y in zip(a, b))


def rounded(frame: np.ndarray, x0, y0, x1, y1, radius: float, colour, alpha: float, top_only: bool = False) -> None:
    """A panel with round corners (all four, or the top ones), blended over the picture."""
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
    a0, b0 = max(0, x0), max(0, y0)
    a1, b1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if a1 <= a0 or b1 <= b0:
        return
    r = int(max(1, min(radius, (x1 - x0) / 2, (y1 - y0) / 2)))
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.rectangle(mask, (r, 0), (x1 - x0 - r, y1 - y0), 255, -1)
    cv2.rectangle(mask, (0, r), (x1 - x0, y1 - y0 - (0 if top_only else r)), 255, -1)
    corners = [(r, r), (x1 - x0 - r - 1, r)] + (
        [] if top_only else [(r, y1 - y0 - r - 1), (x1 - x0 - r - 1, y1 - y0 - r - 1)]
    )
    for centre in corners:
        cv2.circle(mask, centre, r, 255, -1, cv2.LINE_AA)
    if top_only:
        cv2.rectangle(mask, (0, y1 - y0 - r), (x1 - x0, y1 - y0), 255, -1)
    share = (mask[b0 - y0 : b1 - y0, a0 - x0 : a1 - x0].astype(np.float32) / 255.0 * alpha)[..., None]
    region = frame[b0:b1, a0:a1]
    region[:] = (region * (1 - share) + np.array(colour, np.float32) * share).astype(np.uint8)


class Plan:
    """The court seen from above, the camera's side at the bottom, so it reads like the picture."""

    def __init__(self, court: dict, camera: dict | None, width: int, height: int, scale: float = 1.0):
        self.court = court
        w, ln = court["width"], court["length"]
        self.centre = np.array([w / 2, ln / 2])
        place = np.array((camera or {}).get("position") or [w / 2, -10.0, 5.0], float)[:2] - self.centre
        if abs(place[0]) > abs(place[1]):  # filmed from a side: the court lies across the plan
            self.far = np.array([-np.sign(place[0]) or 1.0, 0.0])
            across, deep = ln, w
        else:
            self.far = np.array([0.0, -np.sign(place[1]) or 1.0])
            across, deep = w, ln
        self.right = np.array([self.far[1], -self.far[0]])
        self.k = scale * min(0.27 * width / (across + 2 * MARGIN_M), 0.36 * height / (deep + 2 * MARGIN_M))
        self.w, self.h = int((across + 2 * MARGIN_M) * self.k), int((deep + 2 * MARGIN_M) * self.k)
        pad = int(0.018 * height)
        self.x0, self.y0 = width - self.w - pad, height - self.h - pad  # bottom right until placed

    def at(self, points) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, float))[:, :2] - self.centre
        u, v = points @ self.right, points @ self.far
        return np.c_[self.x0 + self.w / 2 + u * self.k, self.y0 + self.h / 2 - v * self.k]

    def draw(self, frame: np.ndarray, colours: dict, box=None) -> None:
        """`box(frame, x0, y0, x1, y1, alpha)`: the HUD's panel in its theme (a plain dark one without)."""
        court = self.court
        w, ln = court["width"], court["length"]
        (box or panel)(frame, self.x0, self.y0, self.x0 + self.w, self.y0 + self.h, alpha=0.62)
        corners = self.at([[0, 0], [w, 0], [w, ln], [0, ln]]).astype(np.int32)
        for team, (a, b) in (("A", (0.0, ln / 2)), ("B", (ln / 2, ln))):
            half = self.at([[0, a], [w, a], [w, b], [0, b]]).astype(np.int32)
            x0, y0, x1, y1 = half[:, 0].min(), half[:, 1].min(), half[:, 0].max(), half[:, 1].max()
            panel(frame, x0, y0, x1, y1, colours[team], 0.22)
        thin = max(1, int(round(self.k * 0.07)))
        cv2.polylines(frame, [corners], True, WHITE, thin, cv2.LINE_AA)
        if court.get("attack_line"):
            for y in (ln / 2 - court["attack_line"], ln / 2 + court["attack_line"]):
                a, b = self.at([[0, y], [w, y]]).astype(int)
                cv2.line(frame, tuple(a), tuple(b), WHITE, thin, cv2.LINE_AA)
        a, b = self.at([[-0.4, ln / 2], [w + 0.4, ln / 2]]).astype(int)
        cv2.line(frame, tuple(a), tuple(b), WHITE, thin * 3, cv2.LINE_AA)


def _scores(document: dict) -> list[dict]:
    """The scoreboard after each counted rally: when it ends, the set's points, the sets won before it."""
    out, won, last, current = [], {"A": 0, "B": 0}, None, None
    for event in document["events"]:
        if event["type"] != "rally" or event.get("ignored") or not event.get("score_after"):
            continue
        if current is not None and event.get("set") != current and last is not None:
            leader = "A" if last["A"] > last["B"] else "B"
            won = {**won, leader: won[leader] + 1}
        current, last = event.get("set"), event["score_after"]
        out.append({"t": event["end_t"], "points": dict(last), "sets": dict(won)})
    return out


def _spot(corner: str, w: int, h: int, width: int, height: int, margin: int) -> tuple[int, int]:
    return (margin if corner[1] == "L" else width - w - margin, margin if corner[0] == "T" else height - h - margin)


class Hud:
    """Everything drawn over one match's video, a picture at a time (the video made, or its preview)."""

    def __init__(self, folder: Path, options: dict, width: int, height: int, fps: float):
        self.options = options = layout(options)
        self.document = json.loads((Path(folder) / analyse.RESULTS).read_text(encoding="utf-8"))
        loaded = analyse._engine(folder)
        if loaded is None:
            raise RuntimeError(tr("nothing_to_show"))
        self.engine, self.frames = loaded
        found = analyse._found(folder)
        self.view, self.warp, _ = motion.views(found)
        self.lang = "fr" if options.get("lang") == "fr" else "en"
        self.width, self.height, self.fps = width, height, fps
        self.s = height / 1080.0 * options["scale"]  # the size of what is written and drawn
        self.margin = int(24 * height / 1080.0)
        self.pen = Pen()
        document = self.document
        self.teams = {team["id"]: team for team in document["teams"]}
        given = options["team_colors"]
        self.colours = {
            team: _bgr(given["AB".index(team)] or self.teams[team]["color"]) if team in "AB" else WHITE
            for team in self.teams
        }
        self.theme = options["theme"]
        self.BG, self.TEXT = _bgr(options["panel"]), _bgr(options["text"])
        self.MUTED = _mix(self.TEXT, self.BG, 0.3)
        self.ACCENT, self.BALL = _bgr(options["accent"]), _bgr(options["ball_color"])
        self.BALL_GUESS = _mix(self.BALL, (235, 235, 235), 0.45)
        self.ON_ACCENT = _ink(self.ACCENT)
        people = {player["id"]: player for player in document["players"]}
        self.labels = {name: self._label(name, player) for name, player in people.items()}
        self.ids = [player["id"] for player in self.engine["players"]]
        self.rallies = [e for e in document["events"] if e["type"] == "rally" and not e.get("ignored")]
        self.touches = [e for e in document["events"] if e["type"] == "touch"]
        self.board = _scores(document)
        self.cameras = {v["id"]: v.get("camera") for v in document["match"]["views"] if v.get("camera")}
        self.plans: dict[int, Plan] = {}
        self.rows_of = self.frames["frame"]
        self.p_row = self.frames["p_row"]  # sorted (smooth.tracks)
        self.trail_rows = max(2, int(round(TRAIL_S * self.engine["source"]["analysed_fps"])))
        # the scoreboard's size, then where it and the plan go
        size = max(10, int(26 * self.s))
        self.line = int(44 * self.s)
        wide = max(self.pen.size(self.teams[team]["name"], size)[0] for team in "AB")
        self.score_w = int(30 * self.s) + wide + int((150 if options["sets"] else 106) * self.s)
        self.score_h = 2 * self.line + int(8 * self.s)
        # the corners are filled in order: the scoreboard, the plan, the club, one under (or above) the other
        self.used: dict[str, int] = {}
        self.score_xy = self._place(options["score_pos"], self.score_w, self.score_h) if options["score"] else (0, 0)
        self.logo = self._logo()
        self.club_xy = None

    def _label(self, name: str, player: dict) -> str:
        """A player's tag: their number and their name, as the options say (their identity when neither is known)."""
        o = self.options
        number = f"{player['number']}" if o["numbers"] and player.get("number") is not None else ""
        named = (player.get("name") or "") if o["names"] else ""
        if not named and not number and o["names"]:
            named = name
        return " ".join(part for part in (number, named) if part)

    def _place(self, corner: str, w: int, h: int) -> tuple[int, int]:
        """Where a panel of w x h goes in its corner, after what is there already."""
        x, y = _spot(corner, w, h, self.width, self.height, self.margin)
        used = self.used.get(corner, 0)
        y = y + used if corner[0] == "T" else y - used
        self.used[corner] = used + h + int(10 * self.s)
        return x, y

    def _logo(self):
        """The club's logo (BGR, alpha) and name, sized to the HUD; None when neither is given."""
        o, s = self.options, self.s
        image = None
        if o["logo"]:
            from nitobad.hud import logo_path

            path = logo_path(o["logo"])
            if path is not None:
                from PIL import Image

                picture = Image.open(path).convert("RGBA")
                tall = max(8, int(60 * s))
                wide = max(1, int(round(picture.width * tall / max(picture.height, 1))))
                if wide > int(220 * s):
                    wide, tall = int(220 * s), max(1, int(round(picture.height * 220 * s / max(picture.width, 1))))
                pixels = np.asarray(picture.resize((wide, tall), Image.LANCZOS), np.float32)
                image = (pixels[..., 2::-1].copy(), pixels[..., 3:] / 255.0)
        name = o["club_name"].strip()
        if image is None and not name:
            return None
        size = max(10, int(24 * s))
        pad = int(10 * s)
        lw = image[0].shape[1] if image is not None else 0
        tw = self.pen.size(name, size)[0] if name else 0
        w = lw + tw + (pad if lw and tw else 0) + 2 * pad
        h = max(image[0].shape[0] if image is not None else 0, int(32 * s)) + 2 * pad
        return {"image": image, "name": name, "size": size, "pad": pad, "w": w, "h": h}

    # ---- the style ------------------------------------------------------------------------------------------------
    def box(self, frame, x0, y0, x1, y1, alpha: float = 0.78, colour=None, title: str | None = None) -> None:
        """A panel of the HUD in its theme: esport (square, accent corners), broadcast (round, a band of the
        accent colour carrying the title), minimal (lighter, an accent line under it)."""
        s, colour = self.s, self.BG if colour is None else colour
        if self.theme == "broadcast":
            rounded(frame, x0, y0, x1, y1, 9 * s, colour, min(1.0, alpha + 0.1))
            if title:
                band = int(24 * s)
                rounded(frame, x0, y0, x1, y0 + band, 9 * s, self.ACCENT, 1.0, top_only=True)
                self.pen.write(frame, title, x0 + 10 * s, y0 + 3 * s, max(9, int(15 * s)), self.ON_ACCENT)
            return
        if self.theme == "minimal":
            panel(frame, x0, y0, x1, y1, colour, alpha * 0.7)
            cv2.rectangle(frame, (int(x0), int(y1) - max(1, int(3 * s))), (int(x1), int(y1)), self.ACCENT, -1)
            if title:
                self.pen.write(frame, title, x0 + 10 * s, y0 + 5 * s, max(9, int(14 * s)), self.MUTED)
            return
        panel(frame, x0, y0, x1, y1, colour, alpha)
        arm, thick = int(12 * s), max(1, int(2 * s))
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (cx, cy), (cx + dx * arm, cy), self.ACCENT, thick, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + dy * arm), self.ACCENT, thick, cv2.LINE_AA)
        if title:
            self.pen.write(frame, title, x0 + 12 * s, y0 + 6 * s, max(9, int(15 * s)), self.ACCENT)

    def _club(self, frame) -> None:
        club = self.logo
        if club is None:
            return
        if self.club_xy is None:
            if self.options["court"] and self.cameras:
                self.plan(next(iter(self.cameras)))  # the plan takes its corner first
            self.club_xy = self._place(self.options["logo_pos"], club["w"], club["h"])
        x, y = self.club_xy
        self.box(frame, x, y, x + club["w"], y + club["h"])
        cx = x + club["pad"]
        if club["image"] is not None:
            rgb, alpha = club["image"]
            lh, lw = alpha.shape[:2]
            ly = y + (club["h"] - lh) // 2
            a0, b0 = max(0, cx), max(0, ly)
            a1, b1 = min(frame.shape[1], cx + lw), min(frame.shape[0], ly + lh)
            if a1 > a0 and b1 > b0:
                share = alpha[b0 - ly : b1 - ly, a0 - cx : a1 - cx]
                region = frame[b0:b1, a0:a1].astype(np.float32)
                frame[b0:b1, a0:a1] = (region * (1 - share) + rgb[b0 - ly : b1 - ly, a0 - cx : a1 - cx] * share).astype(
                    np.uint8
                )
            cx += lw + club["pad"]
        if club["name"]:
            _, th = self.pen.size(club["name"], club["size"])
            self.pen.write(frame, club["name"], cx, y + (club["h"] - th) / 2, club["size"], self.TEXT)

    # ---- where things are ---------------------------------------------------------------------------------------
    def plan(self, view: int) -> Plan:
        number = view if view in self.cameras else next(iter(self.cameras), -1)
        if number not in self.plans:
            o = self.options
            plan = Plan(self.document["match"]["court"], self.cameras.get(number), self.width, self.height, o["scale"])
            if self.plans:  # another view's plan: the same place
                first = next(iter(self.plans.values()))
                x, y = first.x0, first.y0 if o["plan_pos"][0] == "T" else first.y0 + first.h - plan.h
            else:
                x, y = self._place(o["plan_pos"], plan.w, plan.h)
            plan.x0, plan.y0 = x, y
            self.plans[number] = plan
        return self.plans[number]

    def players_at(self, number: int) -> tuple[int, list[tuple[str, np.ndarray, np.ndarray, bool]]]:
        """The frame read at or before this picture, and each player on it: (id, box, place on the floor,
        estimated), moved part of the way to the next frame read (the video has more pictures than were read)."""
        rows_of = self.rows_of
        row = int(np.clip(np.searchsorted(rows_of, number, side="right") - 1, 0, len(rows_of) - 1))
        frames = self.frames

        def at(r: int) -> dict:
            a, b = np.searchsorted(self.p_row, r), np.searchsorted(self.p_row, r + 1)
            return {int(frames["p_player"][k]): k for k in range(a, b)}

        here = at(row)
        share = 0.0
        after: dict = {}
        if row + 1 < len(rows_of) and rows_of[row + 1] > rows_of[row] and self.view[row + 1] == self.view[row]:
            share = float(np.clip((number - rows_of[row]) / (rows_of[row + 1] - rows_of[row]), 0.0, 1.0))
            after = at(row + 1) if share > 0 else {}
        out = []
        for player, k in here.items():
            box, place = frames["p_box"][k].astype(float), frames["p_path"][k].astype(float)
            if player in after:
                j = after[player]
                box = box + (frames["p_box"][j] - box) * share
                place = place + (frames["p_path"][j] - place) * share
            out.append((self.ids[player], box, place, bool(frames["p_est"][k])))
        return row, out

    # ---- one picture ----------------------------------------------------------------------------------------------
    def draw(self, frame: np.ndarray, number: int, first: int, shown: dict | None) -> np.ndarray:
        """Draws over `frame` (picture `number` of the video, in a piece that starts at `first` and shows the
        highlight `shown`), in place, and gives it back."""
        o, s, pen, colours = self.options, self.s, self.pen, self.colours
        base = frame.copy() if o["opacity"] < 0.999 else None
        t = number / self.fps
        row, players = self.players_at(number)
        rally = next((r for r in self.rallies if r["t"] - 0.3 <= t <= r["end_t"] + AFTER_S), None)
        frames = self.frames

        if o["players"]:
            for name, (x0, y0, x1, y1), _, _ in players:
                colour = colours.get(name[0], WHITE)
                centre = (int((x0 + x1) / 2), int(y1))
                axes = (max(6, int((x1 - x0) * 0.5)), max(3, int((x1 - x0) * 0.16)))
                if o["rings"]:
                    cv2.ellipse(frame, centre, axes, 0, 0, 360, colour, max(2, int(3 * s)), cv2.LINE_AA)
                text = self.labels.get(name, "")
                if text:
                    size = max(10, int(19 * s))
                    w, h = pen.size(text, size)
                    top = y0 - h - 6 * s
                    panel(frame, centre[0] - w / 2 - 5 * s, top, centre[0] + w / 2 + 5 * s, top + h, colour, 0.85)
                    pen.write(frame, text, centre[0], top, size, _ink(colour), "m")

        current = int(self.view[row]) if row < len(self.view) else -1
        piece = int(frames["ball_piece"][row]) if row < len(self.view) else -1
        BALL, BALL_GUESS = self.BALL, self.BALL_GUESS
        if o["ball_trail"] and o["trail"] and current >= 0 and piece >= 0:
            # one piece of the ball's flight only: never a line to where the ball was before it was lost
            back = np.arange(max(0, row - self.trail_rows), row + 1)
            back = back[(self.view[back] == current) & (frames["ball_piece"][back] == piece)]
            back = back[np.isfinite(frames["ball_ref"][back, 0])]
            if len(back) >= 2:
                points = motion.apply(np.linalg.inv(self.warp[row]), frames["ball_ref"][back].astype(float))
                for i in range(1, len(points)):
                    a, b = points[i - 1].astype(int), points[i].astype(int)
                    thick = max(1, int(round(5 * s * i / len(points))))
                    guessed = frames["ball_est"][back[i]] or frames["ball_est"][back[i - 1]]
                    cv2.line(frame, tuple(a), tuple(b), BALL_GUESS if guessed else BALL, thick, cv2.LINE_AA)
        ball = frames["ball_px"][row]
        if o["ball_trail"] and np.isfinite(ball).all() and rally is not None:
            guessed = bool(frames["ball_est"][row])
            cv2.circle(
                frame,
                (int(ball[0]), int(ball[1])),
                max(6, int(13 * s)),
                BALL_GUESS if guessed else BALL,
                max(1, int((1.5 if guessed else 2.5) * s)),
                cv2.LINE_AA,
            )

        if o["touches"] and rally is not None:
            self._touch(frame, t, rally, players, ball)
        if o["court"]:
            self._plan(frame, t, rally, players, current, row)
        if o["score"]:
            self._score(frame, t, rally)
        self._club(frame)
        if o["titles"] and o["scope"] != "match" and number - first <= TITLE_S * self.fps:
            text = None
            if shown is not None:
                text = (shown.get("title") or {}).get(self.lang)
            elif rally is not None:
                text = WORDS["rally"][self.lang].format(n=rally["id"])
            if text:
                self._title(frame, text)
        if base is not None:
            cv2.addWeighted(frame, o["opacity"], base, 1.0 - o["opacity"], 0.0, dst=frame)
        return frame

    def _touch(self, frame, t, rally, players, ball) -> None:
        o, s, pen = self.options, self.s, self.pen
        for touch in self.touches:
            if touch["rally"] != rally["id"] or not 0 <= t - touch["t"] <= LABEL_S or touch["kind"] == "other":
                continue
            text = WORDS[touch["kind"]][self.lang] if touch["kind"] in WORDS else touch["kind"]
            if o["speed"] and touch.get("speed_kmh") and touch["kind"] in ("serve", "attack"):
                text += f"  {touch['speed_kmh']} km/h"
            size = max(11, int(26 * s))
            w, h = pen.size(text, size)
            colour = self.colours.get(touch["team"], WHITE)
            box = next((box for name, box, _, _ in players if name == touch.get("player")), None)
            if box is not None:
                x0, y0, x1, _ = box
                x, y = (
                    (x0 + x1) / 2,
                    y0 - h - (34 * s if o["players"] and self.labels.get(touch.get("player")) else 8 * s),
                )
            elif np.isfinite(ball).all():
                x, y = float(ball[0]), float(ball[1]) - h - 24 * s
            else:
                continue
            x = float(np.clip(x, w / 2 + 8, self.width - w / 2 - 8))
            y = float(np.clip(y, 4, self.height - h - 4))
            self.box(frame, x - w / 2 - 8 * s, y - 3 * s, x + w / 2 + 8 * s, y + h + 1 * s, 0.8)
            cv2.rectangle(
                frame,
                (int(x - w / 2 - 8 * s), int(y + h + 1 * s)),
                (int(x + w / 2 + 8 * s), int(y + h + 5 * s)),
                colour,
                -1,
            )
            pen.write(frame, text, x, y, size, self.TEXT, "m")

    def _plan(self, frame, t, rally, players, current, row) -> None:
        o, s, colours = self.options, self.s, self.colours
        plan = self.plan(current)
        plan.draw(frame, colours, self.box)
        if o["arrows"] and rally is not None:
            done = [x for x in self.touches if x["rally"] == rally["id"] and x["t"] <= t and x.get("to")]
            for index, touch in enumerate(done[-6:]):
                a = plan.at([[touch["x"], touch["y"]]])[0].astype(int)
                b = plan.at([[touch["to"]["x"], touch["to"]["y"]]])[0].astype(int)
                colour = colours.get(touch["team"], WHITE)
                cv2.arrowedLine(frame, tuple(a), tuple(b), colour, max(1, int(2 * s)), cv2.LINE_AA, tipLength=0.18)
                text = str(len(done) - len(done[-6:]) + index + 1)
                cv2.circle(frame, tuple(a), max(5, int(9 * s)), colour, -1, cv2.LINE_AA)
                self.pen.write(frame, text, a[0], a[1] - 8 * s, max(8, int(12 * s)), _ink(colour), "m")
        if o["court"] and o["plan_players"]:
            for name, _, where, _ in players:
                if np.isfinite(where).all():
                    dot = plan.at([where])[0].astype(int)
                    radius = max(3, int(6 * s))
                    cv2.circle(frame, tuple(dot), radius, colours.get(name[0], WHITE), -1, cv2.LINE_AA)
                    cv2.circle(frame, tuple(dot), radius, DARK, 1, cv2.LINE_AA)
        if o["court"] and o["plan_ball"]:
            spot = self.frames["ball_court"][row]
            if np.isfinite(spot).all() and rally is not None:
                dot = plan.at([spot[:2]])[0].astype(int)
                cv2.circle(frame, tuple(dot), max(3, int(5 * s)), self.BALL, -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(dot), max(3, int(5 * s)), DARK, 1, cv2.LINE_AA)

    def _score(self, frame, t, rally) -> None:
        o, s, pen, line = self.options, self.s, self.pen, self.line
        state = next((item for item in reversed(self.board) if item["t"] <= t), None)
        points = state["points"] if state else {"A": 0, "B": 0}
        sets = state["sets"] if state else {"A": 0, "B": 0}
        size = max(10, int(26 * s))
        x0, y0 = self.score_xy
        x1 = x0 + self.score_w
        self.box(frame, x0, y0, x1, y0 + self.score_h, 0.78)
        serve_x = x1 - int((128 if o["sets"] else 84) * s)
        for index, team in enumerate("AB"):
            colour = self.colours[team]
            y = y0 + int(4 * s) + index * line
            cv2.rectangle(frame, (x0, y), (x0 + int(10 * s), y + line), colour, -1)
            pen.write(frame, self.teams[team]["name"], x0 + int(22 * s), y + int(5 * s), size, self.TEXT)
            serving = rally is not None and rally.get("serving") == team and t <= rally["end_t"]
            if o["serving"] and serving:
                cv2.circle(frame, (serve_x, y + line // 2), max(3, int(6 * s)), self.BALL, -1, cv2.LINE_AA)
            if o["sets"]:
                pen.write(frame, str(sets[team]), x1 - int(84 * s), y + int(5 * s), size, self.MUTED, "m")
            panel(frame, x1 - int(58 * s), y + int(2 * s), x1 - int(6 * s), y + line - int(2 * s), colour, 0.9)
            pen.write(frame, str(points[team]), x1 - int(32 * s), y + int(5 * s), size, _ink(colour), "m")

    def _title(self, frame, text: str) -> None:
        """At the bottom, in the corner left free (the middle when both are taken)."""
        o, s, pen = self.options, self.s, self.pen
        size = max(12, int(34 * s))
        w, h = pen.size(text, size)
        taken = {o["plan_pos"]} if o["court"] else set()
        taken |= {o["score_pos"]} if o["score"] else set()
        taken |= {o["logo_pos"]} if self.logo is not None else set()
        y0 = self.height - h - self.margin - int(16 * s)
        if "BL" not in taken:
            x0 = self.margin
        elif "BR" not in taken:
            x0 = self.width - self.margin - w - int(28 * s)
        else:
            x0, y0 = (self.width - w) // 2 - int(14 * s), self.margin + int(8 * s)
        self.box(frame, x0, y0 - 8 * s, x0 + w + 28 * s, y0 + h + 6 * s, 0.8)
        pen.write(frame, text, x0 + 14 * s, y0, size, self.TEXT)


def _open(video: Path):
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(tr("video_gone", path=str(video)))
    return capture


def render(folder: Path, video: Path, options: dict, out: Path, say=print) -> None:
    """The video `out`: the pieces of `video` the scope keeps, with the analysis drawn over them."""
    folder = Path(folder)
    capture = _open(video)
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    try:
        hud = Hud(folder, options, width, height, 1.0)
    except Exception:
        capture.release()
        raise
    hud.fps = fps = float(hud.engine["source"]["fps"])
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or int(hud.frames["frame"][-1]) + 1
    pieces = spans(hud.document, hud.options, fps, total)
    if not pieces:
        capture.release()
        raise RuntimeError(tr("nothing_to_show"))

    from nitobad.video import VideoWriter

    writer = VideoWriter(out, width, height, fps, audio_from=video if hud.options["scope"] == "match" else None)
    try:
        for first, last, shown in pieces:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            for number in range(first, last):
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(hud.draw(frame, number, first, shown))
                if number % 150 == 0:
                    say(f"  frame {number} ({number / fps:.1f} s)")
    except BaseException:
        writer.abort()
        raise
    finally:
        capture.release()
    writer.close()


def preview(folder: Path, video: Path, options: dict, t: float, quality: int = 82) -> bytes:
    """One picture of the video at `t` seconds with what the video made with these options would draw on it
    (JPEG), to choose them while looking."""
    capture = _open(video)
    try:
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        hud = Hud(Path(folder), options, width, height, 1.0)
        hud.fps = fps = float(hud.engine["source"]["fps"])
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or int(hud.frames["frame"][-1]) + 1
        number = int(np.clip(round(float(t) * fps), 0, max(0, total - 1)))
        capture.set(cv2.CAP_PROP_POS_FRAMES, number)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(tr("nothing_to_show"))
    finally:
        capture.release()
    # as in a video of the rallies: the title of the rally shows when the picture is near its start
    rally = next((r for r in hud.rallies if r["t"] - BEFORE_S <= number / fps <= r["end_t"] + AFTER_S), None)
    first = int(max(0, (rally["t"] - BEFORE_S) * fps)) if rally is not None else number
    shown = (
        next((h for h in hud.document.get("highlights") or [] if h["t"] <= number / fps <= h["end_t"]), None)
        if hud.options["scope"] == "highlights"
        else None
    )
    hud.draw(frame, number, first, shown)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(tr("nothing_to_show"))
    return data.tobytes()
