"""The match's video with the analysis drawn over it.

    the scoreboard            each player in their colour, the games, the points, who serves
    the rally strip           rally number, strokes, seconds and fastest ball so far, counting as it is played
    the ball                  a thin trail in the colour of the player who hit it last, its speed beside it; dots
                              where it was hidden and its place is worked out
    the bounces               a ring lying on the table where the ball landed
    the landings              a small table that fills with the rally's bounces
    the end of a point        who won it, how, in how many strokes
    the club                  its name and its logo

Everything read is placed in the picture the corners were clicked on; a camera that turns shows it elsewhere, frame
after frame (`steady.Shake`).

What is drawn, how it looks and where it stands are options (job settings `hud`, every one optional, see DEFAULTS), as
in the other sports' overlays. Two panels asked in the same corner are piled up, and what stands in the middle of an
edge moves away from the corners: nothing covers anything, whatever the size chosen.

    render    the whole video, once analysed
    preview   one picture of an analysed match
    sample    one picture of a video not analysed yet, with a rally made up on its table (hud_sample.py)
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from nitobad.hud import TextRenderer, blend_rect, blend_round_rect, contrast, hex_bgr, logo_path, mix

from .i18n import tr
from .steady import Shake
from .table import LENGTH, NET_Y, WIDTH, Table

THEMES = ("broadcast", "esport", "minimal")
CORNERS = ("TL", "TR", "BL", "BR")
DEFAULTS = {
    "lang": "fr",
    # the look
    "theme": "broadcast",  # rounded panels | esport: square ones, their corners marked | minimal: hardly a panel
    "accent": "#4fd8ff",  # the marks of the panels
    "panel": "#0e1822",
    "text": "#f5f5f5",
    "opacity": 0.8,  # the panels'
    "scale": 1.0,  # the size of the panels and of their texts
    "colors": ["#4fd8ff", "#ffb547"],  # player A, player B
    "ball_color": "",  # the trail's; empty: the colour of the player who hit the ball last
    # the score
    "scoreboard": True,
    "games": True,  # the games played
    "server": True,  # a dot beside who serves
    "corner": "TL",
    # the rally strip, in the middle of an edge
    "strip": True,
    "rally_no": True,
    "strokes": True,
    "seconds": True,
    "fastest": True,
    "strip_pos": "top",  # top | bottom
    # on the picture
    "trail": True,
    "bounces": True,
    "shots": True,  # what is written beside the ball after a stroke:
    "speed": True,
    "spin": True,
    "kind": False,  # the name of the stroke
    # the small table with the rally's bounces
    "landings": True,
    "landings_pos": "BR",
    # the end of the point
    "ending": True,
    "how": True,
    "length": True,  # its strokes and seconds
    # the club
    "club_name": "",
    "logo": "",  # an asset sent once, as badminton's (data/assets/<id>.png)
    "logo_pos": "TR",
}
TRAIL_S = 0.32
SPEED_S = 0.75
RING_S = 1.1
END_S = 2.6  # the end of a point is told this long
AFTER_S = 1.2  # the strip stays this long after the last stroke
INK, WHITE = (34, 24, 14), (245, 245, 245)  # BGR
LINE, CENTRE = (244, 238, 232), (183, 163, 142)  # the lines of the small table
NAMED = {"topspin": "topspin", "chop": "backspin"}  # strokes whose name says the spin already


def options(hud: dict | None) -> dict:
    hud = hud or {}
    o = dict(DEFAULTS)
    if hud.get("summary") is False:  # one switch for the three, before each had its own
        o.update(strip=False, landings=False, ending=False)
    o.update({k: v for k, v in hud.items() if k in DEFAULTS and v is not None})
    return o


class Hud:
    def __init__(self, match: dict, tracks: dict, opts: dict | None, width: int, height: int, fps: float):
        self.m, self.o = match, options(opts)
        self.W, self.H, self.fps = width, height, fps
        self.u = min(height, width * 9 / 16) / 1080.0
        self.text = TextRenderer()
        self.lang = self.o["lang"]
        self._style()
        size = np.asarray(tracks["size"], float)
        self.k = np.array([width, height]) / size  # from the picture of the analysis to this one
        self.shake = Shake(tracks["to_cur"] if len(tracks["to_cur"]) else None)
        self.table = Table(np.asarray(match["table"]["corners"], float) * size)
        self.ball, self.seen = tracks["ball_xy"], tracks["ball_seen"]
        self.guessed = tracks.get("ball_guessed", np.zeros(len(self.seen), bool))  # worked out, nobody saw it
        self.points = match["points"]
        self.starts = np.array([p["t0"] for p in self.points])
        self.last_ball: np.ndarray | None = None
        self.net = self.table.to_image([[0, NET_Y], [WIDTH, NET_Y]])
        self._layout()

    def _style(self) -> None:
        o = self.o
        self.theme = o["theme"] if o["theme"] in THEMES else THEMES[0]
        self.scale = float(np.clip(o["scale"], 0.6, 1.6))
        self.alpha = float(np.clip(o["opacity"], 0.2, 1.0))
        self.bg, self.ink = hex_bgr(o["panel"], INK), hex_bgr(o["text"], WHITE)
        self.muted = mix(self.ink, self.bg, 0.4)
        self.accent = hex_bgr(o["accent"], (255, 216, 79))
        self.colors = [hex_bgr(c, WHITE) for c in o["colors"]]
        self.words = [self._readable(c) for c in self.colors]  # the same, to write with
        self.heads = self._readable(self.accent) if self.theme == "esport" else self.muted
        self.trail_color = hex_bgr(o["ball_color"])

    def _readable(self, color):
        """A colour to write with on a panel: pulled towards the text's until it stands out."""
        for t in (0.0, 0.25, 0.45, 0.65, 0.85):
            if contrast(mix(color, self.ink, t), self.bg) >= 3.0:
                return mix(color, self.ink, t)
        return self.ink

    def dot(self, v: float) -> int:
        """Pixels of what is drawn on the picture itself: the ball, the bounces, the margins."""
        return max(1, int(round(v * self.u)))

    def px(self, v: float) -> int:
        """Pixels of a panel or of a text: they follow the size chosen."""
        return max(1, int(round(v * self.u * self.scale)))

    def at(self, frame: int, pts) -> np.ndarray:
        return self.shake.to_frame(frame, pts) * self.k

    def number(self, v: float, digits: int = 1) -> str:
        t = f"{v:.{digits}f}"
        return t.replace(".", ",") if self.lang == "fr" else t

    def fit(self, text: str, size: int, room: float, weight: str = "bold") -> int:
        """The size to write `text` at so that it holds in `room` pixels: `size` or less."""
        w = self.text.size(text, size, weight)[0]
        return size if w <= room else max(6, int(size * room / w))

    def panel(self, img, x: int, y: int, w: int, h: int, a: float = 1.0, mark=None) -> None:
        """The background of a panel in the theme chosen; `a`: how much of it is there (a panel that fades); `mark`:
        the colour of its lines, the accent unless given."""
        line, mark = self.px(3), mark or self.accent
        if self.theme == "minimal":
            blend_rect(img, x, y, w, h, self.bg, 0.7 * self.alpha * a)
            blend_rect(img, x, y + h - line, w, line, mark, a)
            return
        if self.theme == "broadcast":
            r = self.px(10)
            blend_round_rect(img, x, y, w, h, r, self.bg, self.alpha * a)
            blend_rect(img, x + r, y, w - 2 * r, line, mark, a)
            return
        blend_rect(img, x, y, w, h, self.bg, self.alpha * a)
        n = min(self.px(16), w // 3, h // 3)
        for left in (x, x + w - n):
            for top in (y, y + h - line):
                blend_rect(img, left, top, n, line, mark, a)
        for left in (x, x + w - line):
            for top in (y + line, y + h - n):
                blend_rect(img, left, top, line, n - line, mark, a)

    # ----------------------------------------------------------- where
    def _layout(self) -> None:
        """The panels of the corners, piled up from the edge when several are asked in the same one, then the strip."""
        o, edge, gap = self.o, self.dot(28), self.dot(14)
        self.cells = [k for k in ("rally_no", "strokes", "seconds", "fastest") if o["strip"] and o[k]]
        self.club = self._club_block()
        self.name_size = min(self.fit(n, self.px(30), 0.35 * self.W, "semi") for n in self.m["names"])
        self.name_w = max(self.text.size(n, self.name_size, "semi")[0] for n in self.m["names"]) + self.px(58)
        self.map_w = self.px(150)
        self.map_h = int(self.map_w * LENGTH / WIDTH)
        blocks = []
        if self.club:
            blocks.append(("club", o["logo_pos"], self.club["w"], self.club["h"]))
        if o["scoreboard"]:
            scores = [self.m["score"], *(p["score_after"] for p in self.points)]
            blocks.append(("score", o["corner"], self._score_w(scores[-1], scores), 2 * self.px(50) + self.px(8)))
        if o["landings"]:
            m = self.px(14)
            blocks.append(("landings", o["landings_pos"], self.map_w + 2 * m, self.map_h + 2 * m + self.px(24)))
        self.place: dict[str, tuple[int, int]] = {}
        self.taken: list[tuple[int, int, int, int]] = []
        used = dict.fromkeys(CORNERS, edge)
        for name, corner, w, h in blocks:
            corner = corner if corner in CORNERS else "TL"
            x = edge if corner[1] == "L" else self.W - w - edge
            y = used[corner] if corner[0] == "T" else self.H - used[corner] - h
            used[corner] += h + gap
            self.place[name] = (x, y)
            self.taken.append((x, y, w, h))
        self.strip_w, self.strip_h = self.px(150) * len(self.cells), self.px(78)
        if self.cells:
            top = o["strip_pos"] != "bottom"
            self.place["strip"] = self._middle(self.strip_w, self.strip_h, top, edge)
            self.taken.append((*self.place["strip"], self.strip_w, self.strip_h))

    def _middle(self, w: int, h: int, top: bool, edge: int) -> tuple[int, int]:
        """The middle of the top or of the bottom of the picture, further in when a panel stands there already."""
        x, gap = (self.W - w) // 2, self.dot(14)
        y = edge if top else self.H - edge - h
        for bx, by, bw, bh in sorted(self.taken, key=lambda b: b[1] if top else -b[1] - b[3]):
            if x < bx + bw + gap and x + w > bx - gap and y < by + bh + gap and y + h > by - gap:
                y = by + bh + gap if top else by - gap - h
        return x, y

    # ------------------------------------------------------------- club
    def _club_block(self) -> dict | None:
        """The club's logo (BGR, how much of each pixel) and name, at their size; None when neither is given."""
        o, pad = self.o, self.px(12)
        name, path = str(o["club_name"] or "").strip(), logo_path(str(o["logo"] or ""))
        if not name and path is None:
            return None
        size = self.fit(name, self.px(26), 0.3 * self.W) if name else 0
        block = {"name": name, "size": size, "logo": None, "h": self.px(52)}
        w = self.text.size(name, size)[0] + pad if name else 0
        if path is not None:
            from PIL import Image

            im = Image.open(path).convert("RGBA")
            k = min(self.px(72) / im.height, self.px(240) / im.width)
            im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
            rgba = np.asarray(im, np.float32)
            block["logo"] = (rgba[..., 2::-1].copy(), rgba[..., 3:] / 255.0)
            block["h"] = im.height + 2 * pad
            w += im.width + pad
        block["w"] = w + pad
        return block

    def _club(self, img: np.ndarray) -> None:
        (x, y), b, pad = self.place["club"], self.club, self.px(12)
        self.panel(img, x, y, b["w"], b["h"])
        x += pad
        if b["logo"] is not None:
            picture, a = b["logo"]
            h, w = a.shape[:2]
            part = img[y + pad : y + pad + h, x : x + w]
            a, picture = a[: part.shape[0], : part.shape[1]], picture[: part.shape[0], : part.shape[1]]
            part[:] = (part * (1 - a) + picture * a).astype(np.uint8)
            x += w + pad
        if b["name"]:
            self.text.draw(img, b["name"], x, y + b["h"] // 2, b["size"], self.ink, "bold", "lm")

    # ------------------------------------------------------------ score
    def _history(self, sc: dict) -> list:
        return sc.get("history", []) if self.o["games"] else []

    def _score_w(self, sc: dict, among: list | None = None) -> int:
        """The scoreboard's width at this score, or the widest `among` several."""
        return self.name_w + max(len(self._history(x)) for x in among or [sc]) * self.px(40) + self.px(64)

    def _scoreboard(self, img: np.ndarray, t: float, p: dict | None) -> None:
        if p is None:
            sc = self.points[0]["score_before"] if self.points else self.m["score"]
        else:
            sc = p["score_before"] if t <= p["t1"] + 0.6 else p["score_after"]
        names, history = self.m["names"], self._history(sc)
        size, row, pad, col = self.px(30), self.px(50), self.px(14), self.px(40)
        w, h = self._score_w(sc), 2 * row + self.px(8)
        x0, y0 = self.place["score"]
        if self.o["corner"][1] == "R":  # it grows with the games: its right side stays where it is
            x0 = self.W - w - self.dot(28)
        self.panel(img, x0, y0, w, h)
        for side in (0, 1):
            y = y0 + self.px(4) + side * row + row // 2
            color = self.colors[side]
            blend_rect(img, x0, y - row // 2 + self.px(7), self.px(5), row - self.px(14), color, 1.0)
            if self.o["server"] and sc.get("server") == side and not sc.get("done"):
                cv2.circle(img, (x0 + self.px(26), y), self.px(6), color, -1, cv2.LINE_AA)
            self.text.draw(img, names[side], x0 + self.px(44), y, self.name_size, self.ink, "semi", "lm")
            x = x0 + self.name_w
            for g in history:
                won = g[side] > g[1 - side]
                self.text.draw(
                    img, str(g[side]), x + col // 2, y, size, self.ink if won else self.muted, "regular", "mm"
                )
                x += col
            if not sc.get("done"):
                self.text.draw(
                    img, str(sc["points"][side]), x0 + w - pad - self.px(18), y, self.px(36), self.words[side],
                    "bold", "mm",
                )  # fmt: skip

    # ------------------------------------------------------------ rally
    def _strip(self, img: np.ndarray, t: float, p: dict) -> None:
        """Rally number, strokes, seconds, fastest ball: counting while the rally is played."""
        hits = [h for h in p["hits"] if h["t"] <= t]
        speeds = [h["speed_kmh"] for h in hits if h.get("speed_kmh")]
        said = {
            "rally_no": (tr("rally", self.lang), str(p["id"] + 1)),
            "strokes": (tr("shots", self.lang), str(hits[-1]["n"] if hits else 0)),
            "seconds": (tr("time", self.lang), self.number(max(0.0, min(t, p["t1"]) - p["t0"])) + " s"),
            "fastest": (tr("top_speed", self.lang), f"{round(max(speeds))} km/h" if speeds else "–"),
        }
        x0, y0 = self.place["strip"]
        self.panel(img, x0, y0, self.strip_w, self.strip_h)
        cw = self.px(150)
        for i, key in enumerate(self.cells):
            name, value = said[key]
            x = x0 + i * cw + cw // 2
            self.text.draw(img, name.upper(), x, y0 + self.px(20), self.px(17), self.heads, "semi", "mm")
            self.text.draw(img, value, x, y0 + self.px(51), self.px(32), self.ink, "bold", "mm")

    def _landings(self, img: np.ndarray, t: float, p: dict) -> None:
        """A small table seen from above, end 0 at the bottom: the rally's bounces, in their hitters' colours."""
        w, h, m = self.map_w, self.map_h, self.px(14)
        x0, y0 = self.place["landings"]
        self.panel(img, x0, y0, w + 2 * m, h + 2 * m + self.px(24))
        x0, y0 = x0 + m, y0 + m + self.px(24)
        self.text.draw(
            img, tr("landings", self.lang).upper(), x0 + w // 2, y0 - self.px(14), self.px(17), self.heads, "semi", "mm"
        )
        blend_rect(img, x0, y0, w, h, (92, 58, 22), 0.9)
        line = self.px(2)
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), LINE, line, cv2.LINE_AA)
        cv2.line(img, (x0 + w // 2, y0), (x0 + w // 2, y0 + h), CENTRE, 1, cv2.LINE_AA)
        cv2.line(img, (x0 - self.px(6), y0 + h // 2), (x0 + w + self.px(6), y0 + h // 2), LINE, line, cv2.LINE_AA)
        shown = [x for x in p["hits"] if x.get("landing") and x["landing"]["t"] <= t]
        for i, hit in enumerate(shown):
            ld = hit["landing"]
            q = (int(x0 + ld["x"] / WIDTH * w), int(y0 + h - ld["y"] / LENGTH * h))
            new = i == len(shown) - 1
            cv2.circle(img, q, self.px(8 if new else 5), self.colors[hit["side"]], -1, cv2.LINE_AA)
            if new:
                cv2.circle(img, q, self.px(8), LINE, self.px(2), cv2.LINE_AA)

    def _ending(self, img: np.ndarray, t: float, p: dict) -> None:
        a = min(1.0, (t - p["t1"] - 0.35) / 0.2, (p["t1"] + END_S - t) / 0.3)
        if a <= 0:
            return
        side = p["winner"]
        head = tr("point", self.lang, name=self.m["names"][side])
        bits = [tr(p["how"], self.lang)] if p.get("how") and self.o["how"] else []
        if self.o["length"]:
            bits.append(tr("strokes" if p["strokes"] != 1 else "one_stroke", self.lang, n=p["strokes"]))
            bits.append(self.number(p["t1"] - p["t0"]) + " s")
        tail = "  ·  ".join(bits)
        room = self.W - 2 * self.dot(28) - self.px(72)
        s1, s2 = self.fit(head, self.px(44), room), self.fit(tail, self.px(26), room, "semi")
        w = max(self.text.size(head, s1)[0], self.text.size(tail, s2, "semi")[0] if tail else 0) + self.px(72)
        h = self.px(116 if tail else 80)
        x0, y0 = self._middle(w, h, False, self.dot(56))
        self.panel(img, x0, y0, w, h, a, self.colors[side])
        self.text.draw(img, head, self.W // 2, y0 + self.px(40), s1, self.words[side], "bold", "mm", a)
        if tail:
            self.text.draw(img, tail, self.W // 2, y0 + self.px(83), s2, self.ink, "semi", "mm", a)

    # ------------------------------------------------------------- ball
    def _hitter(self, p: dict | None, t: float) -> dict | None:
        last = None
        for h in p["hits"] if p else ():
            if h["t"] <= t:
                last = h
        return last

    def _follow(self, f: int) -> None:
        """Where the ball was last seen, for what is written beside it."""
        if f < len(self.ball) and self.seen[f]:
            q = self.at(f, self.ball[f][None])[0]
            if np.isfinite(q).all():
                self.last_ball = q

    def _trail(self, img: np.ndarray, f: int, color) -> None:
        """A line where the ball was seen, dots where it was hidden and its place is worked out."""
        n = max(3, int(TRAIL_S * self.fps))
        a = max(0, f - n)
        if f >= len(self.ball):
            return
        pts = self.at(f, self.ball[a : f + 1])
        prev = None
        for j, (q, ok, guessed) in enumerate(zip(pts, self.seen[a : f + 1], self.guessed[a : f + 1])):
            u = 1.0 - (f - a - j) / n
            shade = tuple(int(c * u + 0.55 * c * (1 - u)) for c in color)
            if guessed and np.isfinite(q).all():
                cv2.circle(img, _pt(q), self.dot(1 + 4 * u), shade, -1, cv2.LINE_AA)
                prev = None
                continue
            if not ok or not np.isfinite(q).all():
                if j and prev is not None and j - prev[1] > 3:
                    prev = None
                continue
            if prev is not None and np.hypot(*(q - prev[0])) < 0.22 * self.W:
                cv2.line(img, _pt(prev[0]), _pt(q), shade, self.dot(5.5 * u), cv2.LINE_AA)
            prev = (q, j)
        if self.seen[f] and np.isfinite(pts[-1]).all():
            cv2.circle(img, _pt(pts[-1]), self.dot(9), LINE, self.dot(2), cv2.LINE_AA)

    def _label(self, h: dict) -> str:
        """What is written beside the ball after this stroke: its name, its speed, its spin."""
        o, bits = self.o, []
        kind = h.get("kind") if o["kind"] and h.get("kind") != "stroke" else None
        if kind:
            bits.append(tr(kind, self.lang))
        if o["speed"] and h.get("speed_kmh"):
            bits.append(f"{round(h['speed_kmh'])} km/h")
        if o["spin"] and h.get("spin") and NAMED.get(kind) != h["spin"]:
            bits.append(tr("spin_" + h["spin"], self.lang))
        return " · ".join(bits)

    def _shot(self, img: np.ndarray, t: float, h: dict) -> None:
        text = self._label(h)
        if not text or t - h["t"] > SPEED_S or self.last_ball is None:
            return
        size = self.px(25)
        w, th = self.text.size(text, size)
        x, y = self.last_ball + np.array([self.dot(26), -self.dot(40)])
        if x + w + self.px(24) > self.W:
            x = self.last_ball[0] - w - self.px(24) - self.dot(26)
        x, y = int(x), int(max(y, self.px(20)))
        a = min(1.0, (SPEED_S - (t - h["t"])) / 0.2)
        round_ = self.px(8) if self.theme == "broadcast" else 0
        blend_round_rect(
            img, x, y - th // 2 - self.px(4), w + self.px(24), th + self.px(6), round_, self.bg, self.alpha * a
        )
        blend_rect(img, x + self.px(5), y - self.px(9), self.px(3), self.px(18), self.colors[h["side"]], a)
        self.text.draw(img, text, x + self.px(14), y, size, self.ink, "bold", "lm", a)

    def _rings(self, img: np.ndarray, f: int, t: float, p: dict) -> None:
        a = np.linspace(0, 2 * np.pi, 33)
        for h in p["hits"]:
            ld = h.get("landing")
            if not ld or not 0 <= t - ld["t"] <= RING_S:
                continue
            u = (t - ld["t"]) / RING_S
            for r, keep in ((0.045, 1.0), (0.05 + 0.13 * u**0.5, 1.0 - u)):  # the spot, and a wave that spreads
                ring = np.c_[ld["x"] + r * np.cos(a), ld["y"] + r * np.sin(a)]
                q = self.at(f, self.table.to_image(ring))
                if keep <= 0.05 or not np.isfinite(q).all():
                    continue
                x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int) - 4, 0)
                x1, y1 = np.ceil(q.max(axis=0)).astype(int) + 5
                part = img[y0:y1, x0:x1]
                if not part.size:
                    continue
                over, line = part.copy(), [np.round((q - [x0, y0]) * 8).astype(np.int32)]
                if r == 0.045:
                    keep = 1.0 if u < 0.6 else (1.0 - u) / 0.4
                    cv2.fillPoly(over, line, self.colors[h["side"]], cv2.LINE_AA, 3)
                else:
                    cv2.polylines(over, line, True, self.colors[h["side"]], self.dot(3), cv2.LINE_AA, 3)
                part[:] = cv2.addWeighted(over, keep, part, 1.0 - keep, 0.0)

    # ------------------------------------------------------------- draw
    def draw(self, img: np.ndarray, frame: int) -> np.ndarray:
        o, t = self.o, frame / self.fps
        k = int(np.searchsorted(self.starts, t + 0.25, side="right")) - 1
        p = self.points[k] if k >= 0 else None
        live = p is not None and t <= p["t1"] + AFTER_S
        if live and self.shake.ok(frame):  # not a replay nor a close-up between two points
            if o["bounces"]:
                self._rings(img, frame, t, p)
            h = self._hitter(p, t)
            self._follow(frame)
            if o["trail"]:
                self._trail(img, frame, self.trail_color or (self.colors[h["side"]] if h else WHITE))
            if o["shots"] and h:
                self._shot(img, t, h)
        if live and self.cells:
            self._strip(img, t, p)
        if live and o["landings"]:
            self._landings(img, t, p)
        if o["ending"] and p is not None and p["t1"] + 0.35 < t < p["t1"] + END_S:
            self._ending(img, t, p)
        if o["scoreboard"]:
            self._scoreboard(img, t, p)
        if self.club:
            self._club(img)
        return img


def _pt(q) -> tuple[int, int]:
    return int(round(float(q[0]))), int(round(float(q[1])))


def _tracks(folder: Path) -> dict:
    with np.load(folder / "tracks.npz") as z:
        return {k: z[k] for k in ("ball_xy", "ball_seen", "ball_guessed", "to_cur", "size") if k in z}


def render(video: Path, folder: Path, match: dict, hud: dict | None, out: Path, progress=None) -> None:
    from nitobad.cancel import checkpoint
    from nitobad.video import Capture, VideoWriter, iter_frames, prefetch

    from .cores import every_core

    cap = Capture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(match["video"]["fps"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    drawer = Hud(match, _tracks(folder), hud, W, H, fps)
    cap.release()
    tmp = out.with_suffix(".part.mp4")
    writer = VideoWriter(tmp, W, H, fps, audio_from=video)
    try:
        # the next frames are decoded while this one is drawn and written
        with every_core(), closing(prefetch(iter_frames(video))) as frames:
            for n, frame in enumerate(frames, 1):
                writer.write(drawer.draw(frame, n - 1))
                if n % 60 == 0:
                    checkpoint()
                    if progress:
                        progress("render", min(0.999, n / total))
    except BaseException:
        writer.abort()
        tmp.unlink(missing_ok=True)
        raise
    writer.close()
    tmp.replace(out)
    if progress:
        progress("render", 1.0)


def preview(video: Path, folder: Path, match: dict, hud: dict | None, t: float) -> bytes:
    """One JPEG of the video at `t` with the drawings these options would give."""
    from nitobad.video import read_frame

    frame = read_frame(video, t)
    H, W = frame.shape[:2]
    fps = float(match["video"]["fps"])
    drawer = Hud(match, _tracks(folder), hud, W, H, fps)
    f = int(round(t * fps))
    if 0 <= f < len(drawer.seen) and not drawer.seen[f]:
        near = np.flatnonzero(drawer.seen[max(0, f - 6) : f + 1])
        if len(near):
            drawer.last_ball = drawer.at(f, drawer.ball[max(0, f - 6) + near[-1]][None])[0]
    ok, buf = cv2.imencode(".jpg", drawer.draw(frame, f), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
