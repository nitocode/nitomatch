"""The match's video with the analysis drawn over it.

    the scoreboard            each player in their colour, the games, the points, who serves
    the rally strip           rally number, strokes, seconds and fastest ball so far, counting as it is played
    the ball                  a thin trail in the colour of the player who hit it last, its speed beside it
    the bounces               a ring lying on the table where the ball landed
    the landings              a small table that fills with the rally's bounces
    the end of a point        who won it, how, in how many strokes

Everything read is placed in the picture the corners were clicked on; a camera that turns shows it elsewhere, frame
after frame (`steady.Shake`).

Options (job settings `hud`, every one optional): see DEFAULTS.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from nitobad.hud import TextRenderer, blend_rect, blend_round_rect, hex_bgr

from .i18n import tr
from .steady import Shake
from .table import LENGTH, NET_Y, WIDTH, Table

DEFAULTS = {
    "lang": "fr",
    "colors": ["#4fd8ff", "#ffb547"],  # player A, player B
    "scoreboard": True,
    "corner": "TL",
    "trail": True,
    "bounces": True,
    "shots": True,  # the speed beside the ball
    "summary": True,  # the rally strip, the landings, the end of the point
}
TRAIL_S = 0.32
SPEED_S = 0.75
RING_S = 1.1
END_S = 2.6  # the end of a point is told this long
AFTER_S = 1.2  # the strip stays this long after the last stroke
INK = (34, 24, 14)  # the interface's dark blue, in BGR
WHITE, GREY = (244, 238, 232), (183, 163, 142)


def options(hud: dict | None) -> dict:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (hud or {}).items() if k in DEFAULTS and v is not None})
    return o


class Hud:
    def __init__(self, match: dict, tracks: dict, opts: dict | None, width: int, height: int, fps: float):
        self.m, self.o = match, options(opts)
        self.W, self.H, self.fps = width, height, fps
        self.u = min(height, width * 9 / 16) / 1080.0
        self.text = TextRenderer()
        self.colors = [hex_bgr(c, WHITE) for c in self.o["colors"]]
        self.lang = self.o["lang"]
        size = np.asarray(tracks["size"], float)
        self.k = np.array([width, height]) / size  # from the picture of the analysis to this one
        self.shake = Shake(tracks["to_cur"] if len(tracks["to_cur"]) else None)
        self.table = Table(np.asarray(match["table"]["corners"], float) * size)
        self.ball, self.seen = tracks["ball_xy"], tracks["ball_seen"]
        self.points = match["points"]
        self.starts = np.array([p["t0"] for p in self.points])
        self.last_ball: np.ndarray | None = None
        self.net = self.table.to_image([[0, NET_Y], [WIDTH, NET_Y]])

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.u)))

    def at(self, frame: int, pts) -> np.ndarray:
        return self.shake.to_frame(frame, pts) * self.k

    def number(self, v: float, digits: int = 1) -> str:
        t = f"{v:.{digits}f}"
        return t.replace(".", ",") if self.lang == "fr" else t

    def panel(self, img, x: int, y: int, w: int, h: int, alpha: float = 0.82) -> None:
        blend_round_rect(img, x, y, w, h, self.px(10), INK, alpha)

    # ------------------------------------------------------------ score
    def _scoreboard(self, img: np.ndarray, t: float, p: dict | None) -> None:
        if p is None:
            sc = self.points[0]["score_before"] if self.points else self.m["score"]
        else:
            sc = p["score_before"] if t <= p["t1"] + 0.6 else p["score_after"]
        names = self.m["names"]
        size, row, pad = self.px(30), self.px(50), self.px(14)
        name_w = max(self.text.size(n, size, "semi")[0] for n in names) + self.px(58)
        history = sc.get("history", [])
        col = self.px(40)
        w = name_w + len(history) * col + self.px(64)
        h = 2 * row + self.px(8)
        c = self.o["corner"]
        x0 = self.px(28) if c[1] == "L" else self.W - w - self.px(28)
        y0 = self.px(28) if c[0] == "T" else self.H - h - self.px(28)
        self.panel(img, x0, y0, w, h)
        for side in (0, 1):
            y = y0 + self.px(4) + side * row + row // 2
            color = self.colors[side]
            blend_rect(img, x0, y - row // 2 + self.px(7), self.px(5), row - self.px(14), color, 1.0)
            if sc.get("server") == side and not sc.get("done"):
                cv2.circle(img, (x0 + self.px(26), y), self.px(6), color, -1, cv2.LINE_AA)
            self.text.draw(img, names[side], x0 + self.px(44), y, size, WHITE, "semi", "lm")
            x = x0 + name_w
            for g in history:
                self.text.draw(
                    img, str(g[side]), x + col // 2, y, size, WHITE if g[side] > g[1 - side] else GREY, "regular", "mm"
                )
                x += col
            if not sc.get("done"):
                self.text.draw(
                    img, str(sc["points"][side]), x0 + w - pad - self.px(18), y, self.px(36), color, "bold", "mm"
                )

    # ------------------------------------------------------------ rally
    def _strip(self, img: np.ndarray, t: float, p: dict) -> None:
        """Rally number, strokes, seconds, fastest ball: counting while the rally is played."""
        hits = [h for h in p["hits"] if h["t"] <= t]
        speeds = [h["speed_kmh"] for h in hits if h.get("speed_kmh")]
        cells = [
            (tr("rally", self.lang), str(p["id"] + 1)),
            (tr("shots", self.lang), str(hits[-1]["n"] if hits else 0)),
            (tr("time", self.lang), self.number(max(0.0, min(t, p["t1"]) - p["t0"])) + " s"),
            (tr("top_speed", self.lang), f"{round(max(speeds))} km/h" if speeds else "–"),
        ]
        cw, h = self.px(150), self.px(78)
        w = cw * len(cells)
        x0, y0 = (self.W - w) // 2, self.px(28)
        c = self.o["corner"]
        if self.o["scoreboard"] and self.W < self.px(1500):  # a narrow picture: under the scoreboard
            y0 = self.px(150) if c[0] == "T" else y0
        self.panel(img, x0, y0, w, h, 0.88)
        for i, (name, value) in enumerate(cells):
            x = x0 + i * cw + cw // 2
            self.text.draw(img, name.upper(), x, y0 + self.px(20), self.px(17), GREY, "semi", "mm")
            self.text.draw(img, value, x, y0 + self.px(51), self.px(32), WHITE, "bold", "mm")

    def _landings(self, img: np.ndarray, t: float, p: dict) -> None:
        """A small table seen from above, end 0 at the bottom: the rally's bounces, in their hitters' colours."""
        w = self.px(150)
        h = int(w * LENGTH / WIDTH)
        m = self.px(14)
        x0, y0 = self.W - w - self.px(28) - m, self.H - h - self.px(28) - m
        self.panel(img, x0 - m, y0 - m - self.px(24), w + 2 * m, h + 2 * m + self.px(24), 0.72)
        self.text.draw(
            img, tr("landings", self.lang).upper(), x0 + w // 2, y0 - self.px(14), self.px(17), GREY, "semi", "mm"
        )
        blend_rect(img, x0, y0, w, h, (92, 58, 22), 0.9)
        line = max(1, self.px(2))
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), WHITE, line, cv2.LINE_AA)
        cv2.line(img, (x0 + w // 2, y0), (x0 + w // 2, y0 + h), GREY, 1, cv2.LINE_AA)
        cv2.line(img, (x0 - self.px(6), y0 + h // 2), (x0 + w + self.px(6), y0 + h // 2), WHITE, line, cv2.LINE_AA)
        shown = [x for x in p["hits"] if x.get("landing") and x["landing"]["t"] <= t]
        for i, hit in enumerate(shown):
            ld = hit["landing"]
            q = (int(x0 + ld["x"] / WIDTH * w), int(y0 + h - ld["y"] / LENGTH * h))
            new = i == len(shown) - 1
            cv2.circle(img, q, self.px(8 if new else 5), self.colors[hit["side"]], -1, cv2.LINE_AA)
            if new:
                cv2.circle(img, q, self.px(8), WHITE, max(1, self.px(2)), cv2.LINE_AA)

    def _ending(self, img: np.ndarray, t: float, p: dict) -> None:
        a = min(1.0, (t - p["t1"] - 0.35) / 0.2, (p["t1"] + END_S - t) / 0.3)
        if a <= 0:
            return
        side = p["winner"]
        head = tr("point", self.lang, name=self.m["names"][side])
        bits = [tr(p["how"], self.lang)] if p.get("how") else []
        bits.append(tr("strokes" if p["strokes"] != 1 else "one_stroke", self.lang, n=p["strokes"]))
        bits.append(self.number(p["t1"] - p["t0"]) + " s")
        tail = "  ·  ".join(bits)
        s1, s2 = self.px(44), self.px(26)
        w = max(self.text.size(head, s1)[0], self.text.size(tail, s2, "semi")[0]) + self.px(72)
        h = self.px(116)
        x0, y0 = (self.W - w) // 2, self.H - h - self.px(56)
        self.panel(img, x0, y0, w, h, 0.85 * a)
        blend_rect(img, x0 + self.px(20), y0 + h - self.px(6), w - self.px(40), self.px(4), self.colors[side], a)
        self.text.draw(img, head, self.W // 2, y0 + self.px(40), s1, self.colors[side], "bold", "mm", a)
        self.text.draw(img, tail, self.W // 2, y0 + self.px(83), s2, WHITE, "semi", "mm", a)

    # ------------------------------------------------------------- ball
    def _hitter(self, p: dict | None, t: float) -> dict | None:
        last = None
        for h in p["hits"] if p else ():
            if h["t"] <= t:
                last = h
        return last

    def _trail(self, img: np.ndarray, f: int, color) -> None:
        n = max(3, int(TRAIL_S * self.fps))
        a = max(0, f - n)
        if f >= len(self.ball):
            return
        pts = self.at(f, self.ball[a : f + 1])
        prev = None
        for j, (q, ok) in enumerate(zip(pts, self.seen[a : f + 1])):
            if not ok or not np.isfinite(q).all():
                if j and prev is not None and j - prev[1] > 3:
                    prev = None
                continue
            u = 1.0 - (f - a - j) / n
            if prev is not None and np.hypot(*(q - prev[0])) < 0.22 * self.W:
                shade = tuple(int(c * u + 0.55 * c * (1 - u)) for c in color)
                cv2.line(img, _pt(prev[0]), _pt(q), shade, max(1, self.px(5.5 * u)), cv2.LINE_AA)
            prev = (q, j)
        if self.seen[f] and np.isfinite(pts[-1]).all():
            self.last_ball = pts[-1]
            cv2.circle(img, _pt(pts[-1]), self.px(9), WHITE, max(1, self.px(2)), cv2.LINE_AA)

    def _speed(self, img: np.ndarray, t: float, h: dict) -> None:
        if not h.get("speed_kmh") or t - h["t"] > SPEED_S or self.last_ball is None:
            return
        text = f"{round(h['speed_kmh'])} km/h"
        if h.get("spin"):
            text += f" · {tr('spin_' + h['spin'], self.lang)}"
        size = self.px(25)
        w, th = self.text.size(text, size)
        x, y = self.last_ball + np.array([self.px(26), -self.px(40)])
        if x + w + self.px(24) > self.W:
            x = self.last_ball[0] - w - self.px(50)
        x, y = int(x), int(max(y, self.px(20)))
        a = min(1.0, (SPEED_S - (t - h["t"])) / 0.2)
        blend_round_rect(img, x, y - th // 2 - self.px(4), w + self.px(24), th + self.px(6), self.px(8), INK, 0.78 * a)
        blend_rect(img, x + self.px(5), y - self.px(9), self.px(3), self.px(18), self.colors[h["side"]], a)
        self.text.draw(img, text, x + self.px(14), y, size, WHITE, "bold", "lm", a)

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
                    cv2.polylines(over, line, True, self.colors[h["side"]], max(1, self.px(3)), cv2.LINE_AA, 3)
                part[:] = cv2.addWeighted(over, keep, part, 1.0 - keep, 0.0)

    # ------------------------------------------------------------- draw
    def draw(self, img: np.ndarray, frame: int) -> np.ndarray:
        t = frame / self.fps
        k = int(np.searchsorted(self.starts, t + 0.25, side="right")) - 1
        p = self.points[k] if k >= 0 else None
        live = p is not None and t <= p["t1"] + AFTER_S
        if self.shake.ok(frame):  # not a replay nor a close-up between two points
            if live and self.o["bounces"]:
                self._rings(img, frame, t, p)
            if live:
                h = self._hitter(p, t)
                if self.o["trail"]:
                    self._trail(img, frame, self.colors[h["side"]] if h else WHITE)
                if self.o["shots"] and h:
                    self._speed(img, t, h)
        if self.o["summary"] and p is not None:
            if live:
                self._strip(img, t, p)
                self._landings(img, t, p)
            if p["t1"] + 0.35 < t < p["t1"] + END_S:
                self._ending(img, t, p)
        if self.o["scoreboard"]:
            self._scoreboard(img, t, p)
        return img


def _pt(q) -> tuple[int, int]:
    return int(round(float(q[0]))), int(round(float(q[1])))


def _tracks(folder: Path) -> dict:
    with np.load(folder / "tracks.npz") as z:
        return {k: z[k] for k in ("ball_xy", "ball_seen", "to_cur", "size")}


def render(video: Path, folder: Path, match: dict, hud: dict | None, out: Path, progress=None) -> None:
    from nitobad.cancel import checkpoint
    from nitobad.video import VideoWriter

    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(match["video"]["fps"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    drawer = Hud(match, _tracks(folder), hud, W, H, fps)
    tmp = out.with_suffix(".part.mp4")
    writer = VideoWriter(tmp, W, H, fps, audio_from=video)
    try:
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(drawer.draw(frame, n))
            n += 1
            if n % 60 == 0:
                checkpoint()
                if progress:
                    progress("render", min(0.999, n / total))
    except BaseException:
        writer.abort()
        cap.release()
        tmp.unlink(missing_ok=True)
        raise
    cap.release()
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
