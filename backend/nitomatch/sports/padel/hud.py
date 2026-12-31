"""The padel video with the analysis drawn over it: table tennis's overlay (its panels, its options, its way of placing
them), told what a padel match is.

    the scoreboard            each pair in its colour, the sets played, the games, the points, who serves
    the rally strip           point number, strokes, seconds and fastest ball so far
    the ball                  its trail, in the colour of the pair that hit it last
    the bounces               a ring lying on the floor where the ball landed
    the strokes               their name and speed over the player who hit
    the landings              a small court that fills with the rally's bounces
    the end of a point        who won it, how, in how many strokes
    the club                  its name and its logo
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from nitobad.hud import TextRenderer, blend_rect, blend_round_rect

from ..table_tennis import hud as base
from .court import LENGTH, NET_Y, SERVICE_FROM_NET, WIDTH, Court
from .i18n import tr
from .steady import Shake

DEFAULTS = {
    **base.DEFAULTS,
    "accent": "#c8f03c",
    "colors": ["#c8f03c", "#4fd8ff"],  # pair A, pair B
    "corner": "TR",
    "logo_pos": "TL",
    "kind": True,
    "spin": False,  # not read in padel
}
SHOT_S = 1.2
RING_S = 1.5
TOLD = ("winner", "ace", "double_fault", "error", "net", "out")


def options(hud: dict | None) -> dict:
    return {**DEFAULTS, **{k: v for k, v in (hud or {}).items() if k in DEFAULTS and v is not None}}


def _how(p: dict, lang: str) -> str | None:
    how = p.get("outcome") if p.get("how") == "error" and p.get("outcome") in ("net", "out") else p.get("how")
    return tr("how_" + how, lang) if how in TOLD else None


def _points(match: dict, lang: str) -> list[dict]:
    """The points as table tennis's overlay reads them. Of a point served twice, the strokes of the second serve."""
    out = []
    for p in match["points"]:
        hits = []
        for h in p["rallies"][-1]["hits"] if p["rallies"] else ():
            fl = h.get("flight") or {}
            fl = fl if fl.get("ok") else {}
            landing = None
            if fl.get("bounce") and fl.get("bounce_t") is not None and fl.get("bounce_seen"):
                x, y = fl["bounce"]
                if 0 <= x <= WIDTH and 0 <= y <= LENGTH:
                    landing = {"x": x, "y": y, "t": fl["bounce_t"]}
            hits.append(
                {
                    "n": len(hits) + 1,
                    "t": h["t"],
                    "side": h["side"],
                    "slot": h["slot"],
                    "kind": h.get("variant") or h.get("kind"),
                    "speed_kmh": fl.get("speed_kmh"),
                    "landing": landing,
                }
            )
        said = {k: p[k] for k in ("t0", "t1", "winner", "score_before", "score_after")}
        out.append({**said, "id": len(out), "how": _how(p, lang), "strokes": len(hits), "hits": hits})
    return out


class Hud(base.Hud):
    def __init__(
        self,
        match: dict,
        tracks: dict,
        opts: dict | None,
        width: int,
        height: int,
        fps: float,
        shake: Shake | None = None,
    ):
        self.o = options(opts)
        self.lang = self.o["lang"]
        self.W, self.H = width, height
        self.step = int(match["video"]["step"])
        self.video_fps, self.fps = fps, fps / self.step  # what is read has one row every `step` pictures
        self.u = min(height, width * 9 / 16) / 1080.0
        self.text = TextRenderer()
        self._style()
        self.k = np.ones(2)
        self.shake = shake or Shake()
        self.court = Court(np.asarray(match["court"]["corners"], float))
        self.ball, self.seen, self.bbox = tracks["ball_xy"], tracks["ball_seen"], tracks["bbox"]
        self.guessed = np.zeros(len(self.seen), bool)
        self.points = _points(match, self.lang)
        self.m = {"names": match["names"], "score": match["score"], "points": self.points}
        self.starts = np.array([p["t0"] for p in self.points])
        self.last_ball = None
        self._layout()

    # ------------------------------------------------------------ score
    def _score_w(self, sc: dict, among: list | None = None) -> int:
        return super()._score_w(sc, among) + self.px(44)  # the games of the set being played

    def _scoreboard(self, img: np.ndarray, t: float, p: dict | None) -> None:
        if p is None:
            sc = self.points[0]["score_before"] if self.points else self.m["score"]
        else:
            sc = p["score_before"] if t <= p["t1"] + 1.0 else p["score_after"]
        history = self._history(sc)
        size, row, col = self.px(30), self.px(50), self.px(40)
        w, h = self._score_w(sc), 2 * row + self.px(8)
        x0, y0 = self.place["score"]
        if self.o["corner"][1] == "R":  # it grows with the sets: its right side stays where it is
            x0 = self.W - w - self.dot(28)
        self.panel(img, x0, y0, w, h)
        for side in (0, 1):
            y = y0 + self.px(4) + side * row + row // 2
            blend_rect(img, x0, y - row // 2 + self.px(7), self.px(5), row - self.px(14), self.colors[side], 1.0)
            if self.o["server"] and sc.get("server") == side and not sc.get("done"):
                cv2.circle(img, (x0 + self.px(26), y), self.px(6), self.colors[side], -1, cv2.LINE_AA)
            self.text.draw(img, self.m["names"][side], x0 + self.px(44), y, self.name_size, self.ink, "semi", "lm")
            x = x0 + self.name_w
            for g in history:
                ink = self.ink if g[side] > g[1 - side] else self.muted
                self.text.draw(img, str(g[side]), x + col // 2, y, size, ink, "regular", "mm")
                x += col
            if sc.get("done"):
                continue
            self.text.draw(img, str(sc["games"][side]), x + self.px(20), y, size, self.ink, "bold", "mm")
            said = str(sc["labels"][side])
            self.text.draw(img, said, x0 + w - self.px(36), y, self.px(32), self.words[side], "bold", "mm")

    # ------------------------------------------------------------ rally
    def _landings(self, img: np.ndarray, t: float, p: dict) -> None:
        """A small court seen from above, end 0 at the bottom: the rally's bounces, in their hitters' colours."""
        h, m = self.map_h, self.px(14)
        w = int(h * WIDTH / LENGTH)
        x0, y0 = self.place["landings"]
        self.panel(img, x0, y0, self.map_w + 2 * m, h + 2 * m + self.px(24))
        x0, y0 = x0 + m + (self.map_w - w) // 2, y0 + m + self.px(24)
        self.text.draw(
            img, tr("landings", self.lang).upper(), x0 + w // 2, y0 - self.px(14), self.px(17), self.heads, "semi", "mm"
        )
        blend_rect(img, x0, y0, w, h, (150, 84, 30), 0.9)

        def at(x: float, y: float) -> tuple[int, int]:
            return int(x0 + x / WIDTH * w), int(y0 + h - y / LENGTH * h)

        near, far = NET_Y - SERVICE_FROM_NET, NET_Y + SERVICE_FROM_NET
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), base.LINE, self.px(2), cv2.LINE_AA)
        for a, b in (((0, near), (WIDTH, near)), ((0, far), (WIDTH, far)), ((WIDTH / 2, near), (WIDTH / 2, far))):
            cv2.line(img, at(*a), at(*b), base.CENTRE, 1, cv2.LINE_AA)
        cv2.line(img, at(-0.5, NET_Y), at(WIDTH + 0.5, NET_Y), base.LINE, self.px(2), cv2.LINE_AA)
        shown = [x for x in p["hits"] if x["landing"] and x["landing"]["t"] <= t]
        for hit in shown:
            q, new = at(hit["landing"]["x"], hit["landing"]["y"]), hit is shown[-1]
            cv2.circle(img, q, self.px(8 if new else 5), self.colors[hit["side"]], -1, cv2.LINE_AA)
            if new:
                cv2.circle(img, q, self.px(8), base.LINE, self.px(2), cv2.LINE_AA)

    # ---------------------------------------------------- on the picture
    def _shot(self, img: np.ndarray, t: float, h: dict, i: int = 0) -> None:
        """The stroke's name and speed over the player who hit it, followed for as long as it is shown."""
        bits = [tr(h["kind"], self.lang)] if self.o["kind"] and h["kind"] else []
        if self.o["speed"] and h["speed_kmh"]:
            bits.append(f"{round(h['speed_kmh'])} km/h")
        if not bits or t - h["t"] > SHOT_S or h["slot"] >= len(self.bbox):
            return
        box = self.bbox[h["slot"], min(i, self.bbox.shape[1] - 1)]
        if not np.isfinite(box).all():
            return
        text, size, pad = " · ".join(bits), self.px(25), self.px(14)
        x, y = self.at(i, [[(box[0] + box[2]) / 2, box[1]]])[0]
        w, th = self.text.size(text, size)
        w, th = w + 2 * pad, th + self.px(10)
        x0 = int(np.clip(x - w / 2, 0, max(0, self.W - w)))
        y0 = int(max(y - self.dot(12) - th, self.px(4)))
        a = min(1.0, (SHOT_S - (t - h["t"])) / 0.2)
        blend_round_rect(img, x0, y0, w, th, self.px(8) if self.theme == "broadcast" else 0, self.bg, self.alpha * a)
        blend_rect(img, x0 + self.px(5), y0 + self.px(6), self.px(3), th - self.px(12), self.colors[h["side"]], a)
        self.text.draw(img, text, x0 + pad, y0 + th // 2, size, self.ink, "bold", "lm", a)

    def _rings(self, img: np.ndarray, f: int, t: float, p: dict) -> None:
        turn = np.linspace(0, 2 * np.pi, 33)
        for h in p["hits"]:
            ld = h["landing"]
            if not ld or not 0 <= t - ld["t"] <= RING_S:
                continue
            u = (t - ld["t"]) / RING_S
            r = 0.16 + 0.3 * u**0.5
            ring = np.c_[ld["x"] + r * np.cos(turn), ld["y"] + r * np.sin(turn)]
            q = self.at(f, self.court.to_image(ring))
            if not np.isfinite(q).all() or np.abs(q).max() > 4 * self.W:
                continue
            x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int) - 4, 0)
            x1, y1 = np.maximum(np.ceil(q.max(axis=0)).astype(int) + 5, 0)
            part = img[y0:y1, x0:x1]
            if part.size:
                over = part.copy()
                line = [np.round((q - [x0, y0]) * 8).astype(np.int32)]
                cv2.polylines(over, line, True, self.colors[h["side"]], self.dot(4), cv2.LINE_AA, 3)
                part[:] = cv2.addWeighted(over, 1 - u, part, u, 0.0)

    # ------------------------------------------------------------- draw
    def draw(self, img: np.ndarray, frame: int) -> np.ndarray:
        o, t, i = self.o, frame / self.video_fps, frame // self.step
        k = int(np.searchsorted(self.starts, t + 0.25, side="right")) - 1
        p = self.points[k] if k >= 0 else None
        live = p is not None and t <= p["t1"] + base.AFTER_S
        if live and self.shake.ok(i):  # not a replay nor a close-up between two points
            if o["bounces"]:
                self._rings(img, i, t, p)
            h = self._hitter(p, t)
            if o["trail"]:
                self._trail(img, i, self.trail_color or (self.colors[h["side"]] if h else base.WHITE))
            if o["shots"] and h:
                self._shot(img, t, h, i)
        if live and self.cells:
            self._strip(img, t, p)
        if live and o["landings"]:
            self._landings(img, t, p)
        if o["ending"] and p and p["winner"] in (0, 1) and p["t1"] + 0.35 < t < p["t1"] + base.END_S:
            self._ending(img, t, p)
        if o["scoreboard"]:
            self._scoreboard(img, t, p)
        if self.club:
            self._club(img)
        return img


def _tracks(folder: Path) -> dict:
    with np.load(folder / "tracks.npz") as z:
        return {k: z[k] for k in ("ball_xy", "ball_seen", "bbox")}


def _shake(folder: Path) -> Shake:
    from .detect import _read_shake

    return _read_shake(folder) or Shake()


def render(video: Path, folder: Path, match: dict, hud: dict | None, out: Path, progress=None) -> None:
    from nitobad.cancel import checkpoint
    from nitobad.video import Capture, VideoWriter

    cap = Capture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(match["video"]["fps"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    drawer = Hud(match, _tracks(folder), hud, W, H, fps, _shake(folder))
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
        tmp.unlink(missing_ok=True)
        raise
    finally:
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
    img = Hud(match, _tracks(folder), hud, W, H, fps, _shake(folder)).draw(frame, int(round(t * fps)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
