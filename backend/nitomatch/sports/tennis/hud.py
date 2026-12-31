"""The tennis video with the analysis drawn over it: the scoreboard, the ball's trail, where each shot bounced (in or
out) and the name and speed of each shot by the player who hit it.

Everything read is placed in the picture the corners were clicked on; a camera that turns shows it elsewhere, frame
after frame (`steady.Shake`).

Options (job settings `hud`, every one optional):
    lang        "fr" | "en"
    accent      "#rrggbb", the scoreboard's colour
    scoreboard  true: the score in a corner
    corner      "TL" | "TR" | "BL" | "BR"
    trail       true: the ball's last positions
    bounces     true: a ring where the ball landed, green in, red out
    shots       true: the shot's name and speed over the hitter for a second
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from nitobad.hud import TextRenderer

from .court import Court, in_doubles, in_singles
from .i18n import tr
from .steady import Shake

DEFAULTS = {
    "lang": "fr",
    "accent": "#c8f03c",
    "scoreboard": True,
    "corner": "TR",
    "trail": True,
    "bounces": True,
    "shots": True,
}
TRAIL = 7  # samples
SHOT_S = 1.2
BOUNCE_S = 1.5


def _bgr(hexa: str) -> tuple[int, int, int]:
    h = hexa.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def options(hud: dict | None) -> dict:
    o = dict(DEFAULTS)
    o.update({k: v for k, v in (hud or {}).items() if k in DEFAULTS and v is not None})
    return o


class Hud:
    def __init__(
        self, match: dict, tracks: dict, opts: dict, width: int, height: int, fps: float, shake: Shake | None = None
    ):
        self.m = match
        self.shake = shake or Shake()
        self.o = options(opts)
        self.W, self.H, self.fps = width, height, fps
        self.text = TextRenderer()
        self.u = height / 1080.0
        self.court = Court(np.asarray(match["court"]["corners"], dtype=np.float64))
        self.step = int(match["video"]["step"])
        self.ball = tracks["ball_xy"]
        self.seen = tracks["ball_seen"]
        self.bbox = tracks["bbox"]
        self.points = match["points"]
        self.inside = in_doubles if match.get("mode") == "doubles" else in_singles
        self.shots = []  # (t, slot, label)
        self.marks = []  # (t, x_img, y_img, in?)
        lang = self.o["lang"]
        for p in self.points:
            for r in p["rallies"]:
                for h in r["hits"]:
                    label = tr(h.get("variant") or h["kind"], lang) if h.get("kind") else ""
                    sp = h.get("flight", {}).get("speed_kmh") if h.get("flight", {}).get("ok") else None
                    if sp:
                        label += f"  {round(sp)} km/h"
                    if label:
                        self.shots.append((h["t"], h["slot"], label))
                    fl = h.get("flight") or {}
                    if fl.get("ok") and fl.get("bounce") and fl.get("bounce_t") is not None and fl.get("bounce_seen"):
                        bx, by = fl["bounce"]
                        uv = self.court.to_image(np.array([[bx, by]]))[0]
                        self.marks.append((fl["bounce_t"], float(uv[0]), float(uv[1]), self.inside(bx, by, 0.05)))
        self.accent = _bgr(self.o["accent"])

    # ------------------------------------------------------------ score
    def _score_at(self, t: float) -> dict | None:
        cur = None
        for p in self.points:
            if p["t0"] - 0.5 > t:
                break
            cur = p["score_before"] if t <= p["t1"] + 1.0 else p["score_after"]
        return cur or (self.points[0]["score_before"] if self.points else None)

    def _scoreboard(self, img: np.ndarray, t: float) -> None:
        sc = self._score_at(t)
        if sc is None:
            return
        u = self.u
        names = self.m["names"]
        size = int(30 * u)
        row = int(46 * u)
        name_w = max(self.text.size(n, size)[0] for n in names) + int(40 * u)
        sets = [s for s in sc.get("history", [])]
        cols = len(sets) + 2
        col_w = int(44 * u)
        w = name_w + cols * col_w + int(16 * u)
        h = 2 * row + int(8 * u)
        corner = self.o["corner"]
        x0 = int(24 * u) if corner[1] == "L" else self.W - w - int(24 * u)
        y0 = int(24 * u) if corner[0] == "T" else self.H - h - int(24 * u)
        roi = img[y0 : y0 + h, x0 : x0 + w]
        roi[:] = (roi * 0.25 + np.array((24, 20, 14)) * 0.75).astype(np.uint8)
        cv2.rectangle(img, (x0, y0), (x0 + int(6 * u), y0 + h), self.accent, -1)
        for side in (0, 1):
            y = y0 + int(4 * u) + side * row + row // 2
            if sc.get("server") == side:
                cv2.circle(img, (x0 + int(22 * u), y), int(6 * u), (60, 240, 200), -1)
            self.text.draw(img, names[side], x0 + int(34 * u), y, size, (245, 245, 245), anchor="lm")
            x = x0 + name_w
            for g in sets:
                self.text.draw(img, str(g[side]), x + col_w // 2, y, size, (190, 190, 190), anchor="mm")
                x += col_w
            self.text.draw(img, str(sc["games"][side]), x + col_w // 2, y, size, (245, 245, 245), anchor="mm")
            x += col_w
            pts = sc["labels"][side]
            self.text.draw(img, pts, x + col_w // 2, y, size, self.accent, anchor="mm")

    # ------------------------------------------------------------- draw
    def draw(self, img: np.ndarray, frame: int) -> np.ndarray:
        t = frame / self.fps
        i = frame // self.step
        u = self.u
        same_view = self.shake.ok(i)  # not a replay nor a close-up between two points
        if self.o["trail"] and i < len(self.ball) and same_view:
            j0 = max(0, i - TRAIL)
            ball = self.shake.to_frame(i, self.ball[j0 : i + 1])
            prev = None
            for j in range(j0, i + 1):
                if not self.seen[j]:
                    prev = None
                    continue
                p = (int(ball[j - j0, 0]), int(ball[j - j0, 1]))
                a = (j - (i - TRAIL)) / TRAIL
                if prev is not None:
                    cv2.line(img, prev, p, (60, 240, 230), max(1, int(3 * u * a)), cv2.LINE_AA)
                prev = p
            if self.seen[i]:
                cv2.circle(img, prev, int(7 * u), (60, 240, 230), 2, cv2.LINE_AA)
        if self.o["bounces"] and same_view:
            for bt, x, y, good in self.marks:
                if bt <= t <= bt + BOUNCE_S:
                    a = 1 - (t - bt) / BOUNCE_S
                    col = (90, 220, 90) if good else (60, 60, 235)
                    r = int(
                        (10 + 10 * (1 - a)) * u * self.court.scale_at(self.court.to_court(np.array([[x, y]]))[0]) / 40
                    )
                    x, y = self.shake.to_frame(i, [[x, y]])[0]
                    cv2.ellipse(img, (int(x), int(y)), (max(6, r * 2), max(3, r)), 0, 0, 360, col, 2, cv2.LINE_AA)
        if self.o["shots"] and same_view:
            for st, slot, label in self.shots:
                if st <= t <= st + SHOT_S and slot < self.bbox.shape[0]:
                    j = min(i, self.bbox.shape[1] - 1)
                    b = self.bbox[slot, j]
                    if not np.isfinite(b).all():
                        continue
                    x, y = self.shake.to_frame(i, [[(b[0] + b[2]) / 2, b[1]]])[0]
                    y -= 10 * u
                    tw, th = self.text.size(label, int(26 * u))
                    x0, y0 = int(x - tw / 2 - 8 * u), int(y - th - 6 * u)
                    if x0 < 0 or y0 < 0 or x0 + tw + 16 * u > self.W:
                        continue
                    roi = img[y0 : int(y), x0 : int(x0 + tw + 16 * u)]
                    roi[:] = (roi * 0.35 + np.array((24, 20, 14)) * 0.65).astype(np.uint8)
                    self.text.draw(img, label, x, y - 3 * u, int(26 * u), (245, 245, 245), anchor="mb")
        if self.o["scoreboard"]:
            self._scoreboard(img, t)
        return img


def _tracks(folder: Path) -> dict:
    with np.load(folder / "tracks.npz") as z:
        return {k: z[k] for k in z.files}


def _shake(folder: Path) -> Shake:
    from .detect import _read_shake

    return _read_shake(folder) or Shake()


def render(video: Path, folder: Path, match: dict, hud: dict | None, out: Path, progress=None) -> None:
    from nitobad.cancel import checkpoint
    from nitobad.video import Capture, VideoWriter, iter_frames, prefetch

    cap = Capture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(match["video"]["fps"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    hud_ = Hud(match, _tracks(folder), hud or {}, W, H, fps, _shake(folder))
    cap.release()
    tmp = out.with_suffix(".part.mp4")
    writer = VideoWriter(tmp, W, H, fps, audio_from=video)
    try:
        # the next frames are decoded while this one is drawn and written
        with closing(prefetch(iter_frames(video))) as frames:
            for n, frame in enumerate(frames, 1):
                writer.write(hud_.draw(frame, n - 1))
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
    """One JPEG of the video at `t` with the HUD these options would draw."""
    from nitobad.video import read_frame

    frame = read_frame(video, t)
    H, W = frame.shape[:2]
    fps = float(match["video"]["fps"])
    img = Hud(match, _tracks(folder), hud or {}, W, H, fps, _shake(folder)).draw(frame, int(round(t * fps)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes()
