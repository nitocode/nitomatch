"""The padel video with the analysis drawn over it: table tennis's overlay (its panels, its options, its way of placing
them), told what a padel match is.

    the scoreboard            each pair in its colour, the sets played, the games, the points, who serves
    the rally strip           point number, strokes, seconds and fastest ball so far
    the ball                  its trail, in the colour of the pair that hit it last
    the players               a halo on the floor under each, the name and the energy left, under the feet or over the
                              head (people.py: who is who, and what the energy is)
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

from nitobad.analysis import fill_gaps, smooth
from nitobad.hud import WARN, TextRenderer, aa_poly, blend_rect, blend_round_rect, fill_poly

from ..table_tennis import hud as base
from .court import LENGTH, NET_Y, SERVICE_FROM_NET, WIDTH, Court
from .i18n import tr
from .people import energy, of_people, paces, read, said_names
from .steady import Shake

DEFAULTS = {
    **base.DEFAULTS,
    "accent": "#c8f03c",
    "colors": ["#c8f03c", "#4fd8ff"],  # pair A, pair B
    "corner": "TR",
    "logo_pos": "TL",
    "kind": True,
    "spin": False,  # not read in padel
    # the players
    "halo": True,
    "tags": True,  # the name of each
    "energy": True,  # ... with the energy left
    "tags_pos": "below",  # below | above
}
HALO_M = 0.5  # its radius
FEET_OFF = 0.3  # of a player's height: feet found further than this from under the head are not theirs
LATELY_S = 0.5  # a player not seen for longer than this has no halo: where they are is a guess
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
                    # the pair of who hit it, as the halos have it; the score may believe in another change of ends
                    "side": h["player"] // 2 if h.get("player", -1) >= 0 else h["side"],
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
        self._people(match, tracks)
        self._layout()

    # ----------------------------------------------------------- players
    def _people(self, match: dict, tracks: dict) -> None:
        """Where each one stands, how tall they are in the picture, who they are and the energy left to them."""
        self.pos, n = tracks["pos"], tracks["pos"].shape[1]
        self.who = read(match.get("who"), n, self.fps)
        self.called = said_names(match.get("players"))
        self.tops: dict[int, float] = {}  # by slot: the top of the name written over a head
        seen = tracks["observed"]
        wide = max(1, int(round(LATELY_S * self.fps)))
        self.near = np.stack([np.convolve(row, np.ones(2 * wide + 1), "same") > 0 for row in seen])
        self.tall = np.stack([_filled(b[:, 3] - b[:, 1], self.fps) for b in self.bbox])
        self.pos = self._stood(self.pos.astype(np.float64))
        self.left = None
        if self.o["tags"] and self.o["energy"]:
            struck = [
                (int(round(h["t"] * self.fps)), h["player"])
                for p in match["points"]
                for r in p["rallies"]
                for h in r["hits"]
                if h.get("player", -1) >= 0
            ]
            if "energy" in tracks:
                self.left = tracks["energy"]
            elif struck:
                self.left = energy(of_people(paces(self.pos, seen, self.fps), self.who), struck, self.fps)

    def _stood(self, pos: np.ndarray) -> np.ndarray:
        """Feet hidden by the net's band are placed metres too far, the halo at the height of the head: they are put
        back under it, at the height of that player."""
        out = pos.copy()
        for s, box in enumerate(self.bbox):
            low = box[:, 1] + self.tall[s]
            foot = self.court.to_image(np.nan_to_num(pos[s]))
            wrong = (
                np.isfinite(low) & (np.abs(foot[:, 1] - low) > FEET_OFF * self.tall[s]) & (low < self.H / self.k[1] - 4)
            )
            if wrong.any():
                out[s, wrong] = self.court.to_court(np.c_[(box[wrong, 0] + box[wrong, 2]) / 2, low[wrong]])
                out[s, ~np.isfinite(low)] = np.nan  # not seen: between the places before and after, as put right
                out[s] = smooth(fill_gaps(out[s]), self.fps, 0.4)
        return out

    def _players(self, img: np.ndarray, frame: int, t: float) -> None:
        o, self.tops = self.o, {}
        if not (o["halo"] or o["tags"]):
            return
        x = min(frame / self.step, self.pos.shape[1] - 1.0)  # between two samples: the halo glides
        i, j = int(x), min(int(x) + 1, self.pos.shape[1] - 1)
        there = []
        for slot in range(len(self.pos)):
            person = int(self.who[slot, i])
            spot = self.pos[slot, i] + (x - i) * (self.pos[slot, j] - self.pos[slot, i])
            if person < 0 or not self.near[slot, i] or not np.isfinite(spot).all():
                continue
            foot = self.at(i, self.court.to_image(spot[None]))[0]
            if np.isfinite(foot).all() and -0.2 * self.W < foot[0] < 1.2 * self.W and foot[1] < 1.3 * self.H:
                there.append((slot, person, spot, foot))
        if o["halo"]:
            for _, person, spot, _ in there:
                self._halo(img, i, spot, self.colors[person // 2], t * 1.6 + person)
        if o["tags"]:
            self._tags(img, i, there)

    def _halo(self, img: np.ndarray, i: int, spot, color, turn: float) -> None:
        """Badminton's: a disc and two rings on the floor, three white marks turning round them."""

        def circle(r: float, a0: float = 0.0, a1: float = 2 * np.pi, n: int = 40) -> np.ndarray:
            a = np.linspace(a0, a1, n)
            return self.at(i, self.court.to_image(np.c_[spot[0] + r * np.cos(a), spot[1] + r * np.sin(a)]))

        ring = circle(HALO_M)
        if not np.isfinite(ring).all() or np.abs(ring).max() > 4 * self.W:
            return
        x0, y0 = np.maximum(np.floor(ring.min(axis=0)).astype(int) - 2, 0)
        x1, y1 = np.maximum(np.ceil(ring.max(axis=0)).astype(int) + 3, 0)
        part = img[y0:y1, x0:x1]
        if part.size:
            over = part.copy()
            fill_poly(over, ring - [x0, y0], color)
            part[:] = cv2.addWeighted(over, 0.32, part, 0.68, 0)
        aa_poly(img, ring, color, self.dot(2.5), closed=True)
        aa_poly(img, circle(0.64 * HALO_M), color, self.dot(1), closed=True)
        for k in range(3):
            a = turn + k * 2 * np.pi / 3
            aa_poly(img, circle(1.24 * HALO_M, a, a + 0.7, 10), base.WHITE, self.dot(2.5))

    def _tags(self, img: np.ndarray, i: int, there: list) -> None:
        """The name of each and the energy left, under the feet or over the head; two that would meet are moved apart."""
        size, pad, gap = self.px(20), self.px(9), self.px(4)
        placed: list[tuple[int, int, int, int]] = []
        above = self.o["tags_pos"] == "above"
        # the nearest first: the others make room, away from the camera
        for slot, person, spot, foot in sorted(there, key=lambda q: -q[3][1]):
            name = self.called[person]
            left = float(self.left[person, i]) if self.left is not None else None
            if not name and left is None:
                continue
            fits = self.fit(name, size, self.px(190), "semi") if name else size
            nw = self.text.size(name, fits, "semi")[0] if name else 0
            number = f"{round(left)}" if left is not None else ""
            w = max(self.px(104) if number else 0, nw + (self.px(40) if number else 0)) + 2 * pad
            h = self.px(29) + (self.px(9) if number else 0)
            head = foot[1] - self.tall[slot, i] * self.k[1]
            low = self.at(i, self.court.to_image([[spot[0], spot[1] - 1.24 * HALO_M]]))[0][1]
            x = int(np.clip(foot[0] - w / 2, 2, max(2, self.W - w - 2)))
            over, under = head - self.dot(10) - h, max(low, foot[1]) + self.dot(8)
            y = over if above else under
            if y + h > self.H - 2:  # no room under the feet: over the head
                y = over
            elif above and (y < 2 or any(_meet((x, y, w, h), q) for q in self.taken)):  # nor a panel in front of it
                y = under
            for _ in range(4):
                hit = next((q for q in placed if _meet((x, y, w, h), q)), None)
                if hit is None:
                    break
                y = hit[1] - h - gap
            y = int(np.clip(y, 2, max(2, self.H - h - 2)))
            placed.append((x, y, w, h))
            if y < head:
                self.tops[slot] = y
            color = self.colors[person // 2]
            blend_round_rect(img, x, y, w, h, self.px(6) if self.theme == "broadcast" else 0, self.bg, self.alpha)
            blend_rect(img, x, y + self.px(5), self.px(3), h - self.px(10), color, 1.0)
            line = y + self.px(15)
            if name:
                self.text.draw(img, name, x + pad, line, fits, self.ink, "semi", "lm")
            if number:
                tint = WARN if left < 25 else self.words[person // 2]
                self.text.draw(img, number, x + w - pad, line, self.px(19), tint, "bold", "rm")
                bar, long = y + h - self.px(9), w - 2 * pad
                blend_rect(img, x + pad, bar, long, self.px(5), self.ink, 0.22)
                blend_rect(img, x + pad, bar, max(1, int(long * left / 100)), self.px(5), tint, 1.0)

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
        y0 = int(max(min(y, self.tops.get(h["slot"], y)) - self.dot(12) - th, self.px(4)))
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
        if self.shake.ok(i):
            self._players(img, frame, t)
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


def _meet(a, b) -> bool:
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def _filled(v: np.ndarray, fps: float) -> np.ndarray:
    """A height in the picture without its holes, nor its jumps: a player bends, the name does not."""
    ok = np.isfinite(v)
    if not ok.any():
        return np.zeros(len(v))
    return smooth(np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])[:, None], fps, 0.8)[:, 0]


def _tracks(folder: Path) -> dict:
    with np.load(folder / "tracks.npz") as z:
        return {k: z[k] for k in ("ball_xy", "ball_seen", "bbox", "pos", "observed")}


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
