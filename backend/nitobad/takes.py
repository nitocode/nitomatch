"""Edited videos: other cameras and jump cuts.

The analysis assumes one fixed camera filming play as it happened. A broadcast or a
montage breaks that in two ways:
  * stretches shot by another camera (replays, close-ups): the court calibration does not
    hold there, and whoever is detected is not standing where the homography says;
  * jump cuts of the main camera (the time between two rallies is edited out): players and
    shuttle are suddenly somewhere else, and rallies follow one another without the pause
    the rules count on (a new serve never comes within seconds of a point).

Both are read from the picture (`scan`, `find_takes`). The video is then a list of takes;
for the analysis a long pause with nobody on the court is put between two takes (`pad_*`),
so that tracking and the rally rules see what they expect: players who leave and come
back, and time between two points. The results go back to the frames of the video
(`unpad`). A video that was not edited has one take, and nothing changes for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .cancel import checkpoint
from .court import COURT_LENGTH, COURT_WIDTH
from .detect import L_ANK, L_SHO, R_ANK, R_SHO
from .outputs import whole
from .video import Capture

THUMB = (160, 90)  # the picture is compared at this size (grey levels)
BLUR = 6.0  # ... after taking out what is wider than this (px): lines and edges remain
# Likeness to the background image above which a frame is the main camera. Measured: another
# camera on the same court 0.42 at most, the main camera 0.68 at least, also with somebody
# walking right in front of it (who hides a part of the picture and leaves the rest as it is).
ON_AIR_SIM = 0.55
SCAN_VERSION = 2  # of what `scan` stores in its cache
CUT_DIFF = 1.0  # mean grey-level change from the previous frame a jump cut makes, at least
CUT_RATIO = 4.0  # ... and so many times the change of the frames around it
CUT_IOU = 0.25  # a player whose box overlaps none of the previous frame's this much has "jumped"
# Pause put between two takes for the analysis. Longer than the breaks the rally rules know
# (a new serve, a new game): what was cut out may hold points that were never shown.
PAD_S = 35.0
MIN_AIR_S = 0.5  # a shorter stretch of the main camera between two others is not a take
STATURE_GAP = 0.05  # partners whose standing heights differ by this share can be told apart by it
STATURE_MARGIN = 0.03  # ... and are swapped back in a take where the order is the other way round by this much


def _thumb(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, THUMB, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _structure(thumb: np.ndarray) -> np.ndarray:
    """What makes a view recognisable whatever the light and whoever stands in it: its lines
    and edges (the picture minus its blurred self), centred and scaled."""
    v = (thumb - cv2.GaussianBlur(thumb, (0, 0), BLUR)).ravel()
    v = v - v.mean()
    return v / max(float(np.linalg.norm(v)), 1e-6)


def scan(video: str | Path, background: np.ndarray, cache: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per frame: likeness to the background image (1 = the same view; the correlation of
    their lines and edges) and mean change from the previous frame. One decoding pass over
    the video, cached."""
    if cache and cache.exists():
        data = np.load(cache)
        if "version" in data and int(data["version"]) == SCAN_VERSION:
            return data["sim"], data["diff"]
    ref = _structure(_thumb(background))
    sim, diff = [], []
    prev = None
    cap = Capture(video)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            checkpoint()
            t = _thumb(frame)
            sim.append(float(ref @ _structure(t)))
            diff.append(0.0 if prev is None else float(np.mean(np.abs(t - prev))))
            prev = t
    finally:
        cap.release()
    out = np.array(sim, np.float32), np.array(diff, np.float32)
    if cache:
        with whole(cache) as new:
            np.savez_compressed(new, sim=out[0], diff=out[1], version=SCAN_VERSION)
    return out


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) of every stretch of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


def _on_court(dets: list) -> list[np.ndarray]:
    """Boxes of the people standing on or around the court (detections already projected)."""
    return [
        d.bbox for d in dets if -1.0 <= d.court[0] <= COURT_WIDTH + 1.0 and -1.5 <= d.court[1] <= COURT_LENGTH + 1.5
    ]


@dataclass
class Takes:
    on_air: np.ndarray  # (n,) bool: the frame shows the main camera
    cuts: list[int]  # first frame of every take but the first
    fps: float
    index: np.ndarray = field(init=False)  # (n,) frame of the video -> frame of the padded timeline

    def __post_init__(self) -> None:
        n = len(self.on_air)
        starts = np.zeros(n, np.int64)
        starts[[c for c in self.cuts if 0 < c < n]] = 1
        self.pad = int(round(PAD_S * self.fps))
        self.index = np.arange(n) + self.pad * np.cumsum(starts)

    @property
    def edited(self) -> bool:
        return bool(self.cuts) or not bool(self.on_air.all())

    @property
    def n_padded(self) -> int:
        return int(self.index[-1]) + 1 if len(self.index) else 0

    def frame(self, f: float) -> int:
        """Frame of the video for a frame of the padded timeline (inside a pause: the last
        frame of the take before it)."""
        return int(np.clip(np.searchsorted(self.index, int(round(f)), side="right") - 1, 0, len(self.index) - 1))

    def padded(self, f: int) -> int:
        return int(self.index[int(np.clip(f, 0, len(self.index) - 1))])

    # ------------------------------------------------------------- padding
    def pad_dets(self, all_dets: list[list]) -> list[list]:
        """Detections on the padded timeline: nobody during the pauses, nor on another camera."""
        out: list[list] = [[] for _ in range(self.n_padded)]
        for f, dets in enumerate(all_dets[: len(self.index)]):
            if self.on_air[f]:
                out[self.index[f]] = dets
        return out

    def pad_shuttle(self, raw: np.ndarray) -> np.ndarray:
        out = np.zeros((self.n_padded, raw.shape[1]), raw.dtype)
        n = min(len(raw), len(self.index))
        keep = self.on_air[:n]
        out[self.index[:n][keep]] = raw[:n][keep]
        return out

    def pad_frames(self, by_frame: dict[int, list]) -> dict[int, list]:
        return {self.padded(f): v for f, v in by_frame.items() if 0 <= f < len(self.index) and self.on_air[f]}

    def pad_sounds(self, times: np.ndarray, db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Sounds of the video (s) as frames of the padded timeline, those of other cameras left out."""
        frames = np.asarray(times) * self.fps
        whole = np.clip(frames.astype(int), 0, len(self.index) - 1)
        keep = self.on_air[whole] & (frames < len(self.index))
        return (self.index[whole] + frames - whole)[keep], np.asarray(db)[keep]

    # ----------------------------------------------------------- unpadding
    def unpad(self, analysis, ev) -> None:
        """Bring an analysis made on the padded timeline (and its event analyzer) back to the
        frames of the video, in place."""
        idx = self.index
        for p in analysis.players:
            for name in (
                "pos",
                "observed",
                "bbox",
                "kpts",
                "foot_img",
                "view",
                "view_img",
                "motion",
                "height_px",
                "speed",
                "dist_cum",
                "energy",
            ):
                arr = getattr(p, name)
                if arr is not None:
                    setattr(p, name, arr[idx])
        if getattr(analysis, "ends", None) is not None:
            analysis.ends = analysis.ends[idx]
        analysis.n_frames = len(idx)
        analysis.init_frame = self.frame(analysis.init_frame)
        if analysis.formations is not None:
            analysis.formations = analysis.formations[:, idx]
        if analysis.shuttle_xy is not None:
            analysis.shuttle_xy = analysis.shuttle_xy[idx]
        if analysis.timeline:
            for key, val in analysis.timeline.items():
                if isinstance(val, np.ndarray):
                    analysis.timeline[key] = val[idx]
        for r in analysis.rallies or []:
            r.start, r.end = self.frame(r.start), self.frame(r.end)
            if r.landing_frame >= 0:
                r.landing_frame = self.frame(r.landing_frame)
            for h in r.hits:
                h.frame = self.frame(h.frame)
        if ev is None:
            return
        ev.n = len(idx)
        ev.xy, ev.vis, ev.raw = ev.xy[idx], ev.vis[idx], ev.raw[idx]
        for fl in ev.flights.values():
            if fl is not None:
                fl.f0, fl.f1 = self.frame(fl.f0), self.frame(fl.f1)
                if fl.landing_frame >= 0:
                    fl.landing_frame = float(self.frame(fl.landing_frame))
        for name in ("flights", "_feat", "_opts", "_contacts"):
            setattr(ev, name, {self.frame(f): v for f, v in getattr(ev, name).items()})

    def to_json(self) -> dict:
        off = [[round(a / self.fps, 2), round(b / self.fps, 2)] for a, b in _runs(~self.on_air)]
        return {"cuts": [round(c / self.fps, 2) for c in self.cuts], "off_air": off}

    # ------------------------------------------------------------ partners
    def settle_partners(self, analysis, cam) -> int:
        """Who is who after a cut, on an analysis made on the padded timeline.

        Across a cut the tracker meets the two partners of a side again with nothing but
        their outfits to tell them apart, and partners dress alike. How tall they stand
        does not change: when two partners clearly differ in height in the take where they
        were named, a take that shows them the other way round has their names swapped,
        and their tracks are exchanged over it. Returns the number of takes put right."""
        n = self.n_padded
        half = self.pad // 2
        edges = [0] + [self.padded(c) - half for c in self.cuts] + [n]
        spans = list(zip(edges, edges[1:]))
        fixed = 0
        for side in (0, 1):
            pair = [p for p in analysis.players if p.side == side]
            if len(pair) != 2:
                continue
            tall = [[_stature(p, cam, a, b) for a, b in spans] for p in pair]
            ref = next((k for k, (a, b) in enumerate(spans) if a <= analysis.init_frame < b), 0)
            r0, r1 = tall[0][ref], tall[1][ref]
            if not (np.isfinite(r0) and np.isfinite(r1)) or abs(r0 - r1) < STATURE_GAP * max(r0, r1):
                continue
            first_taller = r0 > r1
            for k, (a, b) in enumerate(spans):
                s0, s1 = tall[0][k], tall[1][k]
                if k == ref or not (np.isfinite(s0) and np.isfinite(s1)):
                    continue
                if (s0 > s1) != first_taller and abs(s0 - s1) >= STATURE_MARGIN * max(s0, s1):
                    for name in ("pos", "observed", "bbox", "kpts"):
                        x, y = getattr(pair[0], name), getattr(pair[1], name)
                        x[a:b], y[a:b] = y[a:b].copy(), x[a:b].copy()
                    fixed += 1
            for p in pair:
                p.finalize(analysis.court, analysis.fps)
        return fixed


def _stature(p, cam, f0: int, f1: int) -> float:
    """How tall a player stands between two frames (m, shoulders above the lower ankle): the
    upper values, as he is seldom upright while playing. NaN when seen too little."""
    k = p.kpts[f0:f1]
    pos = p.pos[f0:f1]
    conf = np.nan_to_num(k[:, [L_SHO, R_SHO, L_ANK, R_ANK], 2], nan=0.0)
    ok = (conf > 0.5).all(axis=1) & np.isfinite(pos).all(axis=1)
    if ok.sum() < 10:
        return float("nan")
    k, pos = k[ok], pos[ok]
    floor = np.concatenate([pos, np.zeros((len(pos), 1))], axis=1)
    ppm = np.linalg.norm(cam.project(floor + [0.0, 0.0, 1.0]) - cam.project(floor), axis=1)
    rise = k[:, [L_ANK, R_ANK], 1].max(axis=1) - k[:, [L_SHO, R_SHO], 1].mean(axis=1)
    return float(np.percentile(rise / np.maximum(ppm, 1.0), 85))


def find_takes(sim: np.ndarray, diff: np.ndarray, all_dets: list[list], fps: float, jumps: list[int] = ()) -> Takes:
    """The takes of a video, from the scan of its picture and the (projected) detections.

    Another camera: the picture no longer looks like the background of the video. A jump
    cut of the main camera: the picture changes much more than on the frames around it and
    at least half of the people on the court are, from one frame to the next, somewhere
    else (a bumped camera moves the whole picture but leaves everybody on his box; players
    cannot all jump a body width in a frame).
    `jumps`: frames where the camera itself was suddenly elsewhere, for a video put back on one
    view (steady.py). The movement is no longer in that picture: when it still changes that much,
    time was cut out there, wherever the players are."""
    n = min(len(sim), len(all_dets))
    air = np.asarray(sim[:n]) >= ON_AIR_SIM
    for a, b in _runs(~air):  # a frame or two that look odd (a flash): still the main camera
        if b - a <= 2 and a > 0 and b < n:
            air[a:b] = True
    short = int(MIN_AIR_S * fps)
    for a, b in _runs(air):
        if b - a < short and not (a == 0 and b == n):
            air[a:b] = False
    cuts = [a for a, _ in _runs(air) if a > 0]
    jumped = set(jumps)
    w = max(3, int(round(0.5 * fps)))
    for a, b in _runs(air):
        prev = _on_court(all_dets[a])
        for f in range(a + 1, b):
            cur = _on_court(all_dets[f])
            people = len(cur) >= 2 and len(prev) >= 2
            if diff[f] > CUT_DIFF and (people or f in jumped):
                around = np.delete(diff[max(a + 1, f - w) : min(b, f + w + 1)], min(f - a - 1, w))
                if len(around) and diff[f] > CUT_RATIO * max(float(np.median(around)), 0.1):
                    moved = sum(1 for box in cur if max((_iou(box, o) for o in prev), default=0.0) < CUT_IOU)
                    if f in jumped or (moved >= 2 and moved >= len(cur) / 2):
                        cuts.append(f)
            prev = cur
    full = np.ones(len(all_dets), bool)
    full[:n] = air
    return Takes(on_air=full, cuts=sorted(set(cuts)), fps=fps)
