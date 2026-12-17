"""The whole tennis analysis of one video: detect -> players and ball -> points -> score -> shots -> statistics and
advice -> match.json (and the HUD video, hud.py).

Files written in the job's folder:
    people.pkl, ball.npz  detection caches (detect.py): what takes the minutes, computed once
    tracks.npz            players (court metres, picture boxes), the ball in the picture, every sample
    match.json            the results (schema/tennis.match.schema.json)
    output.mp4            the video with the HUD (hud.py)

Everything after the detection takes seconds: a correction of the results (a point's winner, a point that is not
one, the starting score, the names) runs it again from the caches (`render=False`).
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from nitobad.cancel import checkpoint
from nitobad.video import probe

from . import advice, events, shots, stats
from .camera import Camera, background_image
from .court import Court
from .detect import detect_video
from .flight import FlightFitter
from .players import follow
from .scoring import Clue, Format, Score, decode, settle, starts_for

Progress = Callable[[str, float], None]
VERSION = 1  # of the events cache
FORMAT_VERSION = "1.0"  # of match.json (schema/tennis.match.schema.json): a minor change only adds fields
SIDES = ("A", "B")


def _noop(stage: str, frac: float) -> None:
    pass


@dataclass
class TennisSettings:
    corners: list[list[float]]
    mode: str = "singles"  # "singles" | "doubles"
    names: list[str] = field(default_factory=lambda: ["", ""])  # player (team) A, B
    near_at_start: str = ""  # "A" | "B": who plays from the camera's end at the start ("": found by the score)
    format: dict | int = 1  # an FFT format number (1-7) or Format fields
    score_start: dict = field(
        default_factory=dict
    )  # {"sets": [a, b], "games": [a, b], "points": [a, b], "server": "A"}
    level: str = "club"
    hands: dict = field(default_factory=dict)  # {"A": "right" | "left"}; missing: read from the serves
    trim: list | None = None
    init_time: float = 0.0
    focal: float | None = None
    point_overrides: dict = field(default_factory=dict)  # {"<t0>": {"winner": "A"|"B"} or {"ignore": true}}
    hud: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TennisSettings:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        s = cls(**known)
        if not isinstance(s.corners, list) or len(s.corners) != 4:
            raise ValueError("corners: four [x, y] points are needed")
        if s.mode not in ("singles", "doubles"):
            raise ValueError("mode: singles or doubles")
        if s.near_at_start not in ("", "A", "B"):
            raise ValueError("near_at_start: A, B or empty")
        if s.level not in advice.LEVELS:
            raise ValueError(f"level: one of {', '.join(advice.LEVELS)}")
        s.fmt()  # raises on a bad format
        return s

    @property
    def pps(self) -> int:
        return 2 if self.mode == "doubles" else 1

    def fmt(self) -> Format:
        if isinstance(self.format, int) or (isinstance(self.format, str) and str(self.format).isdigit()):
            n = int(self.format)
            if not 1 <= n <= 7:
                raise ValueError("format: FFT formats are numbered 1 to 7")
            return Format.fft(n)
        return Format.from_json(self.format)

    def start(self) -> list[Score]:
        ss = self.score_start or {}
        srv = ss.get("server")
        base = Score(
            sets=tuple(ss.get("sets", (0, 0))),
            games=tuple(ss.get("games", (0, 0))),
            points=tuple(ss.get("points", (0, 0))),
            server=SIDES.index(srv) if srv in SIDES else 0,
        )
        servers = [base.server] if srv in SIDES else [0, 1]
        out = []
        for sv in servers:
            s = settle(Score(sets=base.sets, games=base.games, points=base.points, server=sv), self.fmt())
            if self.near_at_start:
                # end 0 is the camera's: A there means side 0 at end 0, not flipped
                from dataclasses import replace

                out.append(replace(s, flipped=self.near_at_start == "B"))
            else:
                out += starts_for(s)
        return out


def _point_key(t0: float) -> str:
    return f"{t0:.1f}"


def _override(overrides: dict, t0: float) -> dict | None:
    for k, v in overrides.items():
        try:
            if abs(float(k) - t0) <= 0.6:
                return v
        except ValueError:
            continue
    return None


def _how(p: events.Point) -> str:
    r = p.last
    if p.double_fault:
        return "double_fault"
    if r.outcome == "in":
        return "ace" if len(r.hits) == 1 and r.hits[0].serve else "winner"
    if r.outcome in ("out", "net"):
        return "error"
    return "unknown"


def _events_key(job: TennisSettings) -> dict:
    """What the points read depend on: the rest (names, score, corrections, level) only changes match.json."""
    return {"v": VERSION, "corners": job.corners, "mode": job.mode, "init_time": job.init_time, "focal": job.focal}


def read_video(video: Path, out_dir: Path, job: TennisSettings, progress: Progress = _noop) -> dict:
    """Detections (cached by detect.py), players, ball and points (cached in events.pkl): what build() needs."""
    cache = out_dir / "events.pkl"
    key = _events_key(job)
    if cache.exists():
        try:
            with open(cache, "rb") as fh:
                got = pickle.load(fh)
            if got.get("key") == key:
                progress("detect", 1.0)
                return got
        except Exception:
            pass
    meta = probe(video)
    W, H = int(meta["width"]), int(meta["height"])
    court = Court(np.asarray(job.corners, dtype=np.float64))
    det = detect_video(video, court, out_dir, progress, ball=True, players_per_side=job.pps)
    sps = det["fps"] / det["step"]
    checkpoint()
    progress("track", 0.0)
    pl = follow(det["people"], court, sps, job.pps, job.init_time)
    progress("track", 0.3)
    cam = Camera.calibrate(court, W, H, background_image(video), job.focal)
    cands = [c[c[:, 2] >= 0.3] if len(c) else c for c in det["ball"]]
    track = events.follow_ball(cands, pl, cam, sps, float(np.hypot(W, H)), court)
    np.savez_compressed(out_dir / "tracks.npz", **pl.arrays(), **track.to_arrays(), sps=sps, step=det["step"])
    progress("track", 0.6)
    checkpoint()
    _tns, _hits, rallies, points = events.read(pl, court, FlightFitter(cam, sps), track.xy, track.seen, sps)
    got = {"key": key, "meta": meta, "court": court, "cam": cam, "players": pl, "sps": sps, "step": det["step"],
           "rallies": rallies, "points": points}  # fmt: skip
    with open(cache.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(got, fh)
    cache.with_suffix(".tmp").replace(cache)
    return got


def analyse(video: Path, out_dir: Path, job: TennisSettings, progress: Progress = _noop) -> dict:
    """match.json of a video (already cut to the part analysed)."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    got = read_video(video, out_dir, job, progress)
    progress("track", 0.8)
    match = build(got["points"], got["rallies"], got["players"], got["cam"], got["court"], job, got["sps"],
                  got["meta"], got["step"])  # fmt: skip
    match["timings"] = {"analyse_s": round(time.time() - t_start, 1)}
    tmp = out_dir / "match.json.tmp"
    tmp.write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out_dir / "match.json")
    progress("track", 1.0)
    return match


def run(video: Path, out_dir: Path, settings: dict, progress: Progress = _noop, render: bool = True) -> dict:
    """The job's analysis (jobs.py): the part of the video chosen, match.json, and the HUD video unless `render` is
    False (a correction: the results again from the caches, in about a second)."""
    from nitobad.pipeline import trim_bounds, trimmed_video

    job = TennisSettings.from_dict(settings)
    source = video
    meta = probe(video)
    bounds = trim_bounds(job, meta["duration_s"])  # type: ignore[arg-type]
    if bounds is not None:
        video = trimmed_video(Path(video), out_dir, *bounds, progress)
    before = {}
    if (out_dir / "match.json").exists():
        try:
            before = json.loads((out_dir / "match.json").read_text(encoding="utf-8")).get("timings", {})
        except Exception:
            pass
    match = analyse(Path(video), out_dir, job, progress)
    if not render and before.get("render_s") is not None:
        match["timings"]["render_s"] = before["render_s"]  # the video on disk is the previous run's
    match["video"]["offset_s"] = bounds[0] if bounds else 0.0
    match["video"]["source"] = Path(source).name if not str(source).startswith("http") else None
    (out_dir / "match.json").write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
    if render:
        from .hud import render as draw

        t = time.time()
        draw(Path(video), out_dir, match, job.hud, out_dir / "output.mp4", progress)
        match["timings"]["render_s"] = round(time.time() - t, 1)
        (out_dir / "match.json").write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
    return match


def build(points, rallies, pl, cam, court, job: TennisSettings, sps: float, meta: dict, step: int) -> dict:
    """match.json from the points read: the owner's corrections, the score, the sides of every hit, the shots, the
    statistics and the advice."""
    fmt = job.fmt()
    clues, kept = [], []
    for p in points:
        t0 = p.f0 / sps
        ov = _override(job.point_overrides, t0) or {}
        if ov.get("ignore"):
            continue
        c = Clue(**events.point_clue(p))
        if ov.get("winner") in SIDES:
            c.fixed = SIDES.index(ov["winner"])
        clues.append(c)
        kept.append((p, ov))
    dec = decode(clues, fmt, job.start())
    pts_json, hits_by_point = [], []
    sides_at = np.full((pl.pos.shape[1], 2), -1, int)  # per sample: the side at end 0 and end 1
    k = pl.pos.shape[0]
    for i, ((p, ov), w, miss, bef, aft) in enumerate(zip(kept, dec.winners, dec.missed, dec.before, dec.after)):
        side_at_end = {bef.end_of(s): s for s in (0, 1)}
        f0, f1 = p.f0, p.f1
        lo = f0 if i == 0 else (kept[i - 1][0].f1 + 1)
        sides_at[lo : f1 + 1, 0] = side_at_end[0]
        sides_at[lo : f1 + 1, 1] = side_at_end[1]
        slots = {str(side_at_end[e]): [s for s in range(k) if int(pl.side[s]) == e] for e in (0, 1)}
        hits = [h for r in p.rallies for h in r.hits]
        for h in hits:
            h.side = side_at_end[h.end]
        # second serve: the serve of the second rally of a point
        if len(p.rallies) == 2 and p.rallies[1].hits and p.rallies[1].hits[0].serve:
            p.rallies[1].hits[0].detail["second"] = True
        hands = {}
        for s in range(k):
            side = side_at_end[int(pl.side[s])]
            hands[s] = job.hands.get(SIDES[side], "right")
        for r in p.rallies:
            shots.classify(r, pl, hands)
        first = p.rallies[0]
        pts_json.append(
            {
                "id": i,
                "t0": round(f0 / sps, 2),
                "t1": round(f1 / sps, 2),
                "server": bef.server,
                "server_end": first.server_end,
                "deuce": first.deuce,
                "serve_seen": first.server_end is not None,
                "first_fault": len(p.rallies) == 2,
                "winner": w,
                "winner_end": bef.end_of(w) if w >= 0 else None,
                "how": "corrected" if ov.get("winner") else _how(p),
                "outcome": p.last.outcome,
                "sure": round(float(p.last.sure), 2),
                "corrected": bool(ov),
                "missed_before": miss,
                "score_before": bef.to_json(),
                "score_after": aft.to_json(),
                "slots": slots,
                "rallies": [
                    {
                        "t0": round(r.f0 / sps, 2),
                        "t1": round(r.f_end / sps, 2),
                        "outcome": r.outcome,
                        "fault": r.fault,
                        "hits": [dict(h.to_json(sps), side=h.side) for h in r.hits],
                    }
                    for r in p.rallies
                ],
            }
        )
        hits_by_point.append(hits)
    st = stats.compute(pts_json, hits_by_point, pl, sps, job.pps)
    final = dec.after[-1] if dec.after else (job.start()[0])
    names = [job.names[i] if i < len(job.names) and job.names[i] else f"{SIDES[i]}" for i in (0, 1)]
    return {
        "format": "nitomatch.match",
        "sport": "tennis",
        "version": FORMAT_VERSION,
        "generator": {"name": "nitomatch"},
        "video": {
            "fps": meta["fps"],
            "samples_per_s": round(sps, 3),
            "step": step,
            "width": meta["width"],
            "height": meta["height"],
            "duration_s": meta["duration_s"],
            "trim": job.trim,
        },
        "court": {"corners": court.to_json(), "mirrored": court.mirrored},
        "camera": cam.to_json(),
        "scoring": fmt.to_json(),
        "mode": job.mode,
        "names": names,
        "level": job.level,
        "points": pts_json,
        "score": final.to_json(),
        "stats": st,
        "heatmap": stats.heatmap(pl, sides_at, job.pps),
        "advice": advice.advise(st, job.level),
        "settings": {k: getattr(job, k) for k in TennisSettings.__dataclass_fields__},
    }
