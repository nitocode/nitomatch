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
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from nitobad.cancel import checkpoint
from nitobad.outputs import whole
from nitobad.video import drop_cuts, probe, read_frame

from . import advice, cache, events, racket, shots, sound, stats, who
from .camera import Camera, background_image
from .court import PADEL, SPORT, Court
from .detect import detect_video
from .flight import FlightFitter
from .players import follow
from .scoring import Clue, Format, Score, decode, settle, starts_for

Progress = Callable[[str, float], None]
MISSED_SURE = 0.75  # an unseen end is called an error from this sure on
VERSION = 4  # of the events cache
FORMAT_VERSION = "1.0"  # of match.json (schema/tennis.match.schema.json): a minor change only adds fields
SIDES = ("A", "B")


def _noop(stage: str, frac: float) -> None:
    pass


@dataclass
class TennisSettings:
    corners: list[list[float]]
    mode: str = "singles"  # "singles" | "doubles"
    names: list[str] = field(default_factory=lambda: ["", ""])  # player (team) A, B
    players: list = field(default_factory=list)  # padel: the names of the four, [[a1, a2], [b1, b2]]
    players_t: float | None = None  # padel: the time of the picture they were named on, in the whole video: left, right
    player_hands: list = field(default_factory=list)  # padel: the racket hand of each, as `players` ("": not said)
    near_at_start: str = ""  # "A" | "B": who plays from the camera's end at the start ("": found by the score)
    format: dict | int = 1  # an FFT format number (1-7) or Format fields
    score_start: dict = field(
        default_factory=dict
    )  # {"sets": [a, b], "games": [a, b], "points": [a, b], "server": "A"}
    level: str = "club"
    hands: dict = field(default_factory=dict)  # {"A": "right" | "left"}; missing: read from all their shots
    corners_t: float | None = None  # the time of the picture the corners were clicked on, in the whole video
    trim: list | None = None
    init_time: float = 0.0
    focal: float | None = None
    point_overrides: dict = field(default_factory=dict)  # {"<t0>": {"winner": "A"|"B"} or {"ignore": true}}
    hud: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TennisSettings:
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        s = cls(**known)
        if PADEL:
            s.mode = "doubles"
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


def _how(p: events.Point, won: int | None) -> str:
    """How the point ended; `won`: the end the score says won it."""
    r = p.last
    if _doubted(p, won):
        return "unknown"
    if p.double_fault:
        return "double_fault"
    if r.outcome == "in":
        return "ace" if len(r.hits) == 1 and r.hits[0].serve else "winner"
    if r.outcome in ("out", "net"):
        return "error"
    if r.end_won is not None and r.end_won != r.hits[-1].end and r.sure >= MISSED_SURE:
        return "error"  # where the ball went was not seen, but its last hitter lost the point
    return "unknown"


def _doubted(p: events.Point, won: int | None) -> bool:
    """The score that fits all the points gives this one to the other end than its last shot does."""
    return won is not None and p.last.end_won is not None and won != p.last.end_won


def _events_key(job: TennisSettings) -> dict:
    """What the points read depend on: the rest (names, score, corrections, level) only changes match.json."""
    return {"v": VERSION + 6 * int(PADEL), "corners": job.corners, "mode": job.mode, "init_time": job.init_time, "focal": job.focal,
            "corners_t": job.corners_t, "trim": job.trim}  # fmt: skip


def _kept(out_dir: Path, job: TennisSettings) -> dict | None:
    """The points already read for these settings, None when they have to be read from the video."""
    got = cache.load(out_dir)
    # kept by a version that did not write the part of the video down: the same part
    return got if got and {"trim": job.trim, **got["key"]} == _events_key(job) else None


def _reference(source: Path, job: TennisSettings) -> np.ndarray | None:
    """The picture the corners were clicked on."""
    try:
        return read_frame(source, job.corners_t or 0.0)
    except Exception:
        return None


def read_video(
    video: Path, out_dir: Path, job: TennisSettings, progress: Progress = _noop, source: Path | None = None
) -> dict:
    """Detections (cached by detect.py), players, ball and points (cached in events.pkl): what build() needs."""
    got = _kept(out_dir, job)
    if got is not None:
        progress("detect", 1.0)
        return got
    meta = probe(video)
    W, H = int(meta["width"]), int(meta["height"])
    corners = np.asarray(job.corners, dtype=np.float64)
    if PADEL:
        from .anchors import outer

        corners = outer(corners)
    court = Court(corners)
    reference = _reference(Path(source or video), job)
    det = detect_video(video, court, out_dir, progress, ball=True, players_per_side=job.pps, reference=reference)
    sps = det["fps"] / det["step"]
    checkpoint()
    progress("track", 0.0)
    pl = follow(det["people"], court, sps, job.pps, job.init_time)
    progress("track", 0.3)
    # the net is looked for on the median picture; a camera that turns has none, but the reference picture
    still = reference if det["shake"].moving else background_image(video)
    cam = Camera.calibrate(court, W, H, still, job.focal)
    cands = [c[c[:, 2] >= 0.3] if len(c) else c for c in det["ball"]]

    def rackets(hits):
        progress("track", 0.45)
        racket.look(
            video, hits, pl, det["shake"], sps, det["step"], progress=lambda x: progress("track", 0.45 + x * 0.3)
        )

    changes, colors, deltas = (), [], []
    if PADEL:
        from .broadcast import samples, updates

        changes = list(updates(samples(video, colors, det["step"], deltas)))
    track, rallies, points = events.read(
        pl,
        court,
        FlightFitter(cam, sps),
        cands,
        sps,
        sound.onsets(video),
        rackets,
        changes=changes,
        colors=colors,
        deltas=deltas,
    )
    with whole(out_dir / "tracks.npz") as new:
        np.savez_compressed(new, **pl.arrays(), **track.to_arrays(), sps=sps, step=det["step"])
    progress("track", 0.78)
    checkpoint()
    got = {"key": _events_key(job), "meta": meta, "court": court, "cam": cam, "players": pl, "sps": sps, "step": det["step"],
           "rallies": rallies, "points": points}  # fmt: skip
    cache.save(out_dir, got)
    return got


def analyse(
    video: Path,
    out_dir: Path,
    job: TennisSettings,
    progress: Progress = _noop,
    source: Path | None = None,
    got: dict | None = None,
) -> dict:
    """match.json of a video (already cut to the part analysed). `got`: the points already read (`read_video`)."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    got = got or read_video(video, out_dir, job, progress, source)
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
    job = TennisSettings.from_dict(settings)
    source = video
    before = {}
    if (out_dir / "match.json").exists():
        try:
            before = json.loads((out_dir / "match.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    got = None if render or not before.get("video") else _kept(out_dir, job)
    if got is not None:
        # a correction: the video is not needed (it may not even be here, bundle.py)
        match = analyse(Path(video), out_dir, job, progress, got=got)
        match["video"]["offset_s"] = before["video"].get("offset_s", 0.0)
        match["video"]["source"] = before["video"].get("source")
    else:
        from nitobad.pipeline import trim_bounds, trimmed_video

        bounds = trim_bounds(job, probe(video)["duration_s"])  # type: ignore[arg-type]
        if bounds is not None:
            video = trimmed_video(Path(video), out_dir, *bounds, progress)
        match = analyse(Path(video), out_dir, job, progress, Path(source))
        match["video"]["offset_s"] = bounds[0] if bounds else 0.0
        match["video"]["source"] = Path(source).name if not str(source).startswith("http") else None
    drawn = (before.get("timings") or {}).get("render_s")
    if not render and drawn is not None:
        match["timings"]["render_s"] = drawn  # the video on disk is the previous run's
    (out_dir / "match.json").write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
    if render:
        from .hud import render as draw

        t = time.time()
        draw(Path(video), out_dir, match, job.hud, out_dir / "output.mp4", progress)
        match["timings"]["render_s"] = round(time.time() - t, 1)
        (out_dir / "match.json").write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")
        if not Path(video).name.startswith("trim_"):
            drop_cuts(out_dir)
    return match


def _hands(kept, dec, pl, job: TennisSettings, sps: float) -> dict:
    """Each player's racket hand: the owner's word, else what all their shots say, else right (nine in ten)."""
    hits = []
    for (p, _), bef in zip(kept, dec.before):
        for h in (h for r in p.rallies for h in r.hits):
            h.side = 0 if bef.end_of(0) == h.end else 1
            hits.append(h)
    read = shots.racket_hands(hits) if job.pps == 1 else {}
    out = {}
    for i, name in enumerate(SIDES):
        if job.hands.get(name) in ("left", "right"):
            out[name] = {"hand": job.hands[name], "how": "given", "sure": 1.0}
        elif i in read:
            out[name] = {"hand": read[i][0], "how": "read", "sure": read[i][1]}
        else:
            out[name] = {"hand": "right", "how": "default", "sure": 0.0}
        if i in read:
            out[name]["read"] = read[i][0]
    return out


def _persons(kept, dec, pl, job: TennisSettings, sps: float):
    """Padel: which of the four each slot follows, moment by moment (padel/people.py)."""
    from .people import People

    sides_at = np.full((pl.pos.shape[1], 2), -1, int)
    before = 0
    for (p, _), bef in zip(kept, dec.before):
        near = 0 if bef.end_of(0) == 0 else 1
        sides_at[before : p.f1 + 1] = near, 1 - near
        before = p.f1 + 1
    named = None if job.players_t is None else job.players_t - (job.trim[0] if job.trim else 0.0)
    return People(pl, [p for p, _ in kept], sides_at, sps, job.players, job.player_hands, job.hands, named)


def build(points, rallies, pl, cam, court, job: TennisSettings, sps: float, meta: dict, step: int) -> dict:
    """match.json from the points read: the owner's corrections, the score, the sides of every hit, the shots, the
    statistics and the advice."""
    fmt = job.fmt()
    clues, kept = [], []
    open_score = PADEL and not job.score_start and not any(p.last.board_end is not None for p in points)
    for p in points:
        t0 = p.f0 / sps
        ov = _override(job.point_overrides, t0) or {}
        if ov.get("ignore"):
            continue
        c = Clue(**events.point_clue(p))
        if open_score:
            # Unknown initial game score. A change of ends or an unexpected
            # serving box should not reverse observed point winners.
            c.server_sure, c.deuce_sure = 0.52, 0.51
        if ov.get("winner") in SIDES:
            c.fixed = SIDES.index(ov["winner"])
        clues.append(c)
        kept.append((p, ov))
    for c, s in zip(clues, who.swapped(pl, [(p.f0, p.f1) for p, _ in kept])):
        if s is not None:
            c.swapped, c.swapped_sure = s
            if open_score:
                c.swapped_sure = min(c.swapped_sure, 0.53)
    dec = decode(clues, fmt, job.start())
    hands = _hands(kept, dec, pl, job, sps)
    persons = _persons(kept, dec, pl, job, sps) if PADEL and kept else None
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
        by_slot = {s: hands[SIDES[side_at_end[int(pl.side[s])]]]["hand"] for s in range(k)}
        for r in p.rallies:
            shots.classify(r, pl, by_slot, sps, persons.hand_of if persons else None)
            if PADEL:
                from .corrections import relabel

                relabel(r.hits, ov.get("shots") or {}, sps)
        first = p.rallies[0]
        won = bef.end_of(w) if w >= 0 else None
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
                "winner_end": won,
                **({"incomplete": True} if PADEL and p.last.incomplete else {}),
                **({"broadcast_winner_end": p.last.board_end} if PADEL and p.last.board_end is not None else {}),
                "how": "corrected" if ov.get("winner") else _how(p, won),
                "outcome": p.last.outcome,
                "sure": 0.5 if _doubted(p, won) else round(float(p.last.sure), 2),
                "corrected": bool(ov.get("winner")),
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
                        "hits": [
                            dict(h.to_json(sps), side=h.side, **({"player": persons.of(h)} if persons else {}))
                            for h in r.hits
                        ],
                    }
                    for r in p.rallies
                ],
            }
        )
        hits_by_point.append(hits)
    st = stats.compute(pts_json, hits_by_point, pl, sps, job.pps)
    final = dec.after[-1] if dec.after else (job.start()[0])
    names = [job.names[i] if i < len(job.names) and job.names[i] else f"{SIDES[i]}" for i in (0, 1)]
    if PADEL:
        from .names import pair_names

        names = pair_names(job.names, job.players)
    return {
        "format": "nitomatch.match",
        "sport": SPORT,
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
        **({"players": job.players} if PADEL and job.players else {}),
        "level": job.level,
        "hands": hands,
        **(persons.to_json(hits_by_point) if persons else {}),
        "points": pts_json,
        "score": final.to_json(),
        "stats": st,
        "heatmap": stats.heatmap(pl, sides_at, job.pps),
        "advice": advice.advise(st, job.level),
        "settings": {k: getattr(job, k) for k in TennisSettings.__dataclass_fields__},
    }
