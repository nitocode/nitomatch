"""The whole table tennis analysis of one video: detect -> players and ball -> rallies -> score -> strokes ->
statistics and advice -> match.json (and the video with the drawings, hud.py).

Files written in the job's folder:
    ball.npz, people.pkl  detection caches (detect.py): what takes the minutes, computed once
    events.pkl            the rallies read (cache.py): what a correction starts from, without the video
    tracks.npz            the players (table metres, picture boxes) and the ball in the picture, every frame:
                          seen, or worked out from its flight (whereabouts.py)
    match.json            the results (schema/table_tennis.match.schema.json)
    output.mp4            the video with the drawings (hud.py)

Everything after the detection takes seconds: a correction of the results (a point's winner, a rally that is not a
point, the starting score, the names) runs it again from the caches (`render=False`).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from nitobad.cancel import Background, checkpoint
from nitobad.outputs import whole
from nitobad.video import drop_cuts, probe, read_frame

from . import advice, board, cache, events, shots, stats, who
from .camera import Camera, orient
from .detect import detect_video, detected, took, work_scale
from .players import follow
from .reading import BOUNCE, HIT, SERVE, SERVED, Eye
from .scoring import Clue, Format, Score, decode, started
from .table import BALL_R, LENGTH, NET_H, NET_Y, WIDTH, Table, zone
from .whereabouts import whereabouts

Progress = Callable[[str, float], None]
VERSION = 6  # of the events cache
BOARD_SURE = 0.95  # of who won a point, when the umpire's board says so too
FORMAT_VERSION = "1.0"  # of match.json: a minor change only adds fields
SIDES = ("A", "B")
STEP_NAMES = {SERVE: "serve", SERVED: "bounce", BOUNCE: "bounce", HIT: "hit"}


def _noop(stage: str, frac: float) -> None:
    pass


@dataclass
class TableTennisSettings:
    corners: list[list[float]]  # the table's, in pixels of the video, in any order
    corners_t: float | None = None  # the time of the picture they were clicked on, in the whole video
    names: list[str] = field(default_factory=lambda: ["", ""])  # player A, B
    end_at_start: str = ""  # "A" | "B": who plays from end 0 (nearest to the camera, or on the left) at the start
    games_to_win: int = 3
    points: int = 11
    score_start: dict = field(default_factory=dict)  # {"games": [a, b], "points": [a, b], "server": "A"}
    level: str = "club"
    hands: dict = field(default_factory=dict)  # {"A": "right" | "left"}; missing: read from all their strokes
    trim: list | None = None
    init_time: float = 0.0
    focal: float | None = None  # in pixels of the video
    game_scores: list = field(default_factory=list)  # [[11, 7], [9, 11]]: how the video's first games ended, if known
    point_overrides: dict = field(default_factory=dict)  # {"<t0>": {"winner": "A" | "B"} or {"ignore": true}}
    hud: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> TableTennisSettings:
        s = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        if not isinstance(s.corners, list) or len(s.corners) != 4:
            raise ValueError("corners: four [x, y] points are needed")
        if s.end_at_start not in ("", *SIDES):
            raise ValueError("end_at_start: A, B or empty")
        if s.level not in advice.LEVELS:
            raise ValueError(f"level: one of {', '.join(advice.LEVELS)}")
        s.known()  # raises on a bad format, or a score no game ends at
        return s

    def fmt(self) -> Format:
        return Format(int(self.games_to_win), int(self.points))

    def known(self) -> list[tuple[int, int]]:
        fmt = self.fmt()
        got = [(int(a), int(b)) for a, b in self.game_scores or []]
        if not all(fmt.ends_at(a, b) for a, b in got):
            raise ValueError("game_scores: a game cannot end like this")
        return got

    def start(self) -> list[Score]:
        ss = self.score_start or {}
        server = SIDES.index(ss["server"]) if ss.get("server") in SIDES else None
        near = SIDES.index(self.end_at_start) if self.end_at_start in SIDES else None
        return started(self.fmt(), ss.get("games") or (0, 0), ss.get("points") or (0, 0), server, near)


def _override(overrides: dict, t0: float) -> dict:
    for k, v in overrides.items():
        try:
            if abs(float(k) - t0) <= 0.6:
                return v
        except ValueError:
            continue
    return {}


def _events_key(job: TableTennisSettings) -> dict:
    """What the rallies read depend on: the rest (names, score, corrections, level) only changes match.json."""
    return {"v": VERSION, "corners": job.corners, "corners_t": job.corners_t, "focal": job.focal, "trim": job.trim}


def _kept(out_dir: Path, job: TableTennisSettings, older: bool = False) -> dict | None:
    """The rallies already read for these settings, None when they have to be read from the video. `older`: those an
    older version read will do."""
    got = cache.load(out_dir)
    key = _events_key(job)
    if got and older:
        key["v"] = got["key"].get("v")
    return got if got and got["key"] == key else None


def _placed(out_dir: Path) -> bool:
    """Whether the ball's places are those the rallies tell (whereabouts.py): older analyses kept the draft."""
    try:
        with np.load(out_dir / "tracks.npz") as z:
            return "ball_guessed" in z
    except (OSError, ValueError):
        return False


def at_work_size(source, job: TableTennisSettings) -> tuple[np.ndarray, np.ndarray, Table, Camera]:
    """(the picture the corners were clicked on, at the size of the analysis; its corners; the table; the camera)."""
    ref = read_frame(source, job.corners_t or 0.0)
    usual = work_scale(ref.shape[0])
    got = _at_scale(ref, usual, job)
    k = work_scale(ref.shape[0], smallest_ball(got[-1]))
    return got if k == usual else _at_scale(ref, k, job)


def smallest_ball(cam: Camera) -> float:
    """The ball's width (pixels) at the end of the table where it looks the smallest."""
    ends = np.array([[WIDTH / 2, y, 0.0] for y in (0.0, LENGTH)])
    return 2 * BALL_R * min(Eye(cam).scale(p) for p in ends)


def _at_scale(ref: np.ndarray, k: float, job: TableTennisSettings) -> tuple[np.ndarray, np.ndarray, Table, Camera]:
    if k < 1:
        ref = cv2.resize(ref, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = ref.shape[:2]
    corners = orient(np.asarray(job.corners, float) * k, w, h, ref)
    table = Table(corners)
    return ref, corners, table, Camera.calibrate(table, w, h, ref, job.focal * k if job.focal else None)


def read_video(video: Path, out_dir: Path, job: TableTennisSettings, progress: Progress = _noop, source=None) -> dict:
    """Detections (cached by detect.py), players, ball and rallies (cached in events.pkl): what build() needs."""
    got = _kept(out_dir, job)
    # The ball of an older analysis is placed again from its detections. Without them (a match brought from a bundle) the
    # whole video would be read again, hours without a graphics card, for a correction the ball drawn has no part in.
    if got is not None and (_placed(out_dir) or not detected(out_dir)):
        progress("detect", 1.0)
        if "board" not in got and board.WEIGHTS.exists():  # not looked for the first time
            got["board"] = board.looks(video)
            cache.save(out_dir, got)
        return got
    # the umpire's board is read meanwhile: it asks nothing of the graphics card, which the detection waits for
    reads = Background(board.looks, video) if board.WEIGHTS.exists() else None
    try:
        got = _rallies(video, out_dir, job, progress, source)
        if reads:
            got["board"] = reads.result()
    finally:
        if reads:
            reads.stop()
    cache.save(out_dir, got)
    return got


def _rallies(video: Path, out_dir: Path, job: TableTennisSettings, progress: Progress, source) -> dict:
    """What `read_video` keeps, but for the umpire's board."""
    meta = probe(video)
    ref, _, table, cam = at_work_size(source or video, job)
    seen = detect_video(video, cam, table.image_corners, ref, out_dir, progress)
    checkpoint()
    progress("track", 0.0)
    pl = follow(seen.people, seen.people_frames, seen.n, cam, seen.fps)
    progress("track", 0.3)
    checkpoint()
    reach = events.reach_px(cam, seen.fps)
    parts, zone = events.follow_ball(seen, cam, reach)
    got_rallies = events.rallies(parts, zone, seen.ball, pl, cam, seen.fps, reach)
    eye = Eye(cam)
    metre = eye.scale(np.array([WIDTH / 2, NET_Y, 0.0]))
    ball = whereabouts(parts, got_rallies, seen.ball, eye, seen.fps, metre)
    with whole(out_dir / "tracks.npz") as new:
        np.savez_compressed(
            new,
            **pl.arrays(),
            ball_xy=ball.xy.astype(np.float32),
            ball_seen=ball.seen,
            ball_guessed=ball.guessed,
            to_cur=seen.shake.to_cur if seen.shake.moving else np.zeros((0, 3, 3)),
            fps=seen.fps,
            size=np.array([seen.width, seen.height]),
        )
    progress("track", 0.8)
    checkpoint()
    return {"key": _events_key(job), "meta": meta, "table": table, "cam": cam, "players": pl, "fps": seen.fps,
           "size": [seen.width, seen.height], "rallies": got_rallies}  # fmt: skip


def analyse(video: Path, out_dir: Path, job: TableTennisSettings, progress: Progress = _noop, source=None, got=None):
    """match.json of a video (already cut to the part analysed). `got`: the rallies already read (`read_video`)."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    got = got or read_video(video, out_dir, job, progress, source)
    progress("track", 0.85)
    match = build(got, job)
    # the detections may be older than this run, and take most of the time: they say theirs themselves
    match["timings"] = {"analyse_s": round(time.time() - t_start, 1), **took(out_dir)}
    _write(out_dir, match)
    progress("track", 1.0)
    return match


def _write(out_dir: Path, match: dict) -> None:
    with whole(out_dir / "match.json") as new:
        new.write_text(json.dumps(match, ensure_ascii=False), encoding="utf-8")


def part_analysed(video: Path, out_dir: Path, job: TableTennisSettings, progress: Progress = _noop):
    """The part of the video chosen, cut once then kept (the video itself when it is all of it), and the second of the
    whole video it starts at."""
    from nitobad.pipeline import trim_bounds, trimmed_video

    bounds = trim_bounds(job, probe(video)["duration_s"])  # type: ignore[arg-type]
    if bounds is None:
        return video, 0.0
    return trimmed_video(Path(video), out_dir, *bounds, progress), bounds[0]


def run(video: Path, out_dir: Path, settings: dict, progress: Progress = _noop, render: bool = True) -> dict:
    """The job's analysis (jobs.py): the part of the video chosen, match.json, and the drawn video unless `render` is
    False (a correction: the results again from the caches, in about a second)."""
    job = TableTennisSettings.from_dict(settings)
    source = video
    before = {}
    if (out_dir / "match.json").exists():
        try:
            before = json.loads((out_dir / "match.json").read_text(encoding="utf-8"))
        except Exception:
            pass
    got = None if render or not before.get("video") else _kept(out_dir, job, older=True)
    if got is not None:
        # a correction: the video is not needed (it may not even be here, bundle.py), nor what is read better since
        match = analyse(Path(video), out_dir, job, progress, got=got)
        match["video"]["offset_s"] = before["video"].get("offset_s", 0.0)
        match["video"]["source"] = before["video"].get("source")
    else:
        video, offset = part_analysed(video, out_dir, job, progress)
        match = analyse(Path(video), out_dir, job, progress, source)
        match["video"]["offset_s"] = offset
        match["video"]["source"] = Path(source).name if not str(source).startswith("http") else None
    drawn = (before.get("timings") or {}).get("render_s")
    if not render and drawn is not None:
        match["timings"]["render_s"] = drawn  # the video on disk is the previous run's
    _write(out_dir, match)
    if render:
        from .hud import render as draw

        t = time.time()
        draw(Path(video), out_dir, match, job.hud, out_dir / "output.mp4", progress)
        match["timings"]["render_s"] = round(time.time() - t, 1)
        _write(out_dir, match)
        if not Path(video).name.startswith("trim_"):
            drop_cuts(out_dir)
    return match


# ------------------------------------------------------------- match.json
def clue_of(r: events.Rally, before: events.Rally | None, fps: float) -> Clue:
    """What a rally says to the score."""
    seen = sum(1 for e in r.events if not e.hidden)
    point = 0.97 if seen >= 5 else 0.9 if seen >= 3 else 0.6
    if len(r.strokes) <= 2:
        point = min(point, 0.85)  # a let, a serve played again, the ball given back: one in seven
    if r.server is None:
        point -= 0.25
    if before is not None and (r.f0 - before.f1) / fps < 2.5:
        point = min(point, 0.55)  # nobody serves again so soon: the ball given back, a replay
    p = None if r.winner is None else (r.sure if r.winner == 0 else 1 - r.sure)
    return Clue(p_end0=p, server_end=r.server, server_sure=r.server_sure, point=point, span=(r.f0 / fps, r.f1 / fps))


def _hands(kept, dec, pl, job: TableTennisSettings) -> dict:
    """Each player's racket hand: the owner's word, else what all their strokes say, else right (nine in ten)."""
    strokes: tuple[list, list] = ([], [])
    for (r, _), bef in zip(kept, dec.before):
        for e in r.events:
            if e.kind in (SERVE, HIT) and not e.hidden:
                kp = _pose(pl, e)
                if kp is not None:
                    strokes[0 if bef.end_of(0) == e.end else 1].append((e, kp))
    out = {}
    for i, name in enumerate(SIDES):
        read = shots.racket_hand(strokes[i])
        if job.hands.get(name) in ("left", "right"):
            out[name] = {"hand": job.hands[name], "how": "given", "sure": 1.0}
        elif read and read[1] >= 0.6:
            out[name] = {"hand": read[0], "how": "read", "sure": read[1]}
        else:
            out[name] = {"hand": "right", "how": "default", "sure": 0.0}
    return out


def _pose(pl, e) -> np.ndarray | None:
    slot = pl.slots(e.end)[0]
    f = int(round(e.f))
    for d in (0, 1, -1, 2, -2, 3, -3):
        if 0 <= f + d < pl.kpts.shape[1] and np.isfinite(pl.kpts[slot, f + d, 0, 0]):
            return pl.kpts[slot, f + d]
    return None


def _r(v, digits: int = 2):
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def _hits(r: events.Rally, bef: Score, pl, hands: dict, eye: Eye, table: Table, size, fps: float) -> list[dict]:
    """The strokes of a rally, as match.json gives them."""
    w, h = size
    out: list[dict] = []
    first = next((e for e in r.events if e.kind in (SERVE, HIT)), None)
    # the serve may not have been seen: the score says who served
    shift = 1 if first is not None and first.kind == HIT and bef.end_of(bef.server) != first.end else 0
    for i, e in enumerate(r.events):
        if e.kind not in (SERVE, HIT):
            continue
        side = 0 if bef.end_of(0) == e.end else 1
        land = r.events[i + 1] if i + 1 < len(r.events) else None
        if e.kind == SERVE and i + 2 < len(r.events):
            land = r.events[i + 2]
        elif e.kind == SERVE:
            land = None
        landing = None
        if land is not None and land.kind == BOUNCE and not land.hidden:
            depth, lane = zone(land.p[0], land.p[1])
            uv = table.to_image(land.p[:2])
            landing = {"x": _r(land.p[0], 3), "y": _r(land.p[1], 3), "t": _r(land.f / fps), "depth": depth,
                       "lane": lane, "at": [_r(uv[0] / w, 4), _r(uv[1] / h, 4)]}  # fmt: skip
        leaves = r.events[i + 1] if e.kind == SERVE and i + 1 < len(r.events) else e
        net = leaves.net_z if leaves.fit >= shots.SEEN else None
        slot = pl.slots(e.end)[0]
        pos = pl.near(slot, int(round(e.f)))
        stroke = climbed = None
        if e.kind == HIT and not e.hidden and pos is not None:
            hand = hands[SIDES[side]]["hand"]
            stroke = shots.side_of(e, pl.kpts[slot], pos, hand, eye, fps)
            climbed = shots.climb(e, pl.kpts[slot], pos, hand, eye, fps)
        n = len(out) + 1 + shift
        out.append(
            {
                "n": n,
                "t": _r(e.f / fps),
                "side": side,
                "end": e.end,
                "kind": "serve" if n == 1 else shots.kind(r.events, i, fps, climbed),
                "stroke": stroke,
                "spin": None if n == 1 else shots.spin(r.events, i),
                "speed_kmh": shots.speed_kmh(e, serve=n == 1),
                "net_clearance_m": _r(net - NET_H if net is not None else None),
                "landing": landing,
                "pos": None if pos is None else [_r(pos[0]), _r(pos[1])],
                "at": [_r(e.xy[0] / w, 4), _r(e.xy[1] / h, 4)],
                "seen": not e.hidden,
            }
        )
    return out


def _path(r: events.Rally, fps: float) -> list[dict]:
    """The ball in space, event by event, for the 3D replay: between two events it flies under `pull`."""
    return [
        {
            "t": _r(e.f / fps, 3),
            "kind": STEP_NAMES[e.kind],
            "end": e.end,
            "p": [_r(v, 3) for v in e.p],
            "pull": _r(e.fall, 1) if e.fit > 0 else None,
            "seen": not e.hidden,
        }
        for e in r.events
    ]


def build(got: dict, job: TableTennisSettings) -> dict:
    """match.json from the rallies read: the owner's corrections, the score, the sides of every stroke, the
    statistics and the advice."""
    pl, fps, meta, table, size = got["players"], got["fps"], got["meta"], got["table"], got["size"]
    fmt, eye = job.fmt(), Eye(got["cam"])
    clues, kept = [], []
    before = None
    for r in got["rallies"]:
        ov = _override(job.point_overrides, r.f0 / fps)
        if ov.get("ignore"):
            continue
        c = clue_of(r, before, fps)
        if ov.get("winner") in SIDES:
            c.fixed = SIDES.index(ov["winner"])
        before = r
        clues.append(c)
        kept.append((r, ov))
    for c, s in zip(clues, who.swapped(pl, [(int(r.f0), int(r.f1)) for r, _ in kept])):
        if s is not None:
            c.swapped, c.swapped_sure = s
    shown = board.shown(got.get("board"), [c.span for c in clues if c.span])
    dec = decode(clues, fmt, job.start(), known=job.known(), board=shown)
    hands = _hands(kept, dec, pl, job)
    points = []
    pending = 0
    for (r, ov), c, w, miss, bef, aft, told in zip(
        kept, clues, dec.winners, dec.missed, dec.before, dec.after, dec.told
    ):
        pending += miss
        if w < 0:  # a rally that is not a point: a let, the ball given back
            continue
        end = bef.end_of(w)
        agrees = r.winner is None or r.winner == end
        hits = _hits(r, bef, pl, hands, eye, table, size, fps)
        if not hits:
            continue
        points.append(
            {
                "id": len(points),
                "t0": _r(r.f0 / fps),
                "t1": _r(r.f1 / fps),
                "server": bef.server,
                "server_end": bef.end_of(bef.server),
                "winner": w,
                "winner_end": end,
                "how": r.how if agrees and not (ov.get("winner") and r.winner is None) else None,
                "sure": 1.0 if ov.get("winner") else _r(max(r.sure if agrees else 0.5, BOARD_SURE if told else 0.0)),
                "corrected": bool(ov),
                "missed_before": pending,
                "score_before": bef.to_json(),
                "score_after": aft.to_json(),
                "slots": {str(s): pl.slots(bef.end_of(s))[0] for s in (0, 1)},
                "strokes": hits[-1]["n"],
                "hits": hits,
                "path": _path(r, fps),
            }
        )
        pending = 0
    final = dec.after[-1] if dec.after else job.start()[0]
    st = stats.compute(points, pl, fps)
    games = max(1, sum(final.games) + int(any(final.points)))
    names = [job.names[i] if i < len(job.names) and job.names[i] else SIDES[i] for i in (0, 1)]
    k = size[1] / meta["height"]
    return {
        "format": "nitomatch.match",
        "sport": "table_tennis",
        "version": FORMAT_VERSION,
        "generator": {"name": "nitomatch"},
        "video": {
            "fps": meta["fps"],
            "width": meta["width"],
            "height": meta["height"],
            "duration_s": meta["duration_s"],
            "trim": job.trim,
        },
        # in fractions of the picture the corners were placed on
        "table": {"corners": [[_r(x / size[0], 4), _r(y / size[1], 4)] for x, y in table.to_json()]},
        "camera": {**got["cam"].to_json(), "scale": round(k, 4)},
        "scoring": fmt.to_json(),
        "names": names,
        "level": job.level,
        "hands": hands,
        "points": points,
        "score": final.to_json(),
        "stats": st,
        "advice": advice.advise(st, job.level, games),
        "settings": {k: getattr(job, k) for k in TableTennisSettings.__dataclass_fields__},
    }
