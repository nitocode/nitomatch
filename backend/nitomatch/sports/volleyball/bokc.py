"""Volleyball vA: bokc's work on volleyball (nitocode/nitomatch#13) inside this analysis. The app offers it as a
sport of its own ("Volleyball vA") beside ours ("Volleyball vB", the default), so both can be used and compared;
a match keeps the version it was created with (info.json `"engine": "va"`, none or "vb" for ours).

What is his, as he left it:
  - the players are followed by the shared tracker (nitobad.tracker), set for volleyball as his pull requests
    allow: the court's size (#16), the people who stand still by the lines left out (#29), one outfit per side
    of the net (#31), no partner swap fix since team-mates wear one kit (#39); a fixed number of players per
    side (2 on the beach, 6 indoors, the number his tracker was not made for), each one an identity; when no
    frame shows them all, a start with those one frame shows, the others taken up as they appear, and each
    slot's position smoothed (TrackerConfig.partial_start and position_smoothing);
  - the ball is found by TrackNetV3 fine-tuned on beach volleyball (#40, public weights, heatmap threshold 0.3,
    with the shuttle's InpaintNet since it ships none), one place per picture of the video; on an indoor court,
    once downloaded, by the same network taught further on 12 indoor venues (`ball_model`).
What stays ours, since he has none of it: the court marked (his court.py and lens.py, in both), the camera
followed when it turns (motion.py), the people detected (detect.py), the steady paths and the jumps
(players.settle), the ball's flights, the rallies, the touches, the score, the statistics. The shirt numbers
are read as for ours (numbers.py) and put back the team-mates his tracker exchanged (numbers.repair_slots); no
line-up.

`read` reads the video once more (the ball, and a colour histogram of each person as his tracker wants it) into
bokc.npz; `players` and `ball` then give build() what players.read and follow_ball give it otherwise."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import ball as balls
from . import motion, players
from . import numbers as shirts
from .calibration import Calibration

CACHE = "bokc.npz"
VERSION = 1
THRESHOLD = 0.3  # the heatmap threshold bokc measured the beach weights with
SMOOTHING = (0.3, 0.05)  # TrackerConfig.position_smoothing as bokc measured it on 10 indoor venues (#13)
GAP_ROWS = 3  # TrackNet's ball lost this many frames read in a row: a new piece of path


BALL_MODELS = {  # TrackNet's weights for the ball, by the court they were taught on
    "beach": "tracknetv3-beach-volleyball",
    "indoor": "tracknetv3-indoor-volleyball",
}
# The longest gap InpaintNet (taught on a shuttle) fills, seconds, by the kind of court. On 12 indoor venues,
# 0.6 s put about as many balls in the wrong place as in the right one: 0.2 s raises the share of right balls
# from 0.68 to 0.78, with the indoor weights as with the beach ones, for 2 or 3 points fewer found. Not measured
# on a beach court: kept as it was.
INPAINT_S = {"beach": 0.6, "indoor": 0.2}
FILL_ROWS = 8  # vB's ball fills a gap of TrackNet's if a ball TrackNet sees is this many frames read away at most,
FILL_PX = 15.0  # and at most this far from it (reference pixels a frame read, at 1280 pixels wide)


def ball_model(info: dict | None) -> str:
    """The ball weights a match is read with: the indoor ones for an indoor court once downloaded (on 12 indoor
    venues never seen they find 63 % of the moving balls, the beach ones 48 %), else the beach ones."""
    from nitobad.config import MODELS_DIR

    if court_kind(info) == "indoor" and (MODELS_DIR / BALL_MODELS["indoor"] / "TrackNet_best.pt").is_file():
        return "indoor"
    return "beach"


def court_kind(info: dict | None) -> str:
    """ "beach" when the match says so, else "indoor"."""
    return "beach" if ((info or {}).get("court") or {}).get("kind") == "beach" else "indoor"


def weights(model: str = "beach") -> tuple[Path, Path]:
    from nitobad.config import MODELS_DIR

    return (
        MODELS_DIR / BALL_MODELS[model] / "TrackNet_best.pt",
        MODELS_DIR / "tracknetv3" / "InpaintNet_best.pt",
    )


def _info(folder: Path) -> dict:
    try:
        return json.loads((Path(folder) / "info.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def chosen(info: dict | None) -> bool:
    """Is this match analysed with bokc's work (vA)?"""
    return (info or {}).get("engine") == "va"


def _stamp(found: dict) -> str:
    return f"{VERSION}:{len(found['frame'])}:{len(found['p_frame'])}"


def load(folder: Path, found: dict) -> dict | None:
    path = Path(folder) / CACHE
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        if str(data["stamp"]) != _stamp(found):
            return None
        # read with other ball weights than the match would get now (the indoor ones downloaded since): again
        info = _info(folder)
        made_with = str(data["model"]) if "model" in data.files else "beach"
        if made_with != ball_model(info):
            return None
        # or with InpaintNet over other gaps than the court now gets
        inpainted = float(data["inpaint_s"]) if "inpaint_s" in data.files else 0.6
        if inpainted != INPAINT_S[court_kind(info)]:
            return None
        return {"ball": data["ball"].astype(float), "app": data["app"].astype(np.float32)}


def wanted(folder: Path, found: dict) -> bool:
    return load(folder, found) is None


def read(video: Path, folder: Path, found: dict, say=print) -> Path:
    """The ball on every picture of the video (TrackNet) and each person's colours (his appearance), saved."""
    from nitobad.detect import appearance
    from nitobad.shuttle import ShuttleTracker

    info = _info(folder)
    model, gap_s = ball_model(info), INPAINT_S[court_kind(info)]
    tracknet, inpaint = weights(model)
    for path in (tracknet, inpaint):
        if not path.is_file():
            raise RuntimeError(
                f"volleyball vA needs {path}: run `python scripts/download_models.py --beach-volleyball` once"
                " (and `--indoor-volleyball` for indoor courts)"
            )
    say(f"bokc: ball (TrackNet {model} volleyball)")
    tracker = ShuttleTracker(tracknet, inpaint, THRESHOLD)
    ball = tracker.track(Path(video), progress=lambda f: None, inpaint_s=gap_s)
    say("bokc: the players' colours")
    frames = found["frame"]
    p_frame, boxes, points = found["p_frame"], found["p_box"].astype(float), found["p_points"].astype(float)
    order = np.argsort(p_frame, kind="stable")
    bounds = np.searchsorted(p_frame[order], frames)
    ends = np.searchsorted(p_frame[order], frames, side="right")
    app = np.full((len(p_frame), 144), 1 / 144, np.float32)
    capture = cv2.VideoCapture(str(video))
    try:
        number, row = 0, 0
        while row < len(frames):
            ok = capture.grab()
            if not ok:
                break
            if number == frames[row]:
                ok, frame = capture.retrieve()
                if ok:
                    for k in order[bounds[row] : ends[row]]:
                        seen = appearance(frame, boxes[k], points[k])
                        if seen is not None:
                            app[k] = seen
                row += 1
                if row % 600 == 0:
                    say(f"  frame {number}")
            number += 1
    finally:
        capture.release()
    out = Path(folder) / CACHE
    part = out.with_name(out.name + ".part.npz")
    np.savez_compressed(
        part,
        stamp=np.array(_stamp(found)),
        model=np.array(model),
        inpaint_s=np.array(gap_s),
        ball=ball.astype(np.float32),
        app=app.astype(np.float16),
    )
    part.replace(out)
    return out


def players_of(
    found: dict, calibration: Calibration, cache: dict, readings: dict | None = None
) -> tuple[players.People, players.Roster]:
    """The players as bokc's tracker follows them: one fixed slot per player, his settings for volleyball; with
    the shirt numbers read (`readings`, numbers.py), team-mates exchanged put back and each slot's number."""
    from nitobad.detect import Detection
    from nitobad.tracker import (
        STATIC_RADIUS_M,
        TrackerConfig,
        find_init_frame,
        find_partial_start,
        pick_players,
        static_spots,
        track,
    )

    fps = found["meta"]["fps"] / found["meta"]["stride"]
    people = players.place(found, calibration)
    rows = len(found["frame"])
    court = calibration.court
    per_side = 6 if court.attack_lines else 2
    points = found["p_points"].astype(float)
    conf = found["p_conf"].astype(float)
    all_dets: list[list] = [[] for _ in range(rows)]
    index: list[list[int]] = [[] for _ in range(rows)]
    for k in np.argsort(people.row, kind="stable"):
        if people.view[k] < 0 or not np.isfinite(people.floor[k]).all():
            continue
        row = int(people.row[k])
        all_dets[row].append(
            Detection(
                bbox=people.box[k],
                conf=float(conf[k]),
                kpts=points[k],
                foot_img=people.feet[k],
                court=people.floor[k].astype(float),
                app=cache["app"][k],
            )
        )
        index[row].append(int(k))
    dims = {"court_width": court.width, "court_length": court.length, "net_y": court.net_y}
    cfg = TrackerConfig(
        players_per_side=per_side,
        fps=fps,
        ignore_static_officials=True,
        one_outfit_per_side=True,
        fix_swaps=False,
        partial_start=True,
        position_smoothing=SMOOTHING,
        **dims,
    )
    # his rule for the officials who stand still by the lines, applied before the players of the first frame are
    # picked (his tracker would refuse one of them standing there): what the tracker then sees is the same
    spots = static_spots(all_dets, cfg)
    for row in range(rows):
        keep = [
            i for i, d in enumerate(all_dets[row]) if all(np.hypot(*(d.court - s)) >= STATIC_RADIUS_M for s in spots)
        ]
        all_dets[row] = [all_dets[row][i] for i in keep]
        index[row] = [index[row][i] for i in keep]
    cfg.ignore_static_officials = False
    gap = max(1, int(round(0.5 * fps)))
    start = find_init_frame(all_dets, per_side, preferred=0, gap=gap, **dims)
    if start is None:  # from behind an end line, part of the far team is always hidden
        start, known = find_partial_start(all_dets, cfg), None
    else:
        known = pick_players(all_dets, start, per_side, False, court.width, court.length, court.net_y, gap)
    assign = track(all_dets, cfg, start, known)
    people.track = np.full(len(people.row), -1, np.int32)
    for slot in range(assign.shape[0]):
        for row in np.flatnonzero(assign[slot] >= 0):
            people.track[index[row][assign[slot, row]]] = slot
    people.track, numbered, moved = shirts.repair_slots(people.track, people.row, people.floor, per_side, readings, fps)
    if moved:
        print(f"bokc: team-mates put back by their shirt numbers on {moved} frames ({moved / fps:.1f} s)")
    players.settle(people, calibration, fps)
    people.player = people.track.copy()
    people.team = np.where(people.track >= 0, people.track // per_side, -1).astype(np.int32)
    roster = players.Roster([], [], [], [], [None, None])
    for slot in range(2 * per_side):
        side = slot // per_side
        colours = people.shirt[people.track == slot]
        colours = colours[colours.sum(axis=1) > 0]
        roster.ids.append(f"{'AB'[side]}{slot % per_side + 1}")
        roster.team.append(side)
        roster.libero.append(False)
        roster.colour.append(tuple(float(c) for c in (np.median(colours, axis=0) if len(colours) else np.zeros(3))))
        roster.number.append(numbered.get(slot))
    for side in (0, 1):
        colours = people.shirt[(people.team == side) & (people.shirt.sum(axis=1) > 0)]
        if len(colours):
            roster.team_colour[side] = tuple(float(c) for c in np.median(colours, axis=0))
    return people, roster


def ball_of(found: dict, cache: dict, fill: balls.Path | None = None) -> balls.Path:
    """The ball where TrackNet sees it, on the frames read, put on each view's reference picture; a piece of path
    ends where it is lost for a moment or the view changes. Where TrackNet loses it, `fill` (vB's path, ball.path)
    carries a piece on when its ball is near one TrackNet sees a few frames before or after (`_fill`)."""
    frames = found["frame"]
    rows = len(frames)
    view, warp, _ = motion.views(found)
    seen = cache["ball"]
    inside = np.clip(frames, 0, len(seen) - 1)
    here = seen[inside]
    visible = (here[:, 2] > 0) & (frames < len(seen))
    ref, ok = balls._on_reference(here[:, :2], np.arange(rows), view, warp)
    ok &= visible
    out = balls.Path(np.full((rows, 2), np.nan), np.zeros(rows), view, np.full(rows, -1, np.int32))
    out.xy[ok] = ref[ok]
    out.conf[ok] = 1.0
    number, first, last = 0, None, None
    for row in np.flatnonzero(ok):
        if last is not None and (row - last > GAP_ROWS or view[row] != view[last]):
            if (ok[first : last + 1]).sum() >= balls.MIN_CHAIN:
                out.chain[first : last + 1] = number
                number += 1
            else:
                out.xy[first : last + 1] = np.nan
                out.conf[first : last + 1] = 0.0
            first = None
        if first is None:
            first = row
        last = row
    if first is not None:
        if (ok[first : last + 1]).sum() >= balls.MIN_CHAIN:
            out.chain[first : last + 1] = number
        else:
            out.xy[first : last + 1] = np.nan
            out.conf[first : last + 1] = 0.0
    if fill is not None:
        _fill(out, fill, FILL_PX * float((found.get("meta") or {}).get("width") or 1280) / 1280)
    return out


def _fill(out: balls.Path, other: balls.Path, px: float) -> None:
    """Where `out` has no ball, `other`'s ball when it carries one of `out`'s pieces on: within `px` a frame read of
    a ball `out` has at most FILL_ROWS frames read before or after, on the same view; it joins that piece. Only a
    ball that goes on from TrackNet's is taken, never one vB starts alone (on 12 indoor venues: 2 points more of
    the moving balls found, the share of right ones unchanged; most where the camera pans, which TrackNet's still
    background does not follow)."""
    have = out.chain >= 0
    rows = len(have)
    for row in np.flatnonzero(~have & (other.chain >= 0) & np.isfinite(other.xy).all(axis=1)):
        for step in range(1, FILL_ROWS + 1):
            near = [
                r
                for r in (row - step, row + step)
                if 0 <= r < rows
                and have[r]
                and out.view[r] == out.view[row]
                and np.hypot(*(out.xy[r] - other.xy[row])) <= px * step
            ]
            if near:
                out.xy[row], out.conf[row], out.chain[row] = other.xy[row], other.conf[row], out.chain[near[0]]
                break
