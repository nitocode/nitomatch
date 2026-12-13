"""From what was read in the video to the session's results: match.json.

`results` puts the pieces together for a whole video: the actions of every sequence (actions.py), the replays
marked, the owner's corrections applied, the notes on each action, the statistics (stats.py) and the advice
(advice.py). It reads two files of the run folder, scan.json (the sequences and views) and detections.npz (what
the detectors saw), and the session's own settings; it needs neither the video nor a graphics card, and takes a
few seconds: it runs again after every correction, every goal marked.

Besides match.json (NitoMatch's public format, `sport` "goalkeeper": docs/match-format.md) it writes tracks.npz:
the goalkeeper's box and points and the ball on every frame, for the interface to draw over the video.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

from .. import __version__
from . import actions as acts
from . import advice, detect, measure, stats
from .goal import goal_of
from .keeper import HEIGHT_M

FORMAT = "nitomatch.match"
FORMAT_VERSION = "0.9"
SPORT = "goalkeeper"
HEIGHT_RANGE_M = (1.0, 2.2)


def height_of(value) -> float:
    """The goalkeeper's height in metres, from what the session says (metres or centimetres); 1.80 when not
    given or not a height."""
    try:
        height = float(value)
    except (TypeError, ValueError):
        return HEIGHT_M
    if height > 3:
        height /= 100.0
    return height if HEIGHT_RANGE_M[0] <= height <= HEIGHT_RANGE_M[1] else HEIGHT_M


def definitions() -> dict:
    """The thresholds the figures of the file were computed with."""
    from . import ballpath, moves

    return {
        "set_speed_ms": acts.SET_SPEED,
        "set_window_s": acts.SET_S,
        "estimated_reaction_s": acts.REACTION_S,
        "dive_sideways_m": moves.DIVE_M,
        "ball_held_s": ballpath.HELD_S,
        "ball_near_m": ballpath.NEAR_M,
        "reach_standing_m": acts.REACH_M,
        "ground_trust": measure.TRUST,
    }


def results(folder: Path, session: dict, say=print) -> dict:
    """The document of a session, from its run folder (scan.json, detections.npz) and its settings:
    {name, date, goalkeeper: {name, height_m}, goal: {format | width_m, height_m}, video: {name},
    views: {"<view id>": {"fit": camera.to_json(...)}}, pins: [{frame, x, y}], corrections: [...]}.
    Also writes tracks.npz in the folder."""
    scan = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
    data = detect.read(folder / "detections.npz")
    fps = data["meta"]["fps"]
    goal = goal_of(session.get("goal"))
    keeper = session.get("goalkeeper") or {}
    height_m = height_of(keeper.get("height_m"))
    saved = session.get("views") or {}
    corrections = [c for c in session.get("corrections") or [] if isinstance(c, dict)]
    pins = [(int(p["frame"]), float(p["x"]), float(p["y"])) for p in session.get("pins") or []]
    marks = [
        {"t": c["t"], **{k: c["set"][k] for k in ("strike_s", "origin_px") if c["set"].get(k) is not None}}
        for c in corrections
        if isinstance(c.get("set"), dict) and ("strike_s" in c["set"] or "origin_px" in c["set"])
    ]
    found, tracks = [], []
    seconds = 0.0
    for item in scan["sequences"]:
        if item.get("skip"):
            continue
        seconds += item["end_s"] - item["start_s"]
        view = measure.View.load((saved.get(str(item.get("view"))) or {}).get("fit"))
        read = acts.sequence(data, item, goal, height_m, view, pins, marks)
        found.extend(read["actions"])
        if read["body"] is not None:
            tracks.append((item["id"], read))
    found.sort(key=lambda action: action["t"])
    for number, action in enumerate(found, start=1):
        action["id"] = f"a{number}"
    if len(scan["sequences"]) > 1:  # an edited video: the same move may be shown twice
        acts.mark_replays(found, {item["id"]: item.get("view") for item in scan["sequences"]})
    for action in found:
        action.pop("_path", None)
    found = acts.correct(found, corrections)
    for number, action in enumerate(found, start=1):
        action.setdefault("id", f"u{number}")
        action["frame"] = int(round(action["t"] * fps))
        action["notes"] = advice.notes(action, goal)
    counted = stats.compute(found, seconds, goal.hold_s)
    kept = stats.counted(found)
    counted.update(advice.judged(kept, goal))
    say(f"  {len(found)} actions: {counted['saves']} saves, {counted['goals']} goals, {counted['unknown']} to confirm")
    write_tracks(folder / "tracks.npz", tracks)
    video = session.get("video") or {}
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "sport": SPORT,
        "generator": {"name": "nitomatch", "version": __version__},
        "definitions": definitions(),
        "match": {
            "name": session.get("name"),
            "date": session.get("date") or date.today().isoformat(),
            "goal": goal.to_json(),
            "sources": [
                {
                    "name": video.get("name"),
                    "fps": round(fps, 3),
                    "width": data["meta"]["width"],
                    "height": data["meta"]["height"],
                    "duration_s": scan.get("duration_s"),
                    "analysed_s": round(seconds, 1),
                }
            ],
            "sequences": [
                {k: item.get(k) for k in ("id", "start_s", "end_s", "view", "skip")} for item in scan["sequences"]
            ],
            "views": [
                {
                    "id": view["id"],
                    "seconds": view["seconds"],
                    "marked": bool((saved.get(str(view["id"])) or {}).get("fit")),
                    "camera": ((saved.get(str(view["id"])) or {}).get("fit") or {}).get("camera"),
                }
                for view in scan["views"]
            ],
        },
        "players": [
            {
                "id": "goalkeeper",
                "name": keeper.get("name") or None,
                "height_m": height_m,
                "stats": counted,
            }
        ],
        "advice": advice.advise(counted, goal),
        "events": found,
    }


def write_tracks(path: Path, tracks: list) -> Path:
    """tracks.npz: for every frame analysed where the goalkeeper was followed, `frame`, `sequence`, `box` (4),
    `points` (17 x 2, NaN when unseen), `state` (1 up, -1 down), `ball` (x, y, width; NaN when unseen)."""
    frames, sequences, boxes, points, states, balls = [], [], [], [], [], []
    for number, read in tracks:
        body, ball = read["body"], read["ball"]
        frames.append(body.frame)
        sequences.append(np.full(len(body.frame), number))
        boxes.append(body.box)
        points.append(body.points)
        states.append(read["state"])
        balls.append(np.c_[ball.centre, ball.width])
    part = path.with_name(path.name + ".part.npz")
    np.savez_compressed(
        part,
        frame=np.concatenate(frames).astype(np.int32) if frames else np.zeros(0, np.int32),
        sequence=np.concatenate(sequences).astype(np.int32) if frames else np.zeros(0, np.int32),
        box=np.concatenate(boxes).astype(np.float32) if frames else np.zeros((0, 4), np.float32),
        points=np.concatenate(points).astype(np.float32) if frames else np.zeros((0, 17, 2), np.float32),
        state=np.concatenate(states).astype(np.int8) if frames else np.zeros(0, np.int8),
        ball=np.concatenate(balls).astype(np.float32) if frames else np.zeros((0, 3), np.float32),
    )
    part.replace(path)
    return path


def write(document: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    part.replace(path)
    return path
