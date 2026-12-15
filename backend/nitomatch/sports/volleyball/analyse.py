"""The volleyball engine as the application sees it: one function per thing it asks.

A match lives in a folder (app.py writes what the owner says, this module what the analysis finds):

    info.json        name, level, court, teams, players' names (the owner)
    views/<n>.json   the marks clicked on view n's reference picture (the owner)
    review.json      the owner's corrections
    lineup.json      the players the owner confirmed on a picture, and who is not a player (optional)
    detections.npz   people, postures, ball candidates and camera moves of every frame read (detect: the long step)
    pictures/<n>.jpg the reference picture of each view (detect)
    engine.json      what was found from them: players, rallies, touches, before any correction (build: seconds)
    engine.npz       the same per frame: players' places and postures, the ball's (what is drawn over the video)
    match.json       the results, corrections applied, with statistics, advice and highlights (rescore: instant)

So a correction or a name never reads the video again, and a court marked again only runs `build`.
Nothing here imports torch: `detect` loads it when it runs."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from . import __version__

from . import advice as advising
from . import ball as balls
from . import calibration as calibrations
from . import detect as detection
from . import bokc, highlights, lens, motion, players, rallies, score, smooth, stats
from . import numbers as shirts
from .i18n import tr

DETECTIONS, RESULTS, ENGINE, FRAMES = "detections.npz", "match.json", "engine.json", "engine.npz"
LINEUP = "lineup.json"
PICTURES = "pictures"  # the reference picture of each view, kept when the video is read
VERSION = "0.10"
TEAMS = "AB"
MIN_VIEW_S = 2.0  # a view shorter than this is a glimpse (a replay, a close-up): not offered for marking
BACK_ROW_M = 3.2  # an attack hit further than this from the net is a back-row attack
REPLAY_BEFORE_S, REPLAY_AFTER_S = 0.6, 1.2
BETWEEN_S = 2.0  # two touches further apart than this: a touch was missed, no flight is drawn between them
SPEED_KMH = (15.0, 135.0)  # a ball's speed outside these is a flight badly read: not told
POSTURE_HELD = 4  # frames a posture is kept when the next ones were not read
JOINT_OK = 0.2

_CACHE: dict[str, tuple[float, object]] = {}


def _cached(path: Path, load):
    """What `load` reads from a file, kept until the file changes."""
    stamp = path.stat().st_mtime
    held = _CACHE.get(str(path))
    if held is None or held[0] != stamp:
        while len(_CACHE) >= 6:
            _CACHE.pop(next(iter(_CACHE)))
        held = _CACHE[str(path)] = (stamp, load(path))
    return held[1]


def _json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _found(folder: Path) -> dict:
    return _cached(Path(folder) / DETECTIONS, detection.read)


def _hex(bgr) -> str | None:
    if bgr is None or not np.isfinite(np.asarray(bgr, float)).all():
        return None
    b, g, r = (int(np.clip(round(float(v)), 0, 255)) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------------------------------------- the video read


def detect(video: Path, folder: Path, say=print) -> None:
    """Reads the video (the long step) and writes detections.npz in the match's folder, with the reference
    picture of each view (pictures/<view>.jpg): the court can then be marked where the video is not."""
    folder = Path(folder)
    detection.detect(Path(video), folder / DETECTIONS, say=say)
    if bokc.chosen(_json(folder / "info.json", {})):
        read_bokc(video, folder, say)
    else:
        read_numbers(video, folder, say)
    shutil.rmtree(folder / PICTURES, ignore_errors=True)
    (folder / PICTURES).mkdir(parents=True, exist_ok=True)
    for view in (facts(folder) or {}).get("views", []):
        try:
            (folder / PICTURES / f"{view['id']}.jpg").write_bytes(
                _frame(video, int(round(view["at_s"] * _found(folder)["meta"]["fps"])))
            )
        except LookupError:
            continue  # a picture that cannot be read again is asked from the video when needed


def read_numbers(video: Path, folder: Path, say=print) -> bool:
    """Reads the players' shirt numbers (numbers.py) when there is a reader and they were not read from this
    detection yet. False when there was nothing to read."""
    folder = Path(folder)
    if not (folder / DETECTIONS).is_file():
        return False
    found = _found(folder)
    if not shirts.wanted(folder, found):
        return False
    say("shirt numbers")
    return shirts.read(Path(video), folder, found, say) is not None


def read_bokc(video: Path, folder: Path, say=print) -> bool:
    """What bokc's tracker and ball model need (bokc.py), on a match analysed with his work. False when there
    was nothing to read."""
    folder = Path(folder)
    if not (folder / DETECTIONS).is_file() or not bokc.chosen(_json(folder / "info.json", {})):
        return False
    found = _found(folder)
    if not bokc.wanted(folder, found):
        return False
    return bokc.read(Path(video), folder, found, say) is not None


def bokc_wanted(folder: Path) -> bool:
    """Would `read_bokc` read anything?"""
    folder = Path(folder)
    return (
        (folder / DETECTIONS).is_file()
        and bokc.chosen(_json(folder / "info.json", {}))
        and bokc.wanted(folder, _found(folder))
    )


def numbers_wanted(folder: Path) -> bool:
    """Would `read_numbers` read anything (a reader, and no reading of this detection)?"""
    folder = Path(folder)
    return (
        (folder / DETECTIONS).is_file()
        and not bokc.chosen(_json(folder / "info.json", {}))  # vA reads no number
        and shirts.wanted(folder, _found(folder))
    )


def facts(folder: Path) -> dict | None:
    """What the detection says of the video: {"fps", "size", "duration_s", "views"}; each view (a stretch
    filmed without the camera jumping elsewhere) with its number, where its reference picture is in the
    video, how long it lasts and its share of the video, the longest first. None before the detection."""
    if not (Path(folder) / DETECTIONS).is_file():
        return None
    found = _found(folder)
    meta = found["meta"]
    fps = float(meta["fps"])
    read = fps / meta["stride"]
    view, _, _ = motion.views(found)
    views = []
    for number in np.unique(view[view >= 0]):
        rows = int((view == number).sum())
        at = float(found["k_frame"][number]) / fps
        views.append(
            {
                "id": int(number),
                "at_s": round(at, 2),
                "seconds": round(rows / read, 1),
                "share": round(rows / max(1, len(view)), 3),
            }
        )
    kept = [v for v in views if v["seconds"] >= MIN_VIEW_S or v["id"] == 0] or views
    kept.sort(key=lambda v: -v["seconds"])
    if not kept:
        kept = [{"id": 0, "at_s": 0.0, "seconds": 0.0, "share": 0.0}]
    seconds = len(found["frame"]) / read
    return {
        "fps": fps,
        "size": [int(meta["width"]), int(meta["height"])],
        "duration_s": round(seconds, 2),
        "views": kept,
    }


def _frame(video: Path | None, frame: int) -> bytes:
    """One picture of the video, as a JPEG."""
    capture = cv2.VideoCapture(str(video)) if video is not None else None
    if capture is None or not capture.isOpened():
        raise LookupError(tr("video_gone", path=str(video or "")))
    try:
        if frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok:
        raise LookupError(tr("video_gone", path=str(video)))
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def picture(folder: Path, video: Path | None, view: int, enhanced: bool = False) -> bytes:
    """The reference picture of a view (JPEG): the one its court is marked on. Before the detection there is
    one view, 0: the first picture of the video. `enhanced`: the contrast raised, for lines hard to see.
    The pictures kept by `detect` are used first: `video` may be missing then."""
    frame, view = 0, int(view)
    if (Path(folder) / DETECTIONS).is_file():
        found = _found(folder)
        if not 0 <= view < len(found["k_frame"]) or found["k_parent"][view] >= 0:
            raise LookupError(tr("view_unknown"))
        frame = int(found["k_frame"][view])
    elif view != 0:
        raise LookupError(tr("view_unknown"))
    kept = Path(folder) / PICTURES / f"{view}.jpg"
    data = kept.read_bytes() if kept.is_file() else _frame(video, frame)
    if not enhanced:
        return data
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    image = cv2.addWeighted(image, 1.6, cv2.GaussianBlur(image, (0, 0), 3), -0.6, 0)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


# -------------------------------------------------------------------------------------------- the court marked


def marks(setup: dict) -> dict:
    """What can be clicked on a court of these settings ({kind, net}): its sizes, marks and lines."""
    court = calibrations.court_of(setup)
    return {
        "court": calibrations.court_dict(court),
        "marks": [{"name": name, "x": x, "y": y, "z": z} for name, (x, y, z) in court.marks().items()],
        "lines": [{"name": name, "a": list(a), "b": list(b)} for name, (a, b) in court.lines().items()],
    }


def _clicks(clicks: dict, size) -> dict:
    """The clicks as the interface keeps them ({points: {name: [x, y]}, lines: {name: [[x, y]...]}}) in the
    shape calibration.solve reads."""
    return {
        "image": {"width": int(size[0]), "height": int(size[1])},
        "points": [{"name": name, "px": list(px)} for name, px in (clicks.get("points") or {}).items()],
        "lines": [
            {"name": name, "px": [list(p) for p in pixels]} for name, pixels in (clicks.get("lines") or {}).items()
        ],
    }


def _camera(report: dict, court) -> dict:
    """Where the camera stands and what it looks at (the place of the floor in the middle of its picture)."""
    model = lens.CameraModel.from_dict(report["model"])
    target = [court.width / 2, court.net_y, 0.0]
    try:
        aim = np.asarray(model.to_ground([[model.width / 2, model.height / 2]]), float)[0]
        if np.isfinite(aim).all() and np.linalg.norm(aim[:2] - np.array(target[:2])) < 40:
            target = [round(float(aim[0]), 2), round(float(aim[1]), 2), 0.0]
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return {**report["camera"], "target": target}


def fit(setup: dict, clicks: dict, size) -> dict:
    """The camera the clicks give: {"fit": how well it fits, "outline": the court's lines through it}.
    ValueError (said in the user's language) when they cannot give one."""
    court = calibrations.court_of(setup)
    known = court.marks()
    floor = [name for name in (clicks.get("points") or {}) if name in known and abs(known[name][2]) < 1e-6]
    if len(floor) < 4:
        raise ValueError(tr("marks_few", count=len(floor)))
    try:
        report = calibrations.solve(_clicks(clicks, size), court)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        raise ValueError(tr("marks_bad")) from error
    found = {key: report[key] for key in ("rms_px", "quality", "points", "lines")}
    return {"fit": {**found, "camera": _camera(report, court)}, "outline": report["outline"]}


def _calibration(folder: Path, setup: dict, size) -> tuple[calibrations.Calibration, dict]:
    """The cameras of the views that are marked, and each one's report."""
    court = calibrations.court_of(setup)
    out, reports = calibrations.Calibration(court), {}
    for path in sorted((Path(folder) / "views").glob("*.json")):
        clicks = _json(path)
        if not path.stem.isdigit() or not isinstance(clicks, dict):
            continue
        try:
            report = calibrations.solve(_clicks(clicks, size), court)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue  # marks that do not fit this court any more: the view counts as not marked
        out.models[int(path.stem)] = lens.CameraModel.from_dict(report["model"])
        reports[int(path.stem)] = report
    return out, reports


# ------------------------------------------------------------------------------------------------ the analysis


def ball_speed_px(calibration: calibrations.Calibration) -> dict:
    """The fastest the ball moves on each view's reference picture, pixels per second."""
    return {view: balls.BALL_MS * rallies.metre_px(calibration, view) * 1.5 for view in calibration.models}


def follow_ball(found: dict, calibration: calibrations.Calibration, people: players.People) -> balls.Path:
    """The ball's path, told what a ball looks like on each view: how big, how fast at most, how still."""
    metre = {view: rallies.metre_px(calibration, view) for view in calibration.models}
    return balls.path(
        found,
        ball_speed_px(calibration),
        {view: 0.5 * m for view, m in metre.items()},
        (people.row, people.box, people.track),
        {view: 2 * balls.RADIUS * m for view, m in metre.items()},
    )


def _zone(x: float, y: float, team: int, court, attack: bool = True) -> str:
    """Where along the net, as the team sees it (its left is on its left when it faces the net)."""
    if attack and abs(y - court.net_y) > BACK_ROW_M:
        return "back"
    third = min(2, int(max(0.0, x) // (court.width / 3)))
    return ("left", "middle", "right")[third if team == 0 else 2 - third]


def _place(point) -> dict | None:
    if point is None or not np.isfinite(np.asarray(point, float)[:2]).all():
        return None
    return {"x": round(float(point[0]), 2), "y": round(float(point[1]), 2)}


def _events(found_rallies: list, roster: players.Roster, court) -> list[dict]:
    """The rallies and their touches as match.json tells them."""
    out = []
    for number, rally in enumerate(found_rallies, 1):
        touches = [(i, c) for i, c in enumerate(rally.contacts) if c.what == "touch"]
        end = max(rally.end, touches[-1][1].t if touches else rally.end)
        landing = None
        if rally.landing is not None and np.isfinite(rally.landing[:2]).all():
            side = TEAMS[0 if rally.landing[1] < court.net_y else 1]
            landing = {**_place(rally.landing), "in": bool(rally.landing_in), "side": side}
        out.append(
            {
                "type": "rally",
                "id": number,
                "t": round(float(rally.start), 2),
                "end_t": round(float(end), 2),
                "duration_s": round(float(end - rally.start), 1),
                "set": 1,
                "view": int(rally.view),
                "serving": TEAMS[rally.serving] if rally.serving >= 0 else None,
                "server": None,
                "winner": TEAMS[rally.winner] if rally.winner >= 0 else None,
                "reason": rally.reason,
                "by": roster.ids[rally.by] if rally.by >= 0 else None,
                "score_after": None,
                "touches": len(touches),
                "crossings": int(rally.crossings),
                "landing": landing,
                "confident": bool(rally.confident),
                "reviewed": False,
                "source": "auto",
            }
        )
        for position, (index, contact) in enumerate(touches):
            team = contact.team if contact.team >= 0 else (0 if contact.place[1] < court.net_y else 1)
            flight = rally.flights[index]
            after = next((c.place for c in rally.contacts[index + 1 :] if c.place is not None), None)
            if after is None and flight is not None:
                down = flight.to_floor(rallies.REST_S + flight.t1 - flight.t0)
                after = down[1] if down is not None else flight.p1
            if after is None and position == len(touches) - 1:
                after = rally.landing
            kind = contact.kind or "other"
            zone = None
            if kind == "attack":
                zone = _zone(contact.place[0], contact.place[1], team, court)
            elif kind == "set" and after is not None and np.isfinite(np.asarray(after, float)[:2]).all():
                zone = _zone(after[0], after[1], team, court)
            speed = flight.speed * 3.6 if flight is not None and flight.seen >= 4 else None
            measured = speed is not None and SPEED_KMH[0] <= speed <= SPEED_KMH[1]
            out.append(
                {
                    "type": "touch",
                    "t": round(float(contact.t), 2),
                    "rally": number,
                    "player": roster.ids[contact.player] if contact.player >= 0 else None,
                    "team": TEAMS[team],
                    "kind": kind,
                    "x": round(float(contact.place[0]), 2),
                    "y": round(float(contact.place[1]), 2),
                    "z": round(float(contact.place[2]), 2),
                    "to": _place(after),
                    "speed_kmh": round(speed) if measured else None,
                    "jump_height_m": round(float(contact.jump), 2) if contact.jump > 0.05 else None,
                    "zone": zone,
                    "result": None,
                }
            )
    out.sort(key=lambda event: (event["t"], event["type"] != "rally"))
    return out


def _frames(
    found: dict,
    people: players.People,
    track: balls.Path,
    found_rallies: list,
    fps: float,
    speed_px: dict,
    team: np.ndarray,
    on_court: int = 6,
) -> dict:
    """What is drawn over the video, per frame read: the players and the ball."""
    rows = len(found["frame"])
    view, warp, _ = motion.views(found)
    # the ball drawn: the path, its gaps filled along the flight, never a line between two different flights
    size = (float(found["meta"]["width"]), float(found["meta"]["height"]))
    drawn_ball = smooth.ball(track.xy, track.chain, view, warp, size, fps, speed_px)
    ball_court = np.full((rows, 3), np.nan, np.float32)
    for rally in found_rallies:
        touched = [(i, c) for i, c in enumerate(rally.contacts) if c.place is not None and np.isfinite(c.place).all()]
        for position, (index, contact) in enumerate(touched):
            flight = rally.flights[index]
            following = touched[position + 1][1] if position + 1 < len(touched) else None
            until = following.t if following is not None else None
            if flight is None and following is not None and 0.05 < following.t - contact.t <= BETWEEN_S:
                # not fitted on what was seen: the flight that leaves this touch and reaches the next one
                flight = balls.between(contact.place, following.place, contact.t, following.t)
            if flight is None:
                continue
            if until is None:  # the last touch: down to the floor
                down = flight.to_floor(rallies.REST_S + flight.t1 - flight.t0)
                until = min(down[0] if down is not None else flight.t1, flight.t1 + rallies.REST_S)
            at = np.arange(int(np.ceil(contact.t * fps)), min(rows, int(np.floor(until * fps)) + 1))
            if len(at):
                where = np.asarray(flight.at(at / fps), float)
                where[:, 2] = np.maximum(where[:, 2], balls.RADIUS)
                ball_court[at] = where
    drawn = smooth.thin(smooth.tracks(people, view, warp, fps), team, on_court)
    return {
        "frame": found["frame"].astype(np.int32),
        "view": view.astype(np.int32),
        "ball_px": drawn_ball["px"],
        "ball_ref": drawn_ball["ref"],
        "ball_est": drawn_ball["est"],
        "ball_piece": drawn_ball["piece"],
        "ball_court": ball_court,
        **{f"p_{key}": value for key, value in drawn.items()},
        # everybody seen, for the line-up: their box, their track and the player they are (-1: nobody)
        "d_row": people.row.astype(np.int32),
        "d_box": people.box.astype(np.float32),
        "d_track": people.track.astype(np.int32),
        "d_player": people.player.astype(np.int32),
    }


def build(folder: Path, say=print) -> dict | None:
    """Everything again from the detection: players, ball, rallies, then the results. Seconds, no video read.
    None (and no results left) while no view of the video is marked."""
    folder = Path(folder)
    if not (folder / DETECTIONS).is_file():
        return None
    info = _json(folder / "info.json", {}) or {}
    found = _found(folder)
    meta = found["meta"]
    calibration, reports = _calibration(folder, info.get("court"), (meta["width"], meta["height"]))
    view, _, _ = motion.views(found)
    calibration.models = {number: model for number, model in calibration.models.items() if (view == number).any()}
    if not calibration.models:
        for name in (RESULTS, ENGINE, FRAMES):
            (folder / name).unlink(missing_ok=True)
        return None
    court = calibration.court
    fps = float(meta["fps"]) / meta["stride"]
    say(tr("log_players"))
    lineup = _json(folder / LINEUP, None)
    said = {
        str(identity): int(player["number"])
        for identity, player in (info.get("players") or {}).items()
        if isinstance(player, dict) and isinstance(player.get("number"), int)
    }
    lab = bokc.load(folder, found) if bokc.chosen(info) else None
    if bokc.chosen(info) and lab is None:
        raise RuntimeError("bokc: the video is not read for his tracker and ball yet (bokc step)")
    if lab is not None:  # bokc's tracker and ball model (bokc.py): no line-up, no shirt numbers
        people, roster = bokc.players_of(found, calibration, lab)
    else:
        readings = shirts.load(folder, found)
        people, roster = players.read(found, calibration, lineup, readings, said if lineup else None)
    say(tr("log_ball"))
    track = bokc.ball_of(found, lab) if lab is not None else follow_ball(found, calibration, people)
    say(tr("log_rallies"))
    with np.errstate(all="ignore"):
        found_rallies = rallies.read(found, calibration, people, roster, track)
    on_court = 6 if calibration.court.attack_lines else 2
    drawn = _frames(
        found, people, track, found_rallies, fps, ball_speed_px(calibration), np.array(roster.team), on_court
    )
    # what is counted is what is drawn: the steady track of each player, short losses filled
    steady = SimpleNamespace(
        player=drawn["p_player"], row=drawn["p_row"], path=drawn["p_path"], jump=drawn["p_jump"], est=drawn["p_est"]
    )
    moved = players.movement(steady, roster, fps, court.length, court.width)
    in_rally = np.zeros(len(view), bool)
    for rally in found_rallies:
        in_rally[int(rally.start * fps) : int(rally.end * fps) + 1] = True
    tracked = float(np.isfinite(track.xy[in_rally, 0]).mean()) if in_rally.any() else None
    engine = {
        "version": VERSION,
        "court": {
            "kind": "beach" if (info.get("court") or {}).get("kind") == "beach" else "indoor",
            **calibrations.court_dict(court),
        },
        "source": {
            "fps": float(meta["fps"]),
            "analysed_fps": fps,
            "duration_s": round(len(view) / fps, 2),
            "analysed_s": round(float(sum((view == number).sum() for number in calibration.models)) / fps, 2),
            "width": int(meta["width"]),
            "height": int(meta["height"]),
        },
        "views": [
            {
                "id": int(number),
                "seconds": round(float((view == number).sum()) / fps, 1),
                "marked": number in calibration.models,
                "camera": _camera(reports[number], court) if number in calibration.models else None,
            }
            for number in sorted(set(np.unique(view[view >= 0]).tolist()) | set(calibration.models))
            if number in calibration.models or (view == number).sum() / fps >= MIN_VIEW_S
        ],
        "calibration": calibration.to_dict(),
        "ball": {"tracked": None if tracked is None else round(tracked, 3)},
        "players": [
            {
                "id": roster.ids[index],
                "team": TEAMS[roster.team[index]],
                "role": "libero" if roster.libero[index] else None,
                "color": _hex(roster.colour[index]),
                "number": roster.number[index] if index < len(roster.number) else None,
                **moved[index],
            }
            for index in range(len(roster.ids))
        ],
        "events": _events(found_rallies, roster, court),
    }
    np.savez_compressed(folder / FRAMES, **drawn)
    (folder / ENGINE).write_text(json.dumps(engine), encoding="utf-8")
    say(tr("log_results"))
    return rescore(folder)


def rescore(folder: Path) -> dict | None:
    """The results again from what `build` found: the owner's corrections, the names and the level applied,
    the score counted, the statistics, the advice and the highlights. Instant."""
    folder = Path(folder)
    engine = _json(folder / ENGINE)
    if engine is None:
        return (
            build(folder, lambda line: None)
            if (folder / DETECTIONS).is_file() and not (folder / ENGINE).is_file()
            else None
        )
    info = _json(folder / "info.json", {}) or {}
    corrections = (_json(folder / "review.json", {}) or {}).get("corrections") or []
    court = engine["court"]
    net = (info.get("court") or {}).get("net", "men")
    teams = info.get("teams") or {}
    named = info.get("players") or {}
    events = score.correct(engine["events"], corrections)
    counted = score.count(events, court["kind"])
    score.results(events)
    ids = [player["id"] for player in engine["players"]]
    movement = {
        player["id"]: {"distance_m": player["distance_m"], "jumps": player["jumps"]} for player in engine["players"]
    }
    team_stats = stats.teams(events, movement)
    player_stats = stats.players(events, ids)
    names = {team: (teams.get(team) or {}).get("name") or None for team in TEAMS}
    names |= {key: value["name"] for key, value in named.items() if isinstance(value, dict) and value.get("name")}
    names = {key: value for key, value in names.items() if value}
    people = []
    for player in engine["players"]:
        own = named.get(player["id"]) if isinstance(named.get(player["id"]), dict) else {}
        moving = {key: player[key] for key in ("distance_m", "top_speed_kmh", "sprints", "jumps", "jump_height_m")}
        people.append(
            {
                "id": player["id"],
                "team": player["team"],
                "name": own.get("name") or None,
                # the number the owner gave, else the one read on the shirt
                "number": own.get("number") if own.get("number") is not None else player.get("number"),
                "role": player["role"],
                "color": player["color"],
                "seen_s": player["seen_s"],
                "stats": {**moving, **player_stats[player["id"]]},
                "heatmap": player["heatmap"],
            }
        )
    source = engine["source"]
    document = {
        "format": "nitomatch.match",
        "version": VERSION,
        "sport": "volleyball",
        "generator": {"name": "nitomatch", "version": __version__},
        "definitions": stats.definitions(),
        "match": {
            "name": info.get("name") or folder.name,
            "date": info.get("date") or None,
            "level": info.get("level") or None,
            "court": court,
            "sources": [
                {
                    "name": Path(str(info.get("video") or "")).name,
                    "fps": source["fps"],
                    "duration_s": source["duration_s"],
                    "analysed_s": source["analysed_s"],
                    "width": source["width"],
                    "height": source["height"],
                }
            ],
            "views": engine["views"],
            "score": counted,
            "ball": engine["ball"],
        },
        "teams": [
            {
                "id": team,
                "name": (teams.get(team) or {}).get("name") or f"Team {team}",
                "color": (teams.get(team) or {}).get("color") or ("#f2b705" if team == "A" else "#1f6feb"),
                "stats": team_stats[index],
            }
            for index, team in enumerate(TEAMS)
        ],
        "players": people,
        "events": events,
        "advice": advising.advise(
            team_stats,
            {player["id"]: player["stats"] for player in people},
            events,
            info.get("level") or None,
            names,
            net,
        ),
        "highlights": highlights.pick(events, net, names),
    }
    (folder / RESULTS).write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return document


# ------------------------------------------------------------------------------------- what the screens draw


def _load_frames(path: Path) -> dict:
    with np.load(path) as data:
        out = {key: data[key] for key in data.files}
    out.setdefault("p_est", np.zeros(len(out.get("p_row", [])), bool))  # made before the tracks were filled
    if "ball_piece" not in out and "ball_px" in out:  # made before the ball was drawn by pieces of flight
        shown = np.isfinite(out["ball_px"][:, 0])
        out["ball_est"] = np.zeros(len(shown), bool)
        out["ball_piece"] = np.where(shown, np.cumsum(np.r_[True, ~shown[:-1]] & shown), -1).astype(np.int32)
    return out


def _engine(folder: Path) -> tuple[dict, dict] | None:
    folder = Path(folder)
    if not (folder / ENGINE).is_file() or not (folder / FRAMES).is_file():
        return None
    return _cached(folder / ENGINE, _json), _cached(folder / FRAMES, _load_frames)


def tracks(folder: Path, start: float, end: float) -> dict:
    """The players and the ball on each frame read between two times of the video, in its pixels."""
    loaded = _engine(folder)
    if loaded is None:
        found = facts(folder) or {"fps": None}
        return {
            "fps": found["fps"],
            "start": start,
            "end": end,
            "frames": [],
            "t": [],
            "players": [],
            "ball": [],
            "ball_est": [],
            "ball_piece": [],
            "ball_court": [],
        }
    engine, frames = loaded
    fps = engine["source"]["fps"]
    times = frames["frame"] / fps
    rows = np.flatnonzero((times >= start - 1e-6) & (times <= end + 1e-6))
    ids = [player["id"] for player in engine["players"]]
    people: dict[int, list] = {int(row): [] for row in rows}
    chosen = np.flatnonzero((frames["p_row"] >= rows[0]) & (frames["p_row"] <= rows[-1])) if len(rows) else []
    for k in chosen:
        row = int(frames["p_row"][k])
        where = frames["p_path"][k]
        if row not in people or not np.isfinite(where).all():
            continue
        name = ids[int(frames["p_player"][k])]
        box = [round(float(v), 1) for v in frames["p_box"][k]]
        shown = {
            "id": name,
            "team": name[0],
            "box": box,
            "court": [round(float(where[0]), 2), round(float(where[1]), 2)],
        }
        if frames["p_est"][k]:
            shown["est"] = True  # not seen on this frame: placed between the frames around it
        people[row].append(shown)

    def point(values, digits):
        return [round(float(v), digits) for v in values] if np.isfinite(values).all() else None

    return {
        "fps": fps,
        "start": start,
        "end": end,
        "frames": [int(frames["frame"][row]) for row in rows],
        "t": [round(float(times[row]), 3) for row in rows],
        "players": [people[int(row)] for row in rows],
        "ball": [point(frames["ball_px"][row], 1) for row in rows],
        # True: not seen there, placed along its flight; the trail joins two frames of the same piece only
        "ball_est": [bool(frames["ball_est"][row]) for row in rows],
        "ball_piece": [int(frames["ball_piece"][row]) for row in rows],
        "ball_court": [point(frames["ball_court"][row], 2) for row in rows],
    }


def lineup_at(folder: Path, t: float) -> dict | None:
    """Everybody seen on the frame read nearest to `t` (seconds), for the line-up: the frame, its time and view,
    and each person's box on the video with the player the analysis made of them (null: not a player). None
    before the first analysis."""
    loaded = _engine(folder)
    if loaded is None:
        return None
    engine, frames = loaded
    fps = engine["source"]["fps"]
    if not len(frames["frame"]):
        return None
    row = int(np.argmin(np.abs(frames["frame"] / fps - t)))
    ids = [player["id"] for player in engine["players"]]
    here = np.flatnonzero(frames["d_row"] == row) if "d_row" in frames else np.zeros(0, int)
    people = []
    for k in here:
        player = int(frames["d_player"][k])
        people.append(
            {
                "box": [round(float(v), 1) for v in frames["d_box"][k]],
                "id": ids[player] if 0 <= player < len(ids) else None,
            }
        )
    people.sort(key=lambda person: (person["id"] is None, person["id"] or "", person["box"][0]))
    return {
        "t": round(float(frames["frame"][row] / fps), 3),
        "frame": int(frames["frame"][row]),
        "view": int(frames["view"][row]),
        "people": people,
    }


def _lift(model, points: np.ndarray, floor: np.ndarray) -> list | None:
    """The 17 joints of a posture in metres: each one where its line of sight crosses the upright plane that
    faces the camera through the place the player stands (one camera sees no depth inside a body)."""
    ok = points[:, 2] > JOINT_OK
    if ok.sum() < 8 or not (ok[11] and ok[12]):
        return None
    origin = model.position()
    stand = np.array([floor[0], floor[1], 0.0])
    normal = origin - stand
    normal[2] = 0.0
    normal /= max(1e-9, np.linalg.norm(normal))
    rays = model.rays(points[:, :2]) @ model.rotation
    along = ((stand - origin) @ normal) / np.where(np.abs(rays @ normal) < 1e-9, 1e-9, rays @ normal)
    joints = origin + along[:, None] * rays
    joints[:, 2] = np.clip(joints[:, 2], 0.0, 4.0)
    middle = joints[[11, 12]].mean(axis=0)
    joints = np.where(ok[:, None] & (np.linalg.norm(joints - middle, axis=1) < 1.6)[:, None], joints, middle)
    return np.round(joints, 3).tolist()


def scene(folder: Path, rally: int) -> dict:
    """One rally in 3D: the players' postures and the ball, frame by frame, with its touches."""
    folder = Path(folder)
    loaded, document = _engine(folder), _json(folder / RESULTS)
    if loaded is None or document is None:
        raise LookupError(tr("rally_unknown"))
    engine, frames = loaded
    found = next((e for e in document["events"] if e["type"] == "rally" and e["id"] == int(rally)), None)
    if found is None:
        raise LookupError(tr("rally_unknown"))
    fps, read = engine["source"]["fps"], engine["source"]["analysed_fps"]
    times = frames["frame"] / fps
    rows = np.flatnonzero((times >= found["t"] - REPLAY_BEFORE_S) & (times <= found["end_t"] + REPLAY_AFTER_S))
    calibration = calibrations.Calibration.from_dict(engine["calibration"])
    where = {int(row): i for i, row in enumerate(rows)}
    named = {player["id"]: player for player in document["players"]}
    out: dict[str, dict] = {}
    held: dict[str, tuple[int, list, np.ndarray]] = {}  # the last posture read of each player
    for k in np.flatnonzero(
        (frames["p_row"] >= (rows[0] if len(rows) else 0)) & (frames["p_row"] <= (rows[-1] if len(rows) else -1))
    ):
        row = int(frames["p_row"][k])
        view = int(frames["view"][row])
        floor = frames["p_path"][k]
        if row not in where or view not in calibration.models or not np.isfinite(floor).all():
            continue
        name = engine["players"][int(frames["p_player"][k])]["id"]
        joints = _lift(calibration.models[view], frames["p_points"][k].astype(float), floor.astype(float))
        if joints is not None:
            held[name] = (row, joints, floor.copy())
        elif name in held and row - held[name][0] <= POSTURE_HELD:
            # not read on this frame: the last posture, moved to where the player is now
            shift = np.r_[floor - held[name][2], 0.0]
            joints = np.round(np.asarray(held[name][1]) + shift, 3).tolist()
        if joints is None:
            continue
        player = named.get(name, {})
        entry = out.setdefault(
            name,
            {
                "id": name,
                "team": name[0],
                "color": player.get("color")
                or next((t["color"] for t in document["teams"] if t["id"] == name[0]), None),
                "name": player.get("name"),
                "number": player.get("number"),
                "joints": [None] * len(rows),
            },
        )
        entry["joints"][where[row]] = joints
    ball = [
        [round(float(v), 3) for v in frames["ball_court"][row]]
        if np.isfinite(frames["ball_court"][row]).all()
        else None
        for row in rows
    ]
    after = found.get("score_after")
    before = None
    if after and found.get("winner"):
        before = {**after, found["winner"]: max(0, after[found["winner"]] - 1)}
    touches = []
    for event in document["events"]:
        if event["type"] != "touch" or event["rally"] != found["id"] or event["x"] is None or not len(rows):
            continue
        touches.append(
            {
                "i": int(np.argmin(np.abs(times[rows] - event["t"]))),
                **{key: event[key] for key in ("t", "player", "team", "kind", "x", "y", "z", "speed_kmh")},
            }
        )
    return {
        "court": document["match"]["court"],
        "rally": found,
        "fps": read,
        "start_s": round(float(times[rows[0]]), 3) if len(rows) else found["t"],
        "end_s": round(float(times[rows[-1]]), 3) if len(rows) else found["end_t"],
        "t": [round(float(times[row]), 3) for row in rows],
        "players": list(out.values()),
        "ball": ball,
        "touches": touches,
        "score_before": before,
    }


def preview(folder: Path, video: Path, options: dict, t: float) -> bytes:
    """One picture of the video at `t` with what `render` would draw on it (JPEG)."""
    from . import hud

    return hud.preview(Path(folder), Path(video), options or {}, float(t))


def render(folder: Path, video: Path, options: dict, out: Path, say=print) -> None:
    """A video with the analysis drawn over it (hud.py)."""
    from . import hud

    hud.render(Path(folder), Path(video), options or {}, Path(out), say)
