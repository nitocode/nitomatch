"""How right an analysis is, and how long it takes: its match.json compared with a sheet filled in by eye.

    python -m nitomatch.sports.table_tennis.evaluate SHEET.yaml [SHEET.yaml ...]

The options, the verdict and the tables are those of every sport: see `nitomatch/measuring.py`. Here are the sheet of
table tennis and what is counted.

A sheet (docs/table-tennis.md, "Measuring a change"):

    analysis: 49ffa71c5385        # the folder of the analysis, in --data
    complete: true                # every point of the video is in it: a point it does not have is a false one
    games: [{near: 4, far: 11}]   # the final score of each game, by end of the table
    board: true                   # an umpire's score board is in the picture
    table: [[518, 542], [677, 565], [869, 509], [735, 501]]   # its corners in the video, in pixels, going round it
    hands: {near: right, far: left}   # the racket hand of the players, by the end where each one starts
    rallies:                      # times in seconds, in the part of the video that was analysed
      - {start: 28.96, winner: near, server: far, ending: net}   # who serves, and how the last stroke ends
      - {start: 34.88, winner: null}               # played, but no point: a let, the ball given back
      - {start: 104.0, end: 121.9, winner: far}    # somewhere between the two
      - start: 46.5
        winner: far
        strokes:                                   # all those of the rally, or none
          - {t: 47.25, player: near, side: backhand, kinds: [serve]}
          - {t: 47.87, player: far, side: null, kinds: [topspin, flick]}   # side not seen; either kind is right
          - {t: 48.4, player: near, pos: [0.46, -0.76]}   # between the player's feet: metres on the floor, from the
                                                          # corner of the near end line that the analysis starts from

What is measured is what the app shows: the points once the score has chosen them, not the rallies behind. The table is
looked for in the video again, as the setup page does: it needs the video and the model, so not with --reread.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

from nitomatch import measuring
from nitomatch.measuring import Rate, pair

START_S = 1.5  # a point of the sheet and one of the analysis are the same when they start this close
STROKE_S = 0.2  # ... and two strokes
PLACE_M = 0.3  # ... and two places of a player
MOVED_PX, MOVED_PEAK = 0.35, 0.08  # how far a ball candidate may be off: its place, and its peak in proportion
AROUND_S = 0.4  # the strokes read this long before the first one of the sheet, or after the last, are the rally's
ENDS = ("near", "far")  # end 0 is the one nearer to the camera
ENDINGS = ("net", "out", "winner", "serve_fault")  # "winner": a good ball that is not given back

RATES = (
    Rate("found", "points found", "found", "points"),
    Rate("winner", "points given to the right player", "winner", "points"),
    Rate("false", "false points, of those shown", "false", "shown", more=False),
    Rate("score", "points shown with the right score", "score", "scores"),
    Rate("games", "games with the right score", "games right", "games"),
    Rate("ends", "players at the right end", "ends", "ended"),
    Rate("board", "umpire's board read, with the right score", "board", "boards"),
    Rate("added", "points added by the score that nobody played", "added wrong", "added", more=False),
    Rate("unwarned", "wrong player, of the points shown without a doubt", "unwarned", "no doubt", more=False),
    Rate("doubted", "shown as doubtful, of the points given to the right player", "doubted", "winner", more=False),
    Rate("server", "server right", "server", "servers"),
    Rate("ending", "end of the point right", "ending", "endings"),
    Rate("hand", "racket hand read right", "hand", "hands"),
    Rate("strokes", "strokes found", "strokes found", "strokes"),
    Rate("invented", "strokes invented, of those read", "invented", "strokes read", more=False),
    Rate("place", "place of the player right, within 30 cm", "place", "places"),
    Rate("side", "forehand or backhand right", "side", "sides"),
    Rate("kind", "kind of stroke right", "kind", "kinds"),
    Rate("table", "table found by itself, at the right place", "table", "tables"),
    Rate("mistable", "wrong place proposed for the table, of those proposed", "mistable", "proposed", more=False),
)


# --------------------------------------------------------------- the sheet
def load_sheet(path: Path) -> dict:
    """The sheet, checked: a typing error must not pass for a mistake of the analysis."""
    sheet = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(sheet, dict) or not sheet.get("analysis") or not isinstance(sheet.get("rallies"), list):
        raise ValueError(f"{path}: a sheet needs 'analysis' and 'rallies'")
    hands = sheet.get("hands") or {}
    if not isinstance(hands, dict) or any(e not in ENDS or h not in ("left", "right") for e, h in hands.items()):
        raise ValueError(f"{path}: 'hands' gives left or right, for near and for far")
    table = sheet.get("table")
    if table is not None and not (
        isinstance(table, list)
        and len(table) == 4
        and all(isinstance(c, list) and [isinstance(v, (int, float)) for v in c] == [True] * 2 for c in table)
    ):
        raise ValueError(f"{path}: 'table' is four corners, of two numbers each")
    for r in sheet["rallies"]:
        where = f"{path}: the rally at {r.get('start')}"
        if not isinstance(r.get("start"), (int, float)) or r.get("end", r["start"]) < r["start"]:
            raise ValueError(f"{where}: 'start' is a time in seconds, 'end' a later one")
        if "winner" not in r and not r.get("strokes"):
            raise ValueError(f"{where}: neither its winner nor its strokes, there is nothing to compare")
        if r.get("winner") not in (*ENDS, None):
            raise ValueError(f"{where}: 'winner' is near, far or null")
        if r.get("server") not in (*ENDS, None):
            raise ValueError(f"{where}: 'server' is near or far")
        if r.get("ending") not in (*ENDINGS, None):
            raise ValueError(f"{where}: 'ending' is one of {', '.join(ENDINGS)}")
        for s in r.get("strokes", []):
            if not isinstance(s.get("t"), (int, float)) or s.get("player") not in ENDS:
                raise ValueError(f"{where}: a stroke has a time 't' and a player, near or far")
            if "pos" in s and not (
                isinstance(s["pos"], list) and [isinstance(v, (int, float)) for v in s["pos"]] == [True] * 2
            ):
                raise ValueError(f"{where}: 'pos' is two numbers, metres from a corner of the table")
            if s.get("side") not in ("forehand", "backhand", None):
                raise ValueError(f"{where}: the side of a stroke is forehand, backhand or null")
        r.get("strokes", []).sort(key=lambda s: s["t"])
    sheet["rallies"].sort(key=lambda r: r["start"])
    return sheet


# --------------------------------------------------------------- comparing
def _same_point(r: dict, p: dict) -> float:
    a, b = r["start"], r.get("end", r["start"])
    away = max(a - p["t0"], p["t0"] - b, 0.0)
    if away >= START_S:
        return 0.0
    return (1.0 if a == b else 0.6) * (2.0 - away / START_S)  # a time known exactly goes before "somewhere between"


def _same_stroke(s: dict, h: dict) -> float:
    away = abs(s["t"] - h["t"])
    if away > STROKE_S:
        return 0.0
    return (1.0 if ENDS[h["end"]] == s["player"] else 0.4) - away


def final_scores(points: list[dict]) -> list[dict]:
    """The score each game of an analysis ended on, by end of the table."""
    out: dict[int, dict] = {}
    for p in points:
        before, after = p["score_before"], p["score_after"]
        game = len(before["history"])
        score = after["history"][game] if len(after["history"]) > game else after["points"]
        out[game] = {ENDS[before["ends"][side]]: score[side] for side in (0, 1)}
    return [out[g] for g in sorted(out)]


def scores_before(sheet: dict) -> dict[int, tuple[int, dict]]:
    """The game and the score each point of the sheet starts on, by its place in the sheet. Nothing when the winners do
    not lead to the games of the sheet: a point is missing, or the players change ends within the last game."""
    games = sheet.get("games") or []
    out, game, now = {}, 0, dict.fromkeys(ENDS, 0)
    for i, r in enumerate(sheet["rallies"]):
        if not r.get("winner"):
            continue
        out[i] = (game, dict(now))
        now[r["winner"]] += 1
        if game < len(games) and now == games[game]:
            game, now = game + 1, dict.fromkeys(ENDS, 0)
    return out if sheet.get("complete") and games and game == len(games) else {}


def _score_shown(p: dict) -> tuple[int, dict]:
    before = p["score_before"]
    return len(before["history"]), {ENDS[before["ends"][side]]: before["points"][side] for side in (0, 1)}


def _changes(points: dict[int, dict], scores: dict[int, tuple[int, dict]], n: Counter, wrong: list) -> None:
    """Whether each player is at their end: they change after every game. The sheet does not name them, so it is counted
    from the way of starting that most points agree with. `points`: those found, by their place in the sheet."""
    apart = {i: points[i]["score_before"]["ends"][0] != scores[i][0] % 2 for i in points if i in scores}
    most = 2 * sum(apart.values()) > len(apart)
    n["ended"] += len(apart)
    n["ends"] += sum(a == most for a in apart.values())
    wrong += [(points[i]["t0"], "the players are at the wrong ends") for i, a in apart.items() if a != most]


def _board(looks, points: dict[int, dict], scores: dict[int, tuple[int, dict]], n: Counter, wrong: list) -> None:
    """What was read on the umpire's board before each point, against the score the point starts on. Nobody says which
    number is whose, so it is the way round that agrees most. An umpire who is late counts as a mistake too."""
    from .board import shown

    known = [i for i in points if i in scores]
    n["boards"] += len(known)
    said = shown(looks, [(points[i]["t0"], points[i].get("t1", points[i]["t0"])) for i in known]) or []
    read = [tuple(max(half, key=half.get) if half else None for half in (one.left, one.right)) for one in said]
    ways = []
    for turned in (False, True):  # whether the numbers follow the players when they change ends
        for first in (0, 1):
            ways.append([])
            for i, two in zip(known, read):
                k = first ^ (turned and scores[i][0] % 2)
                ways[-1].append((two, (scores[i][1][ENDS[k]], scores[i][1][ENDS[1 - k]])))
    best = max(ways, key=lambda way: sum(two == true for two, true in way))
    n["board"] += sum(two == true for two, true in best)
    for i, (two, true) in zip(known, best):
        if None not in two and two != true:
            wrong.append((points[i]["t0"], f"the score is {true[0]}-{true[1]}, the board read {two[0]}-{two[1]}"))
    unread = [points[i]["t0"] for i, (two, _) in zip(known, best) if None in two]
    if not said and known:
        wrong.append((points[known[0]]["t0"], "no board found"))
    wrong += [(t, "the board is not read") for t in unread]


def doubtful(p: dict) -> bool:
    """Does the app ask to check this point? The rule is that of `doubtful` in frontend/src/table-tennis/lib/play.ts."""
    return not p.get("corrected") and (p["sure"] < 0.7 or (p["how"] is None and p["sure"] < 0.9))


def compare(sheet: dict, match: dict) -> tuple[Counter, list[str]]:
    """What there is to count, and the mistakes one by one, in time order."""
    rallies, points = sheet["rallies"], match["points"]
    n: Counter = Counter()
    wrong: list[tuple[float, str]] = []
    pairs = dict(pair(len(rallies), len(points), lambda i, j: _same_point(rallies[i], points[j])))
    scores = scores_before(sheet)
    for i, r in enumerate(rallies):
        if "winner" not in r:  # only its strokes are known
            continue
        if r["winner"] is None:
            continue
        p = points[pairs[i]] if i in pairs else None
        n["points"] += 1
        if p is None:
            wrong.append((r["start"], "point missed"))
            continue
        n["found"] += 1
        right, doubt = ENDS[p["winner_end"]] == r["winner"], doubtful(p)
        n["winner"] += right
        n["doubted"] += right and doubt
        n["no doubt"] += not doubt
        n["unwarned"] += not right and not doubt
        if not right:
            told = "" if doubt else ", without a doubt"
            wrong.append((r["start"], f"won by {r['winner']}, given to {ENDS[p['winner_end']]}{told}"))
        if i in scores:
            n["scores"] += 1
            n["score"] += _score_shown(p) == scores[i]
        if r.get("server"):
            n["servers"] += 1
            n["server"] += ENDS[p["server_end"]] == r["server"]
            if ENDS[p["server_end"]] != r["server"]:
                wrong.append((r["start"], f"served by {r['server']}, given to {ENDS[p['server_end']]}"))
        if r.get("ending"):
            n["endings"] += 1
            n["ending"] += p["how"] == r["ending"]
            if p["how"] != r["ending"]:
                wrong.append((r["start"], f"ended by {r['ending']}, read {p['how'] or 'nothing'}"))
    if sheet.get("complete"):
        real = {j for i, j in pairs.items() if rallies[i].get("winner")}
        n["shown"] = len(points)
        n["false"] = len(points) - len(real)
        wrong += [(p["t0"], "not a point") for j, p in enumerate(points) if j not in real]
        _added(rallies, points, pairs, n, wrong)
    found = {i: points[j] for i, j in sorted(pairs.items())}
    if len(sheet.get("games") or []) > 1:
        _changes(found, scores, n, wrong)
    if sheet.get("board") and "board" in match:
        _board(match["board"], found, scores, n, wrong)
    if sheet.get("games"):
        got = final_scores(points)
        n["games"] = len(sheet["games"])
        n["games right"] = sum(a == b for a, b in zip(sheet["games"], got)) if len(got) <= n["games"] else 0
    _hands(sheet.get("hands") or {}, match, n, wrong)
    if "table_found" in match:
        _table(sheet["table"], match["table_found"], n, wrong)
    hits = sorted((h for p in points for h in p["hits"]), key=lambda h: h["t"])
    for r in rallies:
        if r.get("strokes"):
            _strokes(r["strokes"], hits, n, wrong)
    return n, [f"{t:8.2f} s  {what}" for t, what in sorted(wrong)]


def _added(rallies: list[dict], points: list[dict], pairs: dict[int, int], n: Counter, wrong: list) -> None:
    """The points that the score needs and the rallies do not show ("1 point missed before this one"): were they played?"""
    of = {j: i for i, j in pairs.items()}
    last = -1
    for j, p in enumerate(points):
        said = p.get("missed_before", 0)
        i = of.get(j, next((of[k] for k in range(j + 1, len(points)) if k in of), len(rallies)))
        missed = sum(1 for k in range(last + 1, i) if rallies[k].get("winner") and k not in pairs)
        n["added"] += said
        if said > missed:
            n["added wrong"] += said - missed
            wrong.append((p["t0"], f"{said} added before this point, {missed} played"))
        if said or j in of:  # those missed before this point are told now, or never
            last = i - 1 if j not in of else i


def _hands(true: dict, match: dict, n: Counter, wrong: list) -> None:
    """The app says "right" when it cannot read a hand: only what it reads counts, and not what the owner gave."""
    if not match["points"]:
        return
    ends = match["points"][0]["score_before"]["ends"]
    for side, name in enumerate("AB"):
        read = (match.get("hands") or {}).get(name)
        hand = true.get(ENDS[ends[side]])
        if not hand or not read or read["how"] == "given":
            continue
        good = read["how"] == "read" and read["hand"] == hand
        n["hands"] += 1
        n["hand"] += good
        if not good:
            what = read["hand"] if read["how"] == "read" else "nothing"
            wrong.append((match["points"][0]["t0"], f"{ENDS[ends[side]]} plays with the {hand} hand, read {what}"))


def _table(true: list, found: dict | None, n: Counter, wrong: list) -> None:
    """What the setup page proposes. Nothing proposed is a click more; a wrong table may be confirmed without a look."""
    from .find_table_check import RIGHT, off_by

    n["tables"] += 1
    if found is None:
        wrong.append((0.0, "no table proposed"))
        return
    off = off_by(found["corners"], true)
    n["proposed"] += 1
    n["table"] += off < RIGHT
    n["mistable"] += off >= RIGHT
    if off >= RIGHT:
        wrong.append((found["t"], f"table proposed {off:.0%} of its length away, {found['confidence']} confidence"))


def _strokes(true: list[dict], hits: list[dict], n: Counter, wrong: list) -> None:
    read = [h for h in hits if true[0]["t"] - AROUND_S <= h["t"] <= true[-1]["t"] + AROUND_S]
    pairs = pair(len(true), len(read), lambda i, j: _same_stroke(true[i], read[j]))
    n["strokes"] += len(true)
    n["strokes read"] += len(read)
    n["invented"] += len(read) - len(pairs)
    kept_true, kept_read = {i for i, _ in pairs}, {j for _, j in pairs}
    wrong += [(s["t"], "stroke missed") for i, s in enumerate(true) if i not in kept_true]
    wrong += [(h["t"], "stroke invented") for j, h in enumerate(read) if j not in kept_read]
    for i, j in pairs:
        s, h = true[i], read[j]
        if ENDS[h["end"]] != s["player"]:
            wrong.append((s["t"], "stroke given to the wrong player"))
            continue
        n["strokes found"] += 1
        if "pos" in s:
            away = math.dist(s["pos"], h["pos"]) if h.get("pos") else math.inf
            n["places"] += 1
            n["place"] += away <= PLACE_M
            if away > PLACE_M:
                wrong.append(
                    (s["t"], f"the player is {away:.2f} m away" if h.get("pos") else "the player is not placed")
                )
        kinds = s.get("kinds") or []
        if "serve" in kinds:  # known from its place in the rally: nothing to tell
            continue
        if s.get("side"):
            n["sides"] += 1
            n["side"] += h["stroke"] == s["side"]
            if h["stroke"] != s["side"]:
                wrong.append((s["t"], f"{s['side']}, read {h['stroke']}"))
        if kinds:
            n["kinds"] += 1
            n["kind"] += h["kind"] in kinds
            if h["kind"] not in kinds:
                wrong.append((s["t"], f"{' or '.join(kinds)}, read {h['kind']}"))


# --------------------------------------------------------------- the analysis
def moved(ball: list, k: int) -> list:
    """The ball candidates of every frame, each moved by about what the network may be wrong by; as they are for 0. Half a
    pixel is enough for a bounce to change frame and a point to change winner: one measure alone may be luck."""
    import numpy as np

    sizes = [len(c) for c in ball]
    if k == 0 or not sum(sizes):
        return ball
    rng = np.random.default_rng([k, 1])
    every = np.concatenate([c for c in ball if len(c)]).copy()
    every[:, :2] += rng.normal(0.0, MOVED_PX, (len(every), 2))
    every[:, 2] = np.minimum(every[:, 2] * np.exp(rng.normal(0.0, MOVED_PEAK, len(every))), 1.0)
    return np.split(every, np.cumsum(sizes)[:-1])


def reread(folder: Path, k: int = 0) -> dict:
    """match.json as the code of today makes it from the detections kept in the folder, where nothing is written. For
    `k` above 0, from these detections moved by a little."""
    import numpy as np

    from . import analyse, cache, detect, events
    from .steady import Shake

    got = cache.load(folder)
    if got is None or not (folder / "ball.npz").exists():
        raise ValueError(f"{folder}: no detections kept (events.pkl, ball.npz): analyse the video first")
    with np.load(folder / "ball.npz", allow_pickle=True) as z:
        ball = moved(np.split(z["cands"], z["ends"][:-1]), k)
        shake = Shake(z["to_cur"] if len(z["to_cur"]) else None)
        w, h = got["size"]
        seen = detect.Seen(got["fps"], len(z["read"]), w, h, ball, z["read"], z["cuts"], shake, [], [])
    cam, players = got["cam"], got["players"]
    reach = events.reach_px(cam, seen.fps)
    parts, zone = events.follow_ball(seen, cam, reach)
    got["rallies"] = events.rallies(parts, zone, seen.ball, players, cam, seen.fps, reach)
    settings = json.loads((folder / "job.json").read_text(encoding="utf-8"))["settings"]
    # what the owner corrected by hand would hide the mistakes
    settings = {**settings, "point_overrides": {}, "game_scores": None}
    return analyse.build(got, analyse.TableTennisSettings.from_dict(settings))


def beside(folder: Path) -> dict:
    """What was read on the umpire's board: match.json only says the score that came out of it."""
    from . import cache

    got = cache.load(folder) or {}
    return {"board": got["board"]} if "board" in got else {}


def from_video(folder: Path, sheet: dict) -> dict:
    """The table looked for in the video, as the setup page does when it opens, if the sheet says where it is."""
    if not sheet.get("table"):
        return {}
    from nitobad.video import read_frame

    from .find_table import propose
    from .table_search import search

    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    video = folder / str(job.get("video"))
    if not job.get("video") or not video.is_file():
        raise ValueError(f"{folder}: no video, the table of the sheet cannot be looked for")
    return {"table_found": search(lambda t: propose(read_frame(video, t)), job["meta"]["duration_s"])}


def detection_code() -> str:
    """A mark of the code that finds the ball and the players: `reread` does not run it, so a change there must be told.
    It is that of detect.py, of the modules of this folder it imports, and of the reading of a video."""
    here = Path(__file__).parent
    todo, files = [here / "detect.py"], set()
    while todo:
        path = todo.pop()
        if path in files or not path.exists():
            continue
        files.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                todo += [
                    here / f"{name}.py" for name in ([node.module] if node.module else [x.name for x in node.names])
                ]
    tree = ast.parse((here / "analyse.py").read_text(encoding="utf-8"))
    size = next(ast.dump(f) for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == "at_work_size")
    from nitobad import video

    code = [ast.dump(ast.parse(p.read_text(encoding="utf-8"))) for p in (*sorted(files), Path(video.__file__))]
    return hashlib.sha256("\n".join([*code, size]).encode()).hexdigest()[:12]


def outdated(folder: Path) -> str:
    """Why the detections kept in a folder are not those the code of today would make, or an empty text."""
    import numpy as np

    from nitobad.video import probe

    from . import cache, detect

    with np.load(folder / "ball.npz", allow_pickle=True) as z:
        made = z["key"].item()["v"] if "key" in z else detect.VERSION
    if made != detect.VERSION:
        return f"detections of version {made}, the code makes version {detect.VERSION}"
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    video, was = folder / str(job.get("video")), (cache.load(folder) or {}).get("meta") or {}
    if job.get("video") and video.is_file() and not (job.get("settings") or {}).get("trim") and "width" in was:
        now = probe(video)
        if (now["width"], now["height"]) != (was["width"], was["height"]):
            return (
                f"made on pictures of {was['width']}x{was['height']}, the code reads this video at "
                f"{now['width']}x{now['height']}"
            )
    return ""


SPORT = measuring.Sport(
    "table_tennis", RATES, load_sheet, compare, reread, outdated, detection_code, beside, from_video
)

if __name__ == "__main__":
    sys.exit(measuring.main(SPORT))
