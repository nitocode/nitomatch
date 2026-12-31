"""The match's figures, per player (side 0 = player A, side 1 = player B), from the points read (events.py), the score
decoded (scoring.py) and the strokes named (shots.py).

Strokes are numbered from the serve (1): the server plays the odd ones, the receiver the even ones. The three-phase
method (Wu Huanqun, 1988) puts each point, for each player, in the phase of that player's own last stroke:
serve-attack (strokes 1 and 3), receive-attack (2 and 4), rally (5 and more). "Scoring" is the share of a phase's
points won, "usage" the share of all the points it settled.

Every figure counts what was seen, and each ratio comes with the number it is out of (`n`), so that the advice
(advice.py) does not judge on three serves.
"""

from __future__ import annotations

import numpy as np

from . import footwork
from .table import DEPTHS, LANES, LENGTH

PHASES = ("serve_attack", "receive_attack", "rally")
LENGTHS = (("1-2", 1, 2), ("3-4", 3, 4), ("5-7", 5, 7), ("8+", 8, 10**6))
MOMENTS = ("start", "middle", "end")  # of a game: before 5 points, 5 to 8, from 9 on (the leader's points)
STROKES = ("forehand", "backhand")
ERRORS = ("net", "out", "missed", "serve_fault")


def ratio(num: int, den: int) -> dict:
    return {"value": round(num / den, 3) if den else None, "num": int(num), "n": int(den)}


def _mean(vals: list[float], digits: int = 2) -> dict:
    return {"value": round(float(np.mean(vals)), digits) if vals else None, "n": len(vals)}


def own_last(strokes: int, serving: bool) -> int:
    """The number of a player's own last stroke in a rally of `strokes`; a receiver who touched nothing was on
    stroke 2."""
    if serving:
        return strokes if strokes % 2 else max(1, strokes - 1)
    return strokes if strokes % 2 == 0 and strokes else max(2, strokes - 1)


def phase(strokes: int, serving: bool) -> str:
    last = own_last(strokes, serving)
    return PHASES[2] if last >= 5 else PHASES[0] if serving else PHASES[1]


def moment(points: list[int]) -> str:
    top = max(points)
    return MOMENTS[0] if top < 5 else MOMENTS[1] if top < 9 else MOMENTS[2]


def _grid() -> dict:
    return {d: {ln: {"n": 0, "won": 0} for ln in LANES} for d in DEPTHS}


def _streak(points: list[dict], side: int) -> int:
    best = run = 0
    for p in points:
        run = run + 1 if p["winner"] == side else 0
        best = max(best, run)
    return best


def compute(points: list[dict], players=None, fps: float = 50.0) -> dict:
    """`points`: the points as match.json gives them, their sides decoded; `players`: the slots' positions."""
    played = [p for p in points if not p.get("ignored") and p.get("winner") in (0, 1)]
    out = {str(side): _side(played, side, players, fps) for side in (0, 1)}
    lengths = [p["strokes"] for p in played if p.get("strokes")]
    seconds = [p["t1"] - p["t0"] for p in played if p.get("strokes")]
    out["match"] = {
        "points": len(played),
        "rally_mean": _mean(lengths, 1)["value"],
        "rally_median": float(np.median(lengths)) if lengths else None,
        "rally_max": max(lengths) if lengths else None,
        "seconds_mean": _mean(seconds, 1)["value"],
        "play_share": None,
        "lengths": {name: sum(1 for n in lengths if a <= n <= b) for name, a, b in LENGTHS},
        "within_four": ratio(sum(1 for n in lengths if n <= 4), len(lengths)),
    }
    if played and played[-1]["t1"] > played[0]["t0"]:
        out["match"]["play_share"] = round(sum(seconds) / (played[-1]["t1"] - played[0]["t0"]), 3)
    return out


def _side(played: list[dict], side: int, players, fps: float) -> dict:
    serve = [p for p in played if p.get("server") == side]
    receive = [p for p in played if p.get("server") == 1 - side]
    won = lambda ps: sum(1 for p in ps if p["winner"] == side)  # noqa: E731
    known = [p for p in played if p.get("strokes") and p.get("server") in (0, 1)]

    phases = {name: {"won": 0, "lost": 0} for name in PHASES}
    lengths = {name: {"won": 0, "n": 0} for name, _, _ in LENGTHS}
    for p in known:
        phases[phase(p["strokes"], p["server"] == side)]["won" if p["winner"] == side else "lost"] += 1
        for name, a, b in LENGTHS:
            if a <= p["strokes"] <= b:
                lengths[name]["n"] += 1
                lengths[name]["won"] += int(p["winner"] == side)
    third = [p for p in known if p["server"] == side and p["strokes"] == 3]
    moments = {name: {"won": 0, "n": 0} for name in MOMENTS}
    tight = {"won": 0, "n": 0}
    for p in played:
        before = p["score_before"]["points"]
        m = moments[moment(before)]
        m["n"] += 1
        m["won"] += int(p["winner"] == side)
        if min(before) >= 8:
            tight["n"] += 1
            tight["won"] += int(p["winner"] == side)

    ends = {name: 0 for name in ("winners", *ERRORS)}
    strokes = {name: {"n": 0, "errors": 0, "winners": 0} for name in STROKES}
    kinds: dict[str, int] = {}
    spins = {"topspin": 0, "backspin": 0}
    speeds: dict[str, list[float]] = {}
    serve_grid, rally_grid = _grid(), _grid()
    samples = []
    clear, behind, run = [], [], []
    returned = {"n": 0, "failed": 0}
    direct = {"n": 0, "won": 0}
    long_faced = {"n": 0, "attacked": 0}
    for p in played:
        hits = p.get("hits") or []
        last = hits[-1] if hits else None
        how = p.get("how")
        if last is not None and how:
            if last["side"] == side and p["winner"] == side and how == "winner":
                ends["winners"] += 1
            if p["winner"] != side and how in ERRORS and (last["side"] == side or how == "missed"):
                ends[how] += 1
        if p.get("server") == 1 - side and p.get("strokes") and how != "serve_fault":
            returned["n"] += 1
            returned["failed"] += int(p["winner"] != side and p["strokes"] <= 2)
        if p.get("server") == side and p.get("strokes"):
            direct["n"] += 1
            direct["won"] += int(p["winner"] == side and p["strokes"] <= 2)
        for i, h in enumerate(hits):
            if h["side"] != side:
                if h["n"] == 1 and side != p.get("server") and (h.get("landing") or {}).get("depth") == "long":
                    answer = hits[i + 1] if i + 1 < len(hits) else None
                    if answer is not None and answer.get("speed_kmh"):
                        long_faced["n"] += 1
                        long_faced["attacked"] += int(answer.get("kind") in ("topspin", "smash", "flick", "drive"))
                continue
            kind = h.get("kind") or "stroke"
            kinds[kind] = kinds.get(kind, 0) + 1
            if h.get("speed_kmh"):
                speeds.setdefault(kind, []).append(h["speed_kmh"])
            place = h.get("landing")
            if place:
                cell = (serve_grid if h["n"] == 1 else rally_grid)[place["depth"]][place["lane"]]
                cell["n"] += 1
                cell["won"] += int(p["winner"] == side)
            if h["n"] == 1:
                continue
            if h.get("net_clearance_m") is not None and place:
                clear.append(h["net_clearance_m"])
            if h.get("pos"):
                y = h["pos"][1]
                behind.append(-y if h["end"] == 0 else y - LENGTH)
            if h.get("spin") in spins:
                spins[h["spin"]] += 1
            s = strokes.get(h.get("stroke") or "")
            if s is not None:
                s["n"] += 1
                if h is last:
                    s["errors"] += int(p["winner"] != side and how in ("net", "out"))
                    s["winners"] += int(p["winner"] == side and how == "winner")
        slot = (p.get("slots") or {}).get(str(side))
        if players is not None and slot is not None:
            f0, f1 = int(p["t0"] * fps), int(p["t1"] * fps) + 1
            if p.get("strokes", 0) and p["strokes"] >= 3:
                sample = footwork.measure(players, slot, f0, f1, fps)
                if sample is not None:
                    samples.append(sample)
            path = players.pos[slot, f0:f1:5]
            path = path[np.isfinite(path[:, 0])]
            if len(path) > 2:
                steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
                run.append(float(steps[steps < 1.2].sum()))

    n_serve = [h for p in serve for h in (p.get("hits") or [])[:1] if h.get("landing")]
    cells = [(h["landing"]["depth"], h["landing"]["lane"]) for h in n_serve]
    favourite = max(set(cells), key=lambda c: (cells.count(c), c)) if cells else None
    placed = sum(c["n"] for row in rally_grid.values() for c in row.values())
    return {
        "points_won": won(played),
        "points": len(played),
        "serve_won": ratio(won(serve), len(serve)),
        "receive_won": ratio(won(receive), len(receive)),
        "serve_faults": ratio(sum(1 for p in serve if p.get("how") == "serve_fault"), len(serve)),
        "serve_direct": ratio(direct["won"], direct["n"]),
        "receive_errors": ratio(returned["failed"], returned["n"]),
        "phases": {
            k: {**v, "scoring": ratio(v["won"], v["won"] + v["lost"]), "usage": ratio(v["won"] + v["lost"], len(known))}
            for k, v in phases.items()
        },
        "third_ball": {"won": won(third), "lost": len(third) - won(third)},
        "lengths": {k: ratio(v["won"], v["n"]) for k, v in lengths.items()},
        "moments": {k: ratio(v["won"], v["n"]) for k, v in moments.items()},
        "tight": ratio(tight["won"], tight["n"]),
        "best_run": _streak(played, side),
        "worst_run": _streak(played, 1 - side),
        "ends": ends,
        "errors": sum(ends[e] for e in ("net", "out", "serve_fault")),
        "strokes": {k: {**v, "error_rate": ratio(v["errors"], v["n"])} for k, v in strokes.items()},
        "kinds": kinds,
        "spins": spins,
        "speed": {k: {**_mean(v, 1), "max": round(max(v), 1)} for k, v in speeds.items()},
        "serve_grid": serve_grid,
        "serve_long": ratio(sum(1 for d, _ in cells if d == "long"), len(cells)),
        "serve_same": {**ratio(cells.count(favourite) if favourite else 0, len(cells)), "zone": favourite},
        "long_serves_attacked": ratio(long_faced["attacked"], long_faced["n"]),
        "rally_grid": rally_grid,
        "rally_long": ratio(sum(c["n"] for c in rally_grid["long"].values()), placed),
        "rally_middle": ratio(sum(row["middle"]["n"] for row in rally_grid.values()), placed),
        "net_clearance": _mean(clear),
        "behind_table": _mean(behind),
        "footwork": footwork.summary(samples),
        "run_per_point": _mean(run),
    }
