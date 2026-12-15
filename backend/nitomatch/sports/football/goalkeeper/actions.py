"""The actions of a goalkeeper's video: every dive, block, jump, catch and distribution, with what is known of
the shot and of how it ended.

One sequence at a time (`sequence`): the goalkeeper is followed (keeper.py), their moves read from their posture
(moves.py), the ball followed and read against them (ballpath.py), the goal's geometry applied when the view has
its goal marked (measure.py). Each move then becomes an action:

- *when the ball was struck*: seen coming before the goalkeeper moved, the moment it starts coming
  (`shot.source` "ball"); marked by the owner ("user"); else placed REACTION_S before the goalkeeper moves
  ("estimated": the measures that hang on it say so);
- *was the goalkeeper set*: still (SET_SPEED) and on their feet in the instants before the strike;
- *how it ended*: "save" when the goalkeeper has the ball afterwards (caught) or it goes back out on the pitch
  (parried); "goal" when it ends behind them AND is shown in the goal: seen between the posts and past the line
  when the goal is marked (measure.in_goal), else the net moving where it went (net.py). A ball behind them that
  a marked goal shows wide or over is a save (parried) when they touched it, else off target. "unknown" when the
  ball was not seen well enough to tell, or went behind them with nothing to show it went in. The owner settles
  those in one click, and the statistics only count what is known;
- *where*: the goalkeeper's side and the height of the hand; with a marked goal, the part of the goal and the
  goalkeeper's place against the shooter's angle.

A ball the goalkeeper holds without having gone to ground is a *catch* when it came at them, and what they do
with it next is a *distribution*: thrown or kicked, after how long, to which side.

What the owner corrects (`corrections`) is applied last and wins: an action's kind, outcome, side, height, the
moment of the strike, where the ball was struck from, an action to ignore, one the analysis missed.
"""

from __future__ import annotations

import numpy as np

from . import ballpath, keeper, measure, moves, net
from .goal import Goal

REACTION_S = 0.25  # a strike nobody saw is placed this long before the goalkeeper moves
REACTION_MIN, REACTION_MAX = 0.05, 0.9  # a ball seen coming this long before the move was struck then
SET_S = 0.2  # the goalkeeper is judged set over this long before the strike...
SET_SPEED = 0.7  # ...moving slower than this (m/s)
REACH_M = 1.0  # what a goalkeeper covers each side without diving (goal.cover)
TOUCH_M = 0.7  # the goalkeeper touched a ball that came this near
REACH_MAX_M = (
    3.8  # a hand further than this from where the goalkeeper stood is a mismeasure (wrong scale, another person)
)
MOVE_MAX_S = 2.0  # ...and so is a dive that lasts longer than this: the goalkeeper was already moving
MATCH_S = 0.8  # a correction is for the action this close in time
RELEASE_M = 2.0  # the ball has left the goalkeeper when it is this far from them...
RELEASE_S = 1.5  # ...this long at most after they last had it
FOOT_M = 0.35  # a ball this low above the floor when it leaves was kicked
JOLT_S = 0.6  # the camera's jolt is read this long after the ball arrives
JOLT_MOST = 50.0  # ...and no ratio is told above this (a still camera has next to no tremor to compare with)
KINDS = ("dive", "block", "jump", "catch", "distribution")
OUTCOMES = ("save", "goal", "off_target", "unknown")
HANDLING = ("caught", "parried")
SIDES = ("left", "centre", "right")
HEIGHTS = ("low", "mid", "high")


def _credible(value: float | None, most: float) -> float | None:
    """The measure, or None when it is more than can be."""
    return value if value is not None and np.isfinite(value) and value <= most else None


def _row(frames: np.ndarray, frame: int) -> int:
    return int(min(max(np.searchsorted(frames, frame), 0), len(frames) - 1))


def height_of(goal: Goal, metres: float | None) -> str | None:
    """Low, mid or high: the third of the goal's height a hand `metres` above the floor is in."""
    if metres is None or not np.isfinite(metres):
        return None
    third = goal.height / 3
    return "low" if metres < third else "mid" if metres < 2 * third else "high"


def _stance(body: keeper.Body, row: int) -> dict:
    """How the goalkeeper stands on a row: feet apart (metres) and where the hands are against the trunk."""
    out = {}
    ankles = body.points[row, list(keeper.ANKLES)]
    if np.isfinite(ankles).all() and np.isfinite(body.scale[row]):
        out["stance_m"] = round(float(np.linalg.norm(ankles[0] - ankles[1]) / body.scale[row]), 2)
    up = body.upright
    wrists = body.points[row, list(keeper.WRISTS)]
    hips = body.points[row, list(keeper.HIPS)]
    shoulders = body.points[row, list(keeper.SHOULDERS)]
    if np.isfinite(wrists).all() and np.isfinite(hips).all() and np.isfinite(shoulders).all():
        hand, hip, shoulder = (wrists @ up).mean(), (hips @ up).mean(), (shoulders @ up).mean()
        out["hands"] = "low" if hand < hip else "high" if hand > shoulder else "mid"
    return out


def _jolt(shake: np.ndarray, times: np.ndarray, at: float) -> float | None:
    """How hard the camera was jolted in the instants after `at`, against its usual tremor (a ratio)."""
    size = np.linalg.norm(shake, axis=1)
    usual = float(np.median(size)) + 0.3
    near = size[(times >= at - 0.1) & (times <= at + JOLT_S)]
    return round(min(float(near.max()) / usual, JOLT_MOST), 1) if len(near) else None


def sequence(
    data: dict,
    item: dict,
    goal: Goal,
    height_m: float = keeper.HEIGHT_M,
    view: measure.View | None = None,
    pins: list = (),
    marks: list = (),
) -> dict:
    """The actions of one sequence (`item`: its `id`, `start`, `end`) from the detections `data` (detect.read).
    `pins`: where the owner clicked the goalkeeper ((frame, x, y)); `marks`: what they marked on actions
    ({t, strike_s, origin_px}), used while measuring. Returns {"actions", "body", "ball", "state", "place"}:
    the actions, and what they were read from, for the interface to draw."""
    fps = data["meta"]["fps"]
    size = (data["meta"]["width"], data["meta"]["height"])
    inside = (data["frame"] >= item["start"]) & (data["frame"] < item["end"])
    frames = data["frame"][inside]
    shake = data["shake"][inside]
    stir = data["stir"][inside] if len(data.get("stir", ())) == len(data["frame"]) else None
    stir_unit = float(data["meta"].get("stir_unit", 4.0))
    people = (data["p_frame"] >= item["start"]) & (data["p_frame"] < item["end"])
    p_frame, p_box, p_points = data["p_frame"][people], data["p_box"][people], data["p_points"][people]
    empty = {"actions": [], "body": None, "ball": None, "state": None, "place": None}
    if len(frames) < 5 or not people.any():
        return empty
    chosen = keeper.follow(
        p_frame, p_box, fps, [p for p in pins if item["start"] <= p[0] < item["end"]], data["p_shirt"][people]
    )
    if len(chosen) < 5:
        return empty
    body = keeper.body(
        p_frame[chosen], p_box[chosen], p_points[chosen], frames, fps, height_m, view.up if view is not None else None
    )
    if view is not None:
        body.facing = view.side
    state = moves.posture(body)
    balls = (data["b_frame"] >= item["start"]) & (data["b_frame"] < item["end"])
    rows = ballpath.candidates(
        data["b_frame"][balls], data["b_box"][balls], data["b_conf"][balls], p_frame, p_box, p_points, fps, size[1]
    )
    ball = ballpath.ball(rows, body, fps, goal.ball_m)
    places, sized = measure.place(view, body, state == 1) if view is not None else (None, None)
    t = body.t
    found = []

    def marked(at: float) -> dict:
        near = [m for m in marks if abs(float(m.get("t", -99)) - at) <= MATCH_S]
        return min(near, key=lambda m: abs(float(m["t"]) - at)) if near else {}

    def shot_of(start_row: int, evidence: dict, at: float) -> tuple[dict, int]:
        """When the ball was struck, and the row of that moment."""
        mark = marked(at)
        if mark.get("strike_s") is not None:
            when = float(mark["strike_s"])
            return {"t": round(when, 3), "source": "user"}, _row(frames, int(round(when * fps)))
        first = evidence.get("first")
        if evidence.get("coming") and first is not None:
            early = t[start_row] - t[first]
            if REACTION_MIN <= early <= REACTION_MAX:
                return {"t": round(float(t[first]), 3), "source": "ball"}, int(first)
        when = max(float(t[0]), float(t[start_row]) - REACTION_S)
        return {"t": round(when, 3), "source": "estimated"}, _row(frames, int(round(when * fps)))

    def before_strike(strike_row: int) -> dict:
        lo = int(np.searchsorted(t, t[strike_row] - SET_S))
        speeds = body.speed[lo : strike_row + 1]
        speeds = speeds[np.isfinite(speeds)]
        out = _stance(body, strike_row)
        if len(speeds):
            out["set_speed_ms"] = round(float(speeds.mean()), 2)
            out["set"] = bool(speeds.mean() < SET_SPEED and (state[lo : strike_row + 1] == 1).all())
        return out

    def position_of(strike_row: int, evidence: dict, at: float) -> dict | None:
        if view is None or places is None:
            return None
        row = measure.last_place(places, strike_row, t)
        if row is None:
            return None
        origin, read = None, None
        mark = marked(at)
        first = evidence.get("first")
        if mark.get("origin_px"):
            # the owner's click: on the ground when the camera sees it, else at the ball's size around then
            width = float(ball.width[first]) if first is not None and np.isfinite(ball.width[first]) else None
            origin, _ = measure.origin(view, mark["origin_px"], width, goal.ball_m, on_ground=True)
            read = "user" if origin is not None else None
        elif first is not None and evidence.get("coming") and np.isfinite(ball.centre[first]).all():
            origin, read = measure.origin(view, ball.centre[first], float(ball.width[first]), goal.ball_m)
        out = measure.position(view, places[row], origin, REACH_M)
        out["source"] = "size" if sized[row] else "feet"
        if "from" in out:
            out["from"]["source"] = read
        return out

    for move in moves.moves(body, size):
        start_row, landed_row = _row(frames, move["start"]), _row(frames, move["landed"])
        evidence = ballpath.around(ball, start_row, landed_row)
        shot, strike_row = shot_of(start_row, evidence, move["start_s"])
        ready = before_strike(strike_row)
        touched = evidence["touch_m"] is not None and evidence["touch_m"] <= TOUCH_M
        went_in, net_moved = None, None
        if evidence["behind"] and body.facing == "behind" and not evidence["held"]:
            rows = evidence["behind_rows"]
            if view is not None:
                went_in = measure.in_goal(view, ball.centre[rows], ball.width[rows], goal.ball_m)
            net_moved = net.moved(stir, stir_unit, size, t, ball.centre, ball.width, rows, strike_row)
        if evidence["held"]:
            outcome, handling, sure = "save", "caught", True
        elif (went_in == "in" and net_moved is not False) or (went_in is None and net_moved):
            outcome, handling, sure = "goal", None, bool(touched or evidence["coming"])
        elif went_in == "out":
            outcome, handling, sure = ("save", "parried", True) if touched else ("off_target", None, True)
        elif evidence["behind"] and body.facing == "behind":
            outcome, handling, sure = "unknown", None, False
        elif evidence["out"]:
            outcome, handling, sure = "save", "parried", bool(touched)
        else:
            outcome, handling, sure = "unknown", None, False
        side_m = move["sideways_m"] if move["kind"] != "block" else move.get("reach_m", 0.0)
        in_goal = {}
        if view is not None and places is not None:
            row = measure.last_place(places, start_row, t)
            if row is not None:
                in_goal = measure.move_in_goal(view, body, start_row, landed_row, move.get("reach_frame"), places[row])
        if "sideways_m" in in_goal:  # metres along the real goal line: the goalkeeper's right is x > 0
            towards = in_goal["sideways_m"] if move["kind"] != "block" else in_goal.get("reach_m", 0.0)
        else:
            towards = float(body.right(side_m))
        side = "centre" if abs(towards) < 0.3 or move["image_side"] == "centre" else "right" if towards > 0 else "left"
        reach_height = in_goal.get("reach_height_m", move.get("reach_height_m"))
        when_touched = float(t[evidence["touch"]]) if touched else None
        action = {
            "sequence": item["id"],
            "t": move["start_s"],
            "end_s": move["landed_s"],
            "kind": move["kind"],
            "outcome": outcome,
            "handling": handling,
            "sure": sure,
            "side": side,
            "height": height_of(goal, reach_height),
            "shot": shot,
            "keeper": {
                "move_s": _credible(move["move_s"], MOVE_MAX_S),
                "recovery_s": move["recovery_s"],
                "sideways_m": _credible(abs(in_goal.get("sideways_m", move["sideways_m"])), REACH_MAX_M),
                "reach_m": _credible(abs(in_goal.get("reach_m", move.get("reach_m") or 0.0)) or None, REACH_MAX_M),
                "reach_height_m": reach_height,
                "speed_ms": move["speed_ms"],
                "airborne": move["airborne"],
                "scale": "goal" if "sideways_m" in in_goal else "body",
                **ready,
            },
            "position": position_of(strike_row, evidence, move["start_s"]),
            "zone": in_goal.get("zone"),
            "ball": {
                "seen": bool(evidence["seen_before"] or evidence["seen_after"]),
                "touch_m": evidence["touch_m"],
                "touch_s": round(when_touched, 3) if when_touched is not None else None,
                "out_side": evidence["out_side"],
                "jolt": _jolt(shake, t, when_touched if when_touched is not None else move["landed_s"]),
                "in_goal": went_in,
                "net": net_moved,
            },
            "replay_of": None,
            "source": "auto",
            "_path": moves.path_of(body, move["down"], move["landed"]),
        }
        if shot["source"] != "estimated":
            early = round(move["start_s"] - shot["t"], 2)
            action["keeper"]["reaction_s"] = early if 0 <= early <= 1.5 else None
        found.append(action)

    # the ball in the goalkeeper's hands: a catch when it came at them, then what they do with it
    busy = [(a["t"] - 0.3, a["end_s"] + 2.5) for a in found]
    for a, b in ballpath.held(ball):
        if not any(lo <= t[a] <= hi for lo, hi in busy):
            evidence = ballpath.around(ball, a, a)
            if evidence["coming"]:
                shot, strike_row = shot_of(a, evidence, float(t[a]))
                found.append(
                    {
                        "sequence": item["id"],
                        "t": round(float(t[a]), 3),
                        "end_s": round(float(t[min(b, len(t) - 1)]), 3),
                        "kind": "catch",
                        "outcome": "save",
                        "handling": "caught",
                        "sure": True,
                        "side": "centre",
                        "height": None,
                        "shot": shot,
                        "keeper": before_strike(strike_row),
                        "position": position_of(strike_row, evidence, float(t[a])),
                        "zone": None,
                        "ball": {
                            "seen": True,
                            "touch_m": 0.0,
                            "touch_s": round(float(t[a]), 3),
                            "out_side": None,
                            "jolt": None,
                        },
                        "replay_of": None,
                        "source": "auto",
                        "_path": None,
                    }
                )
        released = _release(ball, body, a, b)
        if released is not None:
            found.append({"sequence": item["id"], **released, "replay_of": None, "source": "auto", "_path": None})
    found.sort(key=lambda action: action["t"])
    return {"actions": found, "body": body, "ball": ball, "state": state, "place": places}


def _release(ball: ballpath.Ball, body: keeper.Body, a: int, b: int) -> dict | None:
    """What the goalkeeper did with a ball they held from row `a` to row `b`: a distribution when the ball is
    seen leaving them, None when it is not (lost from sight in their arms, the sequence ends)."""
    t = ball.t
    last = b - 1
    after = np.flatnonzero(np.isfinite(ball.gap[b:]) & (t[b:] <= t[last] + RELEASE_S)) + b
    gone = after[ball.gap[after] >= RELEASE_M] if len(after) else after
    if not len(gone):
        return None
    left = int(gone[0])
    up = body.upright
    # thrown or kicked: how high above the floor the ball was when it left
    floor = moves._floor(body, last)
    high = (
        float(((ball.centre[last] - floor) @ up) / body.scale[last]) if np.isfinite(ball.centre[last]).all() else np.nan
    )
    how = "kick" if np.isfinite(high) and high <= FOOT_M else "throw"
    moved = ball.centre[left] - ball.centre[last]
    across = float(body.right(moved @ np.array([-up[1], up[0]])))
    side = "centre" if abs(across) < 0.25 * np.linalg.norm(moved) else "right" if across > 0 else "left"
    return {
        "t": round(float(t[last]), 3),
        "end_s": round(float(t[left]), 3),
        "kind": "distribution",
        "outcome": None,
        "handling": None,
        "sure": True,
        "side": side,
        "height": None,
        "shot": None,
        "keeper": {"hold_s": round(float(t[last] - t[a]), 1), "how": how},
        "position": None,
        "zone": None,
        "ball": {"seen": True, "touch_m": None, "touch_s": None, "out_side": None, "jolt": None},
    }


def mark_replays(actions: list[dict], views: dict[int, int | None]) -> None:
    """Marks the moves an edited video shows twice (`replay_of`: the `id` of the first showing). `views`: the
    view of each sequence. Only the moves of one view are compared, and only within REPLAY_S."""
    seen: list[dict] = []
    for action in actions:
        path = action.get("_path")
        if path is None:
            continue
        for earlier in seen:
            same_view = views.get(action["sequence"]) == views.get(earlier["sequence"])
            if same_view and action["t"] - earlier["t"] <= moves.REPLAY_S and moves.same_move(earlier["_path"], path):
                action["replay_of"] = earlier["id"]
                break
        else:
            seen.append(action)


def correct(actions: list[dict], corrections: list[dict]) -> list[dict]:
    """The actions with the owner's corrections applied: {"t", "set": {...}} changes the action nearest `t`
    (kind, outcome, handling, side, height, zone, ignore); {"t", "sequence", "add": {...}} adds one the
    analysis missed. Each correction used is marked on its action (`source` "user")."""
    out = [dict(action) for action in actions]
    for correction in corrections or []:
        at = float(correction.get("t", -99))
        if isinstance(correction.get("add"), dict):
            added = correction["add"]
            out.append(
                {
                    "sequence": correction.get("sequence"),
                    "t": round(at, 3),
                    "end_s": round(at + 1.0, 3),
                    "kind": added.get("kind") if added.get("kind") in KINDS else "dive",
                    "outcome": added.get("outcome") if added.get("outcome") in OUTCOMES else "unknown",
                    "handling": added.get("handling") if added.get("handling") in HANDLING else None,
                    "sure": True,
                    "side": added.get("side") if added.get("side") in SIDES else None,
                    "height": added.get("height") if added.get("height") in HEIGHTS else None,
                    "shot": {"t": round(at, 3), "source": "user"},
                    "keeper": {},
                    "position": None,
                    "zone": added.get("zone"),
                    "ball": {"seen": False, "touch_m": None, "touch_s": None, "out_side": None, "jolt": None},
                    "replay_of": None,
                    "source": "user",
                }
            )
            continue
        changes = correction.get("set")
        near = [a for a in out if abs(a["t"] - at) <= MATCH_S and a["source"] != "user-added"]
        if not isinstance(changes, dict) or not near:
            continue
        action = min(near, key=lambda a: abs(a["t"] - at))
        for key, allowed in (("kind", KINDS), ("outcome", OUTCOMES), ("side", SIDES), ("height", HEIGHTS)):
            if changes.get(key) in allowed:
                action[key] = changes[key]
        if "handling" in changes:
            action["handling"] = changes["handling"] if changes["handling"] in HANDLING else None
        if "outcome" in changes:
            action["sure"] = True
            if action["outcome"] != "save":
                action["handling"] = None
        if isinstance(changes.get("zone"), dict):
            action["zone"] = changes["zone"]
        if "ignore" in changes:
            action["ignored"] = bool(changes["ignore"])
        if "replay" in changes and not changes["replay"]:
            action["replay_of"] = None
        action["source"] = "user"
    out.sort(key=lambda action: action["t"])
    return out
