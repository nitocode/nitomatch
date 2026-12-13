"""The figures of a goalkeeper's session, counted from its actions.

Only what is known is counted: an action the owner set aside, the replay of a move already counted, are left
out; a shot whose outcome nobody saw is "unknown" and stays out of the save rate (it says how many there are).
"""

from __future__ import annotations

import statistics

SHOTS = ("dive", "block", "jump", "catch")  # the actions that answer a shot
SIDES = ("left", "centre", "right")
HEIGHTS = ("low", "mid", "high")


def counted(actions: list[dict]) -> list[dict]:
    """The actions that count: not set aside, not a replay."""
    return [a for a in actions if not a.get("ignored") and a.get("replay_of") is None]


def _median(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(statistics.median(values), 2) if values else None


def _mean(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 2) if values else None


def _split(shots: list[dict], key: str, names: tuple) -> dict:
    out = {}
    for name in names:
        mine = [a for a in shots if a.get(key) == name]
        saves = sum(a["outcome"] == "save" for a in mine)
        goals = sum(a["outcome"] == "goal" for a in mine)
        out[name] = {
            "shots": len(mine),
            "saves": saves,
            "goals": goals,
            "save_rate": round(saves / (saves + goals), 3) if saves + goals else None,
        }
    return out


def compute(actions: list[dict], seconds: float, hold_limit_s: float) -> dict:
    """The session's statistics. `seconds`: how much video was analysed; `hold_limit_s`: how long the laws let a
    goalkeeper hold the ball."""
    kept = counted(actions)
    shots = [a for a in kept if a["kind"] in SHOTS and a["outcome"] != "off_target"]
    saves = [a for a in shots if a["outcome"] == "save"]
    goals = [a for a in shots if a["outcome"] == "goal"]
    unknown = [a for a in shots if a["outcome"] == "unknown"]
    dives = [a for a in kept if a["kind"] == "dive"]
    released = [a for a in kept if a["kind"] == "distribution"]
    keepers = [a.get("keeper") or {} for a in shots]
    told = [k["set"] for k in keepers if k.get("set") is not None]
    placed = [a["position"] for a in shots if a.get("position")]
    angled = [p["off_line_m"] for p in placed if p.get("off_line_m") is not None]
    zones: dict[str, dict] = {}
    for a in shots:
        zone = a.get("zone")
        if not zone or a["outcome"] not in ("save", "goal"):
            continue
        cell = zones.setdefault(f"{zone['row']}-{zone['column']}", {"saves": 0, "goals": 0})
        cell["saves" if a["outcome"] == "save" else "goals"] += 1

    def dives_to(side: str) -> dict:
        mine = [a for a in dives if a.get("side") == side]
        # in front of a marked goal a reach is in real metres whichever way the dive goes; at the body's own
        # scale a dive towards the camera looks longer than the same one away from it
        on_goal = [a for a in mine if (a.get("keeper") or {}).get("scale") == "goal"]
        return {
            "count": len(mine),
            "reach_m": _mean((a.get("keeper") or {}).get("reach_m") for a in mine),
            "move_s": _median((a.get("keeper") or {}).get("move_s") for a in mine),
            "on_goal": len(on_goal),
            "reach_goal_m": _mean((a.get("keeper") or {}).get("reach_m") for a in on_goal),
        }

    holds = [(a.get("keeper") or {}).get("hold_s") for a in released]
    return {
        "seconds": round(seconds, 1),
        "actions": len(kept),
        "replays": sum(a.get("replay_of") is not None for a in actions),
        "shots": len(shots),
        "saves": len(saves),
        "goals": len(goals),
        "unknown": len(unknown),
        "off_target": sum(a["outcome"] == "off_target" for a in kept),
        "save_rate": round(len(saves) / (len(saves) + len(goals)), 3) if saves or goals else None,
        "caught": sum(a.get("handling") == "caught" for a in saves),
        "parried": sum(a.get("handling") == "parried" for a in saves),
        "kinds": {kind: sum(a["kind"] == kind for a in kept) for kind in (*SHOTS, "distribution")},
        "sides": _split(shots, "side", SIDES),
        "heights": _split(shots, "height", HEIGHTS),
        "zones": zones,
        "dives": {
            "count": len(dives),
            "left": dives_to("left"),
            "right": dives_to("right"),
            "move_s": _median((a.get("keeper") or {}).get("move_s") for a in dives),
            "reach_m": _mean((a.get("keeper") or {}).get("reach_m") for a in dives),
            "best_reach_m": max(((a.get("keeper") or {}).get("reach_m") or 0.0 for a in dives), default=None),
            "airborne": sum(bool((a.get("keeper") or {}).get("airborne")) for a in dives),
        },
        "set": {
            "known": len(told),
            "set": sum(told),
            "share": round(sum(told) / len(told), 3) if told else None,
        },
        "reaction_s": _median(k.get("reaction_s") for k in keepers),
        "reactions": sum(k.get("reaction_s") is not None for k in keepers),
        "recovery_s": _median(k.get("recovery_s") for k in keepers),
        "position": {
            "known": len(placed),
            "depth_m": _median(p.get("depth_m") for p in placed),
            "off_line_m": _median(abs(v) for v in angled),
            "off_line_side_m": _mean(angled),  # its sign: which side the goalkeeper leans to
            "angles": len(angled),
            "by_size": sum(p.get("source") == "size" for p in placed),  # read from the body's size, not the feet
        },
        "distribution": {
            "count": len(released),
            "throws": sum((a.get("keeper") or {}).get("how") == "throw" for a in released),
            "kicks": sum((a.get("keeper") or {}).get("how") == "kick" for a in released),
            "hold_s": _median(holds),
            "longest_hold_s": max((h for h in holds if h is not None), default=None),
            "over_limit": sum(h is not None and h > hold_limit_s for h in holds),
            "sides": {side: sum(a.get("side") == side for a in released) for side in SIDES},
        },
    }
