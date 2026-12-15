"""The owner's corrections and the running score, on the events of match.json.

The analysis finds the rallies and says who won each one as well as it can see. What it got wrong the owner
corrects on the Analysis tab: the winner of a rally, why, who served, where it starts and ends, a rally that is
not one, a rally that was missed, the kind or the player of a touch. `correct` applies that list to the events as
the analysis found them, so a correction never needs the video again; `count` then gives each rally its set and
the score after it, and `results` tells each touch how it ended (a point, an error, blocked, or play went on).

Everything here works on the plain dictionaries written in match.json (docs/match-format.md): `rally` and `touch`
events, teams "A" and "B", times in seconds of the video. Call them in this order: correct, count, results."""

from __future__ import annotations

import copy

TEAMS = ("A", "B")
REASONS = (
    "ace",
    "serve_error",
    "kill",
    "attack_error",
    "block",
    "blocked_out",
    "net",
    "ball_down",
    "out",
    "fault",
    "unknown",
)
KINDS = ("serve", "reception", "set", "attack", "block", "dig", "free_ball", "other")
GIVEN = ("serve_error", "attack_error", "net", "out", "fault")  # the point is an error of the team that lost it
RALLY_NEAR_S = 1.5  # a correction names a rally by its start, this near
TOUCH_NEAR_S = 0.4  # ...and a touch by its time, this near
AFTER_S = 0.5  # a touch this long after the end of a rally is still of that rally
EDGE_S = 0.05  # times are rounded: a serve may read a hair before its rally's start
# points of a set, points of the deciding set, which set is the deciding one
SETS = {"indoor": (25, 15, 5), "beach": (21, 15, 3)}
CLEAR = 2  # a set is won with this many points more than the other team


def other(team: str) -> str:
    return "B" if team == "A" else "A"


def rallies(events: list[dict]) -> list[dict]:
    """The rallies among the events, in time order."""
    return sorted((e for e in events if e.get("type") == "rally"), key=lambda r: r["t"])


def touches(events: list[dict]) -> dict:
    """The touches of each rally, in time order: {rally id: [touch...]}."""
    out: dict = {}
    for event in sorted((e for e in events if e.get("type") == "touch"), key=lambda t: t["t"]):
        out.setdefault(event.get("rally"), []).append(event)
    return out


def counted(rally: dict) -> bool:
    """A rally that counts for the score and the statistics: not set aside, and somebody won it."""
    return not rally.get("ignored") and rally.get("winner") in TEAMS


def team_of(touch: dict) -> str | None:
    """The team of a touch: the one written, else the letter of its player."""
    if touch.get("team") in TEAMS:
        return touch["team"]
    player = touch.get("player")
    return player[0] if isinstance(player, str) and player[:1] in TEAMS else None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _far(rally: dict, t: float) -> float:
    """How far a time is from the start of a rally: the one it was found at, or the one the owner moved it to."""
    return min(abs(rally.get("found_t", rally["t"]) - t), abs(rally["t"] - t))


def _holds(rally: dict, t: float) -> bool:
    return rally["t"] - EDGE_S <= t <= rally["end_t"] + AFTER_S


def _added(t: float, add: dict, found: list[dict]) -> dict | None:
    """A rally the owner adds: it has no touch, only what the owner says of it."""
    end, winner = add.get("end"), add.get("winner")
    if not _number(end) or end <= t or winner not in (*TEAMS, None):
        return None
    near = min(found, key=lambda r: abs(r["t"] - t), default=None)
    return {
        "type": "rally",
        "id": 0,
        "t": round(float(t), 2),
        "end_t": round(float(end), 2),
        "duration_s": round(float(end) - float(t), 2),
        "set": 1,
        "view": near.get("view", 0) if near else 0,
        "serving": add.get("serving") if add.get("serving") in TEAMS else None,
        "server": None,
        "winner": winner,
        "reason": add.get("reason") if add.get("reason") in REASONS else "unknown",
        "by": None,
        "score_after": None,
        "touches": 0,
        "crossings": 0,
        "landing": None,
        "confident": True,
        "reviewed": True,
        "source": "user",
    }


def _change_rally(rally: dict, change: dict) -> None:
    if "winner" in change and change["winner"] in (*TEAMS, None):
        if change["winner"] != rally.get("winner"):
            rally["reason"], rally["by"] = "unknown", None  # the reason found was the other team's
        rally["winner"], rally["confident"] = change["winner"], True
    if change.get("reason") in REASONS and change["reason"] != rally.get("reason"):
        rally["reason"], rally["by"] = change["reason"], None  # `results` names the player again
    if change.get("serving") in TEAMS:
        rally["serving"] = change["serving"]
    if isinstance(change.get("ignored"), bool):
        if change["ignored"]:
            rally["ignored"] = True
        else:
            rally.pop("ignored", None)
    start = float(change["start"]) if _number(change.get("start")) else rally["t"]
    end = float(change["end"]) if _number(change.get("end")) else rally["end_t"]
    if end > start:
        if round(start, 2) != rally["t"]:
            rally.setdefault("found_t", rally["t"])  # corrections go on naming it by the start it was found at
        rally["t"], rally["end_t"] = round(start, 2), round(end, 2)
        rally["duration_s"] = round(end - start, 2)
    rally["reviewed"] = True


def _change_touch(touch: dict, change: dict) -> bool:
    """Applies a correction to a touch; False when the touch is to be dropped."""
    if change.get("ignored") is True:
        return False
    if change.get("kind") in KINDS:
        touch["kind"] = change["kind"]
    if "player" in change:
        player = change["player"]
        if player is None:
            touch["player"] = None
        elif isinstance(player, str) and player[:1] in TEAMS:
            touch["player"], touch["team"] = player, player[0]
    return True


def correct(events: list[dict], corrections: list[dict] | None) -> list[dict]:
    """The events with the owner's corrections applied, as a new list (the events given are left as they are).

    A correction `{t, set}` changes the rally whose start is nearest `t`: the start the analysis found (kept on
    the rally as `found_t` once the owner has moved it) or the moved one, so the same list can be applied again
    to events already corrected; `{t, add}` adds a rally; `{touch, set}` changes or drops the touch nearest that
    time. A correction that matches nothing is skipped. A touch belongs to the rally that holds its time: after
    a start or an end is moved, touches change rally or are dropped. A rally set aside stays in the events with
    `ignored: true`. The rallies are numbered again in time order, 1 to n, and the touches follow."""
    events = copy.deepcopy(list(events))
    found = [e for e in events if e.get("type") == "rally"]
    by_id = {rally.get("id"): rally for rally in found}
    homes = [[e, by_id.get(e.get("rally"))] for e in events if e.get("type") == "touch"]
    rest = [e for e in events if e.get("type") not in ("rally", "touch")]
    for correction in corrections or ():
        if not isinstance(correction, dict):
            continue
        change, t = correction.get("set"), correction.get("t")
        if isinstance(correction.get("add"), dict) and _number(t):
            rally = _added(t, correction["add"], found)
            if rally is not None:
                found.append(rally)
        elif isinstance(change, dict) and _number(correction.get("touch")):
            at = correction["touch"]
            near = min(homes, key=lambda pair: abs(pair[0]["t"] - at), default=None)
            if near is not None and abs(near[0]["t"] - at) <= TOUCH_NEAR_S and not _change_touch(near[0], change):
                homes.remove(near)
        elif isinstance(change, dict) and _number(t):
            near = min(found, key=lambda rally: _far(rally, t), default=None)
            if near is not None and _far(near, t) <= RALLY_NEAR_S:
                _change_rally(near, change)
    found.sort(key=lambda rally: rally["t"])
    for number, rally in enumerate(found, 1):
        rally["id"] = number
    kept = []
    for touch, home in homes:
        if home is None or not _holds(home, touch["t"]):
            home = next((rally for rally in reversed(found) if _holds(rally, touch["t"])), None)
        if home is not None:
            touch["rally"] = home["id"]
            kept.append(touch)
    out = found + kept + rest
    out.sort(key=lambda e: (e.get("t", 0.0), e.get("type") != "rally"))
    return out


def count(events: list[dict], court_kind: str = "indoor") -> dict:
    """Gives each rally its set (from 1) and, when it counts, the score after it ({A, B}, points of the set);
    returns the score of the video: {"points": rallies won, "sets": points per set (the last one is the set
    being played), "sets_won"}. A rally whose serving team is unknown gets the team of its serve, else the
    winner of the rally before.

    A set ends at 25 (the fifth at 15) indoors, at 21 (the third at 15) on the beach, two points clear. A video
    is often a choice of points of a match: sets are counted only from the points it shows."""
    set_to, last_to, last_set = SETS.get(court_kind, SETS["indoor"])
    serves = {number: team_of(own[0]) for number, own in touches(events).items() if own[0].get("kind") == "serve"}
    points, won = {"A": 0, "B": 0}, {"A": 0, "B": 0}
    sets: list[dict] = []
    current: dict | None = None
    number, previous = 1, None
    for rally in rallies(events):
        rally["set"] = number
        if rally.get("serving") not in TEAMS and not rally.get("ignored"):
            rally["serving"] = serves.get(rally.get("id")) or previous
        if not counted(rally):
            rally["score_after"] = None
            continue
        if current is None:
            current = {"A": 0, "B": 0}
            sets.append(current)
        winner = rally["winner"]
        current[winner] += 1
        points[winner] += 1
        rally["score_after"] = dict(current)
        previous = winner
        target = last_to if number >= last_set else set_to
        if current[winner] >= target and current[winner] - current[other(winner)] >= CLEAR:
            won[winner] += 1
            number += 1
            current = None
    return {"points": points, "sets": sets, "sets_won": won}


def _last(own: list[dict], team: str, kind: str | None = None, before: dict | None = None) -> dict | None:
    """The last touch of a team in a rally (of a kind, before another touch)."""
    stop = next((i for i, touch in enumerate(own) if touch is before), len(own))
    for touch in reversed(own[:stop]):
        if team_of(touch) == team and (kind is None or touch.get("kind") == kind):
            return touch
    return None


def _decide(rally: dict, own: list[dict]) -> dict | None:
    """Marks the touches that ended the rally; returns the touch of the player who made the point or the error."""
    winner, reason = rally["winner"], rally.get("reason")
    loser = other(winner)
    if reason in ("kill", "ace", "block", "blocked_out"):
        kind = {"ace": "serve", "block": "block"}.get(reason, "attack")
        scored = _last(own, winner, kind)
        if scored is not None:
            scored["result"] = "point"
        if reason == "block":
            blocked = _last(own, loser, "attack", scored)
            if blocked is not None:
                blocked["result"] = "blocked"
        if reason == "ace":
            # an ace the receiver touched is charged to that receiver, as on the official sheets
            missed = _last(own, loser, "reception")
            if missed is not None:
                missed["result"] = "error"
        return scored
    if reason in ("serve_error", "attack_error"):
        kind = "serve" if reason == "serve_error" else "attack"
        mine = [t for t in own if rally.get("by") and t.get("player") == rally["by"] and team_of(t) == loser]
        failed = next((t for t in reversed(mine) if t.get("kind") == kind), mine[-1] if mine else None)
        failed = failed or _last(own, loser, kind) or _last(own, loser)
        if failed is not None:
            failed["result"] = "error"
        return failed
    if reason in ("out", "net", "ball_down") and own and team_of(own[-1]) == loser:
        # the team that lost touched last: a reception that goes nowhere, a ball sent out or into the net
        if own[-1].get("kind") == "reception" or reason != "ball_down":
            own[-1]["result"] = "error"
        return own[-1]
    return None


def results(events: list[dict]) -> None:
    """Tells each touch how it ended, in place: "point" (the ace, the kill, the block that scores, the attack
    that goes out off the block), "error" (the serve or the attack that is missed, the reception of an ace, a
    ball sent out or into the net), "blocked" (the attack a block scored on), else "continue". In a rally nobody
    is known to have won, the last touch has no result. Also fills each rally's `touches` (how many), its
    `server` and, when it has none, `by`: the player of the touch that made the point or the error."""
    by_rally = touches(events)
    for rally in rallies(events):
        own = by_rally.get(rally.get("id"), [])
        rally["touches"] = len(own)
        serve = next((touch for touch in own if touch.get("kind") == "serve"), None)
        if serve is not None and serve.get("player"):
            rally["server"] = serve["player"]
        else:
            rally.setdefault("server", None)
        for touch in own:
            touch["result"] = "continue"
        if not counted(rally):
            if own:
                own[-1]["result"] = None
            continue
        deciding = _decide(rally, own)
        if rally.get("by") is None and deciding is not None and deciding.get("player"):
            rally["by"] = deciding["player"]
