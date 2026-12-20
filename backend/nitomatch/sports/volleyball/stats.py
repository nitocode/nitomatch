"""The statistics of a volleyball match, as a coach reads them on an official sheet.

From the events of match.json (the rallies and their touches, corrected by the owner: score.py): for each team
the points and how they were won, side-out and break point, serve, reception, attack (efficiency as FIVB counts
it, by zone, on the first ball and in transition), setting, block, defence, errors given, runs, short and long
rallies; for each player the touches, the points and the errors. Definitions follow the FIVB and NCAA sheets
(knowledge/volleyball/README.md).

What a camera cannot judge is not counted: a reception has no grade, it is "good" when a set and an attack
followed it. Rallies set aside by the owner, and rallies nobody is known to have won, count for nothing."""

from __future__ import annotations

import copy
import functools

from . import score
from .score import GIVEN, TEAMS, other, team_of

ZONES = ("left", "middle", "right", "back")
PLAYER_KINDS = ("serve", "reception", "set", "attack", "block", "dig", "other")


@functools.cache
def knowledge() -> dict:
    """coaching.yaml, read once per process."""
    import yaml

    from nitobad.config import KNOWLEDGE_DIR

    with open(KNOWLEDGE_DIR / "volleyball" / "coaching.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def definitions() -> dict:
    """What the statistics mean, for match.json: the lengths that make a short and a long rally, the formulas."""
    return dict(knowledge()["definitions"])


def share(part: float, total: float) -> float | None:
    return round(part / total, 3) if total else None


def rate(won: int, total: int) -> dict:
    return {"total": total, "won": won, "rate": share(won, total)}


def played(events: list[dict]) -> tuple[list[dict], dict]:
    """The rallies that count, in time order, and the touches of each ({rally id: [touch...]}), every touch with
    its result. On a copy: the events given are left as they are."""
    events = copy.deepcopy(list(events))
    score.results(events)
    by_rally = score.touches(events)
    kept = [rally for rally in score.rallies(events) if score.counted(rally)]
    return kept, {rally["id"]: by_rally.get(rally["id"], []) for rally in kept}


def server(rally: dict) -> str | None:
    """The team that served a rally: the one written, else what an ace or a missed serve tells."""
    if rally.get("serving") in TEAMS:
        return rally["serving"]
    if rally.get("reason") == "ace":
        return rally["winner"]
    if rally.get("reason") == "serve_error":
        return other(rally["winner"])
    return None


def possessions(own: list[dict]) -> list[list[dict]]:
    """The touches of a rally cut into possessions: what one team plays before the ball goes to the other."""
    out: list[list[dict]] = []
    for touch in own:
        team = team_of(touch)
        if out and team is not None and team_of(out[-1][-1]) == team:
            out[-1].append(touch)
        else:
            out.append([touch])
    return out


def _attacks(hits: list[dict]) -> dict:
    total = len(hits)
    kills = sum(t.get("result") == "point" for t in hits)
    errors = sum(t.get("result") == "error" for t in hits)
    blocked = sum(t.get("result") == "blocked" for t in hits)
    return {
        "total": total,
        "kills": kills,
        "errors": errors,
        "blocked": blocked,
        "efficiency": share(kills - errors - blocked, total),
    }


def _speeds(hits: list[dict]) -> tuple[float | None, float | None]:
    """The usual and the top speed of some touches, km/h."""
    known = [t["speed_kmh"] for t in hits if t.get("speed_kmh") is not None]
    if not known:
        return None, None
    return round(sum(known) / len(known), 1), round(max(known), 1)


def _reception_lost(rally: dict, own: list[dict], team: str) -> bool:
    """A serve the team could not play on: an ace, or a reception that is its last touch before the ball is
    down, out or in the net."""
    if rally["winner"] == team:
        return False
    if rally.get("reason") == "ace":
        return True
    last = own[-1] if own else None
    shanked = last is not None and team_of(last) == team and last.get("kind") == "reception"
    return shanked and rally.get("reason") in ("ball_down", "out", "net")


def _band(rally: dict, bands: dict) -> str:
    seconds = rally.get("duration_s")
    if seconds is None:
        seconds = rally["end_t"] - rally["t"]
    if seconds < bands["rally_short_s"]:
        return "short"
    return "long" if seconds > bands["rally_long_s"] else "medium"


def _moved(movement: dict | None, team: str, key: str, digits: int):
    values = [m[key] for player, m in (movement or {}).items() if player[:1] == team and m.get(key) is not None]
    if not values:
        return None
    return round(sum(values), digits) if digits else int(round(sum(values)))


def _team(team: str, rallies: list[dict], touches: dict, movement: dict | None) -> dict:
    rival = other(team)
    bands = knowledge()["definitions"]
    won = [r for r in rallies if r["winner"] == team]
    lost = [r for r in rallies if r["winner"] == rival]
    served = [r for r in rallies if server(r) == team]
    received = [r for r in rallies if server(r) == rival]
    mine = [t for r in rallies for t in touches[r["id"]] if team_of(t) == team]
    own = [p for r in rallies for p in possessions(touches[r["id"]]) if team_of(p[0]) == team]

    def of(kind: str) -> list[dict]:
        return [t for t in mine if t.get("kind") == kind]

    # serve: every rally starts with one, seen or not
    aces = sum(r.get("reason") == "ace" for r in won if server(r) == team)
    missed = sum(r.get("reason") == "serve_error" for r in lost if server(r) == team)
    serve_speed, serve_top = _speeds(of("serve"))

    # reception: the serves that came over
    in_play = [r for r in received if r.get("reason") != "serve_error"]
    reception_errors = sum(_reception_lost(r, touches[r["id"]], team) for r in in_play)
    good = 0
    for possession in own:
        kinds = [t.get("kind") for t in possession]
        if kinds[0] == "reception" and "set" in kinds and "attack" in kinds[kinds.index("set") + 1 :]:
            good += 1

    # attack
    attacks = of("attack")
    attack = _attacks(attacks)
    attack_speed, attack_top = _speeds(attacks)
    first_ball = [t for p in own if p[0].get("kind") == "reception" for t in p if t.get("kind") == "attack"]
    transition = [t for p in own if p[0].get("kind") != "reception" for t in p if t.get("kind") == "attack"]

    # setting: where each set goes (its own zone, else the zone of the attack that follows)
    distribution = dict.fromkeys(ZONES, 0)
    for possession in own:
        for index, touch in enumerate(possession):
            if touch.get("kind") != "set":
                continue
            hit = next((t for t in possession[index + 1 :] if t.get("kind") == "attack"), None)
            zone = touch.get("zone") or (hit.get("zone") if hit else None)
            if zone in distribution:
                distribution[zone] += 1

    blocks = len(of("block"))
    block_points = sum(r.get("reason") == "block" for r in won)
    with_touches = [r for r in rallies if touches[r["id"]]]
    longest = run = 0
    for rally in rallies:
        run = run + 1 if rally["winner"] == team else 0
        longest = max(longest, run)
    lengths = {band: [r for r in rallies if _band(r, bands) == band] for band in ("short", "medium", "long")}
    return {
        "points": len(won),
        "points_serving": sum(server(r) == team for r in won),
        "points_receiving": sum(server(r) == rival for r in won),
        "opponent_errors": sum(r.get("reason") in GIVEN for r in won),
        "side_out": rate(sum(r["winner"] == team for r in received), len(received)),
        "break_point": rate(sum(r["winner"] == team for r in served), len(served)),
        "serve": {
            "total": len(served),
            "aces": aces,
            "errors": missed,
            "ace_rate": share(aces, len(served)),
            "error_rate": share(missed, len(served)),
            "speed_kmh": serve_speed,
            "top_speed_kmh": serve_top,
        },
        "reception": {
            "total": len(in_play),
            "errors": reception_errors,
            "good": good,
            "good_rate": share(good, len(in_play)),
        },
        "attack": {
            **attack,
            "kill_rate": share(attack["kills"], attack["total"]),
            "speed_kmh": attack_speed,
            "top_speed_kmh": attack_top,
            "by_zone": {zone: _attacks([t for t in attacks if t.get("zone") == zone]) for zone in ZONES},
            "first_ball": rate(sum(t.get("result") == "point" for t in first_ball), len(first_ball)),
            "transition": rate(sum(t.get("result") == "point" for t in transition), len(transition)),
        },
        "set": {"total": len(of("set")), "distribution": distribution},
        "block": {"total": max(blocks, block_points), "points": block_points, "touches": blocks},
        "dig": {"total": len(of("dig"))},
        "free_balls": len(of("free_ball")),
        "errors": sum(r.get("reason") in GIVEN for r in lost),
        "touches_per_rally": round(len(mine) / len(with_touches), 2) if with_touches else None,
        "runs": {"longest": longest},
        "rallies": {band: rate(sum(r["winner"] == team for r in group), len(group)) for band, group in lengths.items()},
        "distance_m": _moved(movement, team, "distance_m", 1),
        "jumps": _moved(movement, team, "jumps", 0),
    }


def teams(events: list[dict], movement: dict | None = None) -> list[dict]:
    """The statistics of team A then team B (`TeamStats` of match.json). `movement`: what each player ran and
    jumped ({player id: {"distance_m", "jumps"}}), summed per team; without it those two figures are None."""
    rallies, touches = played(events)
    return [_team(team, rallies, touches, movement) for team in TEAMS]


def _player() -> dict:
    return {
        "touches": dict.fromkeys(PLAYER_KINDS, 0),
        "points": 0,
        "aces": 0,
        "kills": 0,
        "blocks": 0,
        "errors": 0,
        "attack": {"total": 0, "kills": 0, "errors": 0, "blocked": 0, "efficiency": None},
        "serve": {"total": 0, "aces": 0, "errors": 0},
        "reception": {"total": 0, "errors": 0},
    }


def players(events: list[dict], ids) -> dict:
    """What each player did ({player id: the `stats` of `PlayerResult`, less what they ran and jumped}): touches
    by kind (a free ball counts with "other"), points (aces, kills, blocks), errors, attack, serve, reception.
    A touch nobody is named for counts for the team only."""
    rallies, touches = played(events)
    out = {player: _player() for player in ids}
    for rally in rallies:
        for touch in touches[rally["id"]]:
            stats = out.get(touch.get("player"))
            if stats is None:
                continue
            kind, result = touch.get("kind"), touch.get("result")
            stats["touches"][kind if kind in PLAYER_KINDS else "other"] += 1
            stats["points"] += result == "point"
            stats["errors"] += result == "error"
            if kind == "serve":
                stats["serve"]["total"] += 1
                stats["serve"]["aces"] += result == "point"
                stats["serve"]["errors"] += result == "error"
                stats["aces"] += result == "point"
            elif kind == "attack":
                stats["attack"]["total"] += 1
                stats["attack"]["kills"] += result == "point"
                stats["attack"]["errors"] += result == "error"
                stats["attack"]["blocked"] += result == "blocked"
                stats["kills"] += result == "point"
            elif kind == "block":
                stats["blocks"] += result == "point"
            elif kind == "reception":
                stats["reception"]["total"] += 1
                stats["reception"]["errors"] += result == "error"
    for stats in out.values():
        attack = stats["attack"]
        attack["efficiency"] = share(attack["kills"] - attack["errors"] - attack["blocked"], attack["total"])
    return out
