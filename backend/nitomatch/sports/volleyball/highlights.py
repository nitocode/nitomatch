"""The moments of a match worth showing again: the longest rallies and the points that stand out.

Each rally that counts is rated from 0 to 1 with the weights of knowledge/volleyball/coaching.yaml
(`highlights`): how long it lasted and how many times the ball crossed the net, then how it ended (a kill block,
an ace, a kill that follows a dig, a fast serve) and when (the point that stops the other team's run, a point in
the last points of a close set). The best ones over a least score are kept, in time order, each with a title and
the facts that make it a moment, in English and in French; the texts are in the same file.

No published scheme rates a rally: the weights are ours, built on what spectators like (long rallies with many
contacts and crossings) and on how rare each ending is."""

from __future__ import annotations

import numpy as np

from . import stats
from .advice import number, player_name, team_name, texts
from .score import team_of
from .stats import knowledge

# the kinds of moment; when two weigh the same in a rally, the first one names it
KINDS = ("long_rally", "block", "ace", "save", "kill", "comeback", "decisive")
MEN_NET_M, WOMEN_NET_M = 2.40, 2.30  # a net this high or more is a men's net; this low or less, a women's


def _net(net) -> str:
    """Whose net it is, to know what a fast serve is: men, women or mixed."""
    if net in ("men", "women", "mixed"):
        return net
    if isinstance(net, (int, float)) and not isinstance(net, bool):
        return "men" if net >= MEN_NET_M else "women" if net <= WOMEN_NET_M else "mixed"
    return "mixed"


def _after_dig(own: list[dict], scored: dict) -> bool:
    """Whether the attack that scored ends a possession that started with a dig."""
    for possession in stats.possessions(own):
        if any(touch is scored for touch in possession):
            return possession[0].get("kind") == "dig"
    return False


def _late(rally: dict, rules: dict) -> bool:
    """A point played in the last points of a close set."""
    after = rally.get("score_after")
    if not after:
        return False
    before = dict(after)
    before[rally["winner"]] -= 1
    start = rules["late_from_last"] if (rally.get("set") or 1) >= 5 else rules["late_from"]
    return max(before.values()) >= start and abs(before["A"] - before["B"]) <= rules["late_gap"]


def _moment(rally: dict, own: list[dict], stopped: int, makes_run: bool, fast_kmh: float, names) -> dict:
    """One rally as a moment: its score, its kind and its texts. `stopped`: the points of the other team's run
    this point ends (0: none); `makes_run`: this point makes a run of its winner."""
    rules = knowledge()["highlights"]
    weights, told = rules["weights"], rules["texts"]
    winner, reason = rally["winner"], rally.get("reason")
    seconds = rally.get("duration_s")
    if seconds is None:
        seconds = rally["end_t"] - rally["t"]
    crossings = rally.get("crossings") or 0
    serve = next((touch for touch in own if touch.get("kind") == "serve"), None)
    speed = serve.get("speed_kmh") if serve else None
    fast = speed is not None and speed >= fast_kmh
    length = weights["duration"] * seconds + weights["crossings"] * crossings
    long = seconds >= rules["long_rally_s"] or crossings >= rules["long_crossings"] or len(own) >= rules["long_touches"]
    parts = dict.fromkeys(KINDS, 0.0)
    extra = 0.0
    if long:
        parts["long_rally"] = length
    if reason == "block":
        parts["block"] = weights["block"]
    if reason == "ace":
        parts["ace"] = weights["ace"] + (weights["fast_serve"] if fast else 0.0)
    elif fast:
        extra += weights["fast_serve"]
    if reason in ("kill", "blocked_out"):
        scored = next((t for t in reversed(own) if t.get("result") == "point" and team_of(t) == winner), None)
        if scored is not None and _after_dig(own, scored):
            parts["save"] = weights["kill_after_dig"] + weights["kill"]
        else:
            parts["kill"] = weights["kill"]
    if stopped:
        parts["comeback"] = weights["run"]
    elif makes_run:
        extra += weights["run"]
    if _late(rally, rules):
        parts["decisive"] = weights["late"]
    kind = max(KINDS, key=lambda name: parts[name])
    total = length + extra + sum(value for name, value in parts.items() if name != "long_rally")

    player = rally.get("by") if kind in ("ace", "kill", "save", "block") else None
    if player is not None and player[:1] != winner:
        player = None
    after = rally.get("score_after")

    def values(lang: str) -> dict:
        return {
            "team": team_name(names, winner, lang),
            "player": player_name(names, player),
            "duration": f"{number(seconds, lang)} s",
            "touches": len(own),
            "crossings": crossings,
            "points": stopped,
            "speed": f"{round(speed)} km/h" if speed is not None else "",
            "score": f"{after['A']}-{after['B']}" if after else "",
        }

    entry = told[kind]
    title = texts(entry["title_by"] if player and "title_by" in entry else entry["title"], values)
    why = texts(entry["why_plain"] if kind == "long_rally" and not own else entry["why"], values)
    facts = []
    if kind != "long_rally" and seconds >= rules["long_rally_s"]:
        facts.append("duration")
    if speed is not None and (kind == "ace" or fast):
        facts.append("speed")
    if after:
        facts.append("score")
    for fact in facts:
        said = texts(told["facts"][fact], values)
        why = {lang: f"{why[lang]} {said[lang]}" for lang in why}
    return {
        "id": f"rally-{rally['id']}",
        "kind": kind,
        "rally": rally["id"],
        "t": round(max(0.0, rally["t"] - rules["before_s"]), 2),
        "end_t": round(rally["end_t"] + rules["after_s"], 2),
        "score": round(min(1.0, total), 2),
        "title": title,
        "why": why,
    }


def pick(events: list[dict], net="women", names: dict | None = None) -> list[dict]:
    """The moments of a match, in time order: [{id, kind, rally, t, end_t, score, title, why}], texts as
    {en, fr}. `net`: "men", "women", "mixed" or its height in metres (a fast serve is not the same on each);
    `names`: {"A": team name, "B": ..., player id: name}. The events must have been counted (score.count) for
    the score to be told and the last points of a set to be known."""
    base = knowledge()
    rules, run_points = base["highlights"], base["definitions"]["run_points"]
    fast_kmh = rules["serve_fast_kmh"][_net(net)]
    rallies, touches = stats.played(events)
    found = []
    run_team, run, current = None, 0, None
    for rally in rallies:
        if rally.get("set") != current:
            run_team, run, current = None, 0, rally.get("set")
        winner = rally["winner"]
        stopped = run if run_team not in (None, winner) and run >= run_points else 0
        run = run + 1 if run_team == winner else 1
        run_team = winner
        moment = _moment(rally, touches[rally["id"]], stopped, run == run_points, fast_kmh, names)
        if moment["score"] >= rules["least"]:
            found.append(moment)
    # the best ones only: in a short video every rally would be a moment
    most = min(rules["keep"], max(rules["keep_least"], int(np.ceil(rules["keep_share"] * len(rallies)))))
    best = sorted(found, key=lambda moment: -moment["score"])[:most]
    return sorted(best, key=lambda moment: moment["t"])
