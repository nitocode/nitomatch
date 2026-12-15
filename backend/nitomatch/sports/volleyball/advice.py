"""What each team should work on: its statistics judged against knowledge/volleyball/coaching.yaml.

Each rule of the file compares one figure of a team with what a team of its level usually does, or with a
threshold, and, when it fires, gives what was measured (`finding`), what to do about it (`advice`) and often an
exercise for the next practice (`drill`), in English and in French: the interface shows the reader's language. A
rule says nothing on too few actions (`min_*` in the file): a short video gives little advice, on purpose.

Both teams are advised. The points to work on come first, the ones that cost the most points at the top; the
strengths come last."""

from __future__ import annotations

from . import stats
from .score import TEAMS, other, team_of
from .stats import knowledge

LANGS = ("en", "fr")
KEEP = 8  # pieces of advice per team, at most...
KEEP_WORK = 6  # ...of which points to work on
MEN_NET_M = 2.40  # a net this high or more is a men's net


def number(value: float, lang: str, digits: int = 1) -> str:
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "fr" else text


def percent(share: float, lang: str) -> str:
    return f"{round(100 * share)} %" if lang == "fr" else f"{round(100 * share)}%"


def team_name(names: dict | None, team: str, lang: str) -> str:
    """The name the owner gave a team, else "Team A" / "l'équipe A"."""
    return (names or {}).get(team) or knowledge()["words"]["team"][lang].format(id=team)


def player_name(names: dict | None, player: str | None) -> str | None:
    return (names or {}).get(player) or player


def texts(entry: dict, values) -> dict:
    """An entry's {en, fr} texts with the placeholders filled: `values(lang)` gives them for a language. The
    first letter is made a capital (a text may start with "l'équipe A")."""
    out = {}
    for lang in LANGS:
        text = entry[lang].format(**values(lang))
        out[lang] = text[:1].upper() + text[1:]
    return out


def _men(net) -> bool:
    return net == "men" or (isinstance(net, (int, float)) and not isinstance(net, bool) and net >= MEN_NET_M)


def _run(rallies: list[dict], team: str) -> dict | None:
    """The longest run of points of a team inside a set: {"points", "from": score before it, "to": score after}."""
    best = run = None
    tally, current = {"A": 0, "B": 0}, None
    for rally in rallies:
        if rally.get("set") != current:
            tally, current, run = {"A": 0, "B": 0}, rally.get("set"), None
        before = dict(tally)
        tally[rally["winner"]] += 1
        if rally["winner"] != team:
            run = None
            continue
        if run is None:
            run = {"points": 0, "from": before}
        run["points"] += 1
        run["to"] = dict(tally)
        if best is None or run["points"] > best["points"]:
            best = dict(run)
    return best


def _team(team: str, both: dict, players: dict, rallies: list, touches: dict, level: str, usual: dict, names) -> list:
    base = knowledge()
    th, rules, words = base["thresholds"], base["rules"], base["words"]
    rival = other(team)
    mine, theirs = both[team], both[rival]
    found: list[dict] = []

    def say(rule: str, cost: float, values) -> None:
        entry = rules[rule]

        def filled(lang: str) -> dict:
            return {"team": team_name(names, team, lang), **values(lang)}

        item = {
            "id": f"{team}.{rule}",
            "rule": rule,
            "team": team,
            "theme": entry["theme"],
            "good": bool(entry.get("good")),
            "finding": texts(entry["finding"], filled),
            "advice": texts(entry["advice"], filled),
        }
        if "drill" in entry:
            item["drill"] = texts(entry["drill"], filled)
        item["cost"] = float(cost)
        found.append(item)

    # serve
    serve = mine["serve"]
    if serve["total"] >= th["min_serves"]:
        error_rate, ace_rate = serve["error_rate"] or 0.0, serve["ace_rate"] or 0.0
        their_side_out = theirs["side_out"]["rate"] or 0.0
        if error_rate >= usual["serve_error"] + th["error_margin"]:
            say(
                "serve_errors",
                serve["errors"],
                lambda lang: {
                    "errors": serve["errors"],
                    "total": serve["total"],
                    "rate": percent(error_rate, lang),
                    "level": percent(usual["serve_error"], lang),
                },
            )
        elif (
            error_rate < th["safe_serve_error"]
            and ace_rate < th["ace_rate_low"]
            and their_side_out >= usual["side_out"]
        ):
            say(
                "serve_safe",
                (their_side_out - usual["side_out"]) * serve["total"] + 0.5,
                lambda lang: {
                    "rate": percent(error_rate, lang),
                    "aces": serve["aces"],
                    "total": serve["total"],
                    "opponent_side_out": percent(their_side_out, lang),
                },
            )
        if ace_rate >= th["ace_rate_good"] and serve["aces"] >= th["ace_error_good"] * serve["errors"]:
            say(
                "serve_aces",
                serve["aces"],
                lambda lang: {
                    "aces": serve["aces"],
                    "total": serve["total"],
                    "rate": percent(ace_rate, lang),
                    "errors": serve["errors"],
                },
            )

    # side-out and break point: against a team of the same level, what one side wins the other loses
    for rule, figure, least, expected in (
        ("side_out", mine["side_out"], th["min_receptions"], usual["side_out"]),
        ("break", mine["break_point"], th["min_serves"], 1 - usual["side_out"]),
    ):
        if figure["total"] < least or figure["rate"] is None:
            continue

        def won(lang: str, figure=figure, expected=expected) -> dict:
            return {
                "won": figure["won"],
                "total": figure["total"],
                "rate": percent(figure["rate"], lang),
                "level": percent(expected, lang),
            }

        if figure["rate"] <= expected - th["margin"]:
            say(f"{rule}_low", (expected - figure["rate"]) * figure["total"], won)
        elif figure["rate"] >= expected + th["good_margin"]:
            say(f"{rule}_good", (figure["rate"] - expected) * figure["total"], won)

    # reception
    reception = mine["reception"]
    if reception["total"] >= th["min_receptions"] and reception["errors"] / reception["total"] >= th["reception_error"]:
        say(
            "reception_errors",
            reception["errors"],
            lambda lang: {
                "errors": reception["errors"],
                "total": reception["total"],
                "rate": percent(reception["errors"] / reception["total"], lang),
            },
        )
    own = [p for r in rallies for p in stats.possessions(touches[r["id"]]) if team_of(p[0]) == team]
    received = [p for p in own if p[0].get("kind") == "reception"]
    wasted = sum(not any(t.get("kind") == "attack" for t in p) for p in received)
    if len(received) >= th["min_receptions"] and wasted / len(received) >= usual["no_attack"] + th["margin"]:
        say(
            "no_attack",
            0.5 * wasted,
            lambda lang: {
                "count": wasted,
                "total": len(received),
                "rate": percent(wasted / len(received), lang),
            },
        )

    # attack
    attack = mine["attack"]
    if attack["total"] >= th["min_attacks"]:
        total, efficiency = attack["total"], attack["efficiency"]
        costly = False
        if attack["errors"] / total >= usual["attack_error"] + th["error_margin"]:
            costly = True
            say(
                "attack_errors",
                attack["errors"],
                lambda lang: {
                    "errors": attack["errors"],
                    "total": total,
                    "rate": percent(attack["errors"] / total, lang),
                    "level": percent(usual["attack_error"], lang),
                },
            )
        if attack["blocked"] / total >= th["blocked_share"]:
            costly = True
            say(
                "attack_blocked",
                attack["blocked"],
                lambda lang: {
                    "blocked": attack["blocked"],
                    "total": total,
                    "rate": percent(attack["blocked"] / total, lang),
                },
            )

        def figures(lang: str) -> dict:
            return {
                "kills": attack["kills"],
                "errors": attack["errors"],
                "blocked": attack["blocked"],
                "total": total,
                "efficiency": percent(efficiency, lang),
                "level": percent(usual["attack_efficiency"], lang),
            }

        if efficiency >= usual["attack_efficiency"] + th["good_margin"]:
            say("attack_good", attack["kills"], figures)
        elif efficiency <= usual["attack_efficiency"] - th["margin"] and not costly:
            # with many errors or blocks, the rules above already say where the points go
            say("attack_low", (usual["attack_efficiency"] - efficiency) * total, figures)
        weak = [
            (zone, figure)
            for zone, figure in attack["by_zone"].items()
            if figure["total"] >= th["min_zone_attacks"] and figure["efficiency"] <= efficiency - th["zone_gap"]
        ]
        if weak:
            zone, figure = min(weak, key=lambda item: item[1]["efficiency"])
            say(
                "weak_zone",
                figure["errors"] + figure["blocked"],
                lambda lang: {
                    "zone": words["zone"][zone][lang],
                    "zone_from": words["zone_from"][zone][lang],
                    "kills": figure["kills"],
                    "total": figure["total"],
                    "lost": figure["errors"] + figure["blocked"],
                    "efficiency": percent(figure["efficiency"], lang),
                    "team_efficiency": percent(efficiency, lang),
                },
            )
        first, after_dig = attack["first_ball"], attack["transition"]
        if min(first["total"], after_dig["total"]) >= th["min_zone_attacks"]:
            gap = first["rate"] - after_dig["rate"]
            if gap >= th["transition_gap"]:
                say(
                    "transition_low",
                    gap * after_dig["total"],
                    lambda lang: {
                        "transition": percent(after_dig["rate"], lang),
                        "first_ball": percent(first["rate"], lang),
                    },
                )

    # setting: where the sets go
    distribution = mine["set"]["distribution"]
    sets_known = sum(distribution.values())
    if sets_known >= th["min_attacks"]:
        zone, most = max(distribution.items(), key=lambda item: item[1])
        if most / sets_known >= th["one_zone_share"]:
            say(
                "one_zone",
                1.0,
                lambda lang: {
                    "share": percent(most / sets_known, lang),
                    "zone": words["zone"][zone][lang],
                    "zone_to": words["zone"][zone][lang],
                    "count": most,
                    "total": sets_known,
                },
            )
        elif level != "beginner" and distribution["middle"] / sets_known <= th["middle_share_low"]:
            say(
                "middle_unused",
                0.8,
                lambda lang: {
                    "count": distribution["middle"],
                    "total": sets_known,
                    "share": percent(distribution["middle"] / sets_known, lang),
                },
            )

    # block
    enough = len(rallies) >= th["min_rallies"]
    sets_played = max(0.5, len(rallies) / th["set_rallies"])  # the video told in sets, to speak "per set"
    block = mine["block"]
    if enough and block["points"] >= 3 and block["points"] / sets_played >= th["block_good_per_set"]:
        say(
            "block_good",
            block["points"],
            lambda lang: {"points": block["points"], "per_set": number(block["points"] / sets_played, lang)},
        )
    their_attack = theirs["attack"]
    if their_attack["total"] >= th["min_attacks"]:
        scoring = their_attack["kill_rate"] or 0.0
        seen = block["touches"] / their_attack["total"]
        if scoring >= th["opponent_kill_high"] and seen < th["block_touch_low"]:
            say(
                "block_absent",
                (scoring - th["opponent_kill_high"]) * their_attack["total"] + 1.0,
                lambda lang: {
                    "kills": their_attack["kills"],
                    "total": their_attack["total"],
                    "rate": percent(scoring, lang),
                    "touches": block["touches"],
                },
            )

    # what the team does with the ball: free balls, three touches (a block does not count as a touch)
    built = [[t for t in p if t.get("kind") != "block"] for p in own if p[0].get("kind") != "serve"]
    built = [p for p in built if p]
    if len(built) >= th["min_rallies"]:
        free = mine["free_balls"]
        if free / len(built) >= th["free_ball_share"]:
            say("free_balls", 0.3 * free, lambda lang: {"count": free, "share": percent(free / len(built), lang)})
        three = sum(len(p) >= 3 for p in built)
        if level == "beginner" and three / len(built) <= th["three_touches_low"]:
            say(
                "three_touches",
                1.0,
                lambda lang: {"count": three, "total": len(built), "share": percent(three / len(built), lang)},
            )

    # points given: said after the errors themselves
    if theirs["points"] >= th["min_rallies"] and mine["errors"] / theirs["points"] >= th["given_points_share"]:
        lost = [r for r in rallies if r["winner"] == rival]
        on_serve = sum(r.get("reason") == "serve_error" for r in lost)
        on_attack = sum(r.get("reason") == "attack_error" for r in lost)
        say(
            "given_points",
            -1.0,
            lambda lang: {
                "given": mine["errors"],
                "total": theirs["points"],
                "share": percent(mine["errors"] / theirs["points"], lang),
                "serve": on_serve,
                "attack": on_attack,
                "other": mine["errors"] - on_serve - on_attack,
            },
        )

    # rhythm: long rallies, runs
    long = mine["rallies"]["long"]
    if long["total"] >= th["min_long_rallies"]:

        def lasting(lang: str) -> dict:
            return {
                "won": long["won"],
                "total": long["total"],
                "seconds": base["definitions"]["rally_long_s"],
                "rate": percent(long["rate"], lang),
            }

        if long["rate"] <= th["long_rally_win_low"]:
            say("long_rallies_lost", (0.5 - long["rate"]) * long["total"], lasting)
        elif long["rate"] >= th["long_rally_win_good"]:
            say("long_rallies_won", (long["rate"] - 0.5) * long["total"], lasting)
    if enough:
        for rule, side, least in (("run_against", rival, th["run_against"]), ("run_for", team, th["run_for"])):
            run = _run(rallies, side)
            if run is not None and run["points"] >= least:
                say(
                    rule,
                    min(2.0, 0.2 * run["points"]),  # a run is a sign of the errors above, not one more of them
                    lambda lang, run=run: {
                        "points": run["points"],
                        "from_score": f"{run['from'][team]}-{run['from'][rival]}",
                        "to_score": f"{run['to'][team]}-{run['to'][rival]}",
                    },
                )

    # physical: the player who jumps most
    jumpers = [(player, moved.get("jumps")) for player, moved in players.items() if player[:1] == team]
    jumpers = [(player, jumps) for player, jumps in jumpers if jumps]
    if enough and jumpers:
        player, jumps = max(jumpers, key=lambda item: item[1])
        if jumps / sets_played >= th["jumps_high"]:
            say(
                "jumps",
                0.0,
                lambda lang: {
                    "player": player_name(names, player),
                    "jumps": jumps,
                    "per_set": number(jumps / sets_played, lang, 0),
                },
            )
    return found


def advise(
    teams_stats: list[dict],
    players_stats: dict,
    events: list[dict],
    level: str | None,
    names: dict | None = None,
    net=None,
) -> list[dict]:
    """The advice of a match: [{id, rule, team, theme, good, finding, advice, drill?}], texts as {en, fr}.

    `teams_stats`: the statistics of A then B (stats.teams); `players_stats`: {player id: statistics}, with the
    jumps when they are known; `events`: those the statistics were counted on; `level`: beginner, club,
    competitive or pro (None: club); `names`: {"A": team name, "B": ..., player id: name}; `net`: "men",
    "women", "mixed" or its height (at pro level men miss more serves than women: another benchmark)."""
    base = knowledge()
    level = level if level in base["levels"] else "club"
    usual = dict(base["levels"][level])
    if _men(net) and "serve_error_men" in usual:
        usual["serve_error"] = usual["serve_error_men"]
    both = {team: item.get("stats", item) for team, item in zip(TEAMS, teams_stats)}
    players = {player: item.get("stats", item) for player, item in (players_stats or {}).items()}
    rallies, touches = stats.played(events)
    out: list[dict] = []
    for team in TEAMS:
        found = _team(team, both, players, rallies, touches, level, usual, names)
        work = sorted((item for item in found if not item["good"]), key=lambda item: -item["cost"])[:KEEP_WORK]
        good = sorted((item for item in found if item["good"]), key=lambda item: -item["cost"])
        out += (work + good)[:KEEP]
    out.sort(key=lambda item: (item["good"], -item["cost"]))
    for item in out:
        del item["cost"]
    return out
