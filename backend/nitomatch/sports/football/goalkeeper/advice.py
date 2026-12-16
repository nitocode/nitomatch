"""What the session says to work on: the statistics judged against knowledge/goalkeeper/coaching.yaml.

Each rule of the file compares one figure with a threshold and, when it fires, gives what was measured
(`finding`) and what to do about it (`advice`), in French and in English: the interface shows the reader's
language. A rule says nothing on too few actions (`min_samples`), and the strengths come after the points to work
on. `notes` says the same of one action: what stands out in how the goalkeeper faced that shot.
"""

from __future__ import annotations

import functools

from .goal import Goal

LANGS = ("fr", "en")
SMALL_GOAL_M = 4.5  # a goal narrower than this is a small one (futsal, five-a-side)


@functools.cache
def knowledge() -> dict:
    """coaching.yaml, read once per process."""
    import yaml

    from nitobad.config import KNOWLEDGE_DIR

    with open(KNOWLEDGE_DIR / "goalkeeper" / "coaching.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def number(value: float, lang: str, digits: int = 1) -> str:
    text = f"{value:.{digits}f}"
    return text.replace(".", ",") if lang == "fr" else text


def metres(value: float, lang: str) -> str:
    return f"{number(value, lang)} m"


def seconds(value: float, lang: str) -> str:
    return f"{number(value, lang, 2 if value < 2 else 1)} s"


def percent(share: float, lang: str) -> str:
    return f"{round(100 * share)} %" if lang == "fr" else f"{round(100 * share)}%"


def _texts(entry: dict, values) -> dict:
    """An entry's {fr, en} texts with the placeholders filled: `values(lang)` gives them for a language."""
    return {lang: entry[lang].format(**values(lang)) for lang in LANGS}


def _word(name: str, lang: str) -> str:
    return knowledge()["words"][name][lang]


def advise(stats: dict, goal: Goal) -> list[dict]:
    """The session's advice: [{id, theme, good, finding: {fr, en}, advice: {fr, en}}], points to work on first."""
    base = knowledge()
    th, rules = base["thresholds"], base["rules"]
    small = goal.width < SMALL_GOAL_M
    least = th["min_samples"]
    out: list[dict] = []

    def say(rule: str, values):
        entry = rules[rule]
        out.append(
            {
                "id": rule,
                "theme": entry.get("theme"),
                "good": bool(entry.get("good")),
                "finding": _texts(entry["finding"], values),
                "advice": _texts(entry["advice"], values),
            }
        )

    def sides(weak: str, lang: str) -> dict:
        strong = "right" if weak == "left" else "left"
        return {
            "weak": _word(weak, lang),
            "strong": _word(strong, lang),
            "weak_foot": _word(weak, lang),
        }

    # set at the strike
    ready = stats["set"]
    if ready["known"] >= least and ready["share"] is not None:
        moving = ready["known"] - ready["set"]
        if ready["share"] < th["set_share_low"]:
            say(
                "not_set",
                lambda lang: {"count": moving, "total": ready["known"], "share": percent(1 - ready["share"], lang)},
            )
        elif ready["share"] >= th["set_share_good"]:
            say("set_good", lambda lang: {"share": percent(ready["share"], lang)})

    # angle
    position = stats["position"]
    limit = th["off_line_small_m"] if small else th["off_line_m"]
    if position["angles"] >= 3 and position["off_line_m"] is not None and position["off_line_m"] >= limit:
        leaning = "right" if (position["off_line_side_m"] or 0) > 0 else "left"
        opened = "left" if leaning == "right" else "right"
        say(
            "off_line",
            lambda lang: {
                "distance": metres(position["off_line_m"], lang),
                "side": _word(leaning, lang),
                "open": _word(opened, lang),
            },
        )

    # depth (counted by the caller of `depth_counts`, see below)
    depth = stats.get("depth") or {}
    close = th["close_shot_small_m"] if small else th["close_shot_m"]
    if depth.get("on_line_close", 0) >= 2:
        say(
            "on_line_close",
            lambda lang: {
                "count": depth["on_line_close"],
                "close": metres(close, lang),
                "depth": metres(th["on_line_m"], lang),
            },
        )
    if depth.get("far_out_long", 0) >= 2:
        say(
            "far_out_long",
            lambda lang: {
                "count": depth["far_out_long"],
                "long": metres(th["long_shot_m"], lang),
                "depth": metres(th["off_line_long_m"], lang),
            },
        )

    # sides
    left, right = stats["sides"]["left"], stats["sides"]["right"]
    spoke_of_side = False
    if left["save_rate"] is not None and right["save_rate"] is not None:
        enough = min(left["saves"] + left["goals"], right["saves"] + right["goals"]) >= least
        gap = left["save_rate"] - right["save_rate"]
        if enough and abs(gap) >= th["side_gap"]:
            weak = "left" if gap < 0 else "right"
            rates = {"left": left["save_rate"], "right": right["save_rate"]}
            strong = "right" if weak == "left" else "left"
            say(
                "weak_side",
                lambda lang: {
                    **sides(weak, lang),
                    "weak_rate": percent(rates[weak], lang),
                    "strong_rate": percent(rates[strong], lang),
                },
            )
            spoke_of_side = True
    goals = stats["goals"]
    if not spoke_of_side and goals >= least:
        for weak in ("left", "right"):
            mine = stats["sides"][weak]["goals"]
            if mine / goals >= th["goals_one_side"]:
                say(
                    "goals_one_side",
                    lambda lang, weak=weak, mine=mine: {
                        **sides(weak, lang),
                        "count": mine,
                        "total": goals,
                        "share": percent(mine / goals, lang),
                    },
                )
                spoke_of_side = True
    low = stats["heights"]["low"]["goals"]
    known_heights = sum(stats["heights"][h]["goals"] for h in ("low", "mid", "high"))
    if known_heights >= least and low / known_heights >= th["goals_low"]:
        say(
            "goals_low",
            lambda lang: {"count": low, "total": known_heights, "share": percent(low / known_heights, lang)},
        )

    # dives
    dives = stats["dives"]
    if dives["count"] >= least and dives["move_s"] is not None and dives["move_s"] >= th["dive_s"]:
        say("slow_dive", lambda lang: {"time": seconds(dives["move_s"], lang)})
    a, b = dives["left"], dives["right"]
    # only on dives measured in front of a marked goal: elsewhere the camera's own side makes one side longer
    if not spoke_of_side and min(a["on_goal"], b["on_goal"]) >= 3 and a["reach_goal_m"] and b["reach_goal_m"]:
        short, long = sorted((a["reach_goal_m"], b["reach_goal_m"]))
        if (long - short) / long >= th["reach_gap"]:
            weak = "left" if a["reach_goal_m"] < b["reach_goal_m"] else "right"
            say(
                "reach_gap",
                lambda lang: {**sides(weak, lang), "short": metres(short, lang), "long": metres(long, lang)},
            )

    # reaction, recovery
    if stats["reactions"] >= least and stats["reaction_s"] is not None and stats["reaction_s"] >= th["reaction_slow_s"]:
        say("slow_reaction", lambda lang: {"time": seconds(stats["reaction_s"], lang), "total": stats["reactions"]})
    went_down = stats["kinds"]["dive"] + stats["kinds"]["block"]
    if went_down >= least and stats["recovery_s"] is not None:
        if stats["recovery_s"] >= th["recovery_s"]:
            say("slow_recovery", lambda lang: {"time": seconds(stats["recovery_s"], lang)})
        elif stats["recovery_s"] <= th["recovery_good_s"]:
            say("recovery_good", lambda lang: {"time": seconds(stats["recovery_s"], lang)})

    # distribution
    released = stats["distribution"]
    late_from = goal.hold_s - th["hold_margin_s"]
    late = (stats.get("holds") or {}).get("late", 0)
    if released["count"] >= least and late / released["count"] >= th["hold_share"]:
        say(
            "hold_long",
            lambda lang: {
                "count": late,
                "total": released["count"],
                "limit": seconds(late_from, lang),
                "law": seconds(goal.hold_s, lang),
            },
        )

    # the save rate, when enough is known
    known = stats["saves"] + stats["goals"]
    if known >= 2 * least and stats["save_rate"] is not None and stats["save_rate"] >= th["save_rate_good"]:
        say(
            "save_rate_good",
            lambda lang: {
                "share": percent(stats["save_rate"], lang),
                "saves": stats["saves"],
                "goals": stats["goals"],
            },
        )
    return sorted(out, key=lambda item: item["good"])


def judged(actions: list[dict], goal: Goal) -> dict:
    """What the rules above need that the statistics do not count: the shots faced too close to the line or too
    far from it for where they came from, and the balls held nearly as long as the laws allow."""
    th = knowledge()["thresholds"]
    small = goal.width < SMALL_GOAL_M
    close = th["close_shot_small_m"] if small else th["close_shot_m"]
    on_line = far_out = late = 0
    for action in actions:
        position = action.get("position") or {}
        far, depth = position.get("ball_m"), position.get("depth_m")
        if far is not None and depth is not None:
            on_line += far <= close and depth < th["on_line_m"]
            far_out += far >= th["long_shot_m"] and depth > th["off_line_long_m"]
        hold = (action.get("keeper") or {}).get("hold_s")
        late += action["kind"] == "distribution" and hold is not None and hold >= goal.hold_s - th["hold_margin_s"]
    return {"depth": {"on_line_close": int(on_line), "far_out_long": int(far_out)}, "holds": {"late": int(late)}}


def notes(action: dict, goal: Goal) -> list[dict]:
    """What stands out in one action: [{id, good, text: {fr, en}}]."""
    base = knowledge()
    th, texts = base["thresholds"], base["notes"]
    out = []

    def say(name: str, good: bool | None, values):
        out.append({"id": name, "good": good, "text": _texts(texts[name], values)})

    keeper = action.get("keeper") or {}
    if action["kind"] == "distribution":
        if keeper.get("hold_s") is not None:
            late = keeper["hold_s"] >= goal.hold_s - th["hold_margin_s"]
            say("hold", False if late else None, lambda lang: {"time": seconds(keeper["hold_s"], lang)})
        return out
    if keeper.get("set") is True:
        say("set", True, lambda lang: {})
    elif keeper.get("set") is False:
        say("not_set", False, lambda lang: {"speed": f"{number(keeper.get('set_speed_ms') or 0, lang)} m/s"})
    position = action.get("position") or {}
    off = position.get("off_line_m")
    if off is not None:
        limit = th["off_line_small_m"] if goal.width < SMALL_GOAL_M else th["off_line_m"]
        if abs(off) >= limit:
            leaning = "right" if off > 0 else "left"
            say(
                "off_line",
                False,
                lambda lang: {
                    "distance": metres(abs(off), lang),
                    "side": _word(leaning, lang),
                    "open": _word("left" if leaning == "right" else "right", lang),
                },
            )
        else:
            say("on_line", True, lambda lang: {"distance": metres(abs(off), lang)})
    if position.get("ball_m") is not None and position.get("depth_m") is not None:
        say(
            "deep",
            None,
            lambda lang: {"depth": metres(position["depth_m"], lang), "from": metres(position["ball_m"], lang)},
        )
    if keeper.get("reaction_s") is not None:
        slow = keeper["reaction_s"] >= th["reaction_slow_s"]
        say("reaction", False if slow else None, lambda lang: {"time": seconds(keeper["reaction_s"], lang)})
    elif (action.get("shot") or {}).get("source") == "estimated":
        say("estimated", None, lambda lang: {})
    if keeper.get("recovery_s") is not None:
        slow = keeper["recovery_s"] >= th["recovery_s"]
        say("recovery", False if slow else None, lambda lang: {"time": seconds(keeper["recovery_s"], lang)})
    ball = action.get("ball") or {}
    if action.get("source") == "auto":  # what the analysis read of the ball behind the goalkeeper
        if action["outcome"] == "unknown" and ball.get("net") is False:
            say("behind_unproven", None, lambda lang: {})
        elif action["outcome"] in ("save", "off_target") and ball.get("in_goal") == "out":
            say("wide_of_goal", None, lambda lang: {})
    return out
