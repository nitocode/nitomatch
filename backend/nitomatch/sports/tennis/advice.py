"""What each player should work on: their statistics (stats.py) judged against knowledge/tennis/coaching.yaml.

Each rule of the file compares one figure with what a player of the chosen level usually does, or with a
threshold, and, when it fires, gives what was measured (`finding`), what to do about it (`advice`) and an exercise
(`drill`), in English and in French. A rule says nothing on too few shots or points (`min_*` in the file).
The points to work on come first, the strengths last."""

from __future__ import annotations

from functools import lru_cache

LANGS = ("en", "fr")
LEVELS = ("beginner", "club", "competitive", "pro")
KEEP_WORK = 5
KEEP_GOOD = 2


@lru_cache(maxsize=1)
def _cached(mtime: float) -> dict:
    import yaml

    from nitobad.config import KNOWLEDGE_DIR

    with open(KNOWLEDGE_DIR / "tennis" / "coaching.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def knowledge() -> dict:
    """coaching.yaml, read again when it changed (edits apply to the next analysis)."""
    from nitobad.config import KNOWLEDGE_DIR

    return _cached((KNOWLEDGE_DIR / "tennis" / "coaching.yaml").stat().st_mtime)


def number(v: float, lang: str, digits: int = 1) -> str:
    t = f"{v:.{digits}f}"
    return t.replace(".", ",") if lang == "fr" else t


def percent(v: float, lang: str) -> str:
    return f"{round(100 * v)} %" if lang == "fr" else f"{round(100 * v)}%"


def metres(v: float, lang: str) -> str:
    return f"{number(v, lang, 1)} m"


def kmh(v: float, lang: str) -> str:
    return f"{round(v)} km/h"


LEVEL_NAMES = {
    "en": {"beginner": "beginner", "club": "club", "competitive": "competitive", "pro": "professional"},
    "fr": {"beginner": "débutant", "club": "club", "competitive": "compétition", "pro": "professionnel"},
}


def _fire(rule_id: str, kind: str, size: float, values: dict) -> dict:
    """One piece of advice: `values` maps each placeholder to a function of the language."""
    rule = knowledge()["rules"][rule_id]
    out = {"id": rule_id, "kind": kind, "weight": round(float(size), 3)}
    for lang in LANGS:
        fill = {k: (v(lang) if callable(v) else v) for k, v in values.items()}
        out[lang] = {part: rule[lang][part].format(**fill) for part in ("finding", "advice", "drill")}
    return out


def for_player(st: dict, level: str = "club") -> list[dict]:
    kb = knowledge()
    th = kb["thresholds"]
    lv = kb["levels"].get(level, kb["levels"]["club"])
    lvname = {lang: LEVEL_NAMES[lang].get(level, level) for lang in LANGS}
    out = []

    fs = st["first_serve_in"]
    if fs["value"] is not None and fs["n"] >= th["min_serve_points"]:
        if fs["value"] < lv["first_serve_in"] - th["margin"]:
            out.append(_fire("first_serve_low", "work", lv["first_serve_in"] - fs["value"], {
                "value": lambda g: percent(fs["value"], g), "num": fs["num"], "n": fs["n"],
                "target": lambda g: percent(lv["first_serve_in"], g), "level": lambda g: lvname[g]}))  # fmt: skip
        elif fs["value"] > lv["first_serve_in"] + th["good_margin"]:
            out.append(_fire("first_serve_good", "strength", fs["value"] - lv["first_serve_in"], {
                "value": lambda g: percent(fs["value"], g), "num": fs["num"], "n": fs["n"],
                "target": lambda g: percent(lv["first_serve_in"], g), "level": lambda g: lvname[g]}))  # fmt: skip
    df = st["double_faults"]
    if df["value"] is not None and df["n"] >= th["min_serve_points"] and df["value"] > lv["double_faults"] + 0.02:
        out.append(_fire("double_faults_high", "work", df["value"] - lv["double_faults"], {
            "value": lambda g: percent(df["value"], g), "num": df["num"], "n": df["n"]}))  # fmt: skip
    w2 = st["won_on_second"]
    if w2["value"] is not None and w2["n"] >= 6 and w2["value"] < lv["won_on_second"] - th["margin"]:
        out.append(_fire("second_serve_weak", "work", lv["won_on_second"] - w2["value"], {
            "value": lambda g: percent(w2["value"], g), "num": w2["num"], "n": w2["n"]}))  # fmt: skip
    if st["points"] >= th["min_points"]:
        wi, er = st["winners"], st["errors"]
        if er >= 4 and er > th["errors_per_winner"] * max(wi, 1):
            out.append(_fire("errors_high", "work", min(1.0, er / max(wi, 1) / 10), {
                "value": lambda g: number(er / max(wi, 1), g), "winners": wi, "errors": er}))  # fmt: skip
        elif wi >= 4 and wi > er:
            out.append(_fire("winners_good", "strength", min(1.0, (wi - er) / max(wi, 1)), {
                "winners": wi, "errors": er}))  # fmt: skip
    nc = st["net_clearance"]
    if nc["value"] is not None and nc["n"] >= th["min_groundstrokes"] and nc["value"] < th["net_clearance_low"]:
        out.append(_fire("too_flat", "work", th["net_clearance_low"] - nc["value"], {
            "value": lambda g: metres(nc["value"], g), "n": nc["n"]}))  # fmt: skip
    dp = st["depth"]
    if dp["n"] >= th["min_groundstrokes"]:
        deep, short = dp["deep"] / dp["n"], dp["short"] / dp["n"]
        if deep < th["deep_share_low"] or short > th["short_share_high"]:
            out.append(_fire("too_short", "work", max(th["deep_share_low"] - deep, short - th["short_share_high"]), {
                "value": lambda g: percent(deep, g), "short": lambda g: percent(short, g)}))  # fmt: skip
        elif deep > 0.45:
            out.append(_fire("deep_good", "strength", deep - 0.45, {"value": lambda g: percent(deep, g)}))
    bb = st["behind_baseline"]
    if bb["value"] is not None and bb["n"] >= th["min_groundstrokes"] and bb["value"] > th["behind_high"]:
        out.append(_fire("too_far_back", "work", (bb["value"] - th["behind_high"]) / 3, {
            "value": lambda g: metres(bb["value"], g)}))  # fmt: skip
    oc = st["off_centre"]
    if (
        oc["value"] is not None
        and oc["n"] >= th["min_groundstrokes"]
        and st["points"] >= th["min_points"]
        and oc["value"] > th["off_centre_high"]
    ):
        out.append(_fire("no_recovery", "work", (oc["value"] - th["off_centre_high"]) / 3, {
            "value": lambda g: metres(oc["value"], g)}))  # fmt: skip
    di = st["direction"]
    if di["n"] >= th["min_groundstrokes"]:
        cross = di["cross"] / di["n"]
        if cross < th["cross_share_low"]:
            out.append(_fire("few_cross", "work", th["cross_share_low"] - cross, {
                "value": lambda g: percent(cross, g), "n": di["n"]}))  # fmt: skip
    an = st["at_net"]
    if an["value"] is not None and an["n"] >= th["min_points"] and an["value"] < th["at_net_low"]:
        out.append(_fire("never_at_net", "work", 0.05, {"value": lambda g: percent(an["value"], g)}))
    sp = st["speed"]
    fh, bh = sp.get("forehand"), sp.get("backhand")
    if fh and bh and fh["n"] >= 8 and bh["n"] >= 8 and bh["mean"] < th["backhand_ratio_low"] * fh["mean"]:
        r = bh["mean"] / fh["mean"]
        out.append(_fire("weak_backhand", "work", th["backhand_ratio_low"] - r, {
            "value": lambda g: percent(r, g), "bh": lambda g: kmh(bh["mean"], g), "fh": lambda g: kmh(fh["mean"], g)}))  # fmt: skip
    rd = st["return_depth"]
    if rd["n"] >= th["min_returns"] and rd["short"] / rd["n"] > th["short_return_high"]:
        share = rd["short"] / rd["n"]
        out.append(_fire("short_returns", "work", share - th["short_return_high"], {
            "value": lambda g: percent(share, g), "n": rd["n"]}))  # fmt: skip
    work = sorted([a for a in out if a["kind"] == "work"], key=lambda a: -a["weight"])[:KEEP_WORK]
    good = sorted([a for a in out if a["kind"] == "strength"], key=lambda a: -a["weight"])[:KEEP_GOOD]
    return work + good


def advise(stats: dict, level: str = "club") -> dict:
    return {side: for_player(stats[side], level) for side in ("0", "1")}
