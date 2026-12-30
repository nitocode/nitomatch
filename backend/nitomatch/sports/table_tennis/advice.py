"""What each player should work on: their statistics (stats.py) judged against knowledge/table_tennis/coaching.yaml.

Each rule compares one figure with a threshold for the player's level and, when it fires, gives what was measured
(`finding`), what to do about it (`advice`) and an exercise (`drill`), in English and in French. A rule says nothing on
too few points or strokes (`min` in the file): half the points won on 10 serves tells nothing. What to work on comes
first, the strengths last."""

from __future__ import annotations

from functools import lru_cache

LANGS = ("en", "fr")
LEVELS = ("beginner", "club", "regional", "national")
KEEP_WORK = 5
KEEP_GOOD = 3


@lru_cache(maxsize=1)
def _cached(mtime: float) -> dict:
    import yaml

    from nitobad.config import KNOWLEDGE_DIR

    with open(KNOWLEDGE_DIR / "table_tennis" / "coaching.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def knowledge() -> dict:
    """coaching.yaml, read again when it changed (edits apply to the next analysis)."""
    from nitobad.config import KNOWLEDGE_DIR

    return _cached((KNOWLEDGE_DIR / "table_tennis" / "coaching.yaml").stat().st_mtime)


def number(v: float, lang: str, digits: int = 1) -> str:
    t = f"{v:.{digits}f}"
    return t.replace(".", ",") if lang == "fr" else t


def percent(v: float, lang: str) -> str:
    return f"{round(100 * v)} %" if lang == "fr" else f"{round(100 * v)}%"


def _figures(st: dict, games: int) -> dict[str, dict]:
    """What the rules look at, by name: {value, num, n, ...placeholders}."""
    ends = st["ends"]
    faults = {k: ends[k] for k in ("net", "out")}
    main = max(faults, key=lambda k: faults[k])
    fh, bh = (st["strokes"][k]["error_rate"] for k in ("forehand", "backhand"))
    weak, strong = ("backhand", "forehand") if (bh["value"] or 0) >= (fh["value"] or 0) else ("forehand", "backhand")
    a, b = (bh, fh) if weak == "backhand" else (fh, bh)
    gap = {"value": None, "num": 0, "n": min(fh["n"], bh["n"])}
    if a["value"] is not None and b["value"] is not None:
        gap = {**gap, "value": a["value"] - b["value"], "weak": weak, "strong": strong,
               "weak_rate": a["value"], "strong_rate": b["value"]}  # fmt: skip
    everyday = st["points_won"] / st["points"] if st["points"] else 0.0
    tight = st["tight"]
    short = {**st["serve_long"], "value": None if st["serve_long"]["value"] is None else 1 - st["serve_long"]["value"]}
    short["num"] = short["n"] - short["num"]
    return {
        "serve_faults": st["serve_faults"],
        "serve_won": st["serve_won"],
        "receive_won": st["receive_won"],
        "serve_short": short,
        "serve_same": st["serve_same"],
        "serve_direct": st["serve_direct"],
        "receive_errors": st["receive_errors"],
        "long_serves_attacked": st["long_serves_attacked"],
        "serve_attack": st["phases"]["serve_attack"]["scoring"],
        "receive_attack": st["phases"]["receive_attack"]["scoring"],
        "rally": st["phases"]["rally"]["scoring"],
        "rally_long": st["rally_long"],
        "rally_middle": st["rally_middle"],
        "errors_per_game": {"value": st["errors"] / games if games else None, "num": st["errors"], "n": st["points"]},
        "one_error": {**ratio_of(faults[main], sum(faults.values())), "main": main},
        "stroke_gap": gap,
        "tight_drop": {**tight, "value": None if tight["value"] is None else everyday - tight["value"],
                       "tight": tight["value"], "everyday": everyday},
        "worst_run": {"value": st["worst_run"], "num": st["worst_run"], "n": st["points"]},
    }  # fmt: skip


def ratio_of(num: int, den: int) -> dict:
    return {"value": num / den if den else None, "num": num, "n": den}


def _words(kb: dict, fig: dict, limit: float, unit: str, lang: str) -> dict:
    """Every placeholder a text may use, written for the language."""

    def show(v):
        return percent(v, lang) if unit == "share" else number(v, lang, 0 if unit == "count" else 1)

    words = {"value": show(fig["value"]), "target": show(limit), "num": fig.get("num"), "n": fig.get("n")}
    for key in ("weak_rate", "strong_rate", "tight", "everyday"):
        if fig.get(key) is not None:
            words[key] = percent(fig[key], lang)
    for key in ("weak", "strong", "main"):
        if fig.get(key):
            words[key] = kb["words"][fig[key]][lang]
    if fig.get("zone"):
        words["zone"] = ", ".join(kb["words"][z][lang] for z in fig["zone"])
    return words


def for_player(st: dict, level: str = "club", games: int = 1) -> list[dict]:
    kb = knowledge()
    figures = _figures(st, games)
    at = LEVELS.index(level) if level in LEVELS else 1
    out = []
    for name, rule in kb["rules"].items():
        fig = figures[rule["figure"]]
        limit = rule["limits"][at]
        if limit is None or fig["value"] is None or fig["n"] < rule["min"]:
            continue
        over = fig["value"] - limit if rule["when"] == "above" else limit - fig["value"]
        if over < 0 or fig["num"] < rule.get("min_num", 0):
            continue
        piece = {"id": name, "kind": rule["kind"], "weight": round(rule.get("weight", 1.0) * over / rule["scale"], 3)}
        piece["phase"] = rule["phase"]
        for lang in LANGS:
            words = _words(kb, fig, limit, rule.get("unit", "share"), lang)
            piece[lang] = {part: rule[lang][part].format(**words) for part in ("finding", "advice", "drill")}
        out.append(piece)
    work = sorted([a for a in out if a["kind"] == "work"], key=lambda a: -a["weight"])[:KEEP_WORK]
    good = sorted([a for a in out if a["kind"] == "strength"], key=lambda a: -a["weight"])[:KEEP_GOOD]
    return work + good


def advise(stats: dict, level: str = "club", games: int = 1) -> dict:
    return {side: for_player(stats[side], level, games) for side in ("0", "1")}
