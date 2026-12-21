"""Writes the match stats file, `match.json`: NitoMatch's public format (docs/match-format.md, schema in
schema/match.schema.json), with the football fields.

The format was born in NitoFoot as `nitofoot.match` (versions 0.1 to 0.7). Since 0.8 it is `nitomatch.match` with
a `sport` field, shared by every sport of NitoMatch; the football fields did not change."""

import json
from datetime import date
from pathlib import Path

from . import __version__

FORMAT = "nitomatch.match"
FORMAT_VERSION = "0.11"  # 0.11: `team_reading` (football files said 0.8 before)
SPORT = "football"
# Every stat a player can have. None = not computed yet by this version (never 0 by default).
STAT_KEYS = [
    "distance_m",
    "top_speed_kmh",
    "time_seen_s",
    "sprints",
    "high_intensity_distance_m",
    "time_in_goal_s",
    "passes",
    "shots",
    "goals",
    "assists",
    "interceptions",
    "saves",
    # since 0.3 (step `events`)
    "passes_completed",
    "shots_on_target",
    "goals_conceded",
    "touches",
    "possession_s",
]
TEAM_KEYS = ["goals", "possession_share", "passes", "passes_completed", "shots", "shots_on_target"]


def match_document(
    track_stats: dict[int, dict],
    length_m: float,
    width_m: float,
    sources: list[dict],
    names: dict[int, str] | None = None,
    match_date: str | None = None,
    definitions: dict | None = None,
    goal_width_m: float | None = None,
    size_estimated: bool | None = None,
    teams: dict[int, str] | None = None,
    identified: list[dict] | None = None,
    actions: dict | None = None,
    team_names: dict[str, str] | None = None,
    game: dict | None = None,
    team_reading: dict | None = None,
) -> dict:
    """The match.json document. One player per track (`track_stats`, before `identify`), or the players found by
    `identify`: `identified` = [{"id", "name", "team", "track_ids", "stats"}] (then `track_stats` is ignored).
    `actions`: events.json written by `football events` (counts per player and team, list of actions).
    `game`: how many play and whether there is a referee, when the match file says it (formats.Format.public).
    `team_reading`: each team as a whole (team_reading.read), null when not read."""
    names, teams = names or {}, teams or {}
    if identified is None:
        identified = [
            {"id": f"p{i}", "name": names.get(tid), "team": teams.get(tid), "track_ids": [tid], "stats": stats}
            for i, (tid, stats) in enumerate(sorted(track_stats.items(), key=lambda kv: -kv[1]["distance_m"]), start=1)
        ]
    players = []
    counted = (actions or {}).get("players", {})
    for entry in identified:
        stats = dict(entry["stats"])
        stats.update(counted.get(entry["id"], {}))
        grid = stats.get("heatmap")
        players.append(
            {
                "id": entry["id"],
                "name": entry.get("name"),
                "number": entry.get("number"),
                "team": entry.get("team"),
                "track_ids": entry.get("track_ids", []),
                "stats": {key: stats.get(key) for key in STAT_KEYS},
                "heatmap": None
                if grid is None
                else {
                    "cell_m": (definitions or {}).get("heatmap_cell_m", 1.0),
                    "share": [[round(float(v), 4) for v in row] for row in grid],
                },
            }
        )
    pitch = {"length_m": round(length_m, 2), "width_m": round(width_m, 2)}
    if goal_width_m is not None:
        pitch["goal_width_m"] = round(goal_width_m, 2)
    if size_estimated is not None:
        pitch["size_estimated"] = size_estimated
    if actions and definitions is not None:
        definitions = {**definitions, "events": actions.get("definitions")}
    team_ids = sorted({p["team"] for p in players if p["team"]} | set((actions or {}).get("teams", {})))
    team_counts = (actions or {}).get("teams", {})
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "sport": SPORT,
        "generator": {"name": "nitomatch", "version": __version__},
        "definitions": definitions,
        "match": {
            "date": match_date or date.today().isoformat(),
            "pitch": pitch,
            "sources": sources,
            # since 0.4: where the goals come from (how far to trust them), null without actions
            "goals_from": ((actions or {}).get("check") or {}).get("goals_from"),
            # the game, when the match file says it: players of a team on the pitch (5 to 11), a referee or not
            **({"players_per_side": game["players_per_side"], "referee": game["referee"]} if game else {}),
        },
        "teams": [
            {"id": t, "name": (team_names or {}).get(t), **{k: team_counts.get(t, {}).get(k) for k in TEAM_KEYS}}
            for t in team_ids
        ],
        "players": players,
        "events": [{k: v for k, v in e.items() if k != "name"} for e in (actions or {}).get("events", [])],
        # since 0.11: each team as a whole (heat maps with and without the ball, possession by period and zone,
        # zones controlled, what the cameras showed); null when not read (no actions, or a single team)
        "team_reading": team_reading,
    }


def _dumps(value, depth: int = 0) -> str:
    """JSON indented like `json.dumps(indent=2)`, a list of plain values on one line: a row of a map is one line, not
    one line per cell (the same document, about four times smaller)."""
    pad = "  " * depth
    if isinstance(value, dict) and value:
        items = [f"{pad}  {json.dumps(str(k), ensure_ascii=False)}: {_dumps(v, depth + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, (list, tuple)) and any(isinstance(v, (dict, list, tuple)) for v in value):
        return "[\n" + ",\n".join(f"{pad}  {_dumps(v, depth + 1)}" for v in value) + f"\n{pad}]"
    return json.dumps(value, ensure_ascii=False)


def write(document: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dumps(document) + "\n", encoding="utf-8")
    return path
