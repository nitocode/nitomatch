"""The match stats file of a badminton analysis, `match.json`: NitoMatch's public format.

`stats.json` is what the app itself reads: it follows the engine and changes with it. `match.json`
is for everything else (another app, a spreadsheet, a club's website): the same envelope for
every sport of NitoMatch (docs/match-format.md), with the badminton fields described in
schema/badminton.match.schema.json. It is built from `stats.json` when asked, never stored.

Rules of the format: a value set to `null` means "not computed", never zero; a minor version only
adds fields.
"""

from __future__ import annotations

import time

from .court import COURT_LENGTH, COURT_WIDTH

FORMAT = "nitomatch.match"
FORMAT_VERSION = "0.8"
SPORT = "badminton"
TEAMS = ("A", "B")  # the team of side 0 (far side on the video when filmed from behind), then the other

# every stat a player can have: None = not computed by this version, or not for this video (no shuttle)
MOVEMENT_KEYS = (
    "distance_m",
    "top_speed_kmh",
    "avg_speed_kmh",
    "time_moving_pct",
    "sprints",
    "energy_min",
    "energy_end",
    "detection_rate_pct",
)
SHUTTLE_KEYS = (
    "shots",
    "points_won",
    "errors",
    "smash_max_kmh",
    "smash_avg_kmh",
    "net_clear_avg_m",
    "overhead_contact_avg_m",
)
STAT_KEYS = MOVEMENT_KEYS + SHUTTLE_KEYS


def _known(value, digits: int | None = None):
    """A measure, or None when the engine marked it unknown (a negative number, or nothing)."""
    if value is None or (isinstance(value, (int, float)) and value < 0):
        return None
    return round(value, digits) if digits is not None and isinstance(value, float) else value


def player_ids(players: list[dict]) -> dict[int, str]:
    """A1, A2 for the players of side 0, B1, B2 for the others: stable within the file, as in football."""
    out, count = {}, [0, 0]
    for p in players:
        side = 1 if p.get("side") else 0
        count[side] += 1
        out[int(p["pid"])] = f"{TEAMS[side]}{count[side]}"
    return out


def match_document(
    stats: dict, filename: str | None = None, created_at: float | None = None, generator_version: str = "dev"
) -> dict:
    """The match.json document of an analysis, from its stats.json."""
    ids = player_ids(stats.get("players", []))
    events_block = stats.get("events") or None  # None: the shuttle was not tracked for this video
    shuttle = (events_block or {}).get("players", {})
    names = list(stats.get("team_names") or ["", ""])
    players = []
    for p in stats.get("players", []):
        pid = int(p["pid"])
        mine = shuttle.get(str(pid), {}) if events_block else {}
        numbers = {
            "distance_m": p.get("distance_m"),
            "top_speed_kmh": p.get("max_speed_kmh"),
            "avg_speed_kmh": p.get("avg_speed_kmh"),
            "time_moving_pct": p.get("time_moving_pct"),
            "sprints": p.get("sprints"),
            "energy_min": p.get("energy_min"),
            "energy_end": p.get("energy_end"),
            "detection_rate_pct": p.get("detection_rate_pct"),
            **{key: _known(mine.get(key)) for key in SHUTTLE_KEYS},
        }
        heat = p.get("heatmap") or {}
        grid = heat.get("values") or []
        total = sum(sum(row) for row in grid)
        players.append(
            {
                "id": ids[pid],
                "name": p.get("name") or None,
                "team": TEAMS[1 if p.get("side") else 0],
                "stats": {key: numbers.get(key) for key in STAT_KEYS},
                # since 0.8, badminton: how many shots of each type (shots.yaml of the knowledge base)
                "shots_by_type": dict(mine.get("by_type") or {}) if events_block else None,
                # share of the time in each third of the player's half court: at the net, mid court, at the back
                "zones_pct": p.get("zones"),
                "heatmap": None
                if not grid or total <= 0
                else {
                    "cell_m": heat.get("cell"),
                    "x0_m": heat.get("x0"),
                    "y0_m": heat.get("y0"),  # court metres of the first cell's corner
                    "share": [[round(v / total, 5) for v in row] for row in grid],
                },
            }
        )
    teams = []
    for team in stats.get("teams", []):
        side = 1 if team.get("side") else 0
        points = (events_block or {}).get("points")
        teams.append(
            {
                "id": TEAMS[side],
                "name": team.get("name") or names[side] or None,
                "players": [ids[int(pid)] for pid in team.get("players", []) if int(pid) in ids],
                "points": points[side] if points else None,
                "distance_m": team.get("distance_m"),
                "formations_pct": team.get("formations_pct"),  # doubles: front and back, side by side, in between
            }
        )
    events = []
    for rally in (events_block or {}).get("rallies", []):
        winner = rally.get("winner_side")
        landing = rally.get("landing")
        events.append(
            {
                "t": rally.get("start_t"),
                "type": "rally",
                "rally": rally.get("index"),
                "end_t": rally.get("end_t"),
                "duration_s": rally.get("duration_s"),
                "shots": rally.get("shots"),
                "team": TEAMS[winner] if winner in (0, 1) else None,  # the team that won the point
                "reason": rally.get("reason"),  # winner, out, net, missed, serve (shown by the next serve)
                "confident": rally.get("confident"),
                "score_after": rally.get("score_after"),
                "x_m": landing[0] if landing else None,
                "y_m": landing[1] if landing else None,  # where it landed
                "landing_in": rally.get("landing_in"),
                "landing_from": rally.get("landing_source"),
                "reviewed": rally.get("reason") == "manual",  # the owner said who won the point
            }
        )
        for hit in rally.get("hits", []):
            events.append(
                {
                    "t": hit.get("t"),
                    "type": "shot",
                    "rally": rally.get("index"),
                    "player": ids.get(int(hit["pid"])) if hit.get("pid") is not None else None,
                    "team": TEAMS[1 if hit.get("side") else 0],
                    "shot": hit.get("detail") or hit.get("shot"),  # serve_short, smash, drop, clear, lift...
                    "speed_kmh": hit.get("speed_kmh") or None,  # off the racket; null when the flight is not known
                    "stroke": hit.get("contact") or None,
                    "direction": hit.get("direction") or None,
                    "serve": bool(hit.get("serve")),
                    "inferred": bool(hit.get("inferred")),  # true: deduced, the shuttle was hidden
                    "contact_height_m": _known(hit.get("contact_z"), 2),
                    "apex_m": _known(hit.get("apex_m"), 2),
                    "net_clearance_m": _known(hit.get("net_clear_m"), 2),
                    "reviewed": bool(hit.get("reviewed")),  # true: its name or its player comes from the owner
                }
            )
    # rally after rally, each one before its shots (a serve can be hit a moment before the rally is said to start)
    events.sort(key=lambda e: (e["rally"] if e["rally"] is not None else -1, e["type"] != "rally", e["t"] or 0.0))
    summary = events_block or {}
    return {
        "format": FORMAT,
        "version": FORMAT_VERSION,
        "sport": SPORT,
        "generator": {"name": "nitomatch", "version": generator_version},
        "definitions": None,  # the thresholds behind the stats: not written by this version
        "match": {
            "date": time.strftime("%Y-%m-%d", time.localtime(created_at)) if created_at else None,
            "mode": stats.get("mode"),  # singles, doubles
            "court": {"length_m": COURT_LENGTH, "width_m": COURT_WIDTH},
            "sources": [
                {
                    "camera": "cam1",
                    "file": filename,
                    "offset_s": 0.0,
                    "duration_s": stats.get("duration_s"),
                    "fps": stats.get("fps"),
                    "width": stats.get("width"),
                    "height": stats.get("height"),
                }
            ],
            "score": {"start": summary.get("score_start"), "end": summary.get("score_end")} if events_block else None,
            "rallies": summary.get("rally_count") if events_block else None,
            "shots": summary.get("shots_total") if events_block else None,
            "shuttle_visible_pct": summary.get("shuttle_visible_pct") if events_block else None,
        },
        "teams": teams,
        "players": players,
        "events": events,
    }
