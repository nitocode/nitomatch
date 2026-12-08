# The match stats file (`match.json`)

One JSON file per analysed match, made to be read by any other program: a club's website, a
spreadsheet, another app. It is NitoMatch's public format, the same envelope for every sport.

- Football: written by the analysis (`data/football/runs/<match>/match.json`), also given by the
  **Export** tab of a match. Schema: [`schema/football.match.schema.json`](../schema/football.match.schema.json).
- Badminton: given by the **Export** tab of an analysis, and by `GET /api/jobs/<id>/match.json`.
  Schema: [`schema/badminton.match.schema.json`](../schema/badminton.match.schema.json).

`stats.json` (badminton) and the other files of a results folder are what the app itself reads:
they follow the engine and change with it. Build on `match.json`.

## The rules

1. **`null` means "not computed"**, never zero: not by this version, or not for this video (no
   shuttle tracking, no ball). A reader shows what exists and ignores the rest.
2. **A minor version only adds fields** (`0.8` → `0.9`). A reader that ignores unknown fields keeps
   working. A change of meaning would be a major version.
3. Positions are in **metres on the court or pitch plan**, times in **seconds of the match** (of the
   video for one camera; of the first camera when there are several, see `match.sources[].offset_s`).

## The envelope, shared by every sport

```json
{
  "format": "nitomatch.match",
  "version": "0.8",
  "sport": "football",
  "generator": { "name": "nitomatch", "version": "0.2.0" },
  "definitions": { "…": "the thresholds behind the stats of this file, or null" },
  "match": { "date": "2026-11-20", "sources": [{ "camera": "cam1", "file": "angle1.mp4", "offset_s": 0.0 }], "…": "…" },
  "teams": [{ "id": "A", "name": "Whites", "…": "the team's counts" }],
  "players": [{ "id": "A1", "name": "Alex", "team": "A", "stats": { "distance_m": 612.4, "…": "…" }, "heatmap": { "…": "…" } }],
  "events": [{ "t": 64.6, "type": "pass", "player": "A2", "team": "A", "…": "…" }]
}
```

| Field | Meaning |
|---|---|
| `format`, `version` | `nitomatch.match` and the format version. Files made by NitoFoot, the project football comes from, say `nitofoot.match` (versions 0.1 to 0.7) and have no `sport`: read them as football |
| `sport` | `football` or `badminton`: which fields the rest of the file has |
| `players[].id` | Stable **within the file**: the team's letter and a number (`A1`, `B3`) |
| `players[].name` | The name given in the app, `null` when nobody was named |
| `players[].number` | Football: the shirt number, given in the match file or read on the video; `null` when neither |
| `players[].team` | `teams[].id` |
| `players[].stats` | The numbers of the player; every sport has `distance_m`, `top_speed_kmh` and `sprints` |
| `players[].heatmap.share` | Share of the time spent in each cell of `cell_m` metres: one row per cell along y, one value per cell along x. The values sum to 1 |
| `events[]` | What happened, in time order: `t` (seconds), `type`, then `player` and `team` when they are known |

## Football

Pitch plan: `x` along the pitch from the "left" goal (the one chosen at calibration), `y` across it
from the "top" touchline. Example of the football parts:

```json
{
  "definitions": { "sprint_kmh": 18, "sprint_min_s": 1, "high_intensity_kmh": 15, "heatmap_cell_m": 1, "events": { "possession_m": 1.2, "…": "…" } },
  "match": {
    "date": "2026-11-20",
    "pitch": { "length_m": 33.3, "width_m": 16.4, "goal_width_m": 3.5, "size_estimated": true },
    "sources": [{ "camera": "cam1", "file": "angle1.mp4", "offset_s": 0.0 }],
    "goals_from": "scoreboard"
  },
  "teams": [{ "id": "A", "name": "Whites", "goals": 1, "possession_share": 0.39, "passes": 29, "passes_completed": 15, "shots": 3, "shots_on_target": 2 }],
  "players": [{
    "id": "A1", "name": "Alex", "team": "A", "track_ids": [],
    "stats": { "distance_m": 612.4, "top_speed_kmh": 22.1, "time_seen_s": 291.0, "sprints": 4, "high_intensity_distance_m": 85.0,
               "time_in_goal_s": 0.0, "passes": 6, "passes_completed": 4, "shots": 1, "shots_on_target": 1, "goals": 1, "assists": 0,
               "interceptions": 4, "saves": 0, "goals_conceded": 0, "touches": 16, "possession_s": 15.2 },
    "heatmap": { "cell_m": 1, "share": [[0.0, 0.0012]] }
  }],
  "events": [
    { "t": 64.6, "type": "pass", "player": "A2", "team": "A", "to": "A1", "success": true, "x_m": 5.1, "y_m": 2.3, "x_to_m": 9.8, "y_to_m": 4.0 },
    { "t": 71.4, "type": "shot", "player": "A1", "team": "A", "on_target": true, "x_m": 31.2, "y_m": 1.4, "x_to_m": 33.3, "y_to_m": 7.3 },
    { "t": 74.2, "type": "goal", "player": "A1", "team": "A", "keeper": "B1", "x_m": 32.6, "y_m": 7.3 }
  ]
}
```

| Field | Meaning |
|---|---|
| `definitions` | The thresholds used for this file: a sprint is faster than `sprint_kmh` for at least `sprint_min_s`, and so on; `definitions.events` has those of the actions |
| `match.pitch.size_estimated` | `true` when the pitch size was estimated on the video, not measured: the distances depend on it |
| `match.players_per_side`, `match.referee` | Football, only when the match file says the game: the players of a team on the pitch at one time, goalkeeper included (5 to 11), and whether there was a referee. Absent: five-a-side, as before these keys existed. The thresholds that follow from the game are in `definitions` |
| `match.goals_from` | Where the goals come from, the surest first: `match file` (moments given by the owner), `scoreboard` (the score shown on the video: every change is a goal), `kick-offs` (the ball put down at the centre with each team in its half: the team that does not kick off just scored), `net` (several cameras: the ball seen lying in a goal, or coming back out of it), `ball` (estimated from the ball and the players: **check them**); ` + known score` when the final score of the match file set the number |
| `players[].track_ids` | Tracking numbers merged into this player (for debugging); empty when several cameras are fused |
| `stats.time_seen_s` | Time the player is seen; holes of more than 1.5 s do not count |
| `stats.high_intensity_distance_m` | Distance run above `high_intensity_kmh` |
| `stats.time_in_goal_s` | Time spent in goal (in the zone in front of a goal for at least `goalkeeper_min_s`) |
| `heatmap.share` | Out of the periods in goal |
| `stats.passes`, `passes_completed` | Passes tried (the ball leaves a player and travels at least `pass_min_m`), and those a team-mate received |
| `stats.shots`, `shots_on_target` | Shots (a ball struck fast towards the other goal), and those on target: their line crosses the goal line between the posts, or, with several cameras, they go in or the goalkeeper stops them |
| `stats.goals`, `assists` | Goals (own goals left out) and assists: the team-mate who had the ball just before the scorer |
| `stats.interceptions` | Balls taken from the other team, during a pass or a shot, or at a player's feet |
| `stats.saves`, `goals_conceded` | For the goalkeeper of the moment: shots on target caught or pushed away, goals let in |
| `stats.touches`, `possession_s` | Times the player had the ball, and seconds with it |
| `teams[]` | Per team: goals, share of possession (0 to 1), passes, shots. When the final score is given in the match file, `goals` is that score even if the ball was not seen going in every time: `events` then has fewer goals |
| `events[].type` | `pass`, `shot`, `goal`, `interception`, `save` |
| `events[].team` | The team of the action (for a goal: the team that scores, own goal included) |
| `events[].success`, `on_target`, `own_goal` | A pass received by a team-mate; a shot on target; an own goal (only when it is seen) |
| `events[].assist`, `keeper` | For a goal: who set it up, and the goalkeeper who let it in |
| `events[].reviewed` | `true` when the action comes from the owner's review of the match (`known.corrections` in the match file): they saw it, it comes before what the analysis found |
| `x_m`, `y_m`, `x_to_m`, `y_to_m` | Where the ball leaves from (for a goal: where it goes in), and where a pass is received or a shot reaches the goal line |

How the actions are found is told in [football.md](football.md).

## Badminton

Court plan: `x` across the court (0 to 6.1 m), `y` along it (0 to 13.4 m, the net at 6.7 m). Team
`A` is the one whose half is `y` below the net. Example of the badminton parts:

```json
{
  "definitions": null,
  "match": {
    "date": "2026-11-29", "mode": "singles",
    "court": { "length_m": 13.4, "width_m": 6.1 },
    "sources": [{ "camera": "cam1", "file": "final.mp4", "offset_s": 0.0, "duration_s": 491.5, "fps": 30.0, "width": 1920, "height": 1080 }],
    "score": { "start": [0, 0], "end": [16, 7] }, "rallies": 23, "shots": 244, "shuttle_visible_pct": 46.1
  },
  "teams": [{ "id": "A", "name": "Reds", "players": ["A1"], "points": 16, "distance_m": 391.3, "formations_pct": {} }],
  "players": [{
    "id": "A1", "name": "Alex", "team": "A",
    "stats": { "distance_m": 391.3, "top_speed_kmh": 21.2, "avg_speed_kmh": 6.1, "time_moving_pct": 46.3, "sprints": 86,
               "energy_min": 25.3, "energy_end": 100.0, "detection_rate_pct": 63.4, "shots": 121, "points_won": 3, "errors": 1,
               "smash_max_kmh": 329.2, "smash_avg_kmh": 263.3, "net_clear_avg_m": 0.43, "overhead_contact_avg_m": 2.4 },
    "shots_by_type": { "clear": 31, "smash": 12, "drop": 22 },
    "zones_pct": { "front": 2.6, "mid": 68.7, "back": 28.7 },
    "heatmap": { "cell_m": 0.5, "x0_m": -1.0, "y0_m": -2.0, "share": [[0.0, 0.0012]] }
  }],
  "events": [
    { "t": 8.52, "type": "rally", "rally": 0, "end_t": 29.32, "duration_s": 20.8, "shots": 24, "team": "A", "reason": "net",
      "confident": true, "score_after": [1, 0], "x_m": 3.64, "y_m": 6.46, "landing_in": true, "landing_from": "3d",
      "reviewed": false },
    { "t": 8.4, "type": "shot", "rally": 0, "player": "B1", "team": "B", "shot": "serve_short", "speed_kmh": null,
      "stroke": null, "direction": null, "serve": true, "inferred": true, "contact_height_m": null, "apex_m": null, "net_clearance_m": null,
      "reviewed": false }
  ]
}
```

| Field | Meaning |
|---|---|
| `match.date` | The day the video was given to NitoMatch: the day of the match is not known |
| `match.score` | Points of teams A and B before the first rally of the video and after the last; `null` when the shuttle was not tracked (then `events` is empty and the shot numbers are `null`) |
| `teams[].points` | Points won in the video |
| `teams[].formations_pct` | Doubles: share of the time front and back, side by side, and in between |
| `stats.energy_min`, `energy_end` | The energy gauge of the HUD (0 to 100): its lowest value, and its value at the end |
| `stats.points_won`, `errors` | Points ended by a winning shot of the player; points lost on their fault (out, net) |
| `stats.net_clear_avg_m`, `overhead_contact_avg_m` | Average height of the shuttle above the net tape; average contact height of overhead shots |
| `shots_by_type` | Shots per type, the types of [`knowledge/shots.yaml`](../knowledge/shots.yaml) |
| `zones_pct` | Share of the time in each third of the player's half court: `front` (at the net), `mid`, `back` |
| `heatmap.x0_m`, `y0_m` | Court position of the first cell's corner: the grid goes beyond the lines |
| `events[].type` | `rally`, then its `shot`s (each has the `rally` index) |
| rally: `team`, `reason` | The team that won the point, and how it ended: `winner`, `out`, `net`, `missed` (the end was not seen), `serve` (told by who serves next) |
| rally: `confident` | `false` when the winner is a guess |
| rally: `x_m`, `y_m`, `landing_in`, `landing_from` | Where the shuttle landed, whether it was in, and how it is known: `seen` on the video, `3d` from the fitted flight |
| shot: `shot`, `speed_kmh` | Its type and the speed off the racket; `null` when the flight is not known |
| shot: `stroke`, `direction` | Forehand, backhand, around the head…; straight, middle, cross |
| shot: `inferred` | `true` when the shot was deduced (shuttle hidden) |
| shot: `contact_height_m`, `apex_m`, `net_clearance_m` | From the 3D flight, when it could be fitted |
| `events[].reviewed` | `true` when it comes from the owner's review in the app (the list beside the video): who won the rally (its `reason` is then `manual`), the name or the player of the shot. It comes before what the analysis found |

## Versions

| Version | Change |
|---|---|
| 0.8 | The format is named `nitomatch.match` and has a `sport`; badminton files exist. The football fields are those of `nitofoot.match` 0.7 |
| 0.1 to 0.7 | `nitofoot.match`, football only (NitoFoot): `definitions`, heat maps and sprints (0.2), actions and `teams` (0.3), `goals_from` (0.4), kick-offs (0.5), steals and goal checks (0.6), `reviewed`, several cameras for shots and saves (0.7) |
