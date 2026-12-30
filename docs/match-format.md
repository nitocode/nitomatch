# The match stats file (`match.json`)

One JSON file per analysed match, made to be read by any other program: a club's website, a
spreadsheet, another app. It is NitoMatch's public format, the same envelope for every sport.

- Football: written by the analysis (`data/football/runs/<match>/match.json`), also given by the
  **Export** tab of a match. Schema: [`schema/football.match.schema.json`](../schema/football.match.schema.json).
- Badminton: given by the **Export** tab of an analysis, and by `GET /api/jobs/<id>/match.json`.
  Schema: [`schema/badminton.match.schema.json`](../schema/badminton.match.schema.json).
- Goalkeeper: written with the results of a session (`data/goalkeeper/sessions/<session>/match.json`),
  also given by its **Results** tab. Schema: [`schema/goalkeeper.match.schema.json`](../schema/goalkeeper.match.schema.json).

- Volleyball: written with the results of a match (`data/volleyball/matches/<match>/match.json`),
  also given by its **Export** tab. Schema: [`schema/volleyball.match.schema.json`](../schema/volleyball.match.schema.json).
- Padel: tennis's file, on a padel court, given by the **Export** tab.
  Schema: [`schema/padel.match.schema.json`](../schema/padel.match.schema.json).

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
| `sport` | `football`, `badminton`, `goalkeeper` (since 0.9) or `volleyball` (since 0.10): which fields the rest of the file has |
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
| `team_reading` | Since 0.11: each team as a whole, `null` when not read (no actions, or not two teams). Its maps are like the heat maps (`definitions.cell_m` metres a cell), `null` where nothing was seen; **every map of a team is turned so that the team attacks towards +x** |
| `team_reading.seen` | What the cameras showed: `pitch_share` (average share of the pitch shown; `null` when the cameras could not be placed), `view` (share of the time each cell was shown, on the plan itself), `ball_known_share`, `held_share` (share of the time a team is known to have the ball) |
| `team_reading.periods[]` | `start_s`, `end_s`, `held_s` (seconds each team had the ball): 30 s to 15 min long, the shortest giving at most ten periods |
| `team_reading.players.<id>` | Each player with a team, by `players[].id`, on his team's map (attacking towards +x): `team`, `goalkeeper`, `seen_s` and `place` (`all`, `with_ball`, `without_ball`: seconds seen on the pitch, average place `[x, y]`), `heatmap` (the same three, maps of `definitions.player_cell_m` metres a cell, shares of his time), `off_pitch_share` (share of his positions more than `definitions.off_pitch_m` beyond a line: high, the track is not only him), `ball` (his moments with the ball, `[start_s, end_s]`) |
| `team_reading.teams.<id>` | `players_seen` (players of the team seen at a time, on average), `held_s`, `heatmap` and `view` (`all`, `with_ball`, `without_ball`: where its outfield players were, and how much of the time each place was shown), `control` (share of the shown pitch nearer to one of its players: `share`, `with_ball`, `without_ball`, `thirds` from its own goal, `map_with_ball`, `map_without_ball`, read over `seen_s`), `possession_zones_s` (seconds with the ball in 3 lanes, its left to its right, by 3 thirds, its own to the other) |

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

## Goalkeeper

One goalkeeper filmed in their goal: `players` has one entry (`id`: `goalkeeper`), there are no
`teams`, and `events` are the goalkeeper's actions. Lengths are metres; `x` runs along the goal
line from the middle of the goal, positive to the goalkeeper's right as they face the pitch, `y`
out on the pitch from the goal line.

```json
{
  "format": "nitomatch.match", "version": "0.9", "sport": "goalkeeper",
  "match": {
    "name": "Tuesday", "date": "2026-12-12",
    "goal": { "id": "eleven", "width_m": 7.32, "height_m": 2.44, "hold_s": 8.0 },
    "sources": [{ "name": "session.mp4", "fps": 29.97, "duration_s": 650.35, "analysed_s": 646.4 }],
    "sequences": [{ "id": 1, "start_s": 0.0, "end_s": 6.874, "view": 1, "skip": false }],
    "views": [{ "id": 1, "seconds": 171.04, "marked": true, "camera": { "x_m": 3.08, "behind_m": 1.76, "height_m": 0.16 } }]
  },
  "players": [{ "id": "goalkeeper", "name": "Sam", "height_m": 1.84, "stats": {
    "shots": 34, "saves": 14, "goals": 1, "unknown": 19, "save_rate": 0.933,
    "sides": { "left": { "shots": 8, "saves": 3, "goals": 1, "save_rate": 0.75 } },
    "dives": { "count": 11, "move_s": 1.08, "left": { "count": 3, "reach_m": 0.86, "on_goal": 0, "reach_goal_m": null } },
    "set": { "known": 34, "set": 18, "share": 0.529 }, "reaction_s": 0.8, "reactions": 1, "recovery_s": 0.77,
    "position": { "known": 12, "depth_m": 0.0, "off_line_m": 0.37, "angles": 5, "by_size": 11 },
    "distribution": { "count": 8, "throws": 7, "kicks": 1, "hold_s": 0.8, "over_limit": 0 } } }],
  "advice": [{ "id": "not_set", "theme": "set", "good": false,
    "finding": { "en": "You are still moving when the ball is struck on 16 shots out of 34 (47%).", "fr": "…" },
    "advice": { "en": "Get set just before the strike: …", "fr": "…" } }],
  "events": [
    { "id": "a4", "t": 22.523, "end_s": 23.49, "frame": 675, "sequence": 8, "kind": "catch",
      "outcome": "save", "handling": "caught", "sure": true, "side": "centre", "height": null,
      "shot": { "t": 22.122, "source": "ball" },
      "keeper": { "set": true, "set_speed_ms": 0.64, "stance_m": 0.23, "hands": "mid" },
      "position": { "x_m": 0.27, "depth_m": 0.0, "source": "size", "from": { "x_m": 0.69, "y_m": 5.78, "source": "size" },
                    "ball_m": 5.82, "angle_deg": 64.2, "off_line_m": 0.07, "open_left_m": 2.91, "open_right_m": 2.4 },
      "zone": null, "replay_of": null, "source": "auto",
      "notes": [{ "id": "set", "good": true, "text": { "en": "Set when the ball was struck.", "fr": "…" } }] },
    { "id": "a5", "t": 23.457, "end_s": 23.991, "kind": "distribution", "outcome": null, "side": "right",
      "keeper": { "hold_s": 0.9, "how": "throw" } }
  ]
}
```

| Field | Meaning |
|---|---|
| `match.goal` | The goal played on (`id`: `eleven`, `eight`, `five`, `futsal` or `custom`) and `hold_s`, how long the laws let the ball be held |
| `match.sequences[]`, `match.views[]` | The video between two cuts, and the camera placements they show. `views[].marked`: the owner marked the goal on it, its actions are measured in metres in front of the real goal |
| `events[].kind` | `dive` (to ground, sideways), `block` (to ground on the spot or forward), `jump` (a high ball), `catch` (taken standing), `distribution` (the ball released after it was held) |
| `events[].outcome` | `save`, `goal`, `off_target`, or `unknown`: neither seen nor told by the owner. `null` for a distribution. `sure`: seen plainly, or told |
| `events[].shot` | When the ball was struck, and how it is known: seen on the `ball`, `estimated` from the first move, or told by the `user` |
| `events[].keeper` | The body: `set` at the strike, `reaction_s`, `move_s` (first move to landing), `recovery_s`, `reach_m` and `reach_height_m` of the furthest hand, `sideways_m`. `scale`: `goal` when measured in front of a marked goal, else `body` (at the scale of the goalkeeper's height) |
| `events[].position` | On a marked view: where the goalkeeper stood at the strike (`x_m`, `depth_m` off the line), `from` where the ball was struck, the angle the goal fills from there, `off_line_m` from its bisector (negative: towards the left post), `open_left_m` / `open_right_m` of goal left open. `source`: `feet` or `size` (a camera too low to see the ground: within about half a metre) |
| `events[].zone` | The part of the goal the hand covered: `column` (`left`, `centre`, `right`), `row` (`low`, `mid`, `high`), `on_target` |
| `events[].replay_of`, `ignored` | A move an edited video shows again (the `id` of its first showing), an action the owner set aside: neither is counted |
| `events[].source` | `user` when the owner corrected or added the action |
| `events[].notes[]`, `advice[]` | What a coach would say of the action, and of the session: texts in French and English from `knowledge/goalkeeper/coaching.yaml` |
| `players[].stats` | Counts on known outcomes only (`unknown` aside), by `sides`, `heights` and `zones`; `dives` per side (`reach_goal_m`: on a marked goal, the one to compare); `set`, `reaction_s` (on `reactions` shots), `recovery_s`; `position`; `distribution` |

How the actions are found is told in [goalkeeper.md](goalkeeper.md).

## Volleyball

One match, two teams: `teams` and `players` hold the match sheet, `events` the rallies and their
touches. The court plan: `x` across (0 to 9 m, 8 on sand), `y` along (0 to 18 m, 16 on sand), `z`
up; team `A` plays on the half `y < length / 2` at the start of the video.

```json
{
  "format": "nitomatch.match", "version": "0.10", "sport": "volleyball",
  "definitions": { "rally_short_s": 5, "rally_long_s": 10, "run_points": 4, "sprint_kmh": 15,
    "attack_efficiency": "(kills - errors - blocked) / attacks" },
  "match": {
    "name": "Cup final", "date": "2026-12-13", "level": "club",
    "court": { "kind": "indoor", "length": 18.0, "width": 9.0, "net_height": 2.43, "attack_line": 3.0 },
    "sources": [{ "name": "final.mp4", "fps": 59.94, "duration_s": 229.1, "analysed_s": 229.1, "width": 1920, "height": 1080 }],
    "views": [{ "id": 0, "seconds": 229.1, "marked": true, "camera": { "position": [4.4, -11.8, 8.9], "target": [4.5, 8.2, 0.0], "fov_deg": 41.0 } }],
    "score": { "points": { "A": 7, "B": 5 }, "sets": [{ "A": 7, "B": 5 }], "sets_won": { "A": 0, "B": 0 } },
    "ball": { "tracked": 0.62 }
  },
  "teams": [{ "id": "A", "name": "Home", "color": "#f2b705", "stats": {
    "points": 7, "points_serving": 3, "points_receiving": 4, "opponent_errors": 2,
    "side_out": { "total": 6, "won": 4, "rate": 0.667 }, "break_point": { "total": 6, "won": 3, "rate": 0.5 },
    "serve": { "total": 6, "aces": 1, "errors": 1, "ace_rate": 0.167, "error_rate": 0.167 }, "reception": { "total": 5, "errors": 0 },
    "attack": { "total": 9, "kills": 4, "errors": 1, "blocked": 1, "efficiency": 0.222 },
    "block": { "total": 2, "points": 1, "touches": 1 }, "dig": { "total": 3 }, "runs": { "longest": 3 },
    "rallies": { "long": { "total": 2, "won": 1, "rate": 0.5 } }, "free_balls": 1, "errors": 2 } }],
  "players": [{ "id": "A1", "team": "A", "name": "Léa", "number": 7, "role": null, "color": "#e8b21a", "seen_s": 201.4,
    "stats": { "distance_m": 312.5, "top_speed_kmh": 17.2, "sprints": 2, "jumps": 14, "jump_height_m": 0.52,
      "touches": { "attack": 5, "serve": 2 }, "points": 3, "aces": 1, "kills": 2, "blocks": 0, "errors": 1 },
    "heatmap": { "cell_m": 1.0, "share": [[0.0, 0.01, "…"]] } }],
  "events": [
    { "type": "rally", "id": 1, "t": 3.37, "end_t": 9.43, "duration_s": 6.1, "set": 1, "view": 0,
      "serving": "A", "server": "A4", "winner": "A", "reason": "kill", "by": "A1", "score_after": { "A": 1, "B": 0 },
      "touches": 4, "crossings": 3, "landing": { "x": 2.9, "y": 12.7, "in": true, "side": "B" },
      "confident": true, "reviewed": false, "source": "auto" },
    { "type": "touch", "t": 8.71, "rally": 1, "player": "A1", "team": "A", "kind": "attack",
      "x": 1.4, "y": 8.2, "z": 2.9, "to": { "x": 2.9, "y": 12.7 }, "speed_kmh": 74, "jump_height_m": 0.52,
      "zone": "left", "result": "point" }
  ],
  "advice": [{ "id": "A.attack_low", "rule": "attack_low", "team": "A", "theme": "attack", "good": false,
    "finding": { "en": "…", "fr": "…" }, "advice": { "en": "…", "fr": "…" } }],
  "highlights": [{ "id": "rally-9", "kind": "long_rally", "rally": 9, "t": 118.2, "end_t": 141.0, "score": 0.86,
    "title": { "en": "Long rally", "fr": "Long échange" }, "why": { "en": "…", "fr": "…" } }]
}
```

| Field | Meaning |
|---|---|
| `match.court` | `indoor` or `beach`, its sizes and the net's height (men 2.43, women 2.24, or what the owner said) |
| `match.views[]` | The camera placements of the video. `marked`: the owner marked the court on it, it is analysed; `camera`: where it was found to stand |
| `match.score` | `points`: rallies won in the video; `sets`: per set, the last one being played (a video cut on a few points has one set) |
| `match.ball.tracked` | Share of the rallies' pictures on which the ball is seen: how much the touches can be trusted |
| `events[]` of `type: "rally"` | `t` to `end_t`; `serving`, `server`; `winner` (`null`: not seen, not counted) and `reason`: `ace`, `serve_error`, `kill`, `attack_error`, `block`, `blocked_out`, `ball_down`, `out`, `net`, `fault` or `unknown`; `by`: the player who made the point or the error; `landing` when the ball was seen coming down |
| `events[].confident`, `reviewed`, `source`, `ignored` | `confident: false`: the end was not seen clearly, the winner is a proposal. `reviewed`: the owner checked or corrected it. `source: "manual"`: a rally the owner added. `ignored`: set aside, counted nowhere |
| `events[]` of `type: "touch"` | One touch of the rally named by `rally`: `kind` (`serve`, `reception`, `set`, `attack`, `block`, `dig`, `free_ball`, `other`), who, where (`x`, `y`, `z`), where the ball went (`to`), `speed_kmh` and `jump_height_m` when measured, `zone` of an attack or a set (`left`, `middle`, `right`, `back`), `result` (`point`, `error`, `blocked`, `continue`) |
| `teams[].stats` | The match sheet: `side_out` (rallies won when receiving) and `break_point` (when serving), `serve`, `reception`, `attack` (`efficiency` is (kills − errors − blocked) / attacks, with `by_zone`), `set`, `block`, `dig`, `errors`, `runs`, `rallies` by length. The formulas and thresholds are in `definitions` |
| `players[].stats` | Movement (`distance_m`, `top_speed_kmh`, `sprints`, `jumps`, `jump_height_m`) and the player's line: `touches` by kind, `points`, `aces`, `kills`, `blocks`, `errors` |
| `players[].role` | `libero` when the shirt is of another colour than the team's, else `null` |
| `advice[]` | What the figures say, by `theme`: a `finding` and an `advice` in French and English, from `knowledge/volleyball/coaching.yaml` (`rule`) |
| `highlights[]` | The moments worth showing again (`kind`: `long_rally`, `block`, `ace`, `save`, `kill`, `comeback`, `decisive`), with a `score` from 0 to 1 |

How the rallies are found, and what a camera cannot see, is told in [volleyball.md](volleyball.md).

## Versions

| Version | Change |
|---|---|
| 0.11 | Football: `team_reading` (heat maps of the teams and of each player, possession by period and by zone, zones controlled, what the cameras showed); rows of numbers written on one line. Football files said 0.8 until then; files of the other sports are unchanged |
| 0.10 | A fourth sport, `volleyball`, with `advice` and `highlights`. Files of the other sports are unchanged |
| 0.9 | A third sport, `goalkeeper`, with `advice`. Files of the other sports are unchanged and still say 0.8 |
| 0.8 | The format is named `nitomatch.match` and has a `sport`; badminton files exist. The football fields are those of `nitofoot.match` 0.7 |
| 0.1 to 0.7 | `nitofoot.match`, football only (NitoFoot): `definitions`, heat maps and sprints (0.2), actions and `teams` (0.3), `goals_from` (0.4), kick-offs (0.5), steals and goal checks (0.6), `reviewed`, several cameras for shots and saves (0.7) |
