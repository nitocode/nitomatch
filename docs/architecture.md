# Multi-sport architecture

Status: **proposal** (November 2026) for the racket sports; **football joined in December
2026** with an engine of its own (section 6). This document says what is shared between
sports, what each sport must provide, and how to get there without breaking the badminton
engine.

## 1. What changes from one sport to another

The pipeline is the same for every sport:

```
video → court calibration → players (pose + tracking) → ball → hits / bounces / rallies
      → score → stats + coaching → HUD video
```

What differs is mostly **the ball and the rules**, not the players:

| | Badminton | Tennis | Padel | Squash | Table tennis | Volleyball |
|---|---|---|---|---|---|---|
| Players per side | 1–2 | 1–2 | 2 | 1 (shared court) | 1–2 | 6 (2 beach) |
| Court | 13.4 × 6.1, net 1.55 | 23.77 × 10.97, net 0.914 | 20 × 10, glass walls | 9.75 × 6.4, 4 walls | table 2.74 × 1.525 | 18 × 9, net 2.43 / 2.24 |
| Object | shuttle: huge drag, no bounce | ball: drag + spin, bounces | ball + wall rebounds | fast ball, walls | tiny, very fast, spin | large ball, floats |
| Rally ends | shuttle on the floor | 2nd bounce, out, net | 2nd bounce, out | 2nd bounce, tin, out | 2nd bounce, miss | ball on the floor, 4 touches |
| Scoring | rally point to 21 | points / games / sets / tie-break | tennis (+ golden point) | rally point to 11 | to 11, serve every 2 points | rally point to 25 (15), rotation |
| Players cross the net? | no | no | no | **yes, same court** | no | no |
| Camera | fixed, behind / side / corner | fixed, behind, high | behind the glass | behind the glass wall | side | side, high |

So "different ways of computing movements" splits into three layers:

1. **Player movement** — shared. Ground position from the ankles through the court
   homography, speed, distance, zones, heatmaps. Per sport: how many players per side,
   whether they stay on their side (net sports) or share the court (squash), how often
   they leave the ground (volleyball jumps: the current "short dip" filter must accept
   long airborne phases).
2. **Ball movement** — per sport. A tracker (TrackNet-family model trained for that
   ball) and a **flight model**: shuttle = gravity + quadratic drag, no spin; tennis /
   padel = drag + Magnus + bounces (+ walls for padel and squash); table tennis = strong
   spin, bounce on the table; volleyball = drag, near-zero spin floats.
3. **Game logic** — per sport. What a hit, a bounce and the end of a rally look like,
   shot types, the score state machine, coaching rules, HUD vocabulary.

## 2. Target layout

```
backend/nitomatch/
  core/                         sport-agnostic
    video.py                    decoding, frames, ffmpeg rendering
    pose.py                     pose model, YOLO or RF-DETR (today detect.py over nitobad/detectors)
    tracking.py                 N players per side or shared court (today tracker.py)
    court.py                    CourtModel: lines, keypoints, homography, snapping (court_detect.py)
    camera.py                   3D camera from the court + a known height (net, tin, table)
    flight.py                   physics integrator + batched fitting (today trajectory.py)
    decoder.py                  generic dynamic-programming score decoder (from scoring.py)
    movement.py                 speeds, distance, energy, zones, heatmaps (from analysis.py)
    coach.py                    rule engine over knowledge/<sport>/*.yaml
    hud/                        drawing primitives, layout, themes, cards, map
    replay.py                   3D replay data: lifted skeletons, ball in 3D, camera (today replay.py)
    jobs.py, api.py, pipeline.py
  sports/
    __init__.py                 registry: SPORTS = {"badminton": Badminton(), ...}
    base.py                     Sport protocol (below)
    badminton/
      court.py                  BWF court, net 1.55 / 1.524 m
      ball.py                   TrackNetV3 + InpaintNet
      physics.py                shuttle drag (terminal speed 6.7 m/s)
      events.py                 hits, landings, rallies (today events.py)
      rules.py                  rally point 21/30, service courts, doubles rotation
      hud.py                    score panel, shot labels
knowledge/
  badminton/  shots.yaml  positioning.yaml  coaching.yaml
  tennis/     ...
```

A `nitobad` compatibility package re-exports the old modules for a while, so existing
scripts, cached analyses (pickles) and `uvicorn nitobad.api:app` keep working.

## 3. The `Sport` contract

```python
class Sport(Protocol):
    id: str                                  # "badminton"
    formats: dict[str, Format]               # {"singles": Format(per_side=1), "doubles": Format(per_side=2)}
    court: CourtModel                        # dimensions, lines to snap to, 3D references, zones
    shared_court: bool                       # squash: players are not split by a net

    def ball_tracker(self, models_dir) -> BallTracker | None      # None: players only
    flight: FlightModel                      # simulate(p0, v0, t) + bounce / wall events
    events: EventRules                       # hit / bounce detection, rally start and end
    rules: ScoringRules                      # score state, transitions, game end, server rules
    shots: ShotTaxonomy                      # from knowledge/<id>/shots.yaml
    knowledge_dir: Path                      # coaching thresholds and texts
    hud: HudVocabulary                       # FR/EN labels, score panel renderer
```

The pipeline asks the sport for each piece and never tests `if sport == ...`.

### Score decoding for every sport

The badminton decoder (`scoring.py`) is a dynamic programme over
`(score A, score B, server, who stands right in each pair)` with costs for every clue
(winner evidence, service court, shuttle in hand, missed points, game end). The search is
generic; only **the state and its transitions** are badminton. `ScoringRules` provides:

- `initial_states(start_known, start_score)`
- `transitions(state, winner) -> [(next_state, cost)]` (game end, rotation, server change)
- `observation_cost(candidate, state)` for sport-specific clues (service court, rotation)

Rally-point sports (badminton, squash, table tennis, volleyball) share most of it. Tennis
and padel need a bigger state (points in game, games, sets, tie-break, server per game),
still small enough for the same search.

### Flight models

`core/flight.py` keeps the batched Levenberg–Marquardt fitter; the sport gives the
acceleration and the events:

| Object | Acceleration | Events |
|---|---|---|
| Shuttle | g − \|v\| v / L, L ≈ 4.6 m | floor = end of rally |
| Tennis / padel ball | g − k \|v\| v + Magnus (ω × v) | floor bounce (restitution, friction), padel glass |
| Squash ball | as tennis, low restitution | front / side / back walls |
| Table-tennis ball | strong drag and Magnus | table bounce, net |
| Volleyball | g − k \|v\| v | floor = end of rally, touches counted per side |

## 4. What each new sport needs (checklist)

1. **Court model** and its line drawing for snapping and the HUD map.
2. **Ball tracker** weights. TrackNet was first built for tennis; public weights exist
   for tennis and volleyball variants; table tennis usually needs high-fps video.
3. **Physics** constants and bounce / wall events.
4. **Events and rules** + unit tests of the score state machine (like `backend/tests`).
5. **Knowledge base** `knowledge/<sport>/` (shots, positioning, coaching, FR/EN).
6. **HUD**: score panel and labels; the 3D replay needs the court and net drawing of the
   sport (frontend `lib/replay3d.ts`), the rest (players, ball, cameras) is shared.
7. **A validation video** with its score sheet (and a few landing points), plus a
   robustness bench like the badminton one (noisy copies of the ball track).
8. Frontend: flip the sport to `available` in `frontend/src/lib/sports.ts`, add its
   wizard options (formats) and translations.
9. **The time left** while it analyses (below). Not optional.

### The time left

Every analysis says how long it still takes, on its page and, where the home page shows its
progress, there too. It comes from the speed the computer really goes at, never from a fixed
figure; on a computer's first analysis it says "at least", or that it is measuring. Every sport
has it, and a new sport comes with it (`nitobad/pace.py`, `frontend/src/lib/left.ts`):

- built on the job store (`nitobad.jobs.JobStore`): give the engine its `stages` (and the
  `uneven` ones, which do not go at one speed), answer the job through `store.with_left(job)`,
  and show `timeLeft(job.left, t)`;
- built on a list of steps (volleyball, the goalkeeper): give the job a `StepPace`, each step its
  `kind` and `video_s`, and show the same;
- football works it out in the interface from the timings it keeps (`football/lib/progress.ts`).

## 5. Migration plan

| Step | Content | Risk |
|---|---|---|
| 0 — done | NitoMatch name, website with sports (badminton active, others greyed), demo, install docs, licence, CI | none |
| 1 | `sport` field in jobs (default `badminton` for old jobs), `/api/sports`, app routes `/<sport>/…` | low |
| 2 | Move code to `nitomatch/core` + `sports/badminton`, `nitobad` shim; no behaviour change. Gate: same results on the test videos (score edits, bench mean / max) | medium |
| 3 | Extract `ScoringRules` from `scoring.py`, `FlightModel` from `trajectory.py`; same gate | medium |
| 4 | First new sport (suggested: **tennis**, then **padel** which reuses its scoring and most physics) | — |
| 5 | Volleyball (6 players a side, touches, rotation), squash (shared court), table tennis (high fps) | — |

Suggested order of sports: tennis → padel → table tennis → squash → volleyball, from the
most reusable to the most different. This is open for discussion in the issues.

## 6. Football: a sport with its own engine

Five-a-side football came from another project (NitoFoot) with a finished pipeline that has
little in common with a racket sport: one to N cameras fused in one pitch, ten players who
swap places and are named once per match, no net, no HUD video. It was not rewritten onto
the `Sport` contract above, which describes racket sports; it lives next to it:

```
backend/nitomatch/
  exchange.py                   match bundles (.zip), the same for every sport
  sports/football/
    cli.py, check.py ... minimap.py   the engine: one module per step, each usable alone
    app.py                      the application the interface drives (matches, jobs, naming, results)
    api.py                      its routes, /api/football/..., mounted by the app
    exchange.py                 what goes in a football bundle
frontend/src/football/          its screens (views, components, lib), on the app's own styles
```

What every sport shares today:

- **the app**: one server (`nitobad.api:app` mounts each sport's routes), one interface with a
  sport switch, both languages;
- **the page of a match** (`frontend/src/components/match/`, `lib/review.ts`): its head, its tabs,
  the video with a list beside it, a line of that list with its pencil, the frame of an editor,
  and the bar where corrections wait until "Recompute". Each sport fills them with its own list
  (actions, rallies) and its own editor; what is corrected and how it is computed again stays in
  each engine;
- **the graphics card**: one analysis at a time whatever the sport (the badminton worker waits
  while football computes and football refuses to start during a badminton analysis); the
  device and the video encoder come from `nitobad.device` and `nitobad.encoders`;
- **the match format**: `match.json`, one envelope, sport-specific fields
  ([match-format.md](match-format.md), `schema/`);
- **the bundles**: a match prepared on one computer, analysed on another, brought back.

**A part of a sport with a journey of its own.** The goalkeeper's analysis
(`sports/football/goalkeeper`, `/api/goalkeeper/...`, `frontend/src/goalkeeper/`) is listed like a
sport in the app, but it is football: it uses football's video library, its pose and ball models
and its place in the graphics card's queue, and lives inside the football package so that no
sport imports another's code. Its sessions (one video, one goalkeeper, no pitch to calibrate)
have their own folder, `data/goalkeeper/`, and their own fields in `match.json`
([goalkeeper.md](goalkeeper.md)).

**Volleyball** (`sports/volleyball`, `/api/volleyball/...`, `frontend/src/volleyball/`) is a sport
of its own package, built the same way: an engine of modules usable alone, `analyse.py` as the
one door the application goes through, `app.py` and `api.py` around it, its bundle and its
worker job. It is the first rally sport outside `nitobad`: its court and lens model, its ball
flights and its rally logic are written for it and share nothing with badminton's yet
([volleyball.md](volleyball.md)).

What a team sport taught the proposal above: a sport may need several cameras (a list, never
"exactly two"), players that are not split by a net, identities that last a whole match, and a
match file that holds what is known before the analysis. When `nitobad` moves to
`nitomatch/core`, the device, encoder, job queue and exchange modules are the first to become
common; calibration and tracking will tell whether they can be.
