# Football engine: technical notes

Five-a-side football from one or more fixed cameras: who ran how far and how fast, who passed,
shot, scored and saved, the match seen from above, and a report to share. Everything is computed
on your own computer.

The engine was born as **NitoFoot** and joined NitoMatch as its second sport. It lives in
`backend/nitomatch/sports/football` and keeps a pipeline of its own: several cameras fused in one
pitch, players named once per match, no HUD video. What it shares with badminton today is the app
(one server, one interface, one graphics card at a time), the compute device and video encoder
(`nitobad.device`, `nitobad.encoders`), the public match format and the bundles that carry a match
between computers. See [architecture.md](architecture.md).

## The journey of a match

In the app, under **Football** (`/football`):

1. **New match**: the videos (one per camera; each is checked: definition, frame rate, sound), the
   two teams (colour of the shirts or bibs, goalkeeper habit), optionally the players' first names,
   the final score and the pitch size.
2. **Calibrate** each camera once per position: link a few marks of the pitch (corners, posts, ends
   of the halfway line, centre spot) and a few points along its lines between the plan and the
   picture. A mark out of frame is placed in the margin around the picture. Pixels become metres,
   and the lens distortion is corrected.
3. **Run the analysis**. It goes step by step and is taken up where it stopped: a step is only run
   when its result is missing, or older than what it is made from.
4. **Name the players**: a first name under each player's pictures, or on the video (pause, tap a
   player, say who it is). A few **questions** follow where the analysis hesitates. Names and
   answers are landmarks: the identities are computed again with them, in seconds.
5. **Video**: the videos with the top view drawn live, and the actions beside them. Click an action
   to watch it; its pencil says what you saw there (who scored, set up, shot, passed, intercepted
   or saved, that it did not happen), and **Add** gives one the analysis missed, at the video's
   time. The changes wait in a bar until **Recompute**: the actions and the statistics are computed
   again in about five seconds, nothing else.
6. **Results** and **Export** (a report as a web page, a PDF, images, JSON or spreadsheet tables).

## Filming

- **Fixed and high.** One camera in the middle of a long side, 2.5 m high or more, seeing both
  goals, is enough. Two are better: one at each corner of the same long side (or behind each goal),
  each turned towards the other half, so that every player is seen from close by one of them.
- The whole pitch in the picture, no zoom during the match, not facing the sun or the floodlights.
- 1080p, 25 to 50 frames per second. 720p works for the players; the ball is small at the far end.
- Several cameras: a **clap** at the start syncs them to the second through their sound. Venue
  cameras without sound are synced on the clock burnt into their picture.
- The videos of the cameras of a five-a-side venue work well: the clock and the score shown are read.
- A camera clamped to a post or behind a net moves when the ball hits it. The `drift` step measures
  how it turned and the positions follow, but a camera that stays put is better.

## The steps

Each step is a command of its own, usable alone (see "Command line"), and writes its files in the
results folder of the match.

| Step | What it does | Writes |
|---|---|---|
| `check` | Is this video good enough? Definition, frame rate, compression, sound, rotation | (a report) |
| `prepare` | A lighter working copy: H.264, fixed frame rate, the chapters of an action camera joined, a part cut out | a video |
| `sync` | Lines up the cameras: their soundtracks, else the clock shown on the video | `offset_s` in the match file |
| `calibrate` | Fits the camera (position, direction, lens) from marks and lines of the pitch; estimates the pitch size when it is not given | `calib/<camera>.json` |
| `detect` | Players and ball on every frame (YOLO11), then each player followed from frame to frame (ByteTrack) | `detections.csv`, `tracks.csv` |
| `drift` | How the camera turned since the frame it was calibrated on, all along the video | `drift.json` |
| `teams` | The team of each piece of track, from the colour of the shirts as this camera sees them | `teams.csv` |
| `identify` | Joins the pieces of tracks into as many players as the match file says, with the names and answers given | `players.json` |
| `scoreboard` | The score shown on the video, found by how its digits change | `scoreboard.json` |
| `fuse` | All the cameras in one pitch: one position per player and for the ball, 10 times a second | `positions.csv`, `players.json` |
| `events` | The actions: who has the ball, passes, shots, goals and assists, interceptions, saves | `events.json` |
| `stats` | Distance, speed, sprints, time in goal, heat maps, and the public file | `match.json` |
| `minimap` | A camera's video with the top view drawn on it, to share | a video |

### The match file

`match.yaml` holds everything known before the analysis: cameras (video, time offset,
calibration), pitch size, the two teams, the players, and what the owner knows (`known`: the final
score, the moments of the goals, when play starts and ends, and after the match the corrections
made in the Video tab). The app writes it; every step reads it rather than taking options.
A commented template: `backend/nitomatch/sports/football/templates/match.yaml`
(`football match --new <folder>/match.yaml`).

### How the actions are found

Rules on the trajectories on the pitch plan: no image, fast, explainable, testable. The thresholds
are in `match.json` (`definitions.events`).

- The player closest to the ball, within `possession_m` for at least `touch_min_s`, **has it**.
  Between two players who have it, the ball was passed, intercepted or shot. A ball higher than
  `ball_high_m` belongs to nobody.
- A **shot** leaves at `shot_min_kmh` or more towards the goal, from `shot_max_m` at most, and comes
  within `shot_end_m` of the goal line. It is **on target** when its line crosses the goal line
  between the posts, and always when it is a goal. With several cameras, on target means it goes in
  or the goalkeeper stops it.
- **Goals** come from the surest source there is (`match.goals_from`): the moments given in the
  match file; the score shown on the video; the **kick-offs** (the ball still at the centre spot,
  each team in its half: the team that does not kick off just scored); the ball seen lying in a goal;
  failing all that, the ball going into a goal followed by what looks like a goal, to be checked.
  When the final score is given, each team has exactly that number of goals.
- **Play stopped**: when the ball is still and the players slow down, nothing is counted, nor
  between a goal and its kick-off.
- What the owner corrects after watching an action (`known.corrections`) comes before all of it,
  and is marked `reviewed` in the file. A correction is a time of the video and what happened then:
  a goal, a shot, a pass, an interception or a save and who made it, or `none` and the kind of
  action that did not happen; `new: true` adds an action where the analysis found none. The
  `events` step keeps a mark of the corrections it was computed with (`check.known` in
  `events.json`): a correction made since makes that step stale, and only `events` and `stats` run
  again. The app tells what became of each correction (taken into account, to compute, or not
  applied and why).

### Identities

A track breaks whenever players cross or hide each other: on a five-minute clip, about a hundred
pieces per camera for ten players. `identify` joins them back team by team into the number of
players the match file gives, from what each player looks like (shirt, shorts, shoes, height),
where they can and cannot be at the same time, and how fast someone can run from one place to
another. A name given to a piece keeps that piece with that player, and keeps everyone else away
from it. The analysis never looks for more players than announced: that is what avoids doubles.

## Data

Everything is under `data/football` (`NITOMATCH_DATA_DIR` moves `data`):

```
matches/<match>/match.yaml     the match file
matches/<match>/calib/         calibrations and the clicks they were made from
runs/<match>/                  what the analysis wrote: one folder per camera, then the fused results
videos/                        videos sent from the browser
clips/<match>/                 videos cut in the app
export-templates.json          your report templates
```

Videos of another disk are used where they are, never copied: give their folders in
`NITOMATCH_VIDEOS` (several folders: separated like `PATH` entries). The results of a match made
from such videos go next to them (`<folder>/nitomatch/football/<match>/`).

### From one computer to another

A match travels as one `.zip` (the **Export** tab, "Take this match to another computer"), never
with its videos:

- **the preparation**: videos chosen, calibrations, teams, what is known. Prepare on one computer,
  analyse on a faster one;
- **the results**: what the analysis found, a few megabytes, to look at it and export it elsewhere;
- **the whole analysis**: everything it wrote, to keep working on it (naming, questions, computing
  again) without analysing again.

On the other computer: **Import a match** on the football home page. The videos are found by their
name in the folders NitoMatch sees; a camera whose video is missing keeps its results and can be
pointed at its video later (Analysis tab). A match that is already there is replaced (the one there
is put aside in `data/football/replaced`, not deleted) or imported as a copy. Files keep their
dates and a video copied over is recognised by its size, so nothing is analysed again.

## Command line

```powershell
.\football.ps1 doctor                          # Windows: what this computer can do
```

```bash
./football.sh doctor                           # Linux, macOS
```

`football <step> -h` lists the options of a step; `football -h` shows a first test on a clip. Besides
the steps of the table above:

| Command | Use |
|---|---|
| `football doctor` | ffmpeg, PyTorch, the graphics card and the detection settings chosen for it |
| `football match <match.yaml>` | check a match file (`--new`: write the commented template) |
| `football export <match> --kind setup\|results\|analysis` | the match as a bundle |
| `football import <bundle.zip>` | a bundle brought from another computer (`--replace`, `--copy`) |
| `football adopt <NitoFoot folder> <match>` | a match of a NitoFoot project folder brought into NitoMatch (`--link`: leave its results where they are) |

## What quality to expect

- **Distances and speeds** depend on the calibration: with a measured pitch they are within a few
  percent; with an estimated size (`size_estimated`), within about 5 %.
- **The ball** is seen about half of the frames by one camera, almost all the time by two at
  opposite ends. Passes and possession are estimates.
- **Goals**: sure when the score is shown on the video or given by the owner; found from the
  kick-offs otherwise. Shots on target and saves are far better with two cameras.
- **Identities** need the first names given once per match, and a few answers.

## Known limits

- Two teams, one pitch, fixed cameras. No referee tracking, no offside (five-a-side has none).
- A goalkeeper's save right on the line is hard to tell from a goal without a kick-off after it.
- A camera that is moved during the match (not only shaken) needs a new calibration.
- No HUD video and no 3D replay for football yet: the top view over the video stands for them.
