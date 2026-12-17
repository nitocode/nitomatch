# Tennis analysis: technical notes

A tennis match filmed with one fixed camera behind a baseline: the players and the ball followed, every point
found with its serve, its shots and how it ended, the score kept by the rules (games, deuce or the deciding point,
sets, tie-breaks, match tie-breaks, changes of ends), each shot named with its speed, where it bounced and how high
it passed the net, the statistics of both players, what to work on, a plan of each point, and a video with the
score and the shots drawn over it. Singles; doubles is accepted but not tuned yet. Everything runs on your own
computer.

It lives in `backend/nitomatch/sports/tennis` and imports no other sport's code (it uses NitoMatch's shared core:
the pose detector, the tracker's helpers, the video reader and writer, the job queue of `nitobad/jobs.py`). The
coaching benchmarks and texts are in [`knowledge/tennis/coaching.yaml`](../knowledge/tennis/coaching.yaml); the
results follow [`schema/tennis.match.schema.json`](../schema/tennis.match.schema.json).

## The journey of a match

In the app, under **Tennis** (`/tennis`):

1. **Send a video.** A phone or a camera on a stand, up high behind one baseline, the whole court and the net in
   the picture, 50–60 frames a second if possible.
2. **Prepare.** On a picture of the video, click the four corners of the doubles court, the camera's end first
   (near left, near right, far right, far left), then **Snap to the lines**: the corners are moved onto the
   painted lines (each line of the court fitted on its pixels, the crossings giving the court; the net's tape is
   kept out). Choose the part of the video to analyse, the players' names and hands, the level the advice
   compares with, the match format (the FFT's formats 1 to 7) and the score when the video starts. Who plays from
   the camera's end and who serves first can be left to the analysis: the score decoding tries both.
3. **Analysis.** About two to four minutes per minute of 1080p video on a laptop graphics card (RTX 4060). Then
   the tabs: **Points** (the video and every point, with the score before it, the server, the winner and how,
   its shots; a click says who really won it or that it was not a point, and the score that follows is
   computed again in about a second), **Statistics**, **Advice**, **Shots** (where each player's shots bounced,
   by kind; their direction and depth), **Diagram** (a point replayed from above and from the side) and
   **Video and export** (the HUD's look, drawing the video again, the video and match.json).

## The steps

| Step | Code | What it does |
|---|---|---|
| Detection | `detect.py` | Every frame: the people (the shared pose detector, YOLO or RF-DETR as installed), with zoomed tiles that follow the far player (who is 40–60 px tall on an amateur video: a full-frame pass finds them on 0.5 % of the frames, the tiles on about 80 %), and the ball's heat maps (WASB, three frames at a time, on the court's window of the picture). Cached in `people.pkl` and `ball.npz`. |
| Players | `players.py` | One player per end (two in doubles), picked on the court and followed; their feet in court metres. |
| Camera | `camera.py`, `calibrate.py` | The camera's focal length and position from the court and the net's tape, so that a point of the picture at a known height can be placed in 3D. |
| Ball | `ball.py`, `events.follow_ball` | Candidates still for seconds are dropped (balls lying about, a yellow sculpture); several tracks are linked through the rest with a reach that depends on the depth; pieces of tracks are chosen by how much ball they see inside the court's volume and how many hits they explain (the neighbouring court's ball is thrown away). |
| Hits and points | `events.py` | A hit is a sharp turn of the ball within a player's 3D reach; hits alternate between the ends; the first one, from behind a baseline, is a serve. Each shot's flight is fitted in 3D (`flight.py`: gravity, air drag, the bounce, a Levenberg–Marquardt fit on all the flights at once) to tell where it bounced, in or out, and over the net or not. A fault on a first serve followed by a second serve makes one point. |
| Score | `scoring.py` | The rules of tennis, and a beam search that reads the most likely sequence of winners from the clues of each point (which end won it, which end served and from which court), the owner's corrections kept; points the video missed can be put back. On the 118 points of a test match whose score is known, the rules give the right server on every point. |
| Shots | `shots.py` | Serve, return, forehand or backhand (the side of the body against the racket hand, a two-handed backhand from the wrists), volley (met before the bounce), smash, lob (the flight climbs above 4.5 m), drop shot (slow, landing close to the net); direction and depth of the bounce. |
| Statistics, advice | `stats.py`, `advice.py` | Serve, return, winners and errors, speeds, depth, direction, height over the net, position, distance run; each figure against the level's (`coaching.yaml`), when enough was measured. |
| Video | `hud.py` | The scoreboard, the ball's trail, the bounces (green in, red out), the shot's name and speed over the hitter. |

## Why WASB for the ball

Three detectors were compared on three videos (a broadcast-like clip, two amateur matches filmed from behind a
baseline, 2026-12-16):

| | WASB-SBDT (HRNet, tennis weights) | RF-DETR Large | YOLO26 Large | TOTNet |
|---|---|---|---|---|
| Ball found, broadcast-like clip | 83 % of frames | 85 % | 53 % | – |
| Ball found on the rallies, amateur video, after removing still balls and linking | 81 % | 83 % | 73 % | – |
| Speed (frames per second, RTX 4060) | 19–59 | 6–16 | 10–14 | 2.3 |
| What goes wrong | some junk on the fences | takes the centre mark, racket heads and balls lying at the net for the ball | misses the far ball | too slow |

WASB is a TrackNet-style network (it sees three frames, so motion helps it) taught on tennis; it is as good as the
best general detector, three times faster, and makes the kind of mistakes the tracking removes. YOLO or RF-DETR
stay in charge of the players and their poses (`NITOMATCH_DETECTOR`). TOTNet, which handles occlusions better on
paper, runs at 2 fps and was left out.

## What is measured and how well

On a three-minute stretch of an amateur singles match (21 points, the score known), with the current version:

- the far player is seen on about half of the frames, the near one on two thirds; the ball on 81 % of the
  rally frames;
- 15 to 18 of the 21 points are found; the end that served is right on about half of them;
- **who won the point is rarely read from the video yet**: the ball near the camera is fast and small for the
  detector, so the last shots are often missed and the score decoding has little to hold on to. The owner gives
  the winners in the **Points** tab (one click each) and everything else follows.

Next: the last shot of a point (the bounce out, the ball into the net), the near ball, doubles, and a typed
score sequence as in badminton.

## Files of a job

In `data/tennis/<job>/`: `job.json`, the video (`input.*`), `trim_*.mp4` (the part analysed), `people.pkl` and
`ball.npz` (detections), `tracks.npz` (players and ball per sample), `events.pkl` (the points read, so that a
correction takes a second), `match.json`, `output.mp4`.

## API

Under `/api/tennis`: `GET/POST jobs`, `GET/DELETE jobs/<id>`, `thumbnail`, `frame?t=`, `POST court/snap`,
`POST start` (the settings), `POST correct` (`point_overrides`, `names`, `score_start`, `format`, `near_at_start`,
`level`, `hands`, `hud`), `POST render`, `POST cancel`, `video`, `source`, `analysed`, `match.json`,
`tracks?t0=&t1=`, `POST hud/preview?t=`.
