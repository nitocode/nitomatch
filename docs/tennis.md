# Tennis analysis: technical notes

A tennis match filmed with one camera behind a baseline (fixed, or turning a little): the players and the ball followed, every point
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
   kept out). Choose the part of the video to analyse, the players' names (their racket hands are read from the
   video, or given), the level the advice compares with, the match format (the FFT's formats 1 to 7) and the score when the video starts. Who plays from
   the camera's end and who serves first can be left to the analysis: the score decoding tries both.
3. **Analysis.** About two to four minutes per minute of 1080p video on a laptop graphics card (RTX 4060). Then
   the tabs: **Points** (the video and every point, with the score before it, the server, the winner and how,
   its shots; a click says who really won it or that it was not a point, and the score that follows is
   computed again in about a second), **Statistics**, **Advice**, **Shots** (where each player's shots bounced,
   by kind; their direction and depth; the racket hand read, which can be corrected), **3D replay** (a point rebuilt in 3D, to turn around), **Diagram** (a point replayed from above and from the side) and
   **Video and export** (the HUD's look, drawing the video again, the video and match.json).

## The steps

| Step | Code | What it does |
|---|---|---|
| Steadying | `steady.py` | The court's corners are clicked on one picture, the reference. A camera that turns (television, a phone nudged on its stand) is measured on every frame by following the still scenery, and the frame is redrawn in the reference; a replay or a close-up is recognised and nothing is looked for in it. A camera that never moves costs nothing. The video drawn goes the other way, so the marks stay on the court. |
| Detection | `detect.py` | Every frame: the people (the shared pose detector, YOLO or RF-DETR as installed), with zoomed tiles that follow everyone who may be the far player (40–60 px tall on an amateur video: a full-frame pass almost never finds them), and the ball's heat maps (WASB, three frames at a time, on the court's window of the picture). Cached in `people.pkl`, `ball.npz` and `steady.npz`. |
| Players | `players.py` | One player per end (two in doubles): people are followed over short stretches, then the best chain of stretches is chosen over the whole video (where the player stands, how they move), so that a ball boy or the next court's player does not take the place. Their feet in court metres. |
| Who is where | `who.py` | The outfits seen at each end, point after point, fall in two groups when the players changed ends; the score decoder uses it. Nothing is said when the colours do not tell. |
| Camera | `camera.py`, `calibrate.py` | The camera's focal length and position from the court and the net's tape, so that a point of the picture at a known height can be placed in 3D. |
| Ball | `ball.py` | Candidates still for seconds, or coming back around one spot for 20 s (balls lying about, a leaf, a mark of the court), are dropped; several tracks are linked through the rest with a reach that depends on the depth, and cut where they jump to another ball. |
| Hits and bounces | `reading.py`, `sound.py` | Every sharp turn of a track may be a hit (within a player's 3D reach), a bounce or the net. The best chain of events over the video is searched (dynamic programming): the flight between two events must be one a ball can do and pass where the ball was seen, the hits alternate, a rally starts better with a serve. The **sound** of the strings then times the contacts to about 20 ms: how late the sound is differs from one video to the next and drifts, so it is measured from the hits read in the picture: the one delay under which they meet the most sudden sounds, which must stand out clearly from every other. Half the hits may be read wrong and it is still found; with music or a commentary that covers the strings, nothing stands out and the sound is left aside. |
| Last shots | `swing.py`, `touch.py` | Most points end on a ball played and missed, and that last shot is the one the ball's path tells least: next to a far player, a racket's contact looks like a bounce behind the baseline. So after the last shot the path shows, three other signs are followed, the two ends in turn: the hands of a player who hits are three times as fast as usual (learnt from the surest shots of the video), the strings are heard, the ball is next to the body. Whoever touched the ball last and is not seen putting it back in play most often lost the point. What the players do next is weighed with it: nobody runs after a ball that is out, and a shot from the net is often the last. A ball read "in the net" from behind the court counts for little: a low ball beyond it looks the same. |
| Balls in the net | `stopped.py` | A ball the net stops falls at its foot, on the side it came from, bounces low and stays there a second or more, which no ball in play does (a drop shot rises higher, or is on the other side). The shot before it was the last, whatever the players do next: arms up in joy look like a swing. When that ball cannot come from the last shot read (it is there too late, or on the other player's side), the shot just before it is looked for among the unsure ones. |
| Cuts | `players.py` (`cuts`) | Many match videos are cut between the points: the players of both ends jump at the same moment. No rally goes on over a cut. |
| Points | `events.py`, `flight.py` | Each shot's flight fitted in 3D (gravity, drag, spin, the bounce; a Levenberg–Marquardt fit on all the flights at once): where it bounced, in or out, over the net or not. A fault on a first serve followed by a second serve makes one point. |
| Score | `scoring.py` | The rules of tennis, and a beam search that reads the most likely sequence of winners from the clues of each point (which end won it, which end served and from which court), the owner's corrections kept; points the video missed can be put back. On the 118 points of a test match whose score is known, the rules give the right server on every point. |
| Racket hand | `racket.py`, `shots.py` | The racket is looked for on zooms of the hitter around each contact (YOLO or RF-DETR, as installed): which hand holds it. All of a player's shots vote (the hand on the racket, the arm up on a serve, the side of the two-handed shots), and the hand can be given or corrected by the owner. |
| Shots | `shots.py` | Serve, return, forehand or backhand (the side of the body the ball is met on, from the racket, then the wrists, then the ball, against the racket hand; the player's own right and left, whether they face the camera or not), volley (met before the bounce), smash, lob (the flight climbs above 4.5 m), drop shot (slow, landing close to the net); direction and depth of the bounce. A side that cannot be told is called a groundstroke, not guessed. |
| Statistics, advice | `stats.py`, `advice.py` | Serve, return, winners and errors, speeds, depth, direction, height over the net, position, distance run; each figure against the level's (`coaching.yaml`), when enough was measured. |
| Video | `hud.py` | The scoreboard, the ball's trail, the bounces (green in, red out), the shot's name and speed over the hitter. |

## The 3D replay

`replay.py` gives the 3D scene of a point (`GET /api/tennis/jobs/{id}/replay/{point}`) from `match.json` and
`tracks.npz`, when it is asked for: nothing is added to the analysis, and a match analysed before has its replay too.
The viewer is the one of badminton (`frontend/src/lib/replay3d.ts`), with its court (`lib/tennisCourt.ts`) and its
racket (`lib/racketPlayer.ts`).

| | Where it comes from |
|---|---|
| Where the players stand, their gestures | measured in the picture; true as seen from the camera, their depth is estimated |
| The ball, from a racket to its bounce | the flight fitted in 3D, where it is reliable |
| The ball, from its bounce to the next racket, or without a reliable flight | an arc gravity allows between the two, in the time measured |
| How the racket and the head turn, the second hand on the racket | made likely, from the forearm, the ball and the kind of shot |
| The arm of a serve or a smash that the blur hides (often, at the far end) | stretched to the contact, which is known |
| The toss before a serve, the ball after the last bounce | made up |

Where a shot was missed, no ball is drawn. A player not seen for a second or more is not drawn either. A camera that
turns during the point does not turn the **Video** view: it stays the reference picture's.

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

Checked by eye against two videos (2026-12-22):

**An amateur singles match**, three minutes, 21 points whose score is known; the 30 shots of the first 82 seconds
were read one by one:

| | YOLO | RF-DETR |
|---|---|---|
| Points found (and others whose result is not known) | 21 of 21 (1) | 20 of 21 (2) |
| End that served | 21 of 21 | 20 of 20 |
| Shots found (and shots that are not, most of them after a rally's last ball) | 29 of 30 (7) | 29 of 30 (8) |
| Time of the contact | median 0.02 s off; 3 more than 0.1 s off | median 0.03 s off; 2 more than 0.1 s off |
| Serves named | 10 of 10 | 10 of 10 |
| Forehand or backhand, none inverted: the others are said unclear | 16 of 19 | 16 of 19 |
| Racket hands | both right | both right |
| Who won the point, read from the rally's end | 18 of 21 | 18 of 20 |
| Who won the point, once the score is decoded | 19 of 21 | 20 of 20 |

Eight more shots of these 82 seconds, after the ball's path was lost, are found now and were checked by eye; so were
the 25 shots added that way over the three minutes: 22 are real.

**Who won the point, on more of both amateur matches.** Their films show the scoreboard, which gives the winner of
every point. The engine does not read it; it only served to check, with YOLO:

| | Points found | Winner right, before | Winner right, now |
|---|---|---|---|
| First match, the 3 minutes above, used to set the engine | 21 of 21 | 13 of 20 | 19 of 21 |
| First match, 3 minutes looked at along the way | 15 of 16 | 6 of 12 | 10 of 15 |
| First match, 3 minutes never looked at before | 19 of 19 | 7 of 17 | 15 of 19 |
| Second match, 2 minutes, a few points looked at | 6 of 10 | 3 of 5 | 6 of 6 |
| Second match, 3 minutes never looked at before | 10 of 11 | 5 of 10 | 6 of 10 |

With RF-DETR, that last stretch gives 7 of 10, against 7 of 11 before: no gain there. The serving end is right on every
point where a serve is read. "Before" and "now" start from the same score.
On the second match the camera is so close that the near player is often out of the picture.

**A broadcast rally** (Djokovic near the camera, right-handed, Nadal, left-handed): the whole exchange,
73 seconds and 55 shots, is read as one rally with its serve, and both hands are right. Its very last shot, Nadal's backhand into
the net, was missed at first, so its winner was wrong; the ball that stays at the foot of the net tells it now. On the
amateur stretches above, every ball seen to stay there gives the right winner too.

Read again with RF-DETR, the broadcast rally gives the same two hands, the same winner and most of its shots the same
(48 of the first 54). Two shots of the far player are timed 0.4 s later, one of them called a forehand instead of a
backhand; four others are told by one family and left unclear by the other.

On a third video, cut and edited, both racket hands are right and so are the strokes looked at; the light
changes the colours of the outfits too much there, so the change of ends is not read.

What is still weak:

- **who won the point**: three to four in five are right. A shot that is missed after the last one read, or a winner
  nobody runs for, turns it round. The doubtful ones are marked in the **Points** tab, where the owner gives the
  winner with one click and everything else follows;
- both amateur films are cut between the points: a film left running between them was not checked;
- a ball that disappears next to a player counts as hit. Looking for the ball on its way back after a touch finds a few
  more last shots, but as many false ones (71 winners right instead of 76 over the stretches above): left out, except
  for a ball seen to end in the net;
- doubles: accepted, not tuned, and the racket hands are not read;
- the figures come from two matches: another camera height or court may do better or worse.

## Files of a job

In `data/tennis/<job>/`: `job.json`, the video (`input.*`), `trim_*.mp4` (the part analysed), `people.pkl`,
`ball.npz` and `steady.npz` (detections, the camera's movement), `tracks.npz` (players and ball per sample),
`events.pkl` (the points read, so that a correction takes a second or two), `match.json`, `output.mp4`.

## API

Under `/api/tennis`: `GET/POST jobs`, `GET/DELETE jobs/<id>`, `thumbnail`, `frame?t=`, `POST court/snap`,
`POST start` (the settings; `corners_t`: the time of the picture the corners were placed on, `hands`: only the
players whose hand is given), `POST correct` (`point_overrides`, `names`, `score_start`, `format`,
`near_at_start`, `level`, `hands`, `hud`), `POST render`, `POST cancel`, `video`, `source`, `analysed`, `match.json`,
`tracks?t0=&t1=`, `POST hud/preview?t=`, `bundle` (the analysis without its videos, to open elsewhere).

`POST import/local` (`{"bundle", "video", "name", "replace"}`) makes a job of a bundle, its video read where it
is, in the data folder or a folder given with `NITOMATCH_VIDEOS`; `name` is the job's id, 8 to 64 hexadecimal
digits. It is then corrected without a graphics card, nor the video. Run as a service, the app also puts on the
painted lines the corners of a video lent by a link: `POST court/snap/lent` (`{"url", "t", "corners"}`).

A server can hand tennis matches to the GPU worker ([worker.md](worker.md), "Tennis").
