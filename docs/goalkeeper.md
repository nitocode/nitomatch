# Goalkeeper analysis: technical notes

A goalkeeper who films themselves in their goal, in training or in a match, from five-a-side and
futsal to the full-size goal: every intervention found (dive, block, high ball, catch,
distribution), how each one ended (save or goal), where the goalkeeper stood and how fast they
moved, the goal seen by zone, and what the figures say to work on. Everything is computed on your
own computer.

It is a part of football with a journey of its own: one player, one camera, no pitch to calibrate.
It lives in `backend/nitomatch/sports/football/goalkeeper` and shares football's video library,
graphics card queue and pose and ball models. What a goalkeeper coach looks at, and the sources of
the thresholds, are in [`knowledge/goalkeeper/`](../knowledge/goalkeeper/README.md).

## The journey of a session

In the app, under **Goalkeeper** (`/goalkeeper`):

1. **New session**: one video, the goal (full-size, eight-a-side, five-a-side, futsal, or its own
   width and height), the goalkeeper's first name and height. The height is the scale of every
   length measured on the body: give the real one.
2. **Analysis**: the computer reads the video once (see "The steps"). It can be closed meanwhile.
3. **Video**: every action is listed beside the video, the goalkeeper's skeleton and the ball
   drawn over it. One click or one key says how an action ended when the ball was not seen to the
   end (`1` save, `2` goal, `3` off target), corrects its kind, side or height, the moment the
   ball was struck, or sets it aside. An action the analysis missed is added where the video is
   paused; when another person was followed, a click on the goalkeeper puts it right. The
   skeleton can be hidden (**Skeleton**, remembered by the browser). **3D** replays the action
   selected in 3D, once the goal of its view is marked: the goalkeeper and the ball placed in
   front of the goal, seen from the camera, behind the goal, the shooter's eye, the side or above,
   with the shooting angle; frame by frame, as a capture, a drawing over the frozen picture, or a
   video (`GET /api/goalkeeper/sessions/<session>/replay?t0&t1`, `replay.py`).
4. **Goal** (optional): on a picture of each camera placement, click the feet and the top of the
   posts, and points along the bar and posts. Lengths then become metres in front of the real
   goal, and the position at the strike is measured: distance off the line, distance from the
   bisector of the shot's angle, the part of the goal the hand covered.
5. **Results**: save rate, saves by side, height and zone of the goal, dives left and right, set
   position at the strike, reaction, recovery, the positions seen from above, distribution, and
   the advice. `match.json` is exported from there.

Corrections, the marked goal and the goalkeeper's height never start the analysis again: the
results follow in a few seconds.

## Filming

- **Behind the goal, in its axis or near a post**, on a tripod at head height two to four metres
  behind the net, is what measures the most: the feet are seen on the ground, the whole goal mouth
  is in the picture, and a ball that crosses the line comes towards the camera.
- **In the net** (an action camera hung under the bar or laid on the ground) works too. Laid on the
  ground, the camera cannot see where the feet touch it: the position is then read from the
  goalkeeper's apparent size, within about half a metre (`position.source` is `size`).
- **In front of the goal**, from the pitch, is read as well (say so when marking the goal): the
  ball entering the goal is then hidden by the goalkeeper more often.
- Keep the **two posts and the bar** in the picture when you can, and do not move the camera
  during a sequence. 1080p at 30 frames a second is enough; 60 helps the fast dives.
- An **edited video** (highlights, several camera placements, replays) is cut back into its
  sequences; a move shown a second time in slow motion is recognised as a replay and counted
  once. A session filmed in one go needs none of this.

## The steps

```
video ─► scan     cuts, sequences, views (camera placements)             scan.json
      ─► detect   pose of everyone, ball, shirt colours, camera jolts    detections.npz   (GPU, once)
      ─► results  the goalkeeper followed ─► body ─► moves ─► ball ─► actions
                  ─► replays ─► corrections ─► stats ─► advice           match.json, tracks.npz (seconds)
```

| Module | What it does |
|---|---|
| `scan.py` | Small grey pictures of the video, 12.5 a second: a cut is a picture that differs from the previous one far more than its neighbours do (fades too). Sequences that show the same still background are one **view** |
| `detect.py` | The pose model on every frame (every other frame above 40 fps), the ball model, the colour of each shirt, how much the picture shook (a ball in the net shakes a camera fixed to it) and how much each part of it changed once that jolt is taken out (16 x 9 squares: the net moving where the ball hit it) |
| `keeper.py` | Who the goalkeeper is: the path of boxes that stays the largest and the most present through the sequence, in a shirt of its own colour; a click of the owner pins it. Then the body: its centre, the pixels a metre takes where it stands (from the trunk, thighs and shanks seen full length), its speed, how upright it is |
| `moves.py` | Standing, going down, on the ground, up again: a move starts when the body leaves its standing height or speeds up, and ends when it lands. Sideways by half a metre or the trunk across: a dive; on the spot or forward: a block; rising with a hand above the head: a jump |
| `ballpath.py` | The ball through the sequence (boxes on heads and far from any path are dropped), its distance to the goalkeeper's hands and body, whether it stays there (held), goes behind them or back out |
| `actions.py` | Each move with what the ball did: the strike (seen on the ball, else estimated 0.25 s before the first move), the set position before it, the outcome, the measures. Catches taken standing and releases after a hold are actions too |
| `net.py` | Whether the net moved around a ball gone behind the goalkeeper, against the rest of the picture and against the moment before the strike |
| `camera.py`, `measure.py` | The camera fitted on the clicks of a marked goal (place, direction, focal length, lens bend), then the goalkeeper and the ball in metres in front of that goal |
| `stats.py`, `advice.py` | The session's figures, and the rules of `knowledge/goalkeeper/coaching.yaml` applied to them |
| `analyse.py`, `app.py`, `api.py`, `cli.py` | The document, the sessions and their jobs, the routes (`/api/goalkeeper/...`), the command line |

### How an action ends

The outcome is only told when the video shows it:

- **save, caught**: the ball stays at the goalkeeper's hands or body after the move;
- **save, parried**: it was touched and goes back out on the pitch;
- **goal**: seen from behind the goal, it goes on behind the goalkeeper **and** is shown in the goal:
  on a marked goal, its size places it between the posts, under the bar and past the line; else
  the net moves where it went (on the frames after it, the squares around the ball change at
  least 2.5 times as much as the picture's median square, and 3 times as much as before the
  strike). A ball parried past the post goes behind the goalkeeper too, nearer the camera: it is
  not a goal;
- **save, parried** or **off target** as well when a marked goal shows the ball behind the
  goalkeeper wide of a post or over the bar (parried when they touched it);
- **unknown** otherwise (the ball hidden by the body, out of the picture, too small or too fast; or
  behind the goalkeeper with nothing to show it went in: a note on the action says so).
  The interface asks, one key per action. Unknown outcomes are left out of the save rate rather
  than guessed.

### What a marked goal adds

Without it, lengths are read at the scale of the goalkeeper's own body, and a dive towards the
camera looks longer than the same one away from it: the reach of the two sides is only compared
on a marked goal. With it:

- the body and hands of a move are placed in the upright plane across the pitch at the
  goalkeeper's distance: metres along the goal line, the height of the hand, the zone of the goal;
- the goalkeeper's feet are placed on the ground while they stand, when the camera sees the ground
  at more than a few degrees (`definitions.ground_trust`); else their distance comes from their
  apparent size;
- the ball is placed when it is struck (on the ground, else by its apparent width, or by a click
  of the owner on the video): hence the shot's distance, the angle the goal fills from there, its
  bisector, and the width of goal left open on each side of the goalkeeper.

The posts and the bar are one flat thing: how far behind them the camera is trades against its
focal length. What is near the goal plane is placed well either way; for the distance off the
line, also click the penalty spot or the corners of the goal area when they are in the picture.

## Data

```
data/goalkeeper/sessions/<session>/
  session.json     what the owner said: name, date, goalkeeper, goal, video, marked views, pins, corrections
  scan.json        the sequences and the views
  detections.npz   what the detector saw (the costly part)
  tracks.npz       the goalkeeper and the ball frame by frame, for the interface to draw
  match.json       the results: see docs/match-format.md
  views/<n>.jpg    the picture each view's goal is marked on
```

The videos are football's (`data/football/videos`, and the folders of `NITOMATCH_VIDEOS`).

**From one computer to another.** `GET /api/goalkeeper/sessions/<session>/bundle` gives an
analysed session as one file (a bundle of kind `analysis`, as football's: everything above but
`tracks.npz`, which is computed again, and never the video). `POST /api/goalkeeper/import/local`
with `{"bundle", "video", "name", "replace"}` makes a session of a bundle that is on the
computer: its video is the one named, or is looked for by its name in the video folders. This
is how a session analysed by a worker ([worker.md](worker.md)) is looked at, corrected and
computed again on a server without a graphics card. The app has no screen for it yet.

## Command line

```bash
cd backend
python -m nitomatch.sports.football.goalkeeper analyse video.mp4 -o run --format futsal --height 1.84
python -m nitomatch.sports.football.goalkeeper results run --session session.json   # again, with corrections
python -m nitomatch.sports.football.goalkeeper fit run --clicks clicks.json --format futsal
```

`analyse` is `scan`, `detect` and `results` in a row, each of which exists on its own. `--session` is
a file like the app's `session.json` (goal, goalkeeper, marked views, pins, corrections).

## What quality to expect

The analysis was run on two public videos, on an RTX 4060 laptop: a futsal highlights montage
(5 minutes, 61 camera placements, slow-motion replays) and a match on a full-size goal filmed
from the net at ground level (11 minutes, cut with other shots). Neither has a typed truth yet:
what follows is what was observed while reviewing them, not a measured accuracy.

- **Speed**: about 16 frames a second for the detection (a ten-minute video in ten minutes);
  the results in two to three seconds afterwards.
- **Actions found**: 64 shots faced and 9 replays on the first video, 34 shots and 8
  distributions on the second. Expect some to set aside (a player filmed close to the lens, a
  goalkeeper lying down between two exercises) and, on views from the side, another person
  followed until a click names the goalkeeper.
- **Outcomes**: told for 30 % of the shots of the first video and 44 % of the second; the
  others take one key each. The analysis prefers asking to guessing.
- **Times** (first move to landing, landing to standing) are right to a frame or two on the
  synthetic goalkeeper of the tests. The **reaction** needs the ball seen at the strike: it is
  given on few shots, and with their count.
- **Lengths** at body scale depend on the height given and stretch towards the camera; a reach
  over 3.8 m is dropped as a mismeasure. On a marked goal they are metres, as good as the
  marking. The position by apparent size showed a goalkeeper up to 0.8 m behind their line
  on the second video (clamped to the line): take it as an indication.

## Known limits

- One goalkeeper per session; the person followed is the largest and most present one, which a
  coach standing nearer the camera can be: one click puts it right. The path never jumps: from
  one frame to the next it moves at most six body sizes a second, and after a gap it starts
  again near where it was; someone in another shirt is never followed.
- The 3D replay places each point of the body on the upright plane through the feet that faces
  the camera: right seen from the camera, approximate seen from the side. The ball is placed by
  its apparent width, when it is seen wide enough.
- A ball that goes in while hidden by the goalkeeper is "unknown", not a goal.
- Distribution is read when the ball is held then released in the picture: throws and kicks,
  how long the ball was held, to which side. Where the ball goes, and who was free, is not seen
  from behind the goal: the pitch would have to be filmed too.
- The position by apparent size depends on the height given for the goalkeeper.
- Camera placements are told apart by their still background: a camera moved a little between
  two halves is a new view, to be marked again.
