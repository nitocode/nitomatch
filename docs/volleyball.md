# Volleyball analysis: technical notes

A volleyball match filmed with one camera, a club's phone on a tripod or a broadcast: every rally
found with its touches (serve, reception, set, attack, block, dig), who won it and why, the score,
the statistics of a match sheet for both teams and each player, what the figures say to work on,
the moments worth showing again, each rally replayed in 3D, and a video with all of it drawn over
the picture. Indoor six-a-side and beach. Everything is computed on your own computer.

It lives in `backend/nitomatch/sports/volleyball` and imports no other sport's code. What a
volleyball coach looks at, the definitions of the statistics and the sources of the benchmarks are
in [`knowledge/volleyball/`](../knowledge/volleyball/README.md).

The work started in nitocode/nitomatch#13: the court and the lens (`court.py`, `lens.py`) and the
tests of the calibration are bokc's.

## Two versions: vA and vB

The app shows volleyball as two sports with the same screens, so both can be used and compared:

| | **Volleyball vB** (`/volleyball`, the default) | **Volleyball vA** (`/volleyball-va`) |
|---|---|---|
| Players | `players.py`: tracks joined by shirt colour and number, optional **Players** step | bokc's shared tracker (`nitobad/tracker.py`, #16 #29 #31 #39): one fixed place per player, 6 a side indoors, 2 on the beach |
| Ball | `ball.py`, NitoMatch's model | bokc's TrackNetV3 taught on beach volleyball (#40), indoors taught further on 12 indoor venues once downloaded, heatmap threshold 0.3 |
| Shirt numbers | read (`numbers.py`) | none |
| Everything else | court and lens, camera moves, rallies, touches, score, statistics, advice, highlights, HUD, 3D: the same code | |

A match keeps the version it was created with (`"engine": "va"` or `"vb"` in its `info.json`, none
meaning vB). vA reads the video once more for its ball and its players' colours (`bokc.npz`, the
`bokc` step of the CLI) and needs `python scripts/download_models.py --beach-volleyball` once, and
`--indoor-volleyball` for its indoor ball. Its code is `bokc.py`. The worker, and so the hosted
service, analyses vB.

Measured on the five test clips (2026-12-14, the same marked courts): vB's ball is seen on 44–62 %
of the indoor frames, vA's on 10–35 % (its model was taught on sand), so vA finds fewer rallies
indoors; on the beach both see about a fifth of the frames. vA's places never jump but, checked
against the shirt numbers read, hold the wrong person more often indoors and less often on the
beach.

The indoor ball weights were measured on 89 ten-second stretches of 12 indoor venues labelled by hand
(about 2,050 moving balls), each venue scored by a model taught without it: within 20 px, precision /
share of the balls found, vB's ball 0.70 / 0.37, the beach weights 0.82 / 0.49, the indoor weights
0.84 / 0.67 (their first version, taught on those 89 stretches alone: 0.81 / 0.63; the second on 192). vB
still does better with a camera that pans (TrackNet subtracts a still background).

Those are TrackNet's own peaks. vA's ball is what the app builds from them: InpaintNet (taught on a
shuttle) fills short gaps, then the pieces too short are dropped. On an indoor court InpaintNet fills
gaps of 0.2 s at most (0.6 s on a beach court, not measured), and where TrackNet loses the ball, vB's
ball path carries a piece on when it starts within 15 px a frame of it, 8 frames away at most. On the
same balls, with the first version of the indoor weights:

| vA's ball | precision | share found |
|---|---|---|
| beach weights, gaps of 0.6 s filled | 0.68 | 0.55 |
| indoor weights, gaps of 0.6 s filled | 0.68 | 0.69 |
| indoor weights, gaps of 0.2 s filled | 0.78 | 0.66 |
| indoor weights, gaps of 0.2 s, carried on by vB | 0.79 | 0.70 |

## The journey of a match

In the app, under **Volleyball** (`/volleyball`):

1. **New match**: one video, the two teams (name and colour; team A is the one on end A at the
   start), the court (indoor or beach), the net (men 2.43 m, women 2.24 m, mixed 2.35 m or its own
   height) and the level (it sets what the advice compares the teams with).
2. **Court**: on a picture of the video, click the corners of the court and what else is seen of
   it (centre line, attack lines, the net's tape at the antennas, points along a line). Four marks
   on the floor are enough; more marks, and marks on the net, make the measures better. The fitted
   court is drawn over the picture as you click, with the error of each mark. Lines that are hard
   to see show better with **Enhanced picture**; on a floor that carries the lines of several
   sports, the net tells which ones are the court's: each antenna stands over a sideline, and the
   centre line runs under the net. A video cut between several cameras has several
   views, each marked once; a view that is not marked is not analysed.
3. **Analysis**: the computer reads the video once (see "The steps"); the court can be marked
   meanwhile. The rallies are then listed beside the video, the players and the ball drawn over
   it. A rally whose end was not seen clearly is flagged: one click says who won it, why, who
   served; a rally can be set aside, added, its start and end moved, and each touch given its
   kind and its player. The score and every statistic follow at once.
   **Players** (optional): on a picture of the match, everybody seen is framed, the players as
   the analysis found them already named (A1, B3...). Click a person to make them a player, a
   player to change their team or identity, or to say they are not one; give names and shirt
   numbers if you wish. Whoever is not picked on that picture (a referee, a coach, the public)
   is never a player while they are followed. One picture per view, ideally at a serve, when
   everybody is on the court. The results are computed again from what was detected; **Back to
   the analysis alone** forgets it. Without this step, nothing changes.
4. **Statistics**: the scoreboard, the match sheet team against team (points, serve, reception,
   attack with its efficiency, block, dig, errors, side-out and break-point), attack and setting
   by zone, rallies by length, runs, each player's line, heat maps.
5. **Coach**: the advice by theme, what goes well and what to work on.
6. **Highlights**: the longest rallies and the points that stand out, played one after the other.
7. **3D**: any rally replayed in 3D, players' postures, ball and touches, from any side, with the
   drawing tools over it.
8. **HUD**: what the videos show over the picture and how, as badminton's HUD step. Four tabs:
   **Templates** (ready-made looks: full, score only, clean, TV, coaching; and the HUDs saved by
   name, for every match: a club's colours and logo), **Style** (theme: e-sport corners, TV rounded
   panels with a band of the accent colour, minimal; a palette, the accent, panel, text and ball
   colours, the teams' colours on the video, the size from 60 to 160 % and the opacity from 20 to
   100 %), **Elements** (each layer, then its details: the score with the sets and the serving
   team; the players with their ring, name and number; the ball with its trail; the plan of the
   court with the players, the ball and the arrows of the rally; the touches with their speed; the
   titles; and the corners of the score and of the plan) and **Club** (its name, its logo, its
   corner). The language of the HUD is its own. Every change is seen on a picture of the match
   drawn by the server exactly as the video will be
   (`POST /api/volleyball/matches/{id}/render/preview`) and kept with the match (`hud.json`,
   `GET/PUT /api/volleyball/matches/{id}/hud`); a match with no HUD of its own starts from the
   last one saved on the browser. Two things in one corner are stacked.
9. **Video**: the match, its rallies only or its highlights, made with the match's HUD (a video
   asked through the API without some option takes it from `hud.json`).
10. **Export**: `match.json` ([match-format.md](match-format.md)), the videos made, and the match
   as one file to carry to another computer.

Corrections, names, the level and a court marked again never read the video again.

## Filming

- **High and behind an end line**, the whole court in the picture, is what measures the most:
  both teams are seen apart and the ball is seen crossing the net. From the side, high in a
  stand, works too. A broadcast that follows the play is read as well: the camera's turns are
  followed, and each cut to another camera starts a view of its own.
- Keep **the four corners** in the picture when you can. A corner hidden or out of the picture is
  made up for by other marks (attack lines, centre line, the net's tape).
- **Do not move a fixed camera** once the court is marked.
- 1080p at 30 pictures a second is enough; 60 helps the ball. The ball is small: a camera very
  far from the court, or a hall where the ball has the colour of the wall, loses it more often.

## The steps

```
video ─► detect   people and their postures, ball candidates, small things that
                  move, the camera's moves and cuts                      detections.npz, pictures/ (GPU, once)
      ─► build    players ─► ball ─► rallies and touches                 engine.json, engine.npz   (seconds)
      ─► rescore  corrections ─► score ─► statistics ─► advice
                  ─► highlights                                          match.json                (instant)
```

| Module | What it does |
|---|---|
| `court.py`, `lens.py`, `calibration.py` | The court's marks and lines; the camera of a picture from the marks clicked (position, lens, distortion), one per view |
| `motion.py` | Follows a camera that turns or zooms (each picture is laid on the view's reference picture), finds the cuts, and the small things that move between three pictures once the camera's own move is taken away |
| `detect.py` | Reads the video once: people and ball candidates (`yolo11m`, or RF-DETR Large with `NITOMATCH_DETECTOR=rfdetr`), their postures on zooms (`yolo11m-pose` or RF-DETR Keypoint), and `motion.py`'s results |
| `players.py` | Where everyone stands on the court plan, who is followed, who is a player and of which team, jumps |
| `ball.py` | The ball among the candidates (one path through the video), its flights fitted in 3D with gravity and the air's drag |
| `rallies.py` | Rallies from the play itself, touches and their kinds, who won and why |
| `score.py`, `stats.py`, `advice.py`, `highlights.py` | Corrections applied, the score counted, the match sheet, the advice, the moments |
| `evaluate.py` | An analysis compared with a sheet filled in by eye ([Measuring a change](#measuring-a-change)) |
| `hud.py` | The video with the analysis drawn over it |
| `analyse.py` | What the application calls; `app.py`, `api.py` (`/api/volleyball/...`), `bundle.py`, `worker.py` around it |

### Who is a player

Everyone seen is placed on the court plan through the camera of their view (feet on the floor; a
jump is read on the picture and the place held meanwhile). A person followed is a player when
they spend their time inside the lines, and at least a tenth of it well inside (0.7 m): a line
judge, a ball retriever, a coach or the second referee walk along the lines and are left out, as
are the spectators. A server behind the end line stays a player: they come back in. A half never
holds more than six players (two on sand): of the people seen there together, those followed the
longest are the players. Each team has at most eight identities (six, the libero, one to spare);
a shirt of another colour than the team's is the libero's.

What is drawn and counted is a steady track per player, not the raw detections: when one
detection is held per frame, a short loss (up to 1.5 s, behind another player or the net) is
filled on the way between the two sightings, and the place and the box are smoothed (on the
floor, and in the video's pixels where the camera's fit would shake them). A track is broken,
never bridged, at a cut, after a longer loss, or when the next place could not be reached
running (another person taken for the player). A filled place is marked as estimated: drawn a
little lighter, and left out of top speeds and sprints; distances count it, as the player did
run there. On the test videos the boxes' feet shake 4 to 7 times less (from 3–7 px to under
1.6 px a frame), the plan's dots 6 to 15 times less, and distances no longer add the shaking
(about 100–130 m a player in two minutes, against 150–300 m before).

A player lost is often found again under another identity; while the old one would be filled in,
both would be drawn. So a filled place is left out when a team-mate who is seen stands within
0.6 m of it, and a team never has more than six players drawn: one person is never drawn twice.

The ball is drawn the same way. The path follows pieces of the ball's flight; between them the ball
is hidden, blurred or out of the picture. One to three points that leap off the path and come back
are left out (a head taken for the ball). Two pieces are joined when one flight goes through both
(up to 1.5 s out of sight) or, after a touch not seen, by a curve that leaves and arrives at the
ball's speeds (up to 0.4 s), only if the ball can have gone that far: never faster than a ball on
that camera, nor much faster than it went just before and after. A piece followed well that is not
joined goes on at its speed for 0.25 s at most, and stops where the next one begins. What was not
seen is drawn paler, and a line of the trail never joins two pieces: no line crosses the picture
to something else. On the test videos the ball is drawn 87–98 % of the time in rallies (seen 60–69
%), and no line of the trail is faster than a ball.

One camera cannot always tell two players of one team apart after a cut or a crowd at the net:
colours do not, the shirt number does. After the detection, the players seen whole and 90 px tall
or more are read every 0.1 s (`numbers.py`): their torso is set upright from the posture already
found, and a small reader taught on drawn volleyball shirts only (no labelled video) says the number,
on the back or on the chest. A track whose readings change from one number to another for good
(three readings each at least) followed two people when they crossed: it is cut where its box leaps.
A track gets a number when two views at least said it fairly surely and little else was said. Then
the same number in a team is one player, two numbers are never one, and a number seen on two shirts
of very different colours (the libero's is theirs alone) or on two tracks at once is not trusted. The
number read is shown wherever the owner did not give one. The reader's weights are made on this
computer by `python -m nitomatch.sports.volleyball numbers-train` (about 7 minutes on a laptop graphics
card, 83 % of drawn shirts read right); without them, nothing is read and the players are named as
before. A match analysed before is read again at its next analysis, without the detection.

Measured on the test videos, against the numbers read themselves: one number spread over several
identities goes from 5 to 1 (official), 6 to 2 (amateur) and 5 to 1 (end-on); on the end-on video,
where the tracker often swaps two players, the readings that disagree with their identity's number
drop from 58 % to 29 %. Numbers given, checked by eye on the official and end-on videos: right but
for a coach's jacket read 70 and a blue 25 read 5 (refused, the libero wears pink 5). The scores do
not change. A tank top seen from the side, a far player or a blurred number is not read: about one view
in twenty says a number on the broadcast. Names are given per identity in the interface.

The line-up (`lineup.json`, optional, written by the **Players** step) says who plays on one
picture of each view: `{"moments": {view: {"frame", "players": [{"box", "id"}], "others":
[{"box"}]}}}`. Each box is matched to the person detected at that frame (best overlap, at least
0.3): the track of a player keeps that identity from end to end, and so does its team give the
side of the court to the team; a track of `others` is nobody. The other tracks of a half then
join the identity of their team they continue best (the gap in time and place, the shirt's
colour), a new identity while the team has fewer than eight, else nobody when nothing fits.
The rule of six players at once applies to what is drawn and counted, not to what reads the
rallies: on the official test video a stricter rule moved a point to the wrong team. Measured
with a line-up taken from the analysis's own proposal: no team ever has more than six players
drawn, the score of the three scored videos is unchanged, and the identity jumps are 17 % fewer
on the official video (about as many on the others). What it does not do: tell two team-mates apart
when they cross out of sight; shirt numbers would.

### The ball and the rallies

The ball detector alone misses a ball in the air against a crowd; the things that move fill
those gaps, and the path that explains the most of both is kept (objects that stay still, a ball
held under an arm, logos and floor marks are set aside). A flight is fitted in 3D from one touch
to the next, anchored on the player who touched.

A rally is a stretch where the ball is in play, cut at the video's own cuts, at a wait (the
players stand still, no ball in the air) and at a serve. It is kept only when its ball is seen
going over the net, above the tape between the posts on the picture, or from one side of the net to
the other when the camera looks along it: a ball passed back after the point or bounced by the server
stays low. A ball over the net makes a rally after one second in play (an ace, a missed serve), and the rally ends
at most five seconds after the ball last went over. A view whose court was not clicked keeps its rallies, from two
seconds in play. A rally's touches are given to the nearest
player in reach, then read against the rules: a team touches three times at most after a block,
nobody twice in a third of a second. The kinds follow the order of play (serve, reception, set,
attack, block, dig, free ball). Who won comes, in order of trust, from the team that serves next,
from where the ball came down (in, out, in the net), then from the last touch. A rally decided
on the weaker signs is flagged `confident: false` for the owner to check.

## What to expect, and what not to

Measured on four test videos (two broadcasts, an end-on continuous one, and an amateur match
filmed from a stand):

- **Rallies** are found reliably when the ball is seen: on the broadcast cut on eight points,
  seven are found, six with the right winner and one without a winner; the eighth, a serve that
  goes straight out, is missed. On the continuous end-on video (twelve points), fourteen rallies
  are found and the score read is 7-7 for 7-5.
- **Winners** are a proposal: most are flagged to check when the end of the rally is not seen. A
  couple of clicks per set puts the score right, and the statistics follow.
- **Touches**: which team touched is reliable; which player, and the kind of each touch, are
  right in open play and uncertain in a crowd at the net. A referee's call (net touch, rotation,
  double contact, a ball touched by the block before going out) cannot be seen: correct the point.
- **Speeds and heights** are given only when a flight was seen well enough; otherwise they are
  left out (`null`), never guessed.
- **Not read yet**: rotations and substitutions, the score shown by a broadcast.
- **The detector**: the figures above are YOLO's (the default). With `NITOMATCH_DETECTOR=rfdetr`
  the analysis runs without Ultralytics, but it is not tuned for RF-DETR yet: on the same videos
  it finds more ball candidates (4 to 9 a frame against 0.5 to 2.3), detects 1.6 times slower,
  and its rallies and winners are worse (the broadcast cut on eight points: 4-4, four winners
  right out of eight). Filtering its ball candidates is not enough: its players move the
  results too.

## Measuring a change

`evaluate.py` compares an analysis with a sheet filled in by eye and says what gets better or worse. A sheet is a YAML
file; one time and one name for each point are enough, read on the score of the hall or of the broadcast:

```yaml
analysis: cannes-toulon      # the folder of the match in data/volleyball/matches (or in --data)
complete: true               # every point of the video is in it: a rally it does not have is a false one
sets: [984]                  # when a new set starts, in seconds: the teams change ends
points:
  - {score: 130, winner: Toulon}               # when the score shown changes
  - {score: 153, winner: Toulon, late: true}   # put up late: the rally ended anywhere since the point before
  - {end: 181.5, winner: Cannes}               # when the ball is down, where no score is shown
  - {score: 212}                               # played, and nobody knows who won it
```

```bash
python -m nitomatch.sports.volleyball.evaluate sheets/*.yaml --reread --save before.json      # before the change
python -m nitomatch.sports.volleyball.evaluate sheets/*.yaml --reread --against before.json   # after it
```

`--reread` reads the players, the ball and the rallies again from the detections kept: no video, no graphics card, and
nothing is written. It does so 8 times, with the ball moved by a little, so that a gap due to chance is told as such.
One measure of a 20-minute video takes about three minutes of processor and up to 3 GB of memory, and four are made
side by side: `--times 1` is for a quick look. The options
and the verdict are those of table tennis: see [table-tennis.md](table-tennis.md#measuring-a-change).

| Name | What it counts |
|---|---|
| `found` | the points with a rally that ends from 15 s before their score changes to 4 s after, or within 4 s of their `end` |
| `winner` | those also given to the right team, **out of all the points**: a point missed counts against it |
| `false` | the rallies shown that gave no point (`complete` sheets only) |
| `cut` | the points found with more than one rally in that time (`complete` sheets only) |
| `server` | the points found with the right team serving: the winner of the point before, so not at the start of a set (`complete` sheets only) |
| `unwarned`, `doubted` | the points given to the wrong team that the app does not ask to check, of all those it does not; and the right ones it asks to check for nothing |

What these figures cannot say: a rally read by chance in the 19 s around a score counts as found, and the sheet does not
know which team is A, so the way round that makes most winners right is taken, which flatters a short video. Compare two
analyses of the same sheets, and do not trust one figure alone.

## The worker and the bundle

A server can hand a volleyball match to a worker ([worker.md](worker.md)): the worker reads the
video and sends back the match as a bundle (`analysis.zip`: what the detector saw, the picture of
each view, the marks) and, when the court was marked before, `match.json`. With the bundle the
court is marked, the match corrected and the results computed again without the video and
without a graphics card (`POST /api/volleyball/import/local`).

## Command line

```bash
python -m nitomatch.sports.volleyball detect <video> <folder>     # the long step (reads the numbers too)
python -m nitomatch.sports.volleyball numbers <video> <folder>    # the shirt numbers only, after detect
python -m nitomatch.sports.volleyball numbers-train               # makes the reader of shirt numbers
python -m nitomatch.sports.volleyball build <folder>              # needs <folder>/views/<n>.json
python -m nitomatch.sports.volleyball render <folder> <options.json> <out.mp4> --video <video>
```
