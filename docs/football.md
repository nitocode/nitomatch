# Football engine: technical notes

Football from five- to eleven-a-side, from one or more fixed cameras (or one camera that follows
play): who ran how far and how fast, who passed, shot, scored and saved, the match seen from above,
and a report to share. Everything is computed on your own computer. Five-a-side on a small pitch
is what was measured the most; see "From five- to eleven-a-side" for what changes with the game.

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
   and the lens distortion is corrected. A camera that follows play (it turns and zooms from one
   place) is said so on that page: its movement is measured first, then the marks are clicked on
   several frames of the video (see "A camera that follows play").
3. **Run the analysis**. It goes step by step and is taken up where it stopped: a step is only run
   when its result is missing, or older than what it is made from.
4. **Name the players**: a first name under each player's pictures, or on the video (pause, tap a
   player, say who it is). A few **questions** follow where the analysis hesitates. Names and
   answers are landmarks: the identities are computed again with them, in seconds, and a player
   named stays as he was validated (see "Identities").
5. **Video**: the videos with the top view drawn live, and the actions beside them. Click an action
   to watch it; its pencil says what you saw there (who scored, set up, shot, passed, intercepted
   or saved, that it did not happen), and **Add** gives one the analysis missed, at the video's
   time. The changes wait in a bar until **Recompute**: the actions and the statistics are computed
   again in about five seconds, nothing else.
6. **Results** and **Export** (a report as a web page, a PDF, images, JSON or spreadsheet tables).

## Filming

- **Fixed and high.** One camera in the middle of a long side, 2.5 m high or more, seeing both
  goals, is enough. Two are better: at two opposite corners, diagonally, each turned towards the
  middle of the pitch. Each touchline then has a camera near it, a player hidden from one camera is
  seen by the other, and the two lines of sight on the ball cross at a wide angle. If only one side
  can be reached, put one at each corner of that side.
- The whole pitch in the picture, no zoom during the match, not facing the sun or the floodlights.
- **1080p or more at 60 frames per second is recommended.** 720p and 25 frames per second work for
  the players on a small pitch, but the ball is small at the far end, a fast ball smears, and shirt
  numbers cannot be read. On a full-size pitch filmed by one camera, film in 4K if the camera can:
  in 1080p a shirt number is read within about 35 m only (see "What quality to expect").
- Several cameras: a **clap** at the start syncs them to the second through their sound. Venue
  cameras without sound are synced on the clock burnt into their picture.
- The videos of the cameras of a five-a-side venue work well: the clock and the score shown are read.
- A camera clamped to a post or behind a net moves when the ball hits it. The `drift` step measures
  how it turned and the positions follow, but a camera that stays put is better.
- **A full-size pitch (11-a-side)** does not fit in one fixed picture with players big enough: the
  camera then **follows play** from one place (a tripod on a stand or a mast, in the middle of a long
  side, as high as possible), turning and zooming. It must stay at that place: carried around, it
  cannot be followed. See "A camera that follows play".

## The steps

Each step is a command of its own, usable alone (see "Command line"), and writes its files in the
results folder of the match.

| Step | What it does | Writes |
|---|---|---|
| `check` | Is this video good enough? Definition, frame rate, compression, sound, rotation | (a report) |
| `prepare` | A lighter working copy: H.264, fixed frame rate, the chapters of an action camera joined, a part cut out | a video |
| `sync` | Lines up the cameras: their soundtracks, else the clock shown on the video; a camera already lined up by hand (`POST /api/football/matches/<match>/offset` with `{camera, at_s, first_at_s}`: one moment seen in both videos) is left as it is | `offset_s` in the match file |
| `calibrate` | Fits the camera (position, direction, lens) from marks and lines of the pitch; estimates the pitch size when it is not given | `calib/<camera>.json` |
| `detect` | Players and ball on every frame (YOLO11 or RF-DETR, `NITOMATCH_DETECTOR`), then each player followed from frame to frame (ByteTrack) | `detections.csv`, `tracks.csv` |
| `drift` | How the camera turned since the frame it was calibrated on, all along the video; for a camera that follows play, where it looks on every frame | `drift.json` |
| `teams` | The team of each piece of track, from the colour of the shirts as this camera sees them | `teams.csv` |
| `identify` | Reads the shirt numbers where they can be read, then joins the pieces of tracks into as many players as the match file says, with the numbers read and the names and answers given | `players.json`, `numbers.npz` |
| `scoreboard` | The score shown on the video, found by how its digits change | `scoreboard.json` |
| `fuse` | All the cameras in one pitch: one position per player and for the ball, 10 times a second | `positions.csv`, `players.json` |
| `events` | The actions: who has the ball, passes, shots, goals and assists, interceptions, saves | `events.json` |
| `stats` | Distance, speed, sprints, time in goal, heat maps, and the public file | `match.json` |
| `minimap` | A camera's video with the top view drawn on it, to share | a video |

### The match file

`match.yaml` holds everything known before the analysis: cameras (video, time offset,
calibration, whether it follows play), pitch size, the two teams, the players, and what the owner knows (`known`: the final
score, the moments of the goals, when play starts and ends, and after the match the corrections
made in the Video tab). The app writes it; every step reads it rather than taking options.
A commented template: `backend/nitomatch/sports/football/templates/match.yaml`
(`football match --new <folder>/match.yaml`).

### From five- to eleven-a-side

Two keys of the match file say the game (in the app: the "Match" step of a new match, and "The
game" at the top of the composition):

```yaml
match:
  players_per_side: 7      # players of a team ON THE PITCH, goalkeeper included: any number from 5 to 11
  referee: true            # is there a referee on the pitch? true or false
  referee_colour: yellow   # their colour, when there is one and it is known
teams:
  - {id: A, name: Reds, size: 10}   # the squad, substitutes included: not the same number
```

`players_per_side` is not `teams[].size`: a seven-a-side team with three substitutes has
`players_per_side: 7` and `size: 10`. **A match file with neither key is analysed exactly as
before**: five-a-side, a full-size pitch when its goals are 7 m wide or more, a referee when
`referee_colour` is given.

Everything that depends on the game is in one module, `formats.py`; the steps ask it instead of
holding their own constants:

| What | 5 and 6 | 7, 8 and 9 | 10 and 11 |
|---|---|---|---|
| Kind of pitch (goals of 7 m or more: always full-size) | small | reduced | full-size |
| Usual size, when nothing is given (length x width, goals) | 30 x 18 m, 3 m | 60 x 45 m, 6 m | 100 x 64 m, 7.32 m |
| Marks offered at calibration, besides corners, posts, halfway line and centre spot | none | areas 13 m deep reaching 10 m past each post, spots at 9 m, centre circle of 6 m | penalty and goal areas, penalty spots and arcs, centre circle of 9.15 m |
| Who is set aside around the pitch | people on a touchline | also people behind a goal line, 4 m or more past a post; a goalkeeper's colour further than a third of the length from both goals is somebody else | the same, 5.5 m past a post |
| A goalkeeper's place (depth x width around the goal) | 4 x 8 m | 13 x 26 m | 16.5 x 40.32 m |
| "In goal" for the stats: 20 s or more within (kept out of the heat map) | 4 x 8 m | 4 x 12 m | 5.5 x 18.32 m (the goal area) |
| A shot: from at most, ending within, a save within | 20, 7, 5 m | 28, 10, 7 m | 35, 14, 9 m |
| The ball "at a goal", "near" it, "gone" from it, "back" at it | 3, 8, 12, 4 m | 4, 13, 20, 6 m | 5.5, 16.5, 30, 8 m |
| What RF-DETR is given of each picture (`NITOMATCH_DETECTOR=rfdetr`) | the whole picture | the whole picture | 3 x 2 tiles |

- **The squad** of a team is `teams[].size` (at least the players listed); without it, the players
  listed, and at least a full side once `players_per_side` is given (five when nothing is said).
  The identities never make more players than that, and **the shirt numbers kept per team follow
  the squad, substitutes included**, not the number on the pitch.
- **A kick-off** is read when enough players are seen, all in their own half: 6, as at
  five-a-side, up to eight a side, then four players in ten (7, 8 and 9 at nine-, ten- and
  eleven-a-side). Not six in ten of any game: a camera that follows play shows a part of a big
  pitch only (at the kick-off of the eleven-a-side test match, 11 of the 22 players were in the
  picture: the taker and ten opponents in their half). One player in eight seen may be out of
  their half (two at ten- and eleven-a-side, from 16 seen).
- **The marks of a pitch** are offered to a camera that follows play, and to any camera once the
  match file says the number of players. A mark keeps its name and its place whatever the match
  file says later (`left 13 m area, top corner` is never a mark of a full-size pitch). When no size
  is given, the marks at a set distance (areas, spots, circle) give the scale.
- **The thresholds of the actions** are written in `match.json` (`definitions.events`), with
  `players_per_side` when it is not five. Said or not, five-a-side on a small pitch has the same
  ones. A match file that says nothing keeps the five-a-side thresholds even on a full-size pitch
  (as before): say `players_per_side: 11` to get those of the table.
- **The referee.** With `referee: false` nobody is set aside as a referee, a colour left in
  `referee_colour` is not used, and the app does not ask it. With a referee and their colour,
  whoever wears it is set aside by `teams` (role `referee`: never a player, never in the stats).
  On a full-size pitch the assistants wear the same shirt: one is set aside along each touchline
  besides the referee in the middle (up to 5 m inside it, the far one is often that much off), and
  a coach standing on the line in that colour is no player either. When a team wears nearly the
  referee's colour (black against navy), nobody can be told an assistant by it: one referee is
  kept at a time, and the others are players of that team.
  A name may be far from what the camera sees ("blue" for navy shirts): when no shirt at all is
  nearest to a team's colour, the two teams are found first, without the referee's colour, which
  would otherwise gather that team's shirts.
  **With a referee whose colour is not given, nothing is done for them**: the engine cannot tell
  them from the players. Seen often enough in a colour far from both teams', they make a colour
  group of no team (`other-<colour>`): it gives no player when both teams' squads are known
  (`size`, or every name listed), and as many players as are seen at once in that colour otherwise
  (an extra player, to set aside in the app: Players tab, colours seen, "Not a player"). In a
  colour close to a team's, they are taken for a player of that team. When one team has no colour
  of its own (`colour` empty), every such colour is given to that team.
- **The players far away, with RF-DETR.** RF-DETR resizes every picture to its square input without
  keeping its shape: a 16:9 picture is squeezed to 56 % of its width, and somebody a few pixels wide
  then scores under what a person needs. On a full-size pitch `detect` therefore gives it each picture
  in 3 x 2 tiles about as wide as tall, neighbours sharing a band, each at the size the model was
  trained at, and puts the boxes together again (what two tiles both show is kept once). The app
  tells `detect` the match (`football detect --match <match.yaml>`); by hand, `--tiles 3x2` or
  `--tiles none` say it. YOLO keeps the picture's shape and finds them on the whole picture: nothing
  changes with it. Measures in "What quality to expect".
- **Not measured on a video yet:** six-a-side (same pitch as five, one more player a side), and
  everything of the "7, 8 and 9" column. The reduced pitch is the French "foot à 8" one (half a
  full-size pitch); other seven-a-side pitches are marked differently: click only the marks that
  are there, the corners, posts and halfway line always are. The thresholds of the "10 and 11"
  column are set by proportion from the five-a-side ones. On the one full-size test match (five
  minutes, one camera that follows play, its match file says nothing), a copy of the match file
  with `players_per_side: 11` and `referee: true` gave the same players, the same teams and the
  same actions (22 passes, 7 interceptions, the goal and its kick-off), and one stat more: 26 s
  in goal for a goalkeeper. No shot was found either way: these thresholds are not proven.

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

### Each team as a whole

`stats` also reads each team as a whole, for a scout or a coach (`team_reading.py`, written into
`match.json` as `team_reading`; format in [match-format.md](match-format.md)). It needs the actions
(`events`) and two teams; it comes on top of the rest, which stands without it.

- **Who has the ball**: the spells of possession of `events.json` (`spells`: a team keeps the ball
  from one of its possessions until the next one, at most 5 s after its last touch), the very time
  `possession_share` counts. Without the passes: who passes to whom is not needed.
- **Possession by period** (30 s to 15 min, the shortest giving at most ten periods) and **by zone**:
  where the ball was while each team had it, in three lanes by three thirds.
- **Heat maps of the team**, its outfield players over the whole match, while it had the ball and
  while the other team had it.
- **Zones controlled**: every place of the pitch goes to the team of the nearest player seen there
  (at the moments each team has at least `control_min_players` seen), with the ball and without it;
  as a share of the pitch, by third, and as maps.
- **Each player**, for a scout: where he was with the ball and without it (maps of 5 x 5 m cells,
  on his team's map), his average place in each state, how long he was seen, and his moments with
  the ball (`held` of `events.json`: each player's touches in a row, the possessions the passes are
  read from). His maps and places count the moments he was on the pitch; `off_pitch_share` says how
  often his track was beyond a line (more than 0.5 m): high, the track mixes him with someone off
  the pitch (staff, the public, a goalkeeper hardly filmed).
- **What the cameras showed**, moment by moment: the border of each picture sent onto the pitch. A
  camera that follows play shows a third to a half of an eleven-a-side pitch at a time, and the
  players far from the ball are not seen: each map comes with the share of the time each place was
  shown (with the ball and without it apart), and the control is read only where the pitch was shown.

Every map of a team is turned so that it attacks towards +x: its two halves add up. Read every
2 x 2 m cell every half second. On the wide 4K clip of the eleven-a-side test (4 min 07, camera
following play) it takes 4 s; 39 % of the pitch is shown on average, 8 to 9 players a team seen at a
time out of 11. The heat map of a team without the ball there is mostly where the ball was: read it
with the share of the time each place was shown. Its two goalkeepers are hardly filmed (14 and 50 s
of 4 min): both wear black, so `teams` takes as a goalkeeper whoever stays in a goal area in a
team's colour, or stands alone at the back in a kit of nobody else (see "From five- to
eleven-a-side"), and `fuse` gives him the team of the goal he keeps (the one in orange shorts keeps
the blue team's goal).

### Identities

A track breaks whenever players cross or hide each other: on a five-minute clip, about a hundred
pieces per camera for ten players. `identify` joins them back team by team into the number of
players the match file gives, from what each player looks like (shirt, shorts, shoes, height),
where they can and cannot be at the same time, and how fast someone can run from one place to
another. A name given to a piece keeps that piece with that player, and keeps everyone else away
from it. The analysis never looks for more players than announced: that is what avoids doubles.

**What the owner validated is kept** (`cards.py`). Naming a player found says "all of this is one
person, called so": the first name, the team and every piece of track of that player are written in
`cards.json`, in the run folder. The next calculations start from it:

- a piece stays with its card, even cut otherwise by a later step, unless the owner says something
  else of it on the video (a name, "not him", a team): what is pointed at comes first;
- a named player stays in the team of his card, and the owner's first names are kept before the
  names a shirt number gives;
- the same first name given to two players found makes them one (the app asks first when one camera
  sees both at the same time: two people). The place freed is not filled again: a team has as many
  players as the owner named, plus those he left without a name, plus those the match file adds
  later;
- a card can be set aside: `@none` (not a player: its pieces count for nobody, calculation after
  calculation) or `@spare` (one card too many, a mix of several players: its pieces are dealt again
  among the others).

The cards hold for the tracks they were made from: when `tracks.csv` is made again, they are
ignored. The app saves each first name as it is typed (`"recompute": false`) and computes once.

**Shirt numbers** are read where the picture allows (`numbers.py`), and count like names: the same
number in a team is the same player, two numbers are two players.

- Each piece of track is looked at four times a second, where the player's box is whole and 100 px
  tall or more. The pose model finds shoulders and hips; a player seen from behind has his torso
  set upright in a 64 px patch, so that the number is at the same place and of the same size
  whatever the zoom and the lean of the player.
- A small network says how many digits it sees (none, one, two), which, and how sure it is. It
  was taught on **drawn shirts only** (`numbers_train.py`: the fonts of the computer and digits
  written with a pen the ways shirts show them — a 4 open at the top, a 1 with a flag, a 7 with a
  hook —, colours, sleeves and a band of another colour, folds, blur, arms in front), so no
  labelled video is needed.
- A piece gets the number its views said the most, when enough of them said it and few said
  another one: a wrong number names another player, so the reader stays silent when in doubt. A
  two-digit number half hidden by an arm reads as one of its digits, and counts for that number.
- A team has at most as many numbers as players; a number read once in a team and several times in
  the other is taken as a mistake of `teams` and left out.
- A player found by his number is shown as `#7` until he is named. With `players[].number` in the
  match file, he gets the name of the roster by himself.
- What was read is kept in `numbers.npz` next to `tracks.csv`: only `identify`'s first run on a
  video takes time (80 s for the five minutes of the 1080p test on an RTX 4060).
- The reader's weights are not part of the repository: `football numbers-train` makes them once
  (`backend/models/shirt-numbers.pt`, about six minutes on a graphics card, nothing to download
  beyond the pose model). Without them no number is read and `identify` works from looks and
  places alone.

### A camera that follows play

On a full-size pitch the camera turns and zooms to follow play (first test: 11-a-side, 5 minutes,
one camera on the long side, zooming up to 2.2 times). Nothing in its picture stays in place, but it
turns around one point: every frame is the same view redrawn, and a 3x3 map sends it onto any other.

- **`drift`** sees by itself that the camera follows play (the picture moves by more than 3 % of its
  width in a second, on a quarter of the looks) and measures the map of **every frame** onto the
  first one: corners followed from each frame to the next, then each frame set against the
  **keyframe** that shows the most of it, so that nothing adds up over the minutes. On the test, two
  frames 40 s apart or more showing the same place line up to 2 px (median), 5 px for 9 in 10.
  In the app, `detect` of such a camera measures this at the same time (`detect --movement`: the
  processor measures while the graphics card finds the players, `drift.ahead.json`), and `drift`
  only follows the players again with it. The measure is made on a picture half the video's width
  (1920 px for 4K): at a quarter, the movement of the wide 4K test was up to 900 px wrong and its
  marks were no longer found.
- **`calibrate`** then takes marks and lines clicked on **several frames** (each click with its
  second, `at_s`, in the clicks file): a full-size pitch has the marks of the laws of the game
  wherever its size (penalty and goal areas, penalty spots and arcs, centre circle), and no frame
  shows more than a part of them. Each click becomes a line of sight from the camera, and one camera
  is fitted on all of them (`lens.fit_sights`). The calibration kept is a camera at that place
  **looking level** at the middle of the pitch: people standing are upright in its picture wherever
  the camera was looking. On the test, three frames (each goal, the centre circle) were enough: the
  pitch came out 104.7 x 68.9 m without being told, and the players 1.77 m tall at every distance.
- **`track`** moves the tracks it holds by the camera's movement before each frame: without it a
  fast turn loses every player at once (1063 pieces of track on the test, half of them shorter than
  1.2 s; 644 with it, half of them longer than 4 s).
- The steps run in this order: `detect`, `drift` (which follows the players again), the clicks,
  `calibrate`, then `teams`, `identify`, `fuse`, `events`, `stats` as for fixed cameras.
- **In the app**, the calibration page of a camera has a box "This camera follows play"
  (`cameras[].follows` in the match file: `true` or `false` when the owner said it; left out, the
  video tells, that is what `drift` saw). For such a camera the page first runs `detect` and `drift`
  ("Measure the movement": 10 minutes for the 5 minutes of the test, on a laptop graphics card), then
  shows the video: go to a frame, choose a mark or a line on the plan (those of a full-size pitch
  when the goals are), click it on the picture. Each click is kept with the second of its frame. A
  mark is clicked once (clicking it on another frame moves it there); a line can be clicked on
  several frames. A list says what is left to click (each goal and the middle of the pitch, on a
  frame that shows it), the fit is drawn on the frame shown after each click, with the pitch size it
  finds, and once saved the page shows the check pictures `calibrate` writes
  (`calib/<camera>.check*.jpg`, the model drawn on each frame clicked, and `calib/<camera>.top.jpg`,
  the pitch seen from above). An analysis that finds out by itself that a camera follows play stops
  after `drift` and asks for this calibration. Clicked that way, the test came out 104.4 x 69.0 m
  (17 marks and 80 points of lines on three frames).
- The fit of such a camera is allowed to be less close than a fixed one's: good under 10 px from the
  clicks on average, fair under 15 (3 and 6 for a fixed camera). It has no lens terms of its own
  (the bend found with the marks, when there is one, goes with the movement), the movement is known
  to a few pixels, and the lines of a pitch are not painted exactly where the laws put
  them: the careful clicks of the test are 7 px from the model, its marks 10 px (median). A mark is
  shown as probably misplaced when it is three times farther than the others (15 px at least).
- **On a server without a graphics card** (the app as a service, the analysis sent elsewhere), the
  movement is measured alone: `POST .../calibration/<camera>/motion` with `{"detect": false}` runs
  `drift` without `detect` first. Its players are detected later, with the analysis, and their
  tracks follow the movement measured here (`track` reads `drift.json` next to the detections).
  The movement can also be measured elsewhere, by a worker (a `motion` job, see `worker.md`), and
  given to the app: `POST .../calibration/<camera>/motion/local` with `{"path"}`, a `drift.json`
  under the app's root or its video folders, of this camera's video.
- **A preparation bundle** (`--kind setup`) of such a camera, once calibrated on several frames,
  carries its `drift.json` (`run/<camera>/drift.json`, the only file of `run/` a preparation
  holds): the computer that runs the analysis places the players through the very movement the
  marks were clicked through, and does not measure it again (the same video, to the byte, see
  `video.json`). Nothing else of `run/` is taken from a preparation bundle.
- By hand, the same clicks are a file: `calib/<camera>.points.yaml`, then
  `football calibrate --match ... --camera ... --no-window`.
- **Without a click** (`football calibrate ... --auto`, in the app "Find the marks", once the
  movement is measured): the marks and lines are found on the video, for one camera alone that
  cannot be given marks by hand (`autocalib.py`). On 48 frames spread over the video the painted
  lines are picked out of the turf (brighter and paler than the grass around them, the players'
  boxes left out); the movement alone gives the first frame's zoom (the maps of a camera turning
  around one point are rotations only for its true focal length); the two ways the lines run give
  the ground, looked for among cameras held level (0 to 70 degrees below the horizon, turned 20 at
  most), so that the lines of small pitches painted across a big one, or the posts and stands beyond
  it, do not stand the ground on its side; the lines seen from above are then matched with the
  drawing of a pitch (its height, place and size), the camera adjusted on the frames, and the line
  pixels near each line of the drawing taken as its clicks, with a mark where two of them cross.
  They are fitted as clicks are, written to `calib/<camera>.points.yaml` (an earlier file kept as
  `<camera>.points.before-auto.yaml`) and shown on the page, to move, take away or add to. Two
  minutes on a laptop, four to five when the lens bends the picture (next point). How far the
  calibration found draws each mark from where a person put it (median): 15 px on the 1080p test
  (talentz-arena-test, 17 marks clicked by hand, the worst 42 px), 21 px on the 4K clip
  (talentz-arena-4k, 22 marks clicked, the worst 78 px), 16 px on a wide 4K clip of the same arena
  (30 marks read by eye on 7 frames, the worst 38 px). It needs the lines to be seen: a pitch
  without painted lines, or a camera that never shows both goals, is still clicked.
- **A lens that bends the picture** (`settle.py`). The map of each frame onto the first one is free
  (eight numbers): right for a lens that keeps straight lines straight. A wide lens bends them by
  one or two percent at the corners; each map then hides a little of the bend, and the maps chained
  from keyframe to keyframe are the movement of no camera at all. On the wide 4K clip the 30 marks
  read by eye could not be held by one camera: fitted on those very marks, it left them 55 px away,
  and a camera fitted on the middle and one end drew the marks of the other end 106 to 518 px off.
  The search for the marks then kept one place for the pitch among several that fitted about as
  badly, and a few boxes more or fewer on the frames changed which one (found with four sets of
  boxes out of five, the pitch 95 to 101 m long). So, before the marks are searched: frames are kept
  each time the camera looks 6 degrees further ("ties"), corners are matched between every two that
  share a part of their pictures, and **one** camera is fitted on all of them at once: the turn of
  each tie, one focal length, one bend of the lens (`k1`). When that bend is at least 0.005 (half a
  percent at the corners), every frame gets the turn and zoom nearest to its measured map, and the
  maps then go between the pictures without the bend (`"lens": {"k1"}` in `drift.json`; every step
  that takes a pixel to the pitch, or the pitch to a frame, goes through it). The matched corners
  tell the bend loosely (a little more bend with a longer focal length fits them as well: 4.1 px
  left from 0.012 to 0.036 on that clip); **the pitch tells it sharply**: the clicks found are
  fitted again with the movement made for six bends or more, and the one that leaves them nearest is
  kept (that clip: 9.4 px at 0.010, 4.7 px at 0.019, 20 px at 0.038; the pitch 101.7 m long, 105.2
  m, 115.5 m). The marks are then found again through it, and the movement made is written as the
  camera's `drift.json`, the measured one kept next to it (`drift.measured.json`: a later search
  starts from it again, and puts it back when it finds the marks without the bend). A movement
  measured again afterwards (`football drift`) is made again for the lens the file there says, so
  that the calibration still holds; one measured elsewhere and given to the app (`.../motion/local`)
  is not: find the marks again. Measured: on the wide clip the marks are found with each of the five
  sets of boxes, the same pitch every time (105.3 to 105.8 m by 69.0 to 70.8 m, four of the five
  within 10 cm), the marks read by eye 16 to 18 px from where they are drawn (38 to 44 px the
  worst), and one camera fitted on those 30 marks through the movement made leaves them 13 px away
  (55 before); on the 4K clip (bend 0.010) the marks clicked by hand went from 66 to 21 px (the
  worst from 230 to 78), the pitch from 110.5 x 68.9 to 106.3 x 68.2 m; the lens of the 1080p test
  does not bend (0.004 at most) and it is searched as before: its pitch still comes out 101.0 x 67.5
  m when its marks are found, 104.7 x 68.9 m when they are clicked (the same pitch as the two
  others). What is left: a mark on the far touchline, 100 m from a camera 8 m up, is 20 cm further
  for each pixel, and a pitch is not flat (the 30 marks: 0.85 m on the ground for half of them, 3.6
  to 5.4 m for the far end of the halfway line: 30 cm of slope there would be enough); each tie
  keeps its measured zoom, which drifts a little with the bend (found with the rest it did no better
  on the wide clip, 15 px for 16, and worse on the long lens, the worst mark 161 px away for 78);
  and only the search for the marks tells the bend: marks clicked by hand on a movement never
  searched are fitted as before, without it.
- **During the analysis.** A camera said to follow play (`follows: true`) and not calibrated on
  several frames does not stop the analysis: after its movement (`drift`) comes a step that finds
  its marks (`calibrate:<camera>`, the same `--auto`), then what places its players. Nothing is
  measured nor clicked before the launch (`calibrates_itself` in the match's cameras says so). A
  movement measured already goes with the preparation and is not measured again. When the lines
  do not hold the camera the analysis stops and says to click its marks; a worker then sends the
  movement it measured back (`drift-<camera>.json`, see `worker.md`), so that the marks are
  clicked without measuring it again.
- A pitch is **full-size** when its goals are (`pitch.goal_width_m` of 7 m or more, 7.32 by the
  laws), or when the match file says ten or eleven a side. The public is then all around: people
  who stay behind a goal line are put aside like those on a touchline, and somebody in a
  goalkeeper's colour far from both goals is not a goalkeeper. A goalkeeper whose shirt reads as a
  team's is found where he stays: in a goal area (half as large again, in front of the goal line), 3 s
  or more, the deepest one there at a time; his track then takes nothing else of his team, and
  nothing further than a third of the length from both goals. A reduced pitch (seven to nine a
  side) has the same rules: see "From five- to eleven-a-side".
- **A goalkeeper out of his goal**, his shirt read as a team's, is told by two things together: he is
  alone at the back (the deepest towards his goal line nine tenths of the time, nobody within
  2.5 m, in front of the goal and not on a wing) and his kit is not one the outfield players wear.
  Within 20 m of his goal line, 6 m or more behind everybody for 1.5 s, that is enough; further out
  or with a defender near him, he must also wear the kit of a goalkeeper found like that at the
  same end. A defender left alone at the back wears his team's shirt: he stays a player. Measured
  on a wide 4K clip of 4 min where both goalkeepers wear black: of 23 pictures read by eye with a
  goalkeeper on them, 22 have him, 3 before, and none has a false one. It needs a goalkeeper whose
  kit differs from his team's, and is not used when the match file gives a goalkeeper's colour.
- **Two teams in colours of about the same hue** (blue against purple on the test) are told apart by
  their hue, not by the distance between colours: see `teams.py`.

What it does not do yet is in "What quality to expect".

## Data

Everything is under `data/football` (`data` can be [another folder](install.md#where-the-videos-and-analyses-go)):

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
from such videos go next to them (`<folder>/nitomatch/football/<match>/`), unless
`NITOMATCH_VIDEOS_READONLY` is set (folders that cannot be written, such as a storage mounted
read-only): they then stay in the data folder like the others.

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

A server that runs the app as its service and keeps the bundles next to the videos (a storage
mounted in a `NITOMATCH_VIDEOS` folder) imports one where it is, as a job:
`POST /api/football/import/local` with `{"bundle": "<its path>", "mode": "new" | "replace",
"videos": {"cam1": "<its video>"}, "match": "<its name here>"}`. The videos named are used as
they are: the folders are not searched, where every video may bear the same name; and the match
takes the name given, as bundles made on several computers may bear the same.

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
| `football numbers-train` | teach the reader of shirt numbers on drawn shirts, once per computer (`--thousands`: how many, 600 by default; `--workers`; `--output`) |
| `football export <match> --kind setup\|results\|analysis` | the match as a bundle |
| `football import <bundle.zip>` | a bundle brought from another computer (`--replace`, `--copy`) |
| `football adopt <NitoFoot folder> <match>` | a match of a NitoFoot project folder brought into NitoMatch (`--link`: leave its results where they are) |

## What quality to expect

- **Distances and speeds** depend on the calibration: with a measured pitch they are within a few
  percent; with an estimated size (`size_estimated`), within about 5 %.
- **The ball** is seen about half of the frames by one camera, almost all the time by two at
  opposite ends. Passes and possession are estimates.
- **A ball in the air, seen by one camera.** One camera knows where the ball is in the image, not
  how far: taken to be on the ground, a ball 1 m up is drawn 13 m too far from a camera 2.5 m high
  20 m away, 8 m too far from a stand 9 m high 60 m away, and it flies about the top view. Two
  cameras cross their lines of sight. One camera reads the ball's path (`ball.fly`): between two
  touches a ball in the air has one path, and its fall, which is known, tells how far it is. A
  flight of half a second or more is placed that way, with its height; a ball that rolls or lies
  still is left where its box meets the ground. Checked with a second camera on a five-a-side
  match of 54
  minutes: the balls the paths moved were 2.5 m and 1.5 m off before (the two cameras, each taken
  alone; median), 0.45 m and 0.3 m after; balls on the ground did not move (0.35 m). The limits:
  hops shorter than half a second stay where their boxes meet the ground (their fall bends their
  path by less than the boxes are known); a third of the balls truly in the air are still more than
  3 m off; and what is seen in the air without a flight to place it (a header between two short
  flights) is left out for a moment rather than drawn metres away.
- **Goals**: sure when the score is shown on the video or given by the owner; found from the
  kick-offs otherwise. Shots on target and saves are far better with two cameras.
- **Identities** need the first names given once per match, and a few answers.
- **A camera that follows play, 11-a-side** (two tests so far): positions, distances and speeds are
  as good as with a fixed camera while a player is in the picture, about 12 of the 22 at a time.
  **Identities hold where the shirt number can be read, and only there.** A player leaves the
  picture every few seconds and comes back among ten team-mates in the same kit: looks and places
  alone gave one player pieces showing two or three different numbers. With the numbers read
  (test in 1080p at 24 frames per second, checked against 95 pieces whose number was read by eye):
  63 of the 95 got their number, none a wrong one, 32 got none; 16 of the 20 outfield players and
  one goalkeeper were found by their number; and of the seconds of those 95 pieces, 95 % are on a
  player whose other pieces show the same number (62 % without the numbers). The limit is the size
  of the players: a number is read
  on a player 100 px tall or more, which this video gives on 40 % of the views (150 px, where the
  reading is nearly always right, on 12 %; the same framing in 4K would give it on about 70 %).
  Pieces far from the camera are still given by looks and places, so the statistics of a player
  can still hold minutes of another one, and his distance counts the way from where one piece
  ends to where the next begins.
  **The reader knows the shapes of digits it was shown drawn, and no others.** On the second test
  (4K at 60 frames per second, 202 pieces read by eye) the kit with thin white digits was read as
  on the first test (45 of its 91 pieces), the one with heavy round yellow digits — a 4 open at
  the top, a 1 with a flag, a 7 with a hook — on 23 of its 111 pieces only: its views were big
  and sharp, and answered "no number". With such digits drawn too (`numbers_train.penned`), 53 of
  the 111 are read and none wrong, 47 of the 91 of the other kit (3 wrong where there were 5),
  and 63 of the 95 of the first test as before, none wrong. Of the seconds of the pieces read by
  eye, those shown under the right number went from 44 % to 83 % for that team (81 % to 82 % for
  the other): eight of its ten outfield players are shown under their number, five before. A
  team whose numbers stay unread on big views is a kit to draw. What is left wrong is an 11 read
  as 17 (each 1 has a flat flag that touches the stem before it): the reader has no team sheet
  to tell it that nobody wears 17. Teaching it on more shirts (`--thousands 1500`) gave fewer
  wrong views and lost a number read on few views, the 9 of the other kit: the 600 thousand
  stay.
  **The ball** is small and found on half of the frames only, 4 in 5 when the detection runs at the
  full 1920 px (`football detect --imgsz 1920`, twice as slow): its place is then known 71 % of the
  time. The goal of the test was found from the kick-off that followed it; passes are far from all
  found (the ball is given to a player a fifth of the time), and possession follows from them.
  **Long balls** are what such a camera shows worst: from a stand 9 m high, 30 to 100 m from the
  ball, the width of its box says nothing of its height, and on the second test (4 minutes) the
  ball crossed the top view at speeds no ball has 102 times, turned back sharply 36 times and was
  drawn off the pitch 7 % of the time. With the flights read from the paths (45 of them, a quarter
  of the time the ball is known): 46, 15 and 5 %. There is no second camera to check them with;
  two things can be: where a flight ends and the next starts at once, the ball is on the ground
  (0.3 m up as placed, median, 1.2 m with the fall alone); and where a flight starts or ends low,
  a player is 2.7 m away (median), as for the ball taken on the ground. The fall alone put these
  flights 10 % too near the camera (it turns to follow the ball, and the size of the pitch was a
  guess): a flight is put where its lower end is on the ground when that is near enough, and all
  of them as far as the others say (`ball.paths`).
  **The players far away, with RF-DETR** (third test: a wide 4K view that shows a third to a half
  of the pitch, 4 minutes, 49 pictures counted by eye, one every 5 seconds: 897 people on the
  pitch, the team that has the ball on 17 of them). On the whole picture RF-DETR left 241 of the
  897 without a box, and a larger input (1600, 1920 px) changed nothing; in 3 x 2 tiles none is
  left (14 people a frame over the clip, then 33). What follows from it, same match file, same
  marks: the teams were one colour for both (86 % of the boxes in one team, people on chairs as
  the other) and are now told apart, with the referee; the team that has the ball is the right
  one on 14 of the 17 pictures (5 before; the other team once, nobody twice), and where a team
  has it, it is the blue one on 52 % of the pictures against 59 % for the eye (17 % before); 17
  of the 22 players are shown at a time (14). The ball is found no more often (on 28
  of the 39 pictures where the eye sees it, 29 before), and on 4 of them another thing is taken
  for it (1 before): the tiles bring more false balls. Detection takes half as long again (27
  minutes against 18 for these 4 minutes on a laptop RTX 4060). **The marks of this clip were not
  found by themselves on every run** (not with the tiles' boxes): its lens bends the picture, and
  the movement measured through it was that of no camera. They are now (see "A lens that bends
  the picture", in "A camera that follows play"): found with every set of boxes tried, 16 to 18 px
  from the marks read by eye. The whole analysis run again with nothing given (the marks found in
  4 minutes 30, the pitch 105.3 x 69.1 m where the earlier marks made it 101.4 x 65.2 m): the
  players shown on a picture are nearer the eye's count, within one of it on 78 % of the pictures
  for one team and 90 % for the other (35 and 63 % before; 0.9 and 0.3 too many a picture, 2.1 and
  1.1 before: people beside the pitch are no longer on it); the team that has the ball is the
  right one on the same 14 pictures of 17, the ball found as often. What stands at the far
  touchline is still placed 1 to 5 m off (the end of the halfway line 3.6 to 5.4 m, the far
  corners 0.9 and 2.6 m), as said there.
  **Time**: the whole analysis of these 4 minutes takes 44 minutes on a laptop RTX 4060 (79
  before the frames were read through PyAV, `frames.py`): detection 28 minutes (the camera's
  movement measured meanwhile), marks 6, the rest 10. The players' colours, looks and numbers are
  read there on one grid of frames shared by every track (`frames.shared`); with fixed cameras or on
  a smaller pitch, each track is looked at on its own frames. Looking at 1 frame out of 2
  (`detect --stride 2`) would save about 11 more minutes, and find the ball on 2 pictures of the
  39 fewer and the team that has it on 1 of the 17 fewer: every frame is kept.
  **The ball thrown away by the turning camera** (same clip): the detector had a box on 35 of the 39
  balls the eye sees, but what is "seen" as a ball at one place of the picture all match long is left
  out (a mark, a lamp), and the ball a camera follows is always near the middle of its picture: one
  box in six of those the detector is sure of was left out. For such a camera the places are now
  directions seen from it (`ball.directions`), and a box the detector is sure of stays even where the
  others are weak. The ball is found on 34 of the 39 pictures (28 before), another thing taken for it
  on 1 (4), and the team that has the ball is the right one on 15 of the 17 pictures (14); of 30
  balls added, drawn at random over the clip, 28 at least are the ball. On 2 of the 7 pictures where the eye
  cannot tell, a ball is now shown (none before). The possession went from 46 / 54 % to 51 / 49 % and
  the actions from 34 to 44, not checked one by one. Measured on this clip only: with the boxes of an
  older run (whole picture) the gain is about the same, with those of another detector (YOLO) there is none
  (it gives few weak boxes, hence few places to leave out).

## Known limits

- Two teams, one pitch, five to eleven players a side; cameras fixed, or one camera following play
  from one place (see above).
- **No offside**: five- and six-a-side have none; from seven-a-side on it is played (from the
  13 m line or the halfway line, by the competition) and the analysis neither finds it nor takes
  it into account (a goal after an offside nobody whistled counts, a whistled one is only seen as
  play stopping).
- The referee is set aside when their colour is given, not followed: no whistle, no free kick, no
  card. Without their colour they are not told from the players (see "From five- to
  eleven-a-side").
- Six- to nine-a-side were not measured on a video yet: the reduced pitch and its thresholds are
  set by proportion.
- Shirt numbers are read on the back only, one or two digits, on players 100 px tall or more; the
  reader's weights are made on each computer (`football numbers-train`), not shipped.
- A goalkeeper's save right on the line is hard to tell from a goal without a kick-off after it.
- A camera that is moved during the match (not only shaken) needs a new calibration.
- No HUD video and no 3D replay for football yet: the top view over the video stands for them.
