# Table tennis analysis: technical notes

A table tennis match (singles) filmed with one camera, behind the table or on its side: the ball followed, every
bounce placed on the table, every stroke with its side, its kind and its speed, the points and the score kept by the
rules (games of 11 or 21, two points ahead, service every two points, changes of ends), the statistics coaches use,
where the balls land, what to work on, a 3D replay of any rally, and a video with the score, the ball and the bounces
drawn over it. Everything runs on your own computer.

It lives in `backend/nitomatch/sports/table_tennis` and imports no other sport's code (it uses NitoMatch's shared core:
the pose detector, the video reader and writer, the job queue of `nitobad/jobs.py`, the ball network of
`nitobad/wasb_net.py`). The coaching benchmarks and texts are in
[`knowledge/table_tennis/coaching.yaml`](../knowledge/table_tennis/coaching.yaml); the results follow
[`schema/table_tennis.match.schema.json`](../schema/table_tennis.match.schema.json).

## The journey of a match

In the app, under **Table tennis** (`/table-tennis`):

1. **Send a video.** A camera on a stand, a little high (1.80 m or more, so that the top of the table is seen on both
   sides of the net), behind one player and a little to the side, or on the side of the table. If there is a
   score board, keep it in the picture, easy to read: it helps to tell who won each point. The analysis works without
   one too. Both players in the
   picture, 50-60 frames a second if possible: at 30, a fast ball is a smear and crosses the table in five pictures.
2. **Prepare.** The table is looked for by itself, and shown large with its outline and how sure the app is of it: say
   yes, or drag a corner that is off. When no table is found surely enough, or if you would rather, click its four
   corners on a picture of the video, in any order: they are put on its white border. The two ends are named on the
   picture ("End 1", "End 2"). The two players at the start are then shown, their faces if possible, and each name is written under
   its player: that says who plays from which end. "Another picture" when somebody else is shown, "Answer without a
   picture" to be asked in words. Choose the part of the video to analyse, the racket hands (read from the video, or
   given), the level the advice compares with, the format, and the score when the video starts.
3. **HUD**, if you want another one than the one given: see [The video](#the-video). The analysis can be launched
   without opening this step.
4. **Analysis**, with the time left (see [The time left](#the-time-left)), then the tabs:
   - **Match**: the video and, beside it, the rally as it is played (both players with their strokes and their fastest
     ball, the table that fills with the bounces, the last stroke), then the course of the score game by game, and
     every point; a click says who really won it or that it was not a point, and everything that follows is computed
     again in a few seconds. The final score of a game can be given too;
   - **Statistics**: serve and receive, the three phases, length of the rallies, start / middle / end of the games,
     how the points ended, forehand and backhand, kinds of strokes and their speeds;
   - **Placement**: where each player's serves and rally balls land, with the points won behind each zone;
   - **Advice**: what to work on first, with what was measured, what to do and a drill, and the strengths;
   - **3D replay**: any rally in space, as on television, from the video's camera, from behind a player, from the side or
     from above, slowed down as wanted and at each stroke ([below](#the-3d-replay));
   - **Video and export**: the condensed match, the look of the drawing, the video and match.json.

## The steps

| Step | Code | What it does |
|---|---|---|
| Finding the table | `find_table.py` | Before the analysis, to propose the corners: see [Finding the table](#finding-the-table). |
| Naming the players | `portraits.py` | Before the analysis, to show who stands at which end: see [Naming the players](#naming-the-players). |
| Table and camera | `snap.py`, `camera.py`, `table.py` | The corners are put on the outer edge of the white lines. The table is small in the picture, so its corners alone say little of the focal length: the net's tape, 15.25 cm above the surface, settles it, and tells which pair of sides are the end lines. |
| Steadying | `steady.py` | A camera that turns or zooms is measured on every frame by following the still scenery, and what is found is put back in the picture the corners were placed on. A replay, a title or a close-up is recognised, and nothing is looked for in it. |
| Detection | `detect.py` | The video at the size the ball's network was trained for: 720 lines, up to 1080 when the table is far from the camera. A match is mostly waiting: the ball is looked for four times a second, close over the table, where every ball of a rally goes by at each stroke, and every frame is read where it moves. It is then followed outwards from the places it was seen at, in windows as small as 256 x 192; where it is lost, it is looked for once further around the table, then close over it again. The people and their postures, ten times a second (YOLO or RF-DETR, as installed). Cached in `people.pkl` and `ball.npz`. |
| Second look | `streaks.py` | The network misses many smashes: a pale streak ten times longer than a ball. Over the table nothing else is small and quick, so what is there in one picture and in neither of its neighbours, brighter than the table, thin and alone, is added to the candidates. An arm or a racket makes a larger patch. |
| Players | `players.py` | One player per end: the chain of people worth the most over the whole video (close to the table, behind its end line, not sitting still), so that the umpire, the coach or the next table's player does not take the place. |
| Ball | `ball.py`, `events.py` | Candidates that never move are dropped; the best track through the others is found by dynamic programming, with leaps no longer than a ball can do across, along or above the table. In a hall the next table's ball is as bright as ours: a first pass learns where in the picture balls bounce beside our table, and the second one trusts them less there. The network that finds the candidates runs in half precision on an NVIDIA, AMD or Apple card; on a Mac, the first pictures of each video are also read in full precision, which is kept if the two differ. |
| Breaks | `arcs.py` | Between two contacts the ball flies along a smooth curve. The path is cut where a chain of short parabolas explains it best. A finer cut gives the breaks that only may be, such as a bounce hit at once: the reading may use them. |
| Strokes and bounces | `reading.py` | What each break is cannot be told alone. The chain of events that explains the path best under the laws of the game is searched: a serve bounces on the server's half, then on the other one; then a stroke and a bounce in turn; and between two events the ball must fly as a ball does (gravity, the air, the spin) through the pixels where it was seen. It is the flights that give the third dimension: a bounce lies on the table, a stroke within the player's reach. |
| Hidden ball | `going.py` | A player in front of the camera may hide the ball for a second or two. The point goes on, up to four seconds, when three things agree: a player stood in front of nearly half of the table for a second; neither player stopped meanwhile (the arms and legs of each, compared with what they do in the long rallies of the same video); and no serve comes next. Moving alone does not say that a point goes on: whoever fetches the ball moves too. When in doubt the point ends there. The strokes nobody saw are put in from the pace of the rally. |
| Between points | `ready.py` | The ball knocked back to the server goes over the net like a serve. A rally of one or two strokes is left out when the two players stand straighter than they do in the long rallies of the same video; one of which little was seen counts only when they are ready to play. |
| Lets | `let.py` | A serve played again is not a point, and nothing in the picture says "let". Three signs raise a doubt on a point of three strokes or fewer: the serve's path breaks over the net; a good return comes to the server, who leaves it; or nobody returns the serve and the receiver stands straight, not ready. The point is then marked in the list of points, where "Not a point" takes it out. The doubt does not change the score, for real points look like that too now and then: only the order of the serves and the umpire's board leave a let out by themselves. |
| Points | `events.py`, `ending.py` | Whoever hit the last ball that bounced on the other half won the rally, whatever came next. But that last ball is the hardest to see, so six endings are played out from the last bounce read (left alone; given back in the net, out, or good; or that bounce was none: the ball was in the net or out) and compared with the ball seen. Their gap gives how sure the winner is. |
| The umpire's board | `board.py` | When it is in the picture (a flip board, a lit one, a banner), it is found without a click: two numbers side by side, or one above the other, that go up as a score does. On a television's banner, a player's games and points are told apart from the score. When two places look as good as one another, none is read. They are read twice a second by a small network taught only on numbers drawn in the kind of fonts boards use, heavy and narrow, or in seven segments (`board_train.py`; without its weights no board is looked for). It is a clue, not the truth: a player hides it, the umpire is late, or gives a point to the wrong player and mends it later. |
| Where the ball is shown | `whereabouts.py` | The track the reading starts from is a draft: it may go from our ball to another one within reach of a smash. Once the flights are read, the ball is what was seen beside them. Where nothing was, it was hidden: its place comes from the flight, and `tracks.npz` marks it `ball_guessed`, never `ball_seen`. Away from a well read flight nothing is made up: a move no ball can make, slow before and slow after, cuts the draft, and of two pieces that cannot be one ball the better one is kept, unless the other one falls as a ball in the air does (a serve's toss, say). Before a serve, the end of the toss is often hidden by the server: the fall seen is prolonged up to the stroke, and marked `ball_guessed` too. |
| Score | `scoring.py`, `who.py` | The rules, and a search of the most likely sequence of winners from what each rally says: who won it, which end served, which outfit stands at which end. A point the video does not show can be put back where the pause was long enough for it, a let or a rally of the warm-up left out; the owner's corrections are kept. |
| Strokes | `shots.py` | The side, from the body rather than from the ball, which is seen beside a player when it is in front of them: a forehand is prepared with the racket's shoulder drawn back and swung with the forearm pointing outwards, a backhand with that shoulder ahead and the forearm across the body. They are looked at during the quarter of a second before the contact: at the contact itself a fast forehand has already crossed the body. The racket hand is read from all the strokes. Then the kind, from the hand and the flight: the hand climbs through a topspin or a flick and stays level in a push or a block; the speed, how hard the ball dives, where and how soon after its bounce it was hit tell the rest. A stroke of which neither was seen well stays a "stroke". |
| Statistics, advice | `stats.py`, `advice.py` | Below. |
| Video | `hud.py`, `condensed.py` | Below. |

## What the figures mean

A point is read the way coaches read it, by the number of its last stroke (1 is the serve):

- **serve and attack** (strokes 1 and 3), **receive and attack** (2 and 4), **rally** (5 and more): the three-phase
  method (Wu Huanqun, 1988). For each phase, the share of its points that were won, and its weight in the match: the
  share of all the points it settled;
- **length**: 1 to 4 strokes, 5 to 8, 9 and more. Among elite players about two points in three end within four or five
  strokes, which is why serve, receive and third ball come first in the advice;
- **placement**: the half of the table in nine zones, short, half-long (whose second bounce would fall near the end
  line) and long, by left, middle and right of the player who receives. For each zone, how many balls and the share of
  points won. "The same serve" is the share of the serves that fall in the zone used most: a serve that can be guessed;
- **height over the net**, **distance from the table**, **metres run per point**;
- **start, middle and end of the games**, and the points played from 9-9 or when a game can end.

Every figure comes with the number it is out of. A rule of the advice says nothing on too few points: half the points
won on ten serves tells nothing. No study gives these figures for club players: the limits by level are ours, working
values that anyone can edit in `coaching.yaml`.

The **spin** is given as a direction only: lifted (topspin) or cut (backspin), from how hard the ball dives or floats
between the racket and its bounce (`shots.spin`). Nothing is said when the flight does not tell, nor for serves, whose
first flight is too short. It was compared with strokes labelled by eye from the player's movement, without seeing
what the analysis said:

| Strokes labelled | Lifted or cut by eye | Told right | Told the other way | Left untold |
|---|---|---|---|---|
| 95, on which the limits were settled (three videos) | 93 | 80 | 2 | 11 |
| 53 others, drawn afterwards (two videos) | 46 | 42 | 0 | 4 |

A ball **hit flat** is the weak point: of the 7 seen flat among the 53, 6 are told lifted. The eye is not a sure
judge there either, so flat is not a word the analysis uses. The eye could not tell at all for 44 of the 192 strokes
drawn.

**Turns per second** are not given: a camera at 30 or 60 pictures a second does not see the ball turn, and the figure
its flight suggests is several times below what is measured in professional rallies.

**Speeds** are those of the ball as it leaves the racket, from its fitted flight; they come from two bounces or
strokes a few tenths of a second apart, so expect a few km/h either way.

## The video

Drawn over the picture: the score, each player in their colour, with the games and who serves; the rally as it is played
(number, strokes, seconds, fastest ball); the ball's trail in the colour of the player who hit it last, dotted where the
ball was hidden and its place worked out; a ring lying on the table at each bounce; a small table that fills with the
rally's bounces; and, when the point ends, who won it, how and in how many strokes.

This HUD is set in a step of its own before the analysis, and again in the Export tab, which draws the video another
time without analysing it again:

- **Ready-made ones** (Full, Score only, Clean, TV, Coaching) say what is shown and in which style; colours, places,
  club and language stay as they are. One of your own is saved under a name for the next matches
  (`data/table_tennis/hud_templates.json`).
- **Style**: three themes (TV, e-sport, minimal), a palette or the colours of your choice (accent, panels, text, each
  player, the ball's trail), how opaque the panels are, their size.
- **Elements**: each panel and each thing written in it has its switch, and the score, the rally strip, the small table
  and the logo their place. Two panels put in the same corner are piled.
- **Club**: a name and a logo.

The preview is the real drawing (`hud_sample.py` calls the drawer of the video), on a picture of the video with a
made-up rally before the analysis, on a real point after it. The settings are in `hud.DEFAULTS`; those saved before
they were split (`summary`) are still read.

**The condensed match** (`condensed.py`): the Export tab also makes a video without the waiting, each point of the list
from one second before its serve to 2.2 seconds after its end, with its sound and the same HUD. It is drawn from the
video analysed and the results as they stand: a rally said not to be a point is left out and the score is the corrected
one. A correction or another HUD made afterwards does not change it; the page then says so and offers to make it again. A
point the analysis missed is not in it, and the page says how many the score tells are missing. It is kept beside the
whole video, as `condensed.mp4`.

## The 3D replay

Drawn in the browser from `match.json` and the players' tracks (`frontend/src/table-tennis/lib/world.ts` and `replay/`),
with three.js: the hall and the table are made by calculation, the players are one figure made from MakeHuman's (CC0, see
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)). What comes from the video and what does not:

| From the video | Made up to be likely |
|---|---|
| The ball's flights (dashed when they were not seen well), its bounces | The ball tossed before a serve; where it goes after the last event of the point |
| When and where each stroke meets the ball, its kind, its side, its speed, the racket hand | The gesture: a model stroke for each kind and side (`strokes.ts`), placed so that the blade meets the ball at that moment and place |
| Where the players stand | The steps, the stance, the limbs; the body is moved from its track when the ball would be out of the stroke's reach (by 31 cm at the middle stroke of a 47-point match, more than 73 cm for one in twenty) |

**The gestures.** A posture is a row of joint angles, each within what a joint can do (`body.ts`): the wrist bends 40° at
most. The racket is held in the hand, in the shakehand grip, and goes where the arm takes it. For every stroke the
posture nearest to the model gesture that puts the blade on the ball is searched, then the backswing, the contact and the
follow-through are joined from the hips to the wrist (`motion.ts`). The model gestures follow what competition players
do; they are not measured on anybody. On the same match, the 174 strokes meet the ball within a millimetre; the racket
goes into the table at 2 moments, by 5 cm at most.

**The figure.** `frontend/src/lib/figure/player.glb` (1.3 MB, fetched with the replay; badminton's players are the same) is made by
`frontend/scripts/player.mjs`, which says what it needs: MakeHuman's body, clothes and pictures, the hand closed on the
racket, the points tied to the bones of `rig.ts`, next to it. Changing the skeleton means running it again.

The players' looks are the same for everybody, in their colours. Their postures are read by the analysis (`tracks.npz`)
but only in the picture: they are not used here yet.

## The ball's network

WASB, a network that reads three pictures at once, with the weights that Kienzle et al. (University of Augsburg)
trained on 1080p table tennis matches ([KieDani/UpliftingTableTennis](https://github.com/KieDani/UpliftingTableTennis),
GPL-3.0). Three things learnt on the way:

- only the middle one of its three heat maps was trained: the first and the last say nothing, so each frame needs its
  own pass;
- its three pictures must be about a twenty-fifth of a second apart: closer, a ball tossed for a serve hardly moves and
  is missed;
- the ball must be about six pixels wide: a video of 1080 or 2160 lines is brought down to 720, or kept
  larger, up to 1080, when the ball would be smaller than that at the table's far end (`work_scale`).

When the table mirrors the light of a window, its surface gets as pale as the ball and nothing can be told over it
any more. The camera is still, so the bare table is known (the median of the last ten seconds): the surface is then
painted dark, and what differs from the bare table bright (`glare.py`). This is done only while the surface is that
pale.

## Finding the table

A network gives, for each of thirteen places of a table (its corners, the ends of its lines and its net), where in the
picture it could be. One place alone is often wrong; what is looked for is the table that explains them best together, a
rectangle of 2.74 by 1.525 m with its net, seen by an upright camera at a possible distance. The heat gathered by these
places, 13 at most, tells whether a table is there, and the corners are then put on its edges when they are seen.

A player often hides a corner, and a video may open on a close-up. So the page looks at up to eight pictures, spread
over the video, and proposes the one that shows the table best: of the table found in the most of them, the picture
where the least seen of its four edges is seen the furthest. It stops earlier when two pictures agree and one of them
shows at least 90 % of each edge, which takes two or three pictures when the camera does not move.

- **High confidence**: enough heat, and at least 65 % of each of the table's four edges is seen where the corners say.
- **Medium confidence**: enough heat, but the edges are partly hidden or too pale to be checked. The page asks to check
  each corner.
- **Too low**: nothing is proposed, the corners are clicked.

The network is the one of the ball with one picture in. Its table weights (Kienzle et al., same source) know tables as
television shows them. They were taught further by `find_table_train.py` on tables drawn in 3D over free photos, from any
side, height and distance, with people in front, and on the 15 `settings` photos of `table_photos.json`.

How far the worst corner is from where a person put it, as a share of the table's longest side; right is under 5 %.
First the whole search, as the page does it, on videos filmed indoors:

| Videos | Right on the first picture with a table | Right on the picture chosen | ... of which high confidence |
|---|---|---|---|
| 3 club matches from one hall | 3 of 3 | 3 of 3 | 3 |
| 7 free videos from elsewhere | 3 of 7 | 6 of 7 | 3 |

The free ones are a [league final](https://commons.wikimedia.org/wiki/File:2_tekma_finale_dr%C5%BEavne_%C5%BEenske_lige_v_namiznem_tenisu_Ravne_2015.webm)
of 25 minutes, where the first picture gave a table at the back of the hall, a training session, amateur games and two
newsreels, all from Wikimedia Commons. In the one missed, a tilted phone, nothing is proposed. A video of ten tables,
none more filmed than the others, was left out, and so were two that never show the whole table: nothing is proposed
there.

Then single pictures:

| Pictures | Right, high confidence | Right, medium confidence | Nothing proposed |
|---|---|---|---|
| 3 club matches, 20 pictures each | 57 of 57 | 3 of 3 | 0 |
| 13 free photos taken indoors | 3 of 3 | 5 of 9 | 1 |
| 23 free photos taken outdoors | 1 of 1 | 8 of 13 | 9 |

None of these taught the network. The mistakes seen on 15 of the photos (`checked`) helped to set how a table is chosen
among several and what "high" means, and 15 other pictures of the club matches helped to set the limits; nothing was set
on the 8 photos of `indoors`, the 13 of `control` or the free videos. A high confidence was never wrong here, but
outside the club hall it was only given seven times. What is still missed indoors: a corner hidden by a player when no
other picture shows it, a table that leaves the picture, a table side on and dark. Outdoor tables without a net are
mostly left to be clicked.

On a Mac (Apple GPU) a picture takes about a second and a half. `python -m
nitomatch.sports.table_tennis.find_table_check` measures the photos again, and a sheet with a `table` measures it on a
match ([Measuring a change](#measuring-a-change)).

## What was measured

Three videos were read by eye, point by point, and compared with what the analysis finds by itself. First the rallies,
as they are read in the picture:

| Video | Points with a rally | Winner right | Server right | Score read | True score |
|---|---|---|---|---|---|
| A hall, a phone behind the table, 10 min | 58 of 60 | 46 of 56 | 50 of 51 | 9-11 6-11 10-12 | 9-11 7-11 10-12 |
| A televised match, seen from the side, 21 min | 52 of 62 | 42 of 52 | 48 of 48 | 11-7 8-11 13-11 | 11-7 11-9 13-11 |
| One televised rally of 26 strokes | 1 of 1 | 1 of 1 | 1 of 1 | right | |

Then the match as it is shown, once the rules of the score have chosen the points among these rallies:

| Video | Points shown | Real points found | ... with the right winner |
|---|---|---|---|
| The hall, 60 points | 58 | 52 | 43 |
| The televised match, 62 points | 58 | 53 | 43 |

Three matches of one evening in a club were compared later with the board their umpire kept in the picture, read by eye:
it tells who won every point. The third match was kept aside to check, nothing was chosen on it:

| Match | Points with a rally | Winner right, the rally alone | ... with the score | ... and the umpire's board |
|---|---|---|---|---|
| Match 1 | 77 of 80 | 62 | 60 | 75 |
| Match 2 | 58 of 61 | 52 | 53 | 57 |
| Match 3, kept aside | 62 of 70 | 52 | 55 | 59 |

So 97 winners in a hundred with the board (191 of 197), 85 without (168). The truth being read on that same board, the
first figure also checks the board against itself; the second one does not. The eleven games have the right score with
the board, ten without (6 before): the search supposes that a video stops when its match is over. The three videos
show the same model of board, its numbers nine pixels tall: another one has only been tried on drawings. Their pixels
are not square, and these figures are read with the true proportions: with the numbers stretched as they are stored,
187 winners and 10 games are right. Looking for the board and reading it takes about a minute of processor for a match
of twenty-five minutes, spent while the graphics card looks for the ball.

So seven real points in ten are there with the right winner (with the RF-DETR detector of people, 41 and 39 winners
instead of 43 and 43: two in three). The settings were chosen on these videos: another one may
do better or worse. What to expect:

- **about four winners in five are right**, among the points found. Who won is decided by the last ball, the fastest and the worst seen of
  the rally: did it touch the table's edge, the net's tape, or nothing? The page marks the points it is less sure of;
  a click corrects one;
- **the score follows the winners**, so one or two mistakes can turn a close game over. Giving the real score of a game
  (below the video, `game_scores`) puts it right in a few seconds: the points that lead there are looked for. It is the
  score that is mended; which point was read wrong may still be guessed badly;
- **who serves is read well**, and so are the games' limits it settles;
- **a let is not always seen**: a serve that brushes the net without leaving its path, played on by both, looks like any
  other. From behind the table, a ball that is only slowed by the net hardly shows either. On the two matches looked at,
  three lets were known, all on the same one, and two raised a doubt. A let is only marked, and counts as a point until
  it is taken out, unless the serves or the board rule it out. A real point may be marked too;
- **what the video does not show is not found**: an edited match leaves points out. A point the score needs is put
  back, and shown as missed;
- **30 frames a second is little**: a smash crosses the table in four or five pictures, as a streak. Its bounce is
  then often guessed from its flight;
- **nine strokes in ten are found**, always given to the right player, in the rallies the app finds: see below;
- **forehand or backhand is nearly always right** when the picture shows it: 83 of 85 strokes on the four videos the rule
  was settled on, 30 of 30 on a match kept aside (28 of 30 before);
- **the kind is right more than four times in five**, serves left out: 86 of 102, and 30 of 35 on the match kept aside
  (52 and 21 before). A stroke counts as right when the kind is one of those a person watching it would accept. A flick
  is mostly called a topspin or a push, and drives and blocks are often mixed up;
- speeds have no truth to be compared with yet: they are estimates.

These come from 204 strokes of 40 whole rallies, labelled by eye by one person on five videos, four at 30 frames a
second and one at 60. The rallies were drawn among those the app finds, so a rally missed whole does not show here. Of
31 strokes, mostly short balls reached for over the table, the side could not be told, and they are left out.

## Measuring a change

A change of the detection, of the reading or of the score comes with its figures before and after
([development.md](development.md)). `evaluate.py` gives them: it compares an analysis with a sheet filled in by eye. What
it counts is said there; the comparison, the verdict and the tables are in `nitomatch/measuring.py`, for any sport.

```yaml
analysis: 49ffa71c5385        # the folder of the analysis, in data/table_tennis
name: The hall                # optional, for the report
complete: true                # every point is in the sheet: a point it does not have is a false one
games: [{near: 4, far: 11}]   # the final score of each game, by end of the table
board: true                   # an umpire's score board is in the picture
table: [[518, 542], [677, 565], [869, 509], [735, 501]]   # its corners in the video, in pixels, going round it
hands: {near: right, far: left}   # the racket hand of the players, by the end where each one starts
rallies:                      # times in seconds, in the part of the video that was analysed
  - {start: 28.96, winner: near, server: far, ending: net}   # ending: net, out, winner (not given back), serve_fault
  - {start: 34.88, winner: null}              # played, but no point: a let, the ball given back
  - {start: 104.0, end: 121.9, winner: far}   # a point known to be somewhere between the two
  - start: 146.5
    winner: far
    strokes:                                  # all the strokes of the rally, or none
      - {t: 147.25, player: near, side: backhand, kinds: [serve]}
      - {t: 147.87, player: far, side: null, kinds: [topspin, flick]}   # side not seen; either kind is right
      - {t: 148.4, player: near, pos: [0.46, -0.76]}   # where the player stands: metres, as `pos` in match.json
```

`near` and `far` are the ends of the table seen from the camera, whoever plays there. All but `analysis`, `start` and
`winner` (or `strokes`) can be left out: what a sheet does not say is not counted. Then, in `backend`:

```bash
python -m nitomatch.sports.table_tennis.evaluate hall.yaml --reread --save before.json   # the code before
python -m nitomatch.sports.table_tennis.evaluate hall.yaml --reread --against before.json   # after each change
```

```text
WORSE
worse  winner   -6 pp, 60 % (42.1 of 70) -> 54 % (37.9 of 70)
better kind     +20 pp, 25 % (5 of 20) -> 45 % (9 of 20)
same   found, false, strokes, invented, side, time
chance score    +2 pp, 47 % (29.4 of 62) -> 49 % (30.6 of 62)
```

The first line is the verdict, and so is the exit code: 0 nothing worse, 1 something worse, 2 not measured. `pp` are
percentage points.

**One measure alone is luck.** Move the ball by a third of a pixel, less than the network may be wrong by, and other
points change winner: on three matches, the same code gave from 139 to 166 points of 211 to the right player. A setting
chosen on one measure is chosen on that luck. So `--reread` measures 8 times, on detections moved by a little, the same
ones before and after, and tells the average: hence the decimals. A gap that is no larger than what the average may be off
by is told as `chance`, neither better nor worse. `--mistakes` lists those that more than half of the measures make.
`--times 1` is for a quick look, to be measured again.

1. **While working on the rallies, the strokes or the score**: `--reread`. It reads the rallies again with the code as it
   is, from the detections kept beside the analysis: no video, no model, no graphics card, about three minutes for three
   matches, and nothing is written in the analysis. The owner's corrections are left out, or they would hide the mistakes.
2. **To know why**: `--mistakes` lists the new ones with their time in the video (20 at most, `--mistakes 50` for more).
3. **Before the pull request, and for any change of the detection**: analyse the videos again in the app, and run without
   `--reread` (there, corrections count). It is one measure: small gaps say nothing. A `CAUTION` line says when `--reread` does not see the change.
4. **In the pull request**: `--table` prints the same figures as Markdown tables, the gain of each rate first. `--json` is
   for a script, and `--floor winner=70` fails when a rate is lower (or higher, for `false` and `invented`).

**The time counts as much as the figures.** Without `--reread`, it is that of the detection, nearly all of an analysis, in
seconds for a minute of video. With `--reread`, it is that of the processor to read the rallies, corrected by the time a
small work, always the same, takes at that moment: the same code took 63 s, then 246 s in the background, and 67 to 71 s
once corrected. A quarter more is *worse*. A line that starts with `?` is a time that is not compared: one of the two is
missing (an analysis older than this), was taken on another computer, or while other programs used two cores or more.
One same detection took 78 s, then 340 s that way. So close the other programs while a video is analysed, above all those
that use the graphics card: that is not seen here.

| Name | What it counts |
|---|---|
| `found` | the points of the sheet that the analysis shows, starting within 1.5 s |
| `winner` | those also given to the right player, **out of all the points**: a point missed counts against it |
| `false` | the points shown that are not in the sheet, or are no point (`complete` sheets only) |
| `score` | the points found that are shown with the right score, game included (`complete` sheets only; not when the players change ends within the last game) |
| `games` | the games with the right final score |
| `ends` | the points found that have each player at the right end: they change after every game (`complete` sheets of two games or more) |
| `board` | the points found before which the umpire's board was read with the right score (`complete` sheets with `board: true`). A board hidden all along, or an umpire who is late, counts against it: `--mistakes` tells which |
| `added` | the points the score adds for a rally that was not seen, though nobody played them (`complete` sheets only) |
| `unwarned`, `doubted` | the points given to the wrong player that the app does not mark as doubtful, of all those not marked; and the right ones it marks for nothing |
| `server`, `ending` | who serves, and how the point ends, of the points found |
| `hand` | the racket hands read right. A hand said by default counts as not read, and one given by the owner does not count |
| `strokes`, `invented` | the strokes found within 0.2 s and given to the right player; those that nobody played |
| `place` | the players placed within 30 cm of where their feet are seen, of the strokes found |
| `side`, `kind` | forehand or backhand, and the kind of stroke, of the strokes found, serves left out |
| `table`, `mistable` | the tables the setup page finds by itself, no corner further off than 5 % of the longest side; and the wrong ones it proposes. It is looked for in the video with the code as it is: not with `--reread`, and only for a camera that does not move, as the sheet gives one place. Few videos say little: measure the photos too ([Finding the table](#finding-the-table)) |

Keep one match aside, on which no setting is chosen: it tells whether a gain holds elsewhere. Sheets stay out of the
repository, as the videos do.


## Naming the players

The score is kept by side, so one answer decides who wins every point: which player starts at which end. The two
players are looked for in two steps.

**Who they are.** Up to eight pictures of the first minute of the part analysed are looked at (2 s after its start, then
8, 14, 20, 27, 35, 45 and 58 s), and the first one with a player at each end, and nobody else who could be, is shown.
When none is that clear, the best one is shown with a question. Both come from that one picture: they change ends after
each game, so two pictures could show the same person twice. When nobody is found at one of the ends, the question is
asked in words. A picture that shows something else than the one the table was confirmed on is left out: a broadcast
cuts to a coach, or to the public.

**Their faces.** The camera is behind one of them. So a picture where the face is seen is then looked for, for each of
the two apart, every two seconds for a minute and a half. Somebody is taken for the player when standing at the same end,
in an outfit close to the player's and further from the other's. After a change of ends, or with two outfits alike,
nothing passes, and the first picture stays. It takes at most 15 s, and the names can be written meanwhile.

On three club matches filmed by a fixed camera, from 400 starts drawn at random in each, with the people found by the
analysis:

| | |
|---|---|
| Searches that show two players | 1,054 of 1,200 (88 %) |
| Players put at the right end | 2,108 of 2,108 |
| Both faces seen, in the first picture | 56 of 1,054 (5 %) |
| Both faces seen, once looked for | 935 of 1,054 (89 %) |
| Still the same person | 2,108 of 2,108 |

Each player shown was compared with the one followed by the analysis; those it could not settle, near a change of ends
or away from the player followed, were checked by eye (53 of 2,108). A first name goes under the wrong face when the
video starts just before a change of ends (0.4 % of the starts): the time of each picture is written on it.

## The time left

`pace.py` works it out while an analysis runs, from the speed this computer goes at; no duration is written in the code.
The steps to come are taken from the last analysis made on the computer, kept in `data/table_tennis/pace.json` in
seconds per billion pixels of video. The step running is timed on what it has done so far, once 3 % of it is done. As it
does not go evenly, the last analysis counts too near its start, unless this one is 1.5 times faster or slower. On a
computer's first analysis those steps are not known, and the app says "at least". `GET jobs` and `GET jobs/<id>` give it
as `left`: `{"s": seconds, "sure": false}` when it is a least, with `s` null when nothing can be said yet. `left` is null
when nothing is timed.

## Files of a job

In `data/table_tennis/<job>/`: `job.json`, the video (`input.*`), `trim_*.mp4` (the part analysed), `people.pkl`,
`ball.npz` (detections, the camera's movement), `tracks.npz` (the players and the ball in time),
`events.pkl` (the rallies read, so that a correction takes a second or two), `match.json`, `output.mp4`.

## API

Under `/api/table-tennis`: `GET/POST jobs`, `PUT jobs?name=` (the video as the body of the request), `GET/DELETE jobs/<id>`, `thumbnail`, `frame?t=`, `POST table/snap`,
`POST table/find` (the table looked for in one more picture: `{"start"}`, the time of the first one, then with the `looked`
and `seen` of the last answer, and `refused`, places in `seen`; answers `{"looked", "of", "seen", "best", "done", "more"}`,
`best` being the place in `seen` of the one to propose, or null),
`POST players/find` (`{"corners", "corners_t", "start", "end", "refused"}`: the two players at the start, `{"found":
{"t", "clear", "players"}}`, where `players` is the one at end 1 then at end 2, `{"t", "box"}`: what to show of the
picture at `t`, `[x, y, width, height]` in pixels of the video, and `refused` the times of the pictures not to propose
again; `found` is null without them; with `found_t`, the `t` of an answer, their faces are looked for),
`POST start` (the settings; `corners_t`: the time of the picture the corners were placed on, `hands`: only the players
whose hand is given), `POST correct` (`point_overrides`, `names`, `score_start`, `games_to_win`, `points`,
`end_at_start`, `level`, `hands`, `hud`, and `game_scores`: how the video's first games ended, `[[11, 7], [9, 11]]`),
`POST render` (the video drawn again; `{"hud"}` to change its look), `POST cancel`, `video`, `source`, `analysed`, `match.json`,
`tracks?t0=&t1=&every=`, `POST hud/preview?t=` (the HUD on a real picture of the analysed match),
`POST hud/sample` (`{"corners", "t", "hud", "names", "games_to_win", "points", "scene"}`: before the analysis, with a
made-up rally, or the end of a point with `"scene": "point"`), `bundle` (the analysis without its videos, to open elsewhere).

`POST import/local` (`{"bundle", "video", "name", "replace"}`) makes a job of a bundle, its video read where it is, in
the data folder or a folder given with `NITOMATCH_VIDEOS`. Run as a service, the app also puts on the table's edges the
corners of a video lent by a link: `POST table/snap/lent` (`{"url", "t", "corners"}`), finds its table:
`POST table/find/lent` (`table/find`'s body with `url` and `duration`), its players: `POST players/find/lent`
(`players/find`'s body with `url` and `duration`), and draws the HUD on it:
`POST hud/sample/lent` (`hud/sample`'s body with `url`).

`GET/POST hud/templates` and `DELETE hud/templates/<name>`, beside the jobs: the HUDs saved by name.
