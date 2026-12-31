# Padel analysis: technical notes

Padel doubles filmed with one camera behind a back glass: the four players and the ball followed, the points found with
their shots, the score kept by the rules, the glass a ball came off when the video shows it, statistics by pair, and a
video with the score and the shots drawn over it. **Beta**: read the points again before relying on them.

Padel is the tennis engine ([tennis.md](tennis.md)) on another court. `backend/nitomatch/sports/padel` holds only what
differs: its `__init__.py` adds tennis's folder to the package's path, so that `padel.events` is tennis's `events.py`
loaded a second time with padel's court, constants, caches and routes. Both run in the same process without touching
each other; the shared files say `if PADEL` where the games differ. The two folders go together. No model of its own: the
ball is found by WASB's tennis weights, the players by the shared pose detector. Results follow
[`schema/padel.match.schema.json`](../schema/padel.match.schema.json).

## The journey of a match

In the app, under **Padel** (`/padel`):

1. **Send a video.** From behind the back glass, up high if possible, no zoom and no change of shot, the court and the
   overhead gestures in the picture. Keep the sound: it times the contacts.
2. **Prepare.** The court is found by itself and proposed: say yes, ask for another picture, or mark by hand the ends of
   the two **service lines**, at the foot of the side walls: near left, near right, far right, far left. The near back
   glass is often out of the picture: the court is worked out from the 10 × 13.90 m between these lines. With a
   wide-angle camera the lines look curved: only their ends matter. Then the part to analyse, the four players, each
   named under their picture with their racket hand (a pair is called after its two players), the format and the score
   at the start. A hand that is not given counts as the right one.
3. **Choose the HUD** in its own step, with table tennis's designer: ready-made HUDs, theme, colours, what is shown and
   where, the club's name and logo. The picture shown is drawn by the engine on your video, with a made-up rally. A HUD
   can be kept by name, with this computer's data. It can be changed after the analysis, from the Export tab.
4. **Correct.** "Points to review" keeps the doubtful points and those the video cuts off. A click on a time plays the
   shot; its name can be changed, which changes neither the server nor how the point is cut. The winner is corrected apart.
   Draw the video again from the Export tab to have the corrections on it.

## What differs from tennis

| Part | Code | What it does |
|---|---|---|
| Court | `anchors.py`, `tennis/court.py` | 10 × 20 m, service lines 6.95 m from the net, the corners worked out from the service lines. |
| Finding the court | `find_court.py` | No model: the camera is searched for whose view of a padel court (service lines, centre line, net band, sides, end of the floor) falls on what the picture shows. |
| HUD | `hud.py`, `hud_sample.py` | Table tennis's overlay (`table_tennis/hud.py`), told what a padel match is: sets, a small padel court, the shots' names over the hitter; and under each player a halo, with a tag (name, energy) at the feet or over the head. |
| Who is who | `people.py` | Which of the two partners each track follows, all along: their outfits, their side of the court, and the cost of changing. It gives each shot its player, so its racket hand, and each player's metres, shots and energy. |
| Serve | `contacts.py` | Low, behind the service line, the server running in, the receivers back: this takes the place of tennis's toss. |
| Glass | `glass.py` | Between a bounce and a shot, the direct flight is compared with one reflected on a side or back glass, or on two; the reflection must fit clearly better, with the ball seen on both sides of it. Also: the ball and its reflection meeting on a side glass, the ball's apparent size peaking at the near back glass. |
| Shots | `contacts.py`, `tennis/shots.py` | Tennis's kinds, plus a `variant`: off the glass, double glass, bajada, bandeja. Estimates. The víbora is only given by hand. A variant counts in its family and is listed under it. |
| Lost balls | `rallies.py`, `contacts.py` | Rallies put back together when a player or the ball leaves the picture. |
| Edited films | `highlights.py`, `broadcast.py` | A film cut at each point is read shot by shot. |
| Television score | `broadcast.py` | On **two** broadcast layouts, known by the place and colour of their cells, a change of the score tells who won the point. Any other layout is left aside. A correction always wins over it. |
| Advice | `advice.py` | One piece only for now: how often the pair plays from the net. |

## What is measured

Three films: a FIP Finals broadcast, an edited summary of a P3000 final, an amateur match. What was seen by eye is in
`scripts/padel_review.json`; a point is found when its interval and the true one overlap by half (intersection over
union), a shot when it is within 0.3 s, and its family is then compared. Shots that were not annotated are not judged.

| Clip | Points found | Extra | Winner right | Shot family right |
|---|---|---|---|---|
| FIP, 100 s from 30:40 | 3 of 3 | 0 | – | 17 of 17 |
| P3000, 100 s from 14:00 | 6 of 6 | 1 | – | 7 of 10 |
| Amateur, 100 s from 62:40 | 4 of 5 | 1 | – | 13 of 16 |
| FIP, 140 s from 39:00, score read | 5 of 5 | 0 | 4 of 4 | 5 of 5 |
| P3000, 140 s from 17:00, score read | 10 of 10 | 0 | 9 of 9 | 8 of 8 |
| Amateur, 140 s from 56:00 | 7 of 7 | 0 | 3 of 3 | 9 of 9 |
| FIP, 180 s from 45:00, score hidden | 8 of 8 | 0 | 6 of 7 | 31 of 32 |
| P3000, 180 s from 8:50, score hidden | 12 of 13 | 1 | 10 of 12 | 33 of 33 |
| Amateur, 180 s from 58:50 | 7 of 7 | 0 | 3 of 3 | 21 of 22 |

Winners are out of those that could be told by eye. "Score read": the engine knows this broadcast's scoreboard and used it, so
these winners say little of the rallies; "score hidden": it was masked first.

**These clips were used to set the engine**: they say nothing of a match it has never seen, where it will do worse.
One extract set aside has been tried since, 85 s of the FIP broadcast from 15:00, three points read off the television
score. It is too short for a rate, but it shows what to expect:

- the first point was not found, the second was found from its middle (6 s late), the third whole;
- the two winners found were right, with YOLO as with RF-DETR, which gave the same points;
- the same extract compressed to 0.9 Mb/s (1080p) gave **both winners wrong**, each said to be sure (0.93): the last
  shots were lost. Send the camera's own file, not a copy made small by a messaging app;
- the scoreboard was not read: in the first set this broadcast's has one column less than the layout known.

Replay a measure with `python scripts/padel_review.py p3000_180 P3000.json fip_180 FIP.json amateur_180 Amateur.json`
(the clip's name, then its `match.json`).

**The double glass was never confirmed on a real shot.** On simulated flights seen whole, with known ends
(`scripts/padel_corners.py`), 1,305 of 1,571 get the right order, but 183 of 388 from the P3000's camera.

### The court found by itself

On the three films, looked for as the app does (a few pictures along the video), it was right each time, within 1 % of
the picture's width, after two or three pictures. Picture by picture, on 14 per film with mirrored, cropped, recoloured
and small copies: 39 of 42 proposed, the worst 1.8 % off; the three left out were two statistics screens and one tight
crop. On 15 pictures of badminton, table tennis and tennis, nothing was proposed.

**Only three courts, and the rules were set on them**: another club, another floor or another camera can do worse. That is
why nothing is settled without a yes. It takes 3 to 10 s per picture on a processor.

### Telling the partners apart

On seven extracts of the three films, the colour of the shirt seen in the video was compared with the name given to each
of the two near players: 663 of 667 right. The rules were set on these same extracts. Partners dressed alike are told
apart by their side of the court only, and may be taken for each other after they cross.

**The energy is an estimate, not a measure of effort**: 0.5 for a metre, 1.5 for a shot, given back at rest at 1.6 a
second, with a ceiling that comes down over the match (`people.py`, `energy`).

## What is still weak

- glasses seen badly: several panes, the wire fence, reflections, a ball that leaves the picture. When the pane is not
  seen, `wall` is `unknown` and no time is given;
- replays, slow motion and changes of camera angle can cut a rally or add one;
- who won a point, without a known scoreboard: check it, even where the engine does not list it as doubtful;
- speeds and heights after a glass were not checked;
- singles are not offered.
