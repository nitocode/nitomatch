# Badminton engine: technical notes

> Detailed notes on the badminton analysis engine. Overview: [README](../README.md);
> installation: [install.md](install.md); multi-sport organisation:
> [architecture.md](architecture.md).
>
> The engine code still lives in the Python package `nitobad` (`backend/nitobad/`), which
> will become `nitomatch.sports.badminton` (see the architecture).

## Features

| Phase | Content | Status |
|---|---|---|
| 1 — HUD & tracking | Court calibration (4 corners + automatic fit to the lines), pose detection on the GPU (YOLO or RF-DETR), badminton-specific player tracking, court map (with an optional rally path: a numbered dot per shot, an arrow following the shot in flight, then a thin line), ground rings, labels, player cards, speed / distance / energy, doubles formations, HUD video | ✅ |
| 1b — Movement stats | Distance, speeds, sprints, front / middle / back zones, heatmap, % front-back / side-by-side | ✅ |
| 2 — Shuttle & shots | Shuttle tracking (TrackNetV3), hit detection, shot and rally counts, landing (in / out / net), score, shuttle speed, shot type, correction of a rally's winner and of its shots beside the video | ✅ |
| 2b — 3D flights | 3D camera calibration (corners + net tape), physical fit (gravity + drag) of every flight: unseen landings, height above the net, apex, true speed; shadow, height and predicted landing in the HUD | ✅ |
| Custom HUD | 4-step setup wizard (court, players, HUD, analysis); HUD designer with a live preview (the real render on a frame of the video): 3 themes (e-sport, TV, minimal), colours (accent, panels, text, shuttle, players or teams), opacity, size, ~20 elements that can be switched on and off, position of the top bar, map and cards, club name and logo; ready-made presets and saved club presets | ✅ |
| 3 — Coaching | Explanation of every point (winner, forced or unforced error, and its cause: lift too short, net shot too high, area left open, wrong formation, late start...), priorities and strengths per team, card per player (lift depth, height at the net, overhead contact, knee bend while waiting, footwork, first step, split-step, racket up), doubles rotations; reason for the point in the HUD banner | ✅ |

## Usage

```powershell
.\start.ps1
```

- API: <http://localhost:8000> (FastAPI, docs at `/docs`)
- Interface: <http://localhost:5173>, then **Badminton** (<http://localhost:5173/badminton>)

Import a video, then follow the 5-step wizard:

0. **Clip** (optional): keep only the part to analyse (start and end of the match), to
   skip the warm-up or breaks;
1. **Court**: click the 4 corners of the court, going round it: bottom left and bottom right
   (the baseline nearest the camera), then top right and top left (the far baseline); starting
   with the far baseline works too, side A is then the far half; a corner the camera does not see is placed by eye in
   the margin around the picture, then dragged or nudged pixel by pixel with the arrow keys or
   the buttons under the picture) → **Fit to the lines** (light or dark lines, e.g.
   the black lines of a multi-sport hall) → check that the dotted blue net (3D model)
   follows the net tape, otherwise adjust it with the slider;
2. **Players**: singles or doubles, **Detect the players**, player and team names. When
   a box is on somebody else (a spectator behind a baseline, an umpire, a line judge),
   click the right player, shown in a dashed box: they take its place (in doubles, click
   the wrong box first). The analysis starts from the very people shown;
3. **HUD**: start from a preset (Full, Score only, Clean, TV, Coaching) or a saved club
   preset, then set the theme, colours, elements shown, layout, club name and logo. The
   preview is the real HUD render on the chosen frame, with a simulated rally (shuttle in
   flight or end of the point);
4. **Analysis**: shuttle analysis, starting score and, when known, the final score or the
   whole score sequence ("1-0 1-1 2-1 ..."): the analysis must then reach it or follow it
   point by point → **Generate**.

Analyses run one at a time, in the order they were started. **Cancel the analysis**, on
the page of an analysis or in the list, stops one that is waiting or running, at any step
and within seconds, and the next one starts. The steps that had finished (player
detection, shuttle tracking) stay cached, so starting it again carries on after them. An
analysis that already had a result shows that result again, and the settings of the
cancelled run are offered when it is started again. Deleting the analysis in progress
cancels it first.

What you enter is kept in the browser until the analysis starts.

After the analysis, the **HUD video** tab lists the rallies beside the video. Click a rally to
watch it; its pencil corrects who won the point (or that there was no point) and, shot by
shot, who hit and which shot it was. **Names and score**, in the same column, changes the
names, the score at the start, the final score or the whole score sequence. The winner of a
rally can also be changed in the **Rallies & score** tab. The changes wait in a bar ("2
changes to apply · about 11 s") and are kept in the browser until **Recompute**: the score,
the statistics, the coaching and the 3D replay are computed again from the detections kept
aside (players and shuttle), without reading the video, in seconds where the analysis took
minutes. The HUD video is not drawn again by itself: a line above it says when it still
shows the results from before, and **Draw the video again** brings it up to date while the
results stay on screen (more corrections can be prepared meanwhile). Computing
an old analysis again applies the rules of the version installed: results can change beyond
what was corrected.

The **Coaching** tab gives each team's priorities, the explanation of every point and a
card per player; every tip links to the moments of the video it is based on (▶).

### Command line

`analyse.ps1` / `analyse.sh` run the engine without the interface
(`backend/nitobad/cli.py`): what is not given as an option is asked, and the court corners
are clicked in a window (typed on a machine without a screen). The options are listed in
[install.md](install.md#command-line).

```powershell
.\analyse.ps1 C:\videos\match.mp4 --mode doubles --init-time 10 --final-score 21-15
```

`--library` writes the analysis as a job of the web app (`data/jobs/<id>/`), so that the
rallies can be corrected and the 3D replay opened there.

## Engine modules

```
backend/nitobad/
  court.py         BWF court model + image <-> metres homography
  court_detect.py  fit of the corners to the painted lines (top-hat + local search)
  detect.py        pose (GPU; YOLO or RF-DETR, see detectors/), ground contact point, colour descriptor
  steady.py        a camera that moves a little: every frame placed on the floor of the court, the
                   video written again on one still view before anything is detected
  tracker.py       offline tracking: N fixed players per side, nobody crosses the net,
                   Hungarian assignment (ground distance + appearance), forward/backward passes,
                   then partners exchanged by the tracker get their names back (outfits, Viterbi)
  ends.py          the players changing ends between games: found from what they wear
  analysis.py      track cleaning (jumps, outliers), speeds, energy, zones,
                   doubles formations, stats JSON
  shuttle.py       TrackNetV3 (median background + 8-frame windows, temporal ensemble, InpaintNet)
  camera.py        3D camera: focal length (homography, then net tape), pose (planar PnP)
  trajectory.py    shuttle flights in 3D: gravity + drag, batched Levenberg-Marquardt
  events.py        hits, rallies, landings, points, score, shot speed and type
  scoring.py       whole-match score decoding with the rules of the game
  serving.py       who serves, from the way the players stand at every serve of the match
  sound.py         shots heard on the sound track, when they agree with those that are seen
  coach.py         coaching: point explanations, posture, movement, rotations
  tactics.py       coaching, the choices: return of serve, who lifts first, high shuttles,
                   positions, game plan against the other side, level of each player
  replay.py        3D replay scene (players and shuttle in metres)
  hud.py           HUD render (OpenCV + Pillow text sprites): themes, colours, elements, logo
  hud_preview.py   live HUD preview: real render on a frame, simulated rally
  pipeline.py      still view -> detection -> shuttle -> tracking (+ zoomed detection of small or lost
                   players) -> events -> render (ffmpeg)
  jobs.py, api.py  job queue (one analysis at a time, cancellable) + REST API
  cancel.py        cancelling an analysis: a token set by the queue, checkpoints in the long loops
  outputs.py       result files written under temporary names, put in place together at the end
frontend/          Vue 3 + Vite + vue-i18n (FR/EN)
knowledge/         badminton knowledge base (shots, positioning, posture, thresholds and
                   FR/EN coaching texts in coaching.yaml, editable)
```

### Technical points

- **Corrections** (`jobs.py`, `pipeline.py`, `events.py`): `POST /api/jobs/{id}/correct` takes
  only what the owner can say after the analysis (`rally_overrides`, `hit_overrides`, names,
  score at the start, final score, score sequence) and runs the pipeline with `render=False`:
  detections and shuttle come from their caches, events, statistics, coaching and replay are
  computed again, and `output.mp4` is kept as it is. The job remembers the settings its video
  was drawn with (`video_settings`) and is `video_stale` when they differ from the settings of
  its results; `POST /api/jobs/{id}/render` draws the video again (`redraw` on the job: the
  interface keeps the results on screen while it draws). A correction that fails or
  is cancelled leaves the previous results and their settings (`correct_error` says why).
  `hit_overrides` is keyed by the frame of the hit (`{"1234": {"shot": "push", "pid": 2}}`) and
  applied after the rules have named the shots; such a hit is `reviewed` in `stats.json` and in
  `match.json`. `stats.timings` (`analyse_s`, `from_cache`, `render_s`) is what the interface
  uses to announce how long the next correction will take.
- **Cancelling** (`cancel.py`, `jobs.py`): nothing is interrupted from outside. The queue
  sets the token of the running job; the loops over the frames (detection, shuttle,
  takes, zoomed detection, render), the score decoding and the 3D fits call
  `checkpoint()`, which raises `Cancelled`, and the analysis unwinds through its `finally`
  blocks (ffmpeg stopped, video files closed, GPU cache given back). The token is declared
  around the run by the worker thread rather than passed down every signature: the score
  decoding and the 3D fits sit many calls below the pipeline. `POST /api/jobs/{id}/cancel` answers at
  once: the job is `cancelling` until the pipeline has stopped, then `cancelled`, or `done`
  again with its previous result. That result is whole because `stats.json`, `tracks.npz`,
  `scene.npz` and `output.mp4` are written under temporary names and renamed together once
  the video is complete (`outputs.py`). An analysis started from the command line with
  `--library` runs in another program: the app answers 409 to a cancel or a delete of it,
  and Ctrl+C in its terminal stops it, without leaving half a result either.
- **Corner order**: the 4 corners can be clicked in either direction. Clicked the other
  way round, they gave a mirrored court (left and right swapped on the HUD map and in the
  3D replay, 3D camera "flipped"): seen from a camera above the floor, a proper court
  frame turns clockwise in the image, and `Court` swaps the two corners of each baseline
  when it does not. Players keep the numbering seen when the names were entered (left to
  right in the click order), so every name stays on the right player.
- **Ground position**: a player's position = their ankles projected through the court
  homography. When a player jumps (smash), the feet leave the floor: these short dips of
  the vertical coordinate are removed (morphological closing), then the speed is capped
  at 6.5 m/s.
- **Player identity**: the number of players and their side of the net are known;
  assignment is done frame by frame with a distance + shirt/shorts colour cost, starting
  from a reference frame where everyone is visible. On that frame, the people with their
  feet in the court's lines are taken first, then those who move (half a second before
  and after), and the detector's confidence only comes after: a spectator standing
  right behind a baseline is often seen more surely than a player. The players chosen in
  the setup (`player_boxes`) win over all that. During the tracking, somebody standing
  more than 0.75 m outside the lines (`TrackerConfig.play_margin`) is only followed as a
  player who walked there: a player lost for more than a quarter of a second is taken
  back in the lines, never on a line judge, an umpire or a spectator standing nearby.
- **Hits**: a sudden change of direction of the shuttle (including on both sides of a
  short occlusion at contact) within racket reach of a player; the shuttle's direction of
  travel (towards side A or B) separates players who overlap on the image; two hits in a
  row by the same side imply an unseen hit by the other side, which is deduced ("?").
- **Shots that are heard** (`sound.py`): the sharp sounds of the sound track (1.5 to 8 kHz, 9 dB
  above the second around) are compared with the hits that are seen. When enough of them have
  their sound at one same delay, the video lets its shots be heard: 67 % of the hits seen on a
  broadcast singles, 54 % on a broadcast doubles, 33 % on a singles filmed from a corner of the
  court; 14 to 19 % in halls full of other matches, where the sound is then not used at all. An
  unseen hit is put on the loudest sound between its two neighbours instead of half way, and the
  shot before it gets its flight time. Measured by hiding hits that were seen: put back within 0.1 s
  of their true time 70 % of the time instead of 12 % (broadcast singles), 43 % instead of 27 %
  (broadcast doubles). It adds no hit: shuttles that appear next to a player without a turn were
  tried as hits, and none of them was heard.
- **Landing and point**: a still shuttle that nobody holds is on the floor, so its
  projection through the homography gives the exact position: in, out or net (shuttle
  fallen back on the hitter's side). When the landing is not seen (or only computed
  without certainty), the point goes to the side that serves the next rally (rally-point
  scoring: the winner serves); for the last rally of the video, to the last hitter,
  marked "estimated".
- **Point attribution** (`scoring.py`): the whole match is decoded at once (dynamic
  programming, most likely sequence of points) with the rules of the game. The winner of
  a point serves the next one. The server serves from their right court when their score
  is even, from the left when it is odd, and the receiver stands in the diagonal court
  (so also "their" right or left). The court is read from the position of each front
  player relative to their partner behind them, at the moment everyone stands still
  before the serve.
  - In doubles, the rotation is an independent check: the two players of a side only
    swap courts when their side scores on its own serve, so who is on the right at each
    serve reveals a point that was missed or counted twice (a spontaneous swap, common
    among recreational players, stays possible but costs a lot).
  - Serve setups (one player near the short service line, the partner behind on at least
    one side, everyone still) are read from player positions alone: they confirm that a
    short rally is a real point (when it comes long enough after the previous one) and
    reveal points whose shuttle was never seen.
  - In singles the setup has its own rule: the receiver waits in the middle of the court
    (up to 5.6 m from the net), the two players stand on either side of the centre line
    (diagonal service courts) and both are still for a full second; the setup ends when
    one of them moves off, at the serve. Somebody picking up the shuttle while the other
    one waits is no longer taken for a setup. Such a setup is almost always a serve, so
    it counts as a likely point even when no shuttle is seen after it, a rally that
    starts at one is almost surely a point, and one seen while a rally is said to go on
    means that rally was over. A first hit seen more than 1.2 s after the serve says
    nothing about who served (shots were missed before it).
  - The server is also recognised by the shuttle in hand: the shuttle detected against
    the wrist of a front player just before the first hit (27 right, 0 wrong, 7 with no
    clue out of 34 serves); it is often the only sign of the serve when the hit itself
    goes unnoticed. Hand height (receiver with the racket up, server with the hands at the
    waist) only separates server and receiver for players seen from the front: it is not
    used.
  - The way the players stand tells the server when the serve is not seen (`serving.py`). A side
    stands the same way every time it serves from a court: the serve setups of the match are
    gathered by likeness, for each side (joints and place on the court). A group has one server and
    one service court; the rules tie the groups together (a side changes courts between one of its
    serves and the next one), and each rally brings weak clues that its whole group shares: where the
    first flight of the shuttle comes from (right about 3 times in 4), the first shot seen, the
    shuttle in a hand, how the rally ended. How far each clue can be trusted is read on the video
    itself. Solved by belief propagation; used only when no other set of servers is about as likely.
    On 119 serves whose server was read by eye or on the TV scoreboard (seven sets of four videos,
    two of them broadcast), 110 servers are right, 78 without it. The settings were chosen on 100 of them; on
    the 19 others, never used for that, nothing changes: 17 right with or without.
  - Other inputs: end-of-rally clues (landing seen, 3D flight), the probability that a
    short rally is a real point or the shuttle sent back to the server (which then goes to
    the winning side), points missed entirely, the end of a game at 21 (30 at most; a game
    cannot end on a point followed by a real rally less than 30 s later, since players
    rest and change ends between games), an unknown starting score when the video starts
    mid-game and, optionally, the final score or the full sequence given by the user.
  - A long rally (3 hits or more) after a serve setup is almost certainly a point:
    dropping it costs a lot, which stops the decoder from "repairing" a misread winner by
    erasing two points that were seen correctly.
  - Every score is searched at once with arrays, far faster than state by state (52 s -> 0.3 s
    on five minutes of an edited match), and nothing is dropped on the way: a final score given
    by the user is reached however unlikely the clues make it, when enough rallies were found (up to
    two missed points are added before a rally, three after the last one).
  - On 8 min of doubles with the real sequence (37 points): with nothing given, 1
    difference from the real sequence, on the last point (14 with the former local rule);
    with the final score, 0; with the sequence, 0. The last point of a video has no next
    serve to confirm it: giving the final score removes that doubt.
  - On two games of singles between beginners, filmed with a wide-angle camera in a corner
    (the shuttle seen on less than 20 % of the frames, many points over in two shots) and
    watched serve by serve (37 points): with nothing given, 36 points found, none in
    excess, 32 winners right, scores 15-3 (real 15-3) and 14-4 (real 15-4). With the setup
    rule of doubles: 20 points found, 3 in excess, 13 winners right, scores 4-3 and 14-2.
    The service court read from the players was right for 36 of the 37 serves (the players
    served once from the wrong court).
- **Robustness**: two analyses of the same video (the original, and a cut and re-encoded
  copy) give shuttle tracks that differ on 2 to 3 % of the frames, enough to make short
  rallies disappear. Tested on those two tracks and 22 noisy copies (2 to 6 % of the
  shuttle frames removed at random): with nothing given, 1.1 differences on average and 1
  in 23 cases out of 24 (before: 2.4 on average, up to 7); with the final score, 0 in all
  24 cases.
- **Sound is not used** for the score: in a hall where several courts play at the same
  time, the phone microphone hears about 60 % of our hits, but during our rallies only
  ~30 % of the "taps" heard come from our court, and their loudness does not separate
  them (measured on 2 min, stereo audio track of a phone). It could help on a court
  alone, or with a microphone placed near the court.
- **Other courts**: a piece of shuttle track is only kept if it passes within racket
  reach of one of our players (or starts or ends there), stops on the floor of our court,
  or extends a piece already kept; shuttles from neighbouring courts are ignored, and the
  HUD reticle only shows during our rallies. Only the players on our court are tracked.
- **Shuttle speed**: with quadratic drag (terminal speed ≈ 6.7 m/s),
  x(t) = L·ln(1 + v₀t/L), L = v∞²/g ≈ 4.6 m. The distance flown between two hits and the
  flight time give v₀ = L(e^(d/L) − 1)/t.
- **3D camera**: the ground homography gives the focal length (orthogonal rotations,
  principal point at the image centre); it is refined by searching for the focal length
  whose projected net top (1.55 m at the posts, 1.524 m at the centre) falls on the white
  tape of the median background image. Pose by planar PnP on the 4 corners.
- **3D flights**: between two hits, the shuttle only undergoes gravity and quadratic drag
  (a = g − |v| v / L). The 6 parameters of a flight (start position and velocity) are
  fitted so that its projection matches the 2D detections, with soft priors: start within
  racket reach of the hitter (height by contact type, < 1.15 m on a serve) and arrival
  towards the receiver. Gravity gives the scale, so the depth, even with a single camera
  (as in MonoTrack). Exact integration by splitting (drag then gravity), error < 2 mm; all
  initialisations are optimised in one numpy batch (~70 ms per flight). A flight is only
  used when reliable (enough observations, error ≤ 6 px, consistent start).
- **Unseen landing**: the last shot is extended to the floor (including a second fit that
  starts from the first observation, insensitive to the exact time of the hit). It is
  only used when its descent was seen low enough (≤ 1.2 m): passing under the tape = net,
  otherwise in / out from the lines.
- **Shot types shown**: short serve, long serve ("serve" when the length is not known),
  smash, half smash, kill, clear, drop, cut slice, reverse slice, drive, push, block, lift,
  net shot, spin net. The rules find the stroke (`Hit.shot`, the `detail` field, which the
  coaching reasons on); four finer names are read on top of it (`Hit.variant`,
  `EventAnalyzer._variants`) and shown instead: a **half smash** is a smash below 70 % of
  the speed of the player's two fastest ones (or below 150 km/h); a **slice** is a drop
  sent cross-court from the forehand side, a **reverse slice** one sent cross-court around
  the head; a **spin net** is a straight net shot that would fall within 1.3 m of the net.
  Nothing sees the racket face or the spin of the shuttle: slices and spin nets are named
  from the flight (a drop only goes cross-court when the strings cut across the shuttle; a
  net shot that tight is brushed). The six families (smash, drop, lift, drive, the two
  serves) remain for the smash radar and the smash speeds (`Hit.kind`).
- **How a shot was played** (empty when the picture does not tell):
  - *racket hand* of each player: the wrist nearest to the shuttle on their hits, right
    unless the left one clearly wins (at least 4 hits and 1.5 times the right ones);
  - *side of the stroke* (forehand, backhand, around the head): where the shuttle is
    against the hitter's body, for a player facing the net. One camera pins the shuttle
    down across its line of sight only, so this is read where the viewing ray passes the
    player when the camera looks along the court (behind a baseline), else from the fitted
    3D flight, else not given. Above the head on the other side: around the head, or a
    backhand when the shoulders are seen the other way round (back to the net);
  - *course*: straight (under 1.3 m across the court from where it was hit to where it was
    taken or landed), middle (ends within 0.8 m of the centre line) or cross;
  - *contact height* against the net tape: high (1.5 m and more), mid, low (under 1 m), very
    low (under 0.5 m), from the 3D flight or the viewing ray at the player;
  - *jump* on overhead strokes: the lower ankle against an ankle standing where the player
    is on the floor (15 cm at least).
- **A camera that moves a little** (`steady.py`): a phone clamped to a balcony that slides, a
  tripod somebody bumps into, a camera turned to follow the play a little. The court is clicked
  on one frame only: when the view slides by 40 px, the players at the far end stand metres away
  from where they are, and the people behind the court stand in it. Before anything is detected,
  48 frames spread over the video are compared with the frame the court was clicked on. When the
  court stays in place (1.5 px on a picture 1280 wide, or 10 cm), nothing is done. Otherwise
  every frame is placed on the floor of the court (the marks of its lines, followed from a clean
  picture of the floor without the players; two views of one plane are one homography apart,
  whatever the camera did) and the video is written again as a still camera would have filmed it,
  a little wider when that keeps more of the court. The whole analysis, the HUD video and the 3D
  replay use that video. What a frame did not film of it is filled from the clean picture. It adds
  about half the length of the video on a laptop RTX 4060, once: the result is kept in the
  analysis' folder (`steady.mp4`, `steady.json`). Limits: the camera has to stay in about the same
  place, and most of the court in view.
- **Edited videos** (`takes.py`): the analysis assumes one fixed camera filming play as it
  happened. A frame that no longer looks like the background of the video (correlation
  of its lines and edges under 0.55 at 160 x 90) is another camera: nothing is detected or drawn there. A jump cut
  of the main camera is a frame that changes four times more than its neighbours while at
  least half of the players are somewhere else from one frame to the next, or, when the camera
  was moved (`steady.py`), one where its view is suddenly elsewhere. The video is
  then a list of takes; tracking and the rally rules run on a timeline with a 35 s pause
  between two takes (nobody on the court, no shuttle), and the results go back to the
  frames of the video. Partners are told apart again after each cut by how tall they stand
  (shoulders above the ankles, in metres), when they clearly differ in the take where
  they were named. Whoever cut the video took the pauses out, so the main rally between two
  cuts is counted as a point, though the service courts or the shots seen do not agree with the
  score. Limit: a highlights edit skips rallies, so the score cannot be followed from the serves,
  and the winner of a rally is then only known when its end is seen.
- **Changes of ends** (`ends.py`): the tracker follows whoever plays in each half of the court.
  What the players wear (learnt around the frame where they were named) says when the two sides have
  changed halves: at least 15 s of clear evidence, the change being placed in the pause. From there
  on the names, the score, the shots and the statistics follow the people, and the score starts again
  at 0-0 unless the change comes in the middle of a deciding game. Players who stay at their ends
  have not finished their game: the score does not start again there. The 3D replay and the HUD show
  everybody where they are; the heatmaps are drawn on the half a player began on. `stats.json` gives
  the times (`ends_changed`). Limit: two sides dressed alike cannot be told apart, and each game is
  then to be analysed on its own.
- **Speed off the racket**: from the 3D flight when reliable, otherwise from the distance
  to the next hit and the flight time with the drag law (compared with 3D flights: mean
  error ~23 km/h, correlation 0.88), otherwise from the distance flown during the first
  ~0.25 s (less accurate: ~40 km/h). It is shown in the HUD on every shot.
- **Smash or drop**: no single cue is enough (a smash sent deep takes as long as a drop),
  so they vote: speed off the racket (counted twice when it comes from a reliable 3D
  flight; smash above 140 km/h, drop under 110), flight time (smash returned in 0.3 to
  0.5 s, drop in 0.7 to 1 s), speed at the end of the flight before the return (a smash
  still flies fast, a drop arrives at the shuttle's terminal speed, ~24 km/h), direction
  (a smash always goes down, a drop flat or slightly up) and arch (a drop rises a few
  centimetres before falling). A clear leaves the racket fast too, but upwards.
- **Who hit**: the hitters of a rally are chosen together (dynamic programming): every
  hit goes to the best player of one side within racket reach (image distance and
  direction of the shuttle), or is dropped as a false detection; two hits in a row by the
  same side imply an unseen shot by the other side, which needs the time of two flights:
  impossible under 0.8 s, unlikely under 1.2 s. A near player and a far player
  overlapping on the image therefore no longer make a player "reply" to their partner
  (unseen hits invented on the test video: 25 → 9). An unseen shot also needs a shuttle
  that was sent back: when the shuttle was watched all the way between the two hits
  (85 % of the frames, no gap over 0.25 s) and only travelled away from that side, nobody
  replied (`_never_came_back`), so the two hits cannot both be that side's: one goes to
  the other side or is dropped. A lob seen from behind a baseline comes "back" on the
  image by itself, so this only says "cannot tell" more often there.
- **Short or long serve**: the height of the flight when measured (under 2.4 m: short),
  otherwise how the receiver moves between the serve and the return: on a long serve
  they step back a metre or more to take it overhead, on a short one they stay or move
  towards the net. Points whose shuttle was never seen (only the serve setup) still show
  the serve.
- **Shot type** (`events.py`, taxonomy in `knowledge/shots.yaml`): the shuttle's path
  separates shots best, read **in 3D** rather than on the image (on the image, a shuttle
  coming towards the camera goes down even when it rises, and the other way round: this
  caused most errors). The fitted 3D flight when reliable, otherwise the 2D track placed
  on the vertical plane of the shot (from the hitter to where it goes) gives the launch
  angle, the contact height and the highest point; then come the flight time to the next
  hit, the speed, the depth reached, the previous shot and the posture (racket hand, the
  one closest to the shuttle, above the head). Rules: smash = fast (≤ 0.6 s) and down;
  fast and flat from below 2.2 m = drive; drop = down, slower. Between a drive and a drop,
  what counts is where the shuttle would come down if nobody touched it (the free flight
  from the measured launch): a drop falls in the forecourt, a drive carries 3.5 m or more
  past the net, even when the player in front cuts it off near the net (a return of serve
  hit flat at 130 km/h and intercepted 2.6 m from the net is a drive); clear = rises at least
  0.8 m above the racket and to 3 m or more; lift = goes high (2.6 m and more) or deep;
  net shot = stays low towards the front; block = soft reply to an attack (smash, fast
  drop) towards the front, or a winning reply to a smash; short or long serve from the
  flight height (2.4 m), otherwise from the return (a long serve is taken overhead).
- **Serve**: the server is the one given by the rules (the winner of the previous point).
  When the first shot seen belongs to the other side, the serve was not seen (shuttle
  hidden by the net, too small at the back): it is added on the front player of the
  serving side, and the first shot seen becomes the return of serve again. Unseen shots
  (deduced from the alternation of sides) get the most likely type given the shot before
  and the return (between a lift and a low return at the net: a drop). On the test video,
  reviewed shot by shot over 7 points (49 shots): 47 right (24 before); on a second
  analysis of the same video, 43 (24 before), including 3 shots the hit detection did
  not see.
- **Coaching**: explainable rule engine (`coach.py`), thresholds and texts in
  `knowledge/coaching.yaml`, read again on every analysis. A point = the decisive shot
  (winner; forced error if the previous shot was an attack, a fast shuttle or the player
  was hitting on the run; otherwise unforced error), then what made it possible: lift
  taken too close to the net, net shot or serve too high (3D flight), nearest defender
  more than 1.2 m from the landing, pair front / back against the smash, nobody at the
  net, late start; and how the rally started: return of serve lifted or missed, a high
  shuttle cleared instead of attacked, a shuttle landing between the two partners.
- **Tactics** (`tactics.py`): the choices rather than the execution, counted situation
  by situation so that they speak on a short video too. Start of the rally: where the
  server and the receiver stand (doubles: metres behind the short service line), returns
  of a low serve lifted, points won on serve, points lost within four shots. Initiative:
  which side lifts first and what it costs, high shuttles attacked or cleared. Placement:
  drops taken too far from the net, cross-court smashes, how high the shuttle is taken in
  the front court. Doubles: depth of the defenders facing a smash, depth of the front
  player while the partner attacks, one partner receiving most shots.
- **Game plan**: every tip of a side has its mirror for the other side (`exploit` in
  `coaching.yaml`): "your lifts are short" becomes "make this player lift". The three
  strongest ones, one per theme, plus one own strength to use, make each side's plan.
- **Levels**: every advice exists for beginners, intermediate and advanced players. The
  level of each player is estimated from the measures that are solid on an ordinary video
  (smash speed, overhead contact height, lift depth, share of lifts, returns of serve,
  high shuttles attacked, unforced errors, knee bend), and picks the advice shown; the
  app can show another level. Tips of the same theme are not repeated in a side's three
  priorities.
- **Posture**: measured around the opponent's hit from the skeleton. Knee bend = how
  much the hips are lowered relative to the player's standing height, **in metres thanks
  to the 3D camera**: a knee angle measured on the image is distorted by perspective (a
  player seen from behind looks straight-legged). Stance width = real distance between
  the ankles on the floor (homography). Racket up = wrist above the top of the torso.
- **Small or lost players**: the first detection pass sees the whole picture scaled to
  the detector's input; players far from the camera (the far pair of a video shot from the
  side, a wide-angle camera) come out a few dozen pixels high. A second pass zooms on the
  half court whose players are small (every frame) or were lost (those frames): on a
  side-view test video the far pair went from 54 % and 69 % of the frames seen to 94 %,
  the longest gap from 7.7 s to 1.3 s. Cached in `detections_zoom.pkl`.
- **Who is who**: the frame-by-frame tracker follows positions and can exchange two
  partners who cross. A last pass learns each partner's outfit (colour histograms where
  both are clearly apart) and decodes the most likely "straight / swapped" sequence over
  the whole video, changing only where the partners meet or one of them was lost. Partners in
  the same kit are told apart by the colour of their shoes (mixed doubles in matching shirts,
  26 cuts: names exchanged 35 % of the time without them, never with them). On that
  test video the far pair had their names exchanged during 20 s out of 92.
- **Only the people playing**: a lost player is only looked for within 75 cm of the lines, and
  somebody farther out is followed only as the continuation of a player who walked there. When a
  player walks out past a spectator, the tracker can stay on the spectator: as soon as somebody
  dressed like the player stands in the lines while the slot has been out of them for a second,
  the slot goes back to them, and what the spectator did meanwhile is forgotten. Out of the 75 cm,
  the box followed has to overlap the last one: a player who jumps at the baseline is not
  replaced by the person standing behind it. A player lost for more than 1.5 s, or after a cut in
  the video, is only looked for in the lines, anywhere on their side.
- **Hidden feet**: when no ankle is seen (legs behind a partner, an opponent or the net)
  the foot point is worked out from the knees or the torso instead of the bottom of the
  box, and ignored altogether when the feet are seen again within 2 s. The jump filter
  covers 0.6 s (a jump smash).
- **Player speed and distance**: computed on a steadied position (smoothed over 1 s while
  the player is nearly still, over 0.3 s as soon as they move), with 0 km/h under
  0.25 m/s: a player waiting in place no longer shows 1 to 4 km/h of foot-detection
  noise, and the HUD (rings, labels, map) no longer shakes. The rally analysis keeps the
  more reactive position.
- **Energy**: a video-game gauge computed from the movement load (drops while running,
  recovers at rest), not a physiological measurement.
- **3D replay** (`replay.py`, "3D replay" tab): for a chosen interval (a point, or any
  moment of 90 s at most), everything the analysis knows, in metres.
  - Players: ground position (homography) and skeleton lifted to 3D by placing every
    keypoint on the vertical plane facing the camera through the player's feet. That is
    faithful from the camera but flat, so joints are then moved along their own viewing
    ray (the picture seen from the camera does not change): the part of the shoulders
    and hips seen edge-on goes in depth, turned as for a player facing the net, and a
    foot on the floor goes where the floor is when the camera looks down enough. Keypoints
    that jump for a frame are dropped, limbs exchanged left / right put back, the pose is
    smoothed (arms less than the rest) and blended across the moments where the player
    was not detected: a body on every frame. A 3D pose model would be needed to do better.
  - The body drawn on those joints (`frontend/src/lib/figure/posed.ts`) is the figure the sports
    share (MakeHuman, CC0), at the player's own size, with a badminton racket. Measured: where the
    limbs, the trunk and the feet are as seen from the camera, the racket hand, when a shot is
    played. Made up to be likely: how deep a limb goes when it is seen shorter than it is (ahead of
    the body), which way a trunk seen from its side is turned (the racket shoulder back, or ahead
    before a backhand), the racket (it follows the forearm, and points at the shuttle around a
    shot), the head (it follows the shuttle), and the steps (a foot stays put, then steps, instead
    of sliding). On three matches, from the camera, the hand is 5 to 11 cm from where it was
    measured and the foot 2 to 7 cm (medians). Everybody has the same face and build. The mannequin
    of `replay3d.ts` stands in when the figure cannot be fetched; volleyball still uses it.
  - Shuttle: the reliable 3D flights (gravity + drag); elsewhere the free flight, with
    the same physics, that leaves the hitter's contact point and reaches the next contact
    or the landing in the time measured between the two. Not measured, but continuous and
    plausible; the 2D detection placed on a vertical plane, used before, zigzagged.
  - What the replay needs from the tracking (see below): the right name on each partner,
    players seen even when small, feet not guessed from a box cut by another player.
  - Computed once at the end of the analysis into `scene.npz` (camera + 3D shuttle); for
    an older analysis it is rebuilt from the caches on the first request (~20 s), without
    touching the results.
  - three.js render in the browser: original camera, TV, side and top views, free camera,
    frame by frame, PNG captures with a caption.

### What quality to film in?

Measured on 2 minutes of doubles filmed in 4K 60 fps (phone, stands of a hall),
re-encoded in 1080p and 720p, each version analysed from scratch with the same court
corners, on a laptop RTX 4060:

| | 4K | 1080p | 720p |
|---|---|---|---|
| File (2 min) | 968 MB | 70 MB | 26 MB |
| Analysis | 7 min 30 | 4 min 11 | 3 min 42 |
| HUD video render | 11 min 14 | 2 min 32 | 1 min 29 |
| Players: position difference from 4K (median) | reference | 1–2 cm | 2–3 cm |
| Shuttle: 4K detections missed | reference | 2 % | 3 % |
| Rallies, winners, score | reference | identical | identical |

4K brings almost nothing to the analysis: the pose model works on a 1280 px wide image
and TrackNet on 512 × 288, so 4K is scaled down before it is analysed; it mostly costs
decoding (81 frames/s against 335 in 1080p) and encoding the HUD video. **Film in 1080p**
(4K only for a sharper final video). Where the camera stands matters much more than the
resolution: main lens (×1) rather than the ultra-wide one, camera not too far, shuttle
visible on the floor at the end of a rally.

### Known limits

- The shuttle is only seen part of the time (≈ 35–45 % of the frames on the test video,
  with a lot of dead time between points). With 3D, 6 rallies out of 11 have a known
  landing (4 seen + 2 computed); the others stay "estimated" (last hitter), to correct by
  hand if needed.
- 3D rebuilds about half of the flights reliably: the others (hit missed between two
  hits, shuttle hidden too long) keep the 2D estimates. The initial speed remains the
  least accurate value.
- Coaching: a 2–3 minute video gives few cases per player; every tip shows its
  reliability and the moments to review. The split-step (a small hop of a few
  centimetres) is barely above the measurement noise at this resolution: it is marked
  "indicative". Points whose end is not seen are only partly explained.
- A single camera in one place (small movements are taken off), without lens distortion
  correction: a strongly distorting wide angle degrades the 3D calibration.
- The hit and bounce rules are tuned for a fixed camera on the side / in a corner; a
  camera in the axis of the court will need tuning.

## Settings (environment variables)

| Variable | Default | Role |
|---|---|---|
| `NITOMATCH_DEVICE` | `auto` | where the models run (`device.py`): `auto`, `cpu`, `cuda`, `cuda:1`, `xpu`, `mps` |
| `NITOMATCH_DETECTOR` | `yolo` (`rfdetr` when only RF-DETR is installed) | `rfdetr`: the poses come from RF-DETR's keypoint model (Apache-2.0) instead of Ultralytics YOLO |
| `NITOMATCH_POSE_MODEL` | `yolo11m-pose.pt` (`rfdetr-keypoint` with `rfdetr`) | pose model (e.g. `yolo11l-pose.pt`, more accurate) |
| `NITOMATCH_POSE_IMGSZ` | `1280` (`576` with `rfdetr`) | inference resolution |
| `NITOMATCH_POSE_CONF` | `0.25` (`0.15` with `rfdetr`) | lowest score of a person |
| `NITOMATCH_BATCH_SIZE` | `8` | batch size |
| `NITOMATCH_ENCODER` | `auto` | the card's encoder when it works (`encoders.py`), else `libx264` |
| `NITOMATCH_RENDER_WORKERS` | `0` | processes drawing the HUD (`render_pool.py`): `0` = one per free core, at most 4 |
| `NITOMATCH_DATA_DIR` | `data/` | analysis storage (also chosen in the app: [install.md](install.md#where-the-videos-and-analyses-go)) |
