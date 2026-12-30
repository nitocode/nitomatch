# Changelog

Notable changes, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Padel (beta).** A new sport at `/padel`, doubles, one camera behind a back glass, with tennis's workflow: mark the
  ends of the two service lines, name the pairs, set the HUD on your own picture, and get the points, the shots, the
  score, statistics by pair and the drawn video. A shot played off the glass is told when the video shows it, and any
  shot's name can be corrected as well as a point's winner. Points to check are listed apart. See `docs/padel.md` for
  what was measured and what is weak. Results follow `schema/padel.match.schema.json`.
- **Tennis: 3D replay.** A new **3D replay** tab plays any point again in 3D: the players with their measured
  gestures, a tennis racket held in one or two hands, the court, the ball and where it bounced. Turn around it, change
  views, step picture by picture, capture, draw or record. Matches already analysed have it too, without a new
  analysis. What is measured and what is only made likely is said under the replay. See `docs/tennis.md`.

- **Football worker: a light copy of each video, to watch the results on a web page.** A server that asks for it
  (`"watch": true`) gets `watch-<camera>.mp4` with the results: the same match at the same seconds, in H.264, 1080
  lines and 30 frames per second at most. On a line of 30 Mbit/s a 4K video stopped to load and took 1 to 4 s to
  jump to another action; its copy plays without a stop and jumps in 0.2 s. It is made while the analysis runs. See
  `docs/worker.md`.
- **Table tennis: the condensed match.** The Export tab makes a video without the waiting between the points,
  with the sound and the HUD: 5 min 30 s instead of 25 minutes on one of our matches. It follows your corrections, and
  the page says when points are missing from it. See `docs/table-tennis.md`.

- **Table tennis: the table is found by itself.** When a match is prepared, its four corners are no longer clicked: the
  app looks at several pictures of the video, keeps the one that shows the table best, draws its outline with how sure
  it is, and waits for a yes. A corner can still be dragged, and all four still be clicked. When it is not sure enough,
  it proposes nothing. See `docs/table-tennis.md`.

- **Table tennis: measure a change.** `python -m nitomatch.sports.table_tennis.evaluate` compares an analysis with a
  sheet filled in by eye (points, score, changes of ends, umpire's board, servers, endings, doubts, hands, strokes), says
  in a few lines what gets better, worse or slower than before, and lists the mistakes with their time in the video. It
  can read the rallies again without the video: eight times, with the ball moved by a little, so that a gap due to chance
  is told as such. An analysis now keeps how long its detection took, and on what. When the sheet gives the corners
  of the table, it also tells whether the app finds them by itself. See `docs/table-tennis.md`.

- **Table tennis: a tip to film the score board.** The home page now advises keeping a score board in the picture when
  there is one: it helps to tell who wins each point. It is not required.

- **Table tennis: the umpire's board is read.** When a score board is in the picture, it is found by itself, read all
  along the match, and helps to tell who won each point: 191 winners of 197 right on three matches instead of 161,
  59 of 62 instead of 54 on the one kept aside to check. It is weighed with the rallies, the serves and the rules, so
  an umpire who is late or wrong for a point does not carry the score away. A television's banner with a row for each
  player is read too, by its points and not by its games. Without a board nothing changes. A match
  already analysed reads its board when it is analysed again. See `docs/table-tennis.md`.

- **Table tennis: a HUD of your own.** A new step before the analysis, as in badminton: five ready-made
  HUDs, your own saved by name, three styles, the colours, the size, a switch for each thing shown, the
  place of each panel, a club name and a logo, with a live preview on your video. The Export tab has the
  same settings and draws the video again without a new analysis. By default the HUD shows what it did
  before, but for a thin line of colour at the top of its panels. See `docs/table-tennis.md`.

- **Table tennis: lifted or cut.** Each stroke but the serve now says whether the ball was lifted (topspin) or cut
  (backspin), read from the way it dives or floats, and nothing when its flight does not tell. It is shown beside
  the video, in the 3D replay, on the placement plan, in the statistics and on the exported video
  (`hits[].spin` and `stats[].spins` in `match.json`). A ball hit flat may be told lifted. No number of turns
  per second. A slow stroke whose ball dives is no longer called a push: a push cuts the ball. See
  `docs/table-tennis.md`.

- **Table tennis: the time left.** While a match is analysed, its page and its card on the home page say how long it
  still takes, from the speed the computer really goes at. On a computer's first analysis the last steps are not known
  yet, and the app says "at least". See `docs/table-tennis.md`.

- **Choose where the videos and analyses go.** A Storage page in the app (the disk icon) shows the
  folder in use and the room left, and takes another one, on any disk, from the next start; the setup
  takes it too (`-DataDir`, `--data-dir`), and Docker Compose reads the same `.env` file. See
  `docs/install.md`.

- **Large videos no longer fill the disk.** A badminton or tennis video being sent took twice its size,
  partly on the system disk; it is now written once, in its place. The room is checked before a video is
  sent and before an analysis starts, with the room needed and where to change folder. An upload or an
  analysis that fails leaves nothing half written behind, and the copies left by earlier failures are
  deleted when NitoMatch starts.

- **Badminton: a camera that moves a little.** Before the analysis, the court is looked for on frames
  spread over the video. When it is not where it was clicked (a phone that slides, a tripod bumped
  into), every frame is placed on the floor of the court and the video is written again on one still
  view, which the whole analysis then uses. A still camera is analysed as before, on its own video.
  See `docs/badminton.md`.

- **Badminton: who serves, read from the way the players stand.** A side stands the same way every
  time it serves from a court. The serve setups of a match are now compared with one another, and
  with the rules of the game they tell who served when the serve itself is not seen, hence who won
  the rally before. On 119 serves checked by eye or on a TV scoreboard, 110 servers are right
  instead of 78. See `docs/badminton.md`.

- **Badminton: players who change ends.** The analysis finds when the two sides change ends (from
  what they wear); names, score, shots and statistics then follow the people, and the score starts
  again. A match of several games no longer has to be cut into games, unless both sides dress alike.
  `stats.json` gives the times (`ends_changed`).

- **Badminton: shots that are heard.** On a video whose shots can be heard, a shot the camera did
  not see is put at the time of its sound instead of half way between its neighbours. The sound is
  only used when it agrees with the shots that are seen (not in a hall full of other matches).

- **Badminton: the score is worked out in a fraction of a second** instead of up to a few minutes,
  and no longer gives up on a final score typed in the setup because the clues make it unlikely.

- **Table tennis.** A new sport at `/table-tennis`, singles, one camera behind the table or on its side (a
  television camera that turns is followed): send a video, click the table's four corners in any order (put on
  its edges, the two ends named on the picture), who plays, the format and the starting score. The analysis reads
  the ball, every bounce and every stroke (side, kind, speed, height over the net), the points and the score, the
  statistics of the three-phase method, the placement of serves and rally balls, and advice by level
  (`knowledge/table_tennis/coaching.yaml`). The match is watched with a live panel beside the video, any rally is
  replayed in 3D, and the video is drawn with the score, the ball's trail and the bounces. On the matches checked
  by eye about four winners in five are right: a click corrects a point, and the final score of a game can be
  given, which the analysis then follows. The ball is found by
  the network WASB with the table tennis weights of the University of Augsburg (GPL-3.0,
  `scripts/download_models.py` fetches them). See `docs/table-tennis.md`. Results follow
  `schema/table_tennis.match.schema.json`.

- **Badminton: real players in the 3D replay.** The mannequins give way to the figure of table tennis, with a racket
  and the player's name on the back. It is posed on the postures read in the video, so it does what the player did:
  the lunges, the jumps, the arm of a smash. Left-handers hold the racket in the left hand. How the racket and the
  head turn is not measured, only made likely. Matches already analysed have it too. See `docs/badminton.md`.

- **Table tennis: a new 3D replay.** Players with a real body (a MakeHuman figure, CC0), a racket held as it should be, footwork and a gesture
  for each kind of stroke, that meet the ball where and when the video saw it; a hall, a table and a net of true
  size; the ball with its trail and its bounces; a television view that follows the rally, slow motion at each
  stroke, and smooth changes of view. The gestures are an animation, not a measurement: `docs/table-tennis.md`
  says what comes from the video.

- **Tennis.** A new sport at `/tennis`, with the badminton workflow: send a video, mark the court's four corners
  (snapped onto the painted lines), choose the part to analyse, the players, the format (FFT formats 1–7) and the
  starting score; the analysis finds the points, keeps the score by the rules (deuce or deciding point,
  tie-breaks, match tie-breaks, changes of ends), names every shot (serve, return, forehand, backhand, volley,
  smash, lob, drop shot) with its speed, bounce, direction, depth and height over the net, and gives statistics,
  advice by level (`knowledge/tennis/coaching.yaml`), a plan of each point and a video with the score and the
  shots drawn. A point's winner is corrected with one click and the score that follows is computed again. The
  ball is found by WASB-SBDT's tennis model (MIT, `scripts/download_models.py` fetches it), chosen against
  RF-DETR, YOLO and TOTNet (`docs/tennis.md`). Each player's racket hand is read from the video (the racket is
  looked for in the hitter's hands) and can be corrected; a forehand or a backhand that cannot be told is said so.
  The sound of the strings times the contacts, and a camera that turns a little is followed. Who won a point is
  read from who touched the ball last: the swing, the sound and the ball near the player tell the shots its path
  loses, a ball that stays at the foot of the net ends the point, and no rally goes on over a cut of the film.
  Results follow `schema/tennis.match.schema.json`.
- **A sport menu in the header.** Inside the app, the sport of the page is a button that opens the list of
  every sport (the tags no longer fit with six sports), and each sport's upload screen shows all the sports
  at the top, the current one highlighted.

- **Football: each team as a whole.** `stats` adds `team_reading` to `match.json` (format 0.11 for
  football): heat maps of each team over the match, with the ball and without it; the possession by
  period and where the ball was while each team had it (three lanes by three thirds); the zones each
  team controls (every place to the team of the nearest player seen), with the ball and without it;
  and what the cameras showed moment by moment, so that a camera following play says where and how
  long the pitch was in view. Every map of a team is turned so it attacks towards +x. `events.json`
  carries the spells of possession (`spells`) that `possession_share` counts. Who passes to whom is
  not needed. About 4 s for a 4-minute clip: see `docs/football.md`.
- **Football: each player, for a scout.** `team_reading.players` gives each player's maps with the
  ball and without it, his average place in each state, how long he was seen, how often his track
  left the pitch (a sign it mixes him with someone else), and his moments with the ball (`held` of
  `events.json`). `match.json` writes a row of numbers on one line: the same document, about half
  the size.

- **Football first names saved one by one, computed once.** `POST
  /api/football/matches/<match>/names` with `"recompute": false` only saves (it answers `{saved,
  pending}`); the match says `pending` until `POST .../recompute` is asked. `GET .../players?views=N`
  gives up to 12 views per player, taken where the player spends his time (his long pieces of track:
  the tallest boxes anywhere often showed a short piece that was someone else), with the name as the
  owner sees it (`name`; `computed`: the one of the results), a card set aside (`state`) and the
  other players seen at the same time by one camera (`together`: two people, whatever they look
  like). `GET .../players/<player>/views` gives one view per piece of a player, and `POST .../tag`
  takes `"!Name"` for "not him". The pictures of players are kept in memory once cut.

- **Indoor five-a-side V2 reads shots from the strike.** The opt-in `indoor-v2` profile (two fixed
  cameras) ends with a new reading (`indoor_v2/strikes.py`; `indoor-v2.json` says `"version": "2.1"`).
  A shot struck hard blurs, and the classic events made "a pass nobody got, then an interception" of
  it: it is now read from that failed pass when it ends in front of the goal with the ball never seen
  sharp on its way, or from a fast straight run of faint detections leaving the carrier towards the
  goal; a close-range strike made only by a mark of the pitch is removed. On five parts of a match
  never used to set it (63 windows validated blind by a person), run end to end: 8 shots found of 10
  against 3, with as many false alerts over all actions (6). One hall, one match: see
  `docs/indoor-v2.md`.

- **Volleyball vA sees the ball better indoors.** `scripts/download_models.py --indoor-volleyball`
  fetches TrackNetV3 taught further on 12 indoor venues (from the beach weights, on hand-labelled
  Creative Commons BY videos); vA then reads the ball of an indoor court with it, and a ball read
  before with the beach weights is read again. On the 12 venues, each scored by a model that never
  saw it, it finds 63 % of the moving balls (beach weights 48 %) for the same precision (0.81).
  Beach courts keep the beach weights.

- **A football camera that follows play calibrated without a click.** `football calibrate --match
  ... --camera ... --auto` (in the app: "Find the marks" on the calibration page, once the movement
  is measured; `POST /api/football/matches/<match>/calibration/<camera>/auto`) finds the pitch's
  lines on the video, writes them as the camera's clicks (an earlier clicks file kept as
  `<camera>.points.before-auto.yaml`) and fits it: one camera alone that cannot be given marks by
  hand. The camera fit of several frames (`lens.fit_sights`) no longer keeps a camera kilometres away
  with an endless zoom. It also finds the marks of a wide view that barely zooms, with small pitches
  painted across the big one: the ground is looked for among cameras held level.

- **A camera that follows play calibrated by the analysis itself.** A camera said to follow play and
  not calibrated yet gets a `calibrate:<camera>` step after its movement: nothing to measure nor
  click before the launch. A worker sends the measured movement back when its marks are not found
  (`drift-<camera>.json`).

- **Football jobs of different matches together.** `NITOMATCH_PARALLEL_JOBS` (default `1`, as before) lets
  a server whose jobs run on its processors compute that many matches at once. A match still has one job
  at a time, and a second one is refused with its own words: "this match is already being computed".

- **A football camera lined up by hand.** `POST /api/football/matches/<match>/offset` with
  `{camera, at_s, first_at_s}` (one moment, a kick-off or a ball going out, seen at `at_s` in that
  camera's video and at `first_at_s` in the first camera's) sets its `offset_s`; without the two
  times it is forgotten. The sync step leaves a camera lined up this way as it is: two cameras
  without a shared sound and without a clock on the picture no longer stop the analysis.
- **RF-DETR as football's other detector.** `NITOMATCH_DETECTOR=rfdetr` finds the players and the
  ball with RF-DETR (Apache-2.0) instead of Ultralytics YOLO: Large at 1280 px on a card of 6 GB
  or more, Medium at 704 px below, Nano on the processor. On SportsMOT it finds more of the
  players a crowd hides (68 % against 56 %) and its boxes flicker half as much; the ball is seen
  about as often. YOLO stays the default. Football is followed by NitoMatch's own ByteTrack
  (ported from the authors' MIT code), which gives the same tracks as the one Ultralytics shipped.
- **RF-DETR's poses.** With `NITOMATCH_DETECTOR=rfdetr`, badminton's players, the goalkeeper and
  the shirt-number reader get their 17 points from RF-DETR's keypoint model (Apache-2.0) instead of
  YOLO pose: 576 px, people kept from a score of 0.15. On the four badminton truth jobs it finds
  the same points as YOLO11m-pose (79 of 80) and one winner fewer (73 right against 74); the shirt
  numbers are read as well (165 pieces right and 2 wrong against 163 and 3). An analysis made
  with the other family detects its players again and keeps its shuttle track.
- **One detector family per install.** The dependencies are split: `requirements-yolo.txt`
  (Ultralytics, what `requirements.txt` still installs) or `requirements-rfdetr.txt` (RF-DETR,
  Apache-2.0), on top of `requirements-base.txt`. `setup --detector=rfdetr` and the Docker build
  argument `DETECTOR=rfdetr` install RF-DETR alone: the image then holds nothing of Ultralytics.
  Without `NITOMATCH_DETECTOR`, the family installed is used (YOLO when both are). The worker
  image downloads the weights of its family (`python -m nitobad.detectors`).
- **A camera that follows play, prepared on a server without a graphics card.** Its movement
  can be measured alone (`motion` with `{"detect": false}`), and a preparation bundle carries
  it to the computer that runs the analysis, which places the players through the movement the
  marks were clicked through instead of measuring it again. A worker can measure it as a job of
  its own (`"kind": "motion"`, it claims `"kinds": ["analysis", "motion"]`), and the app takes the
  `drift.json` it sent (`POST .../calibration/<camera>/motion/local`); see `docs/worker.md`.
- **The goalkeeper's 3D replay.** An action of a goalkeeper session replayed in 3D in front of
  the marked goal: the goalkeeper's body and the ball, the shooting angle, views from the camera,
  behind the goal, the shooter's eye, the side and above; frame by frame, captures, a coach's
  drawing over the frozen picture and a video recording, as on badminton. The goalkeeper's
  skeleton over the video can be hidden.
- **Volleyball, a first version.** A new sport with its own journey, under **Volleyball**: one
  video of a match, indoor or beach, from a phone on a tripod or a broadcast (a camera that
  turns is followed, a cut to another camera starts a view of its own). The court is marked on
  a picture of each view (four marks are enough; a camera with its lens is fitted). Found: the
  rallies, their touches (serve, reception, set, attack, block, dig), who won each point and
  why, the score. A rally whose end was not seen is flagged and corrected in one click; nothing
  reads the video again. Statistics as on a match sheet (aces and serve errors, reception,
  attack efficiency, kills, blocks, digs, side-out and break-point, zones, runs, each player's
  line and heat map), advice by theme from an editable knowledge base (`knowledge/volleyball/`,
  with its sources), highlights (the longest rallies and the points that stand out), every
  rally replayed in 3D with the drawing tools, and a video of the match, its rallies or its
  highlights with the score, a plan of the court, the players, the ball and the arrows of each
  rally drawn over it. Its **HUD** step is badminton's: ready-made looks and HUDs saved by name,
  three themes, palettes and colours, the club's name and logo, the HUD's own language, each
  layer with its details and the corners, all chosen on a live preview and kept with the match. Players are followed on steady tracks (short losses
  filled and marked as estimated, never across a cut), so the boxes and the plan do not shake
  and distances do not count the shaking; one person is never drawn twice. The ball's trail
  follows its flight through short losses (drawn paler there) and never joins two different
  things by a line across the picture. People around the court (referees, line judges, coaches, spectators)
  are left out; an optional **Players** step confirms who plays on a picture of the match
  (pre-filled by the analysis, one click a person), so a referee or a spectator is never taken
  for a player and each player keeps their identity. Shirt numbers are read on the back and the
  chest (a reader taught on drawn volleyball shirts, `numbers-train`): a track that swaps players
  is cut where its number changes, the same number is one player, and the number read is shown.
  On a television video, the channel's score and logos no longer make two cameras one view: each
  camera gets its own court to mark. The court and lens model come from nitocode/nitomatch#13 (#43). What is
  measured and what is not yet: [docs/volleyball.md](docs/volleyball.md). It detects with YOLO by
  default; `NITOMATCH_DETECTOR=rfdetr` runs it with RF-DETR, not tuned for volleyball yet.
- **Volleyball in two versions, shown as two sports.** **Volleyball vB** (`/volleyball`, the
  default) is the analysis above. **Volleyball vA** (`/volleyball-va`) is the same journey with
  bokc's work from nitocode/nitomatch#13: his shared player tracker (one fixed place per player)
  and his ball model taught on beach volleyball (#40, `scripts/download_models.py
  --beach-volleyball`), without shirt numbers nor the **Players** step. A match keeps the version
  it was created with (`"engine"` in its `info.json`); the worker analyses vB.
- **The worker analyses volleyball matches.** A server hands one out as its video and what its
  owner said (teams, court, net, level, and the court marked on the first picture when it
  was); the worker sends back the match as a bundle (`analysis.zip`: what was seen, a picture
  of each view, never the video) and `match.json` when the court was marked. The app opens the
  bundle (`POST /api/volleyball/import/local`): the court is marked, the match corrected and
  the results computed again without the video and without a graphics card. A worker takes
  volleyball by default (`--sports`). See "Volleyball" in `docs/worker.md`.
- **`match.json` 0.10: a fourth sport.** `sport: "volleyball"`, rallies and touches as
  `events`, the match sheet under `teams` and `players`, `advice` and `highlights`
  ([schema/volleyball.match.schema.json](schema/volleyball.match.schema.json)). Files of the
  other sports are unchanged.
- **The goalkeeper's analysis.** A part of football with its own journey, under **Goalkeeper**:
  one video of a goalkeeper filmed in their goal (from behind it, in the net or in front), from
  five-a-side and futsal to the full-size goal. Dives, blocks, high balls, catches and
  distribution are found and replayed with the goalkeeper's skeleton; each shot ends as a save or
  a goal, in one key when the ball was not seen to the end. Measured: set position at the strike,
  reaction, time of the dive, reach, recovery, saves by side, height and zone of the goal; with
  the goal marked on a picture of the view, the distance off the line, the bisector of each
  shot's angle and the goal left open. Advice comes from the session's own figures and an
  editable knowledge base (`knowledge/goalkeeper/`). An edited video is cut back into its
  sequences and a replay is counted once. Corrections never start the analysis again. See
  [docs/goalkeeper.md](docs/goalkeeper.md).
- **The worker analyses goalkeeper sessions.** A server hands one out as its video and what its
  owner said (goal, goalkeeper's name and height); the worker sends back the session as a bundle
  (`analysis.zip`: everything but the video) with `match.json`. The app makes a session of that
  bundle (`POST /api/goalkeeper/import/local`) and gives one back
  (`GET /api/goalkeeper/sessions/<session>/bundle`): corrections, the marked goal and the
  results computed again need no graphics card. A worker takes goalkeeper sessions by default
  (`--sports`). See "Goalkeeper" in `docs/worker.md`.
- **`match.json` 0.9: a third sport.** `sport: "goalkeeper"`, its actions as `events`, its
  figures under the one player, and `advice`
  ([schema/goalkeeper.match.schema.json](schema/goalkeeper.match.schema.json)). Football and
  badminton files are unchanged.
- **Football: a ball in the air, placed by one camera.** One camera sees where the ball is in the
  picture, not how far: taken on the ground, a ball 1 m up was drawn 8 to 13 m too far, and long
  balls flew about the top view. The ball's path now tells (`ball.fly`): between two touches a
  ball in the air has one path, and its fall, less what the air takes, says how far it is. A
  flight of half a second or more is placed that way, with its height, its lower end on the
  ground when that is near what the fall says; what is seen in the air and cannot be placed is
  left out for a moment (or to a second camera) rather than drawn metres away. Checked with a
  second camera on a five-a-side match: the balls the paths moved were 2.5 m and 1.5 m off, 0.45 m
  and 0.3 m after; balls on the ground did not move. See "What quality to expect" in
  `docs/football.md`.
- **Football: videos filmed by a phone in HDR.** `football prepare` brings a picture in high
  dynamic range (HLG, Dolby Vision, PQ) back to ordinary colours in its working copy, when ffmpeg
  has the `zscale` filter: read as it was, the picture was pale and a shirt's colour changed with
  the light. The video checks warn of an HDR picture, and of frame times that slip (60 frames a
  second written as 59.98 on average: boxes five frames late after five minutes), which a copy at
  a fixed rate puts right.
- **Football: kits of two colours, and the people around the pitch.** The teams step tells a
  kit of two colours from the other team's, finds the goalkeepers by the end they stay at, and
  sets aside the bench, the coach and whoever stands in front of a camera that follows play.
- **Football: shirt numbers written with a pen.** `football numbers-train` also draws digits the
  ways shirts show them (a 4 open at the top, a 1 with a flag, a 7 with a hook): a kit with such
  digits answered "no number" on big sharp views. On the 4K test its players shown under the
  right number went from 44 % to 83 % of the time; the weights are to be made again
  (`football numbers-train`).
- **A football bundle imported where it is.** `POST /api/football/import/local` imports a bundle
  already on this computer (in the data folder or a `NITOMATCH_VIDEOS` folder) as a job: an
  analysis bundle weighs hundreds of megabytes. `videos` names each camera's video, so that the
  folders are not searched by name (a server's storage where every video bears the same name),
  and `match` the name it takes here.
- **Football videos on a storage that cannot be written.** With `NITOMATCH_VIDEOS_READONLY`
  set, the videos of the `NITOMATCH_VIDEOS` folders are still used where they are, but the
  results and cuts of their matches stay in the data folder instead of going next to them (a
  bucket mounted read-only, for the app run as a service).
- **The 3D replay of an analysis made elsewhere.** The app run as a service builds the 3D
  replay of an analysis that a worker made, from its files lent through links
  (`POST /api/replay/lent`: `stats.json`, `scene.npz`, `tracks.npz`). They are copied once
  under `data/lent/`, then read again for each interval; unused for 3 days, they go.
- **The exports of an analysis made elsewhere.** The same lent files give its `match.json` and
  its bundles for another computer (`POST /api/export/lent`, `kind`: `match`, `setup` or `results`;
  the results without the HUD video, which the lending server already has).
- **AMD graphics cards in Docker.** `docker compose --profile rocm up -d --build` builds an
  image with PyTorch's ROCm build, given the card through `/dev/kfd` and `/dev/dri`: the host
  only needs the `amdgpu` driver. Not tested by the maintainers on an AMD card yet.
- **The right players, even with people around the court.** In the Players step, the other
  people seen near the court are shown in dashed boxes: a click on one puts them in place of
  a player the detection got wrong (a spectator, an umpire, a line judge); in doubles, the
  wrong box is clicked first. The boxes shown go to the analysis (`player_boxes`, a box per
  player on the frame at `init_time`, also taken by the HUD preview), which starts from
  those very people; when they are not found again there, the players are picked as before.
  The players preview now gives, for everybody seen, the side whose player they could be
  (`side`, null when too far from the court).
- **The app as the service of another server.** With `NITOMATCH_SERVICE_TOKEN` set, every API
  route but the health check asks for that token, and a badminton job can be made on a video the
  server lends through a web link (`POST /api/jobs/remote`, a new link with `PUT
  /api/jobs/<id>/remote`): the frame, the court's lines, the 3D check, the players found on a
  frame and the HUD preview read it where it is, a frame at a time, without copying it. A hosted
  service can then offer the app's set-up steps in seconds on its own processor, the graphics
  card being used for the analysis alone. Without the token nothing changes. See
  `NITOMATCH_SERVICE_TOKEN` in `docs/install.md`.
- **The language of a video is chosen apart from the interface's.** A French user can make a
  video for English speakers. In badminton, the HUD's language (**Français / English**) now
  sits at the top of the HUD step instead of at the bottom of the Style tab. In football, the
  top view videos (the analysis' and a shared clip) get the same choice; the engine takes it as
  `video_lang` (`POST .../analyse`, `POST .../minimap`, `minimap --lang`, and the `settings` of a
  job handed out by a server), the language of who asks being the default.
- **The worker analyses football too.** A server hands out a football match as the videos of its
  cameras and the match's setup bundle (composition, calibrations, prepared with the app): the
  worker imports the bundle, points each camera at the video it downloaded, runs the analysis the
  way the app's Analysis tab does, and sends back the analysis bundle (to name players and correct
  actions without analysing again) with `match.json`, `events.json` and the heat maps. A worker
  says which sports it takes (`--sports`, every one by default); one without the football engine
  takes badminton only. `Dockerfile.worker` now holds the football engine and its detector. See
  "Football" in `docs/worker.md`.
- **Football from five- to eleven-a-side, with or without a referee.** The match file says how
  many players a team has on the pitch (`match.players_per_side`, any number from 5 to 11:
  six-a-side indoors, 7, 8…; `teams[].size` stays the squad, substitutes included) and whether
  there is a referee (`match.referee`; `match.referee_colour` stays their colour). The app asks
  both when a match is made and in its composition, and asks the referee's colour only when there
  is one. What depends on the game is in one module (`formats.py`) that every step reads: the
  squad taken by default, the kind of pitch (small, reduced, full-size) with the marks offered at
  calibration and its usual size, who is set aside around the pitch, a goalkeeper's place, the
  thresholds of the actions and the players to see at a kick-off. A reduced pitch (seven to nine a
  side) gets its own marks: areas 13 m deep, spots at 9 m, a centre circle of 6 m. The shirt
  numbers kept per team follow the squad. A match file without these keys is analysed exactly as
  before. Six- to nine-a-side were not measured on a video yet, and offside is not found: see
  "From five- to eleven-a-side" and "Known limits" in `docs/football.md`.
- **Football on a full-size pitch, first step.** One camera that follows play from one place,
  turning and zooming, can be analysed: `football drift` measures where it looks on every frame,
  `football calibrate` fits it from marks clicked on several frames (the marks of an 11-a-side
  pitch: areas, penalty spots, centre circle), and the tracks follow its movement. In the app, the
  calibration page of such a camera (a box says it follows play, or the analysis sees it) measures
  its movement, then lets the marks and lines be clicked on several frames of the video, says what
  is left to click, and shows the check pictures once saved. Two teams in colours of about the
  same hue (blue against purple) are told apart by their hue.
  Passes are not reliable there yet, and identities only where the shirt number can be read: see
  "What quality to expect" in `docs/football.md`.
- **Football: shirt numbers are read** on the players seen from behind and big enough in the
  picture (100 px tall or more), and `identify` uses them like names: the same number in a team is
  the same player. A player found by his number is shown as `#7` until he is named, and gets the
  name of the match file when it lists that number. The reader is a small network taught on drawn
  shirts only: `football numbers-train` makes its weights once per computer, with nothing to
  label; without them the analysis works as before. `match.json` and the results carry `number`.
- Football: the video check, the docs and the new-match page now recommend **1080p or more at
  60 frames per second** (4K on a full-size pitch filmed by one camera); 720p and 25 frames per
  second are still analysed.
- Football: two cameras are advised at **opposite corners**, diagonally (each touchline has a
  camera near it, a player hidden from one is seen by the other); the "Venue" tab of the advice is
  gone, a line says a venue's own videos work as they are. The Players and Questions tabs show
  that their first load can take about a minute.
- Home page: the hero turns every 6 s between the badminton HUD, a football match with its
  statistics and a football player's card, all simulated in the browser.
- **Football (five-a-side)**, the second sport of NitoMatch, from one or more fixed cameras: a new
  match in five steps, calibration of each camera in the browser, an analysis taken up where it
  stopped, players named on their pictures or on the video, the questions the analysis asks,
  results (match summary, timeline, actions, pass map, rankings, speed profile, heat maps, player
  cards), the videos with the top view drawn live, and a report as a web page, a PDF, images, JSON
  or spreadsheet tables. Its engine was born as NitoFoot; a match of a NitoFoot folder is brought
  in with `football adopt`.
- A sport switch in the top bar; "Open the app" goes to the sport used last.
- `match.json`, a documented public format for the stats of a match, the same envelope for every
  sport (`docs/match-format.md`, `schema/`): written by the football analysis, and given by the
  new **Export** tab of a badminton analysis, with the same data as spreadsheet tables.
- A match carried from one computer to another as one file, never with its videos: its preparation
  (to analyse it on a faster machine), its results, or the whole analysis. Football: Export tab and
  "Import a match" on its home page, or `football export` / `football import`. Badminton: Export
  tab, and "Import" on the set-up page of the same video.
- `NITOMATCH_VIDEOS`: folders of football videos on other disks, used where they are.
- **Corrections beside the video, in both sports.** The actions of a football match and the rallies
  of a badminton video are listed next to the video; the pencil of a line opens what you saw
  there. Football: who scored, set up, shot, passed, intercepted or saved, an action that did not
  happen, an action the analysis missed. Badminton: who won the rally, who hit each shot and which
  shot it was, and under "Names and score" the names, the score at the start, the final score or
  the whole score sequence. The changes wait in a bar ("3 changes to apply · about 10 s") until
  **Recompute**: only the results are computed again, from what the analysis kept, and the video
  is not read again (about 5 seconds for a football match, 10 to 30 seconds for a badminton video).
- Badminton: `POST /api/jobs/{id}/correct` computes the results again with what was corrected,
  `POST /api/jobs/{id}/render` draws the HUD video again from the results; `stats.json` says how
  long each took (`timings`).
- `match.json` of badminton: `reviewed` on the rallies and the shots the owner corrected, as in
  football.
- A worker, `python -m nitobad.worker --server <address>`: the engine asks a server for videos to
  analyse, runs the usual pipeline and sends the results back. It only makes outgoing calls, so it
  runs behind a home router as well as on a rented graphics card. The few HTTP calls it makes are
  described in [docs/worker.md](docs/worker.md).
- `Dockerfile.worker`: an image of the worker alone, model weights included, for a rented
  graphics card that starts from nothing each time. Tried on an OVHcloud AI Training L4.
- The racket hand of a player can be corrected in the results ("Rallies & score" tab, next to their
  name), where the analysis took a left-hander for a right-hander or the other way round. Like a
  corrected winner, it waits in the bar of the changes until **Recompute**: forehands and backhands
  are computed again in seconds, without running the detection again, and the video is drawn again
  on request (`handed`, also accepted by `POST /api/jobs/{id}/correct`).

### Changed

- **Table tennis: the umpire's board no longer adds to the wait.** It is read while the ball and the players are looked
  for, on processor cores that were idle, instead of after them: about 40 seconds less for an 18-minute match (M5 Max).
  What is read is the same. See `docs/table-tennis.md`.

- **Table tennis: the video is drawn three times faster, the detection takes an eighth less.** Loading the library
  that finds the players left OpenCV on one core for everything that came after it. It gets them all back while a
  match is read and while its video is drawn, and the next pictures are decoded meanwhile: an 18-minute match is drawn
  in 47 seconds instead of 2 min 43 (M5 Max). The results and the pictures are the same. The other sports do not
  change.

- **Table tennis: a third less waiting on a Mac.** The network that finds the ball runs in half precision on Apple's
  graphics cards, as it did on NVIDIA's: the detection of three whole matches went from 77 to 52 minutes (M5 Max).
  The first pictures of each video are read both ways, and a Mac that would not find the same keeps full precision.
  The other sports do not change. See `docs/table-tennis.md`.

- **Football: a match filmed wide in 4K by a camera that follows play is analysed 1.8 times
  faster.** On the 4-minute eleven-a-side test (3840 x 2160, 60 fps, HDR) the whole analysis took
  79 minutes on a laptop RTX 4060 and now takes 44. Most of the time went into reading frames:
  OpenCV turns every frame into a picture, in one thread, 38 ms for such a 4K frame. The steps now
  read through PyAV (`frames.py`: FFmpeg in several threads, the same pixels as OpenCV; OpenCV
  still reads where PyAV is missing) and make pictures only of the frames they use. On a full-size
  pitch filmed by a camera that follows play, `teams`, `identify` and the shirt numbers look at the
  players on one grid of frames shared by every track, one every 0.25 s (a track too short for it on
  its own frames, as before; teams 336 → 132 s, identities 1032 → 351 s). Everywhere else each track
  keeps its own frames: on an indoor five-a-side match with two fixed cameras, the grid lost 3 of the
  31 actions read right and saved little. The clock shown on screen is read on small grey pictures, each
  place of the video looked at once (221 → 51 s). The camera's movement is measured while the
  graphics card finds the players (`detect --movement`, which the app runs for a camera that
  follows play, at a lower priority so that the detection keeps its pace), on grey pictures half
  the video's width made by FFmpeg: `drift` then takes 34 s instead of 20 minutes. Against the 49
  pictures read by eye, the same tracks give the same ball (28 of 39) and the same team with the
  ball (14 of 17); the players of each team on the map are within one of the eye's count on 3
  pictures fewer (84 and 78 % against 90 and 84 %, 0.1 player a picture apart on average); the
  automatic marks are as close to the eye's (17 px, 16 before). New requirement: `av` (PyAV,
  BSD-3-Clause; its wheels carry FFmpeg's libraries, built LGPL).

- **Volleyball vA puts fewer balls in the wrong place indoors.** InpaintNet, taught on a badminton
  shuttle, filled gaps of up to 0.6 s in TrackNet's ball: on 12 indoor venues it put about as many balls
  in the wrong place as in the right one. On an indoor court it now fills gaps of 0.2 s at most, and
  where TrackNet loses the ball, vB's ball path carries TrackNet's on when it starts next to it. On the
  same 2,050 moving balls as the indoor weights, with the indoor weights: 79 % of vA's balls are in the
  right place (68 % before) and 70 % of the balls are found (69 %). A ball read before is read again.
  Beach courts are unchanged.

- **Docker: every image now has its own profile.** `docker compose up -d --build` without
  `--profile` starts nothing any more: use `docker compose --profile nvidia up -d --build`
  for the NVIDIA image (the former default), `--profile rocm` for AMD or `--profile cpu`
  (without `app-cpu` at the end any more).
- The players are picked with their feet in the court's lines first, then those who move,
  and the detector's confidence only after: a spectator standing right behind a baseline,
  seen more surely than a player half turned away, is no longer taken for that player. The
  first frame of the tracking is one where every player stands in the lines, when there is
  one near the frame chosen. On the 12 analyses tried, the players and the frame are the
  same as before.
- A player the tracking lost is taken back in the court's lines (0.75 m around them), and
  no longer on a line judge, an umpire or a spectator standing behind or beside the court:
  somebody out there is only followed as a player who walked there. In a televised singles
  match, the far player was being followed on a line judge for up to 12 s at a time, and in
  a club singles on a spectator seated at the back of the hall for 22 s. The scores of the
  five reference videos are unchanged.
- Faster badminton analysis on a graphics card, with the same results: the frames are prepared
  for the pose model on the graphics card (resized and padded there, not by the processor), the
  next frames are read while the model works, the zoomed second look at the players goes by
  batches of each half-court, the video is cut into takes while the detection runs, and the HUD of
  the video is drawn by several processes at once (`NITOMATCH_RENDER_WORKERS`, up to 4 by
  default). On an RTX 4060 laptop, 92 s of 1080p video at 60 frames per second: detection 150 →
  110 s, zoomed detection 118 → 90 s, video 53 → 36 s.
- The margin around the picture on the court step goes up to twice the picture on each side (150 %
  and 200 % after 100 %), for a camera close to the court whose corners are far outside it.
- The court step says which corner to click by where it is in the picture and how far it is from
  the camera (1. bottom left, near; 2. bottom right, near; 3. top right, far; 4. top left, far)
  instead of "Baseline A / B", and that starting with the far baseline works too.
- Football is analysed faster on a graphics card. The frames are resized for the detector on the
  card instead of the processor, and the clock of a score banner is first looked for during 20 s
  at each place of a video, over 90 s only where something ticks: most videos have no banner, and
  finding that out decoded up to seven and a half minutes of each camera. Two minutes of a match
  filmed by two cameras, on an RTX 4060 laptop: 583 s -> 434 s (detection of the 60 fps camera
  188 -> about 155 s, score banner 139 -> 25 s). The same score, shots and shirt number, and 21 of
  the 23 actions at the same moment; a pass and an interception found in the first seconds, and a
  pass followed by an interception at 59 s read as one pass of the other team.
- One analysis runs at a time on the graphics card, whatever the sport.
- The page of a match looks the same in both sports: the same head, the same tabs, the video (where
  the results are checked and corrected) before the results, the export last. Football's **Video**
  tab moved before **Results**.
- Badminton: correcting a rally no longer draws the HUD video again by itself, which took minutes.
  The results are computed again in seconds; the video says when it still shows the results from
  before, and **Draw the video again** brings it up to date when you want it.
- Football: what you correct in the Video tab is written in the match file (`known.corrections`),
  where it was typed by hand before; a correction can now also say that an action did not happen
  (`none`), name who intercepted or saved (`interception`, `save`), and add an action the analysis
  did not find (`new`).
- Install guide for Windows, for people who never used PowerShell: one `winget` command installs
  the four requirements and accepts their licences, the project is fetched into the home folder
  from a PowerShell opened the normal way (not as administrator), and the troubleshooting table
  says what to do when `git` is not recognized.
- Install guide of the website: a command longer than its box is shown whole, on several lines cut
  between two words, where it had to be scrolled sideways.
- The score in the HUD's top bar is a little smaller (as big as the panels' other figures), so that
  it no longer crowds the team names on its line.

### Fixed

- **Table tennis: the ball no longer jumps to something else on the video.** The trail could go from the ball to the next
  table's one, or to a mark behind the player who had just hit it. The ball is now placed from the flights that were
  read: where it is hidden along one of them, its place is worked out and drawn as dots, never as seen. Points, strokes
  and statistics do not change. Analyse a match again to have it. See `docs/table-tennis.md`.

- **Football: the assistant referees are no longer players.** With the referee's colour given, one person in it was
  kept at a time: the assistants, in the same shirt, went to the team whose colour was nearest, or took the place of
  the referee, who then became a player. On a full-size pitch one assistant is now set aside along each touchline,
  besides the referee. On an eleven-a-side match, the "blue player" who was an assistant for three minutes is gone. A
  match already analysed gets it when its teams are computed again. See `docs/football.md`.

- **Football: a team in navy called "blue" no longer vanishes into the referee's colour.** When every shirt of a team
  was nearer to the referee's colour than to the team's own name, the referee's colour took the whole team, and its
  players then went to the other one. The two teams are now found first, and the referee after them.

- **Football: a goalkeeper in black is no longer an outfield player.** When no goalkeeper colour is given, a dark kit
  reads as the colour of a team in blue or black, and a goalkeeper was only recognised inside his goal area: further
  out, he was mixed with an outfield player or left out. Who stands alone at the back in a kit no outfield player
  wears is now the goalkeeper of that end, on a full-size or reduced pitch. A match already analysed gets it when its
  teams are computed again. See `docs/football.md`.

- **A video whose sound ends before its pictures no longer fails at the end of the analysis.** The writing of the
  video stopped with the sound, and the analysis with it ("Broken pipe"). The rest is now silent. This concerns the
  videos drawn for badminton, tennis, table tennis and volleyball.
- **macOS: no more empty squares on the video.** The font used on a Mac had no "·", which separates what is written on
  the badminton and table tennis videos. Another one, of nearly the same width, takes its place.

- **Windows: an analysis no longer stops because its page is open.** The page reads a video's record while the
  analysis writes its progress there, which Windows may refuse: it is now tried again.
- **Videos whose pixels are not square** (a 4:3 picture stored as 1920x1080, as some converters write them)
  are read with the proportions a player shows, in badminton, tennis and table tennis. The court or the
  table was seen a third too wide: the camera found was wrong, and the video with the drawings came out
  stretched. Such a match set up before has to be added again.
- **Table tennis: the ball over a table washed out by daylight.** A table that mirrors a window is as pale
  as the ball, which was then lost just where it bounces, and most rallies with it. What passes over such a
  table is now brought out before the ball is looked for. Other tables are read as before. See
  `docs/table-tennis.md`.
- **Table tennis: the ball of a table filmed from afar.** Every video was reduced to 720 lines, where the ball of a
  distant table is smaller than its network can see. The size now follows the table: up to 1080 lines when the video
  has them. Such a match takes longer to analyse; the others are read as before.
- **Table tennis: forehands are no longer taken for backhands, and topspins are recognised.** The side is read from
  the swing before the contact, and the kind from how far the hand climbs as well as from the ball's flight, so the
  last stroke of a rally has a kind too. On 137 strokes labelled by eye, 116 kinds are right instead of 73. See
  `docs/table-tennis.md`.
- **Table tennis: fewer serves read during the toss, and fewer strokes after the point.** The toss was sometimes taken
  for the serve, a quarter of a second early, and the ball given back once the point was over for more strokes.
- **Table tennis: a point the video missed is put back where there was time for it.** The score's search now looks at
  the seconds between two points: a missing one needs a long pause, and of two serves in a hurry the short rally is
  the let. It also supposes that a video stops when its match is over. On three matches compared with the umpire's
  board, 10 games of 11 have the right score instead of 6, and all of them when the board is read. See
  `docs/table-tennis.md`.
- **Table tennis: the ball given back between two points is no longer a rally.** It goes over the net
  like a serve, but nobody is ready to play: a rally of one or two strokes is left out when the players
  stand straighter than in the long rallies of the same video. The other way round, a rally of which
  little was seen now counts when they are ready.

- **Table tennis: more of the rallies are read when the ball is seen imprecisely.** A ball placed a pixel
  or two aside looked like a stroke or a bounce that nothing explained, and the whole rally was given up.

- **Table tennis: a stroke played right after the bounce no longer hides the rally.** At 30 frames a
  second two or three pictures separate them, too few for the bounce to be found.

- **Volleyball: fewer rallies read in dead time.** A ball passed back after the point, bounced by the
  server or rolling was taken for a rally. A rally is now kept only when its ball is seen going over the
  net: above the tape between the posts on the picture, or, from a camera that looks along the net,
  from one side of it to the other. On six indoor venues (194 points read on the scoreboard), the
  rallies with no point fall from 129 to 64, for 135 points found instead of 153. Warm-up is not told
  apart: its balls do go over the net.

- **Badminton: only the people playing are followed.** A player who walked out past a spectator could
  leave their name on them for the rest of the match: it now goes back to the player as soon as they
  are in the lines again, and what the spectator did meanwhile is forgotten. A player lost for
  more than 1.5 s, or after a cut in the video, is only looked for in the lines, no longer among the
  people standing next to them. Partners in the same kit no longer exchange their names when they
  cross or after a cut: their shoes tell them apart.

- **Badminton: rallies of an edited video are no longer dropped from the score.** When the pauses were
  cut out of the video, the main rally between two cuts is counted as a point.

- The automatic marks search of a football camera that follows play, when the detector looked at
  1 frame out of 2 (`detect --stride 2`), sampled frames without people boxes: the people were not
  set apart from the lines there. It now takes the people of the nearest detected frame (2 frames
  away at most): on the wide 4K test, 16 px from the marks read by eye, as with every frame.

- **Football goalkeepers of a camera that follows play are the goalkeepers.** On the wide 4K view of
  an eleven-a-side match, both goalkeepers wear black: the colours put one in each team (the orange
  shorts of one, the dark shirt of the other) and only two short pieces of one of them were found in
  goal. The goalkeeper, hardly filmed, was then the one player of his team left free, and his track
  took the substitutes on the bench, the public behind a goal and field players of both teams: 49
  and 74 s "seen", average places 30 m out of goal, 8 and 16 % of the time off the pitch. On a
  full-size or reduced pitch `teams` now also takes as that end's goalkeeper a piece in a team's
  colour that stays in a goal area (its depth and width half as large again, in front of the goal
  line: the public behind it is put on the line), 3 s at least, the deepest one at a time; `identify`
  gives a goalkeeper only those pieces, never one far from both goals; `fuse` gives him the team of
  the goal he keeps after 3 s in it. Same clip: 14 and 50 s, places 4 and 7 m from their goal line,
  never off the pitch; the same possession (47 / 53 %), one pass fewer for each team (the pieces the
  goalkeepers no longer take are counted for their team, without a player). Five-a-side is unchanged.

- **A camera that follows play no longer throws the ball away.** What is seen as a ball at one place of
  the picture all match long is not the ball (a mark, a lamp) and is left out; but a camera that follows
  the ball keeps it near the middle of its picture, and one ball in six that the detector was sure of
  went with the marks. For such a camera a place is now a direction seen from it, whatever way it is
  turned, and a box the detector is sure of stays even where the others are weak (the ball rolling over a
  penalty spot). On the wide 4K view of an eleven-a-side match, against the pictures read by eye: the
  ball on 34 of 39 (28 before), something else taken for it on 1 (4 before), the right team with the ball
  on 15 of 17 (14 before). Matches filmed by fixed cameras are read exactly as before.

- **RF-DETR finds the players far away on a full-size football pitch.** RF-DETR resizes every picture
  to its square input without keeping its shape: a 16:9 picture is squeezed to 56 % of its width, and
  somebody a few pixels wide then scores under what a person needs. On a wide 4K view of an
  eleven-a-side match (49 pictures counted by eye), 241 of the 897 people on the pitch had no box,
  the two teams came out as one colour and the team that has the ball was the right one on 5 pictures
  of 17; a larger input changed nothing. On a full-size pitch (ten or eleven a side, or goals of 7 m)
  `detect` now gives RF-DETR each picture in 3 x 2 tiles sharing a band, each at the size the model
  was trained at, and puts the boxes together again: nobody is left without a box, the teams are told
  apart and the right team has the ball on 14 pictures of 17. The app tells `detect` the match
  (`football detect --match <match.yaml>`; `--tiles 3x2` or `--tiles none` by hand). Detection takes
  half as long again on such a match; smaller pitches and YOLO are analysed as before. The ball is
  not found more often: see `docs/football.md`.

- **A camera that follows play behind a lens that bends the picture: its marks are found, and hold
  from one goal to the other.** The movement of such a camera is a free map per frame, chained from
  keyframe to keyframe. A wide lens bends straight lines by one or two percent at the corners: each
  map hid a little of it, and the chain was the movement of no camera. On a wide 4K clip, 30 marks
  read by eye on 7 frames could not be held by one camera (55 px left; the marks of one end drawn
  106 to 518 px off by a camera fitted on the other end and the middle), and the marks were not found on every run (four sets
  of people boxes out of five, the pitch 95 to 101 m long). Before the marks are searched
  (`football calibrate --auto`, "Find the marks", and the analysis that finds them itself), the
  movement is now made that of one camera behind one lens (`settle.py`): frames kept every 6 degrees
  of view, corners matched between them, the turn of each, one focal length and one bend fitted on
  all at once; then the bend is kept that holds the lines found best (the matched corners tell it
  loosely, the pitch sharply). The movement made is written as `drift.json` with `"lens": {"k1"}`,
  the measured one kept as `drift.measured.json`; everything that takes a pixel to the pitch goes
  through the bend (`Drift.straight`, `Drift.bent`). That clip: found with each of the five sets of
  boxes, the same pitch within 10 cm for four of them (105.3 x 69.1 m), the marks read by eye 16 to
  18 px away (38 to 44 the worst). A 4K clip through a long lens that bends half as much: its marks
  clicked by hand 21 px away where they were 66 (78 for 230 the worst), the pitch 106.3 x 68.2 m
  where it was 110.5 x 68.9. A lens that does not bend (under 0.005) is searched as before. The
  search takes two to three minutes more for a lens that bends. A `drift.json` made this way is read
  rightly by this version only: update what runs the analysis before what prepares the match.

- **A first name given to a football player found holds.** A name was tied to the three longest
  pieces of track of each camera only, and every calculation built again as many players per team as
  the match file announces: the rest of a named card was dealt again (on a two-camera five-a-side
  test, a card kept about 80 % of its frames from one calculation to the next, some half), and with
  one player announced too many a new unnamed card came back each time, asking for a name again. What
  the owner validated is now written down (`cards.json` in the run folder: the first name, the team
  and the pieces of each player found) and kept: a piece stays with its card unless the owner says
  otherwise on the video, a named player stays in the team of his card, two players found given one
  first name become one, and a place freed that way is not filled again. A card can be set aside:
  not a player (`@none`), or one too many (`@spare`: its pieces go back to the others). On the same
  test a card now keeps 96 to 100 % of its frames, and with six announced for five on the pitch the
  twelve players found become ten after one calculation, none without a name. The cards are forgotten
  when the tracks are made again.

- **A football video that ends on a shot no longer fails.** With a camera at each goal, when the last
  player to have the ball shot, the ball changed its way or came back from the goal, and the video
  stopped before anybody had it again, the step "Actions (passes, shots, goals)" stopped with
  `'NoneType' object has no attribute 'start'` and the whole analysis failed. The shot is now read;
  nobody is seen with the ball afterwards, so it is a save only when the goalkeeper turned it away
  in front of his line. Videos that did not fail give the same actions as before.

- **Football players taken for the referee, and passes nobody made.** A team in a colour near the
  referee's (navy blue against black) had its players set aside as referees: eight "referees" at once,
  more than half of its play lost. Only one referee is kept on the pitch at a time; the others go to the team
  whose colour is nearest. Pieces of track that no named player gets but that wear a team's colour now
  carry the ball for that team (`unknown.csv`): their passes, interceptions and shots count for the team
  (`unknown_player`), with no player named. On a 4-minute 11-a-side clip: 16 actions found before, 35
  after, possession 70/30 before, about 50/50 after. A shirt colour of its own, `turquoise`, for the
  pale blue-green of many referees.

- **Football first names follow the players, not their numbers, after a recalculation.** Each
  recalculation numbers the players found again (A1, A2...); "Name the players" kept a first name
  typed on its old number, so after saving it still asked to save names, and saving them again
  renamed the wrong players. The names saved are now shown as the recalculation gives them back; a
  name typed meanwhile goes to the player with the same pictures; and the page says where it stands
  (everyone named, or how many were left without a first name and why).

- **A football recalculation is followed again when its page opens.** Saving the players' first
  names starts a recalculation; leaving "Name the players" and coming back showed the old names and
  no sign of it, and saving again was refused. The page now follows the match's running job when
  it opens, its progress (share, step, Stop) stays in the bar at the bottom, and a name typed
  meanwhile is kept. The page also says that a first name is usually all: tapping a picture only
  corrects a card that mixes several people.
- **A ball parried past the post is no longer a goal.** A ball that went behind the goalkeeper
  counted as a goal; parried past the post, it passes nearer the camera too. A goal now needs the
  ball shown in the goal: on a marked goal, between the posts, under the bar and past the line
  (seen wide or over, it is a save or off target); else the net moving where it went, which the
  detection pass now measures (how much each part of the picture changes). Without either, the
  action is left for the owner to confirm, with a note saying why. On the futsal test video
  (every shot saved) the six goals found are gone; on the goalkeeper POV video, the ball tipped
  over the bar is a save. Sessions detected before keep their saves and catches, and their balls
  behind the goalkeeper are asked rather than counted as goals until they are analysed again.
- **The goalkeeper is followed without jumps.** The path of the person followed never jumps to
  another player: it moves at most six body sizes a second and starts again near where it was
  after a gap, and someone in another shirt is never followed. On the futsal test video this
  removed three goals wrongly counted (they were saves).
- In Docker, drawing the HUD video no longer risks killing the server. The processes that
  draw it pass the frames through shared memory, 75 MB with four of them in 1080p, where
  Docker gives a container 64 MB: `docker-compose.yml` now gives 1 GB (`shm_size`), the
  worker's `docker run` takes `--shm-size=1g`, and wherever the space is smaller the video
  is drawn by fewer processes, or by the server alone.
- The app no longer stays on "Server offline" when it is opened before the server is ready: the
  page asks again until the server answers, `start.ps1` opens it once the server is ready (it takes
  several seconds to load), and a video that cannot be sent says what to check instead of
  "network error".
- The server no longer answers every request with an error (and the app no longer shows "Server
  offline") on an install made with OpenTelemetry 1.46.0, a library FastAPI uses: FastAPI is
  updated to 0.165.2, which works with it.

- **Table tennis: a television camera that moves between two games no longer loses the table.** When the camera
  zoomed or changed its place after the picture the corners were set on, nothing more was read: on a match in three
  games, the last two were lost. The table is now found again by its white border, and the match is followed from there.
  Close-ups and replays are still left out.

## [0.1.0-beta] - 2026-12-02

First public version of NitoMatch (badminton), as a beta: NitoMatch Beta.

### Added

- Graphics cards other than NVIDIA: the analysis runs on AMD (ROCm), Intel Arc and Apple
  silicon as well, or on the CPU; the installer picks the PyTorch build of the card, and
  the HUD video is encoded by the card's own encoder when it works (NVIDIA, AMD, Intel,
  Apple). `NITOMATCH_DEVICE` forces a choice.
- Analysis from the command line (`analyse.ps1`, `analyse.sh`): questions for what is not
  given as an option, a window to click the court corners, results next to the video or
  in the web app's list (`--library`).
- Install guide: a table of the minimum and recommended requirements (system, memory,
  graphics card, disk, software), with the computing time and the memory use measured
  with and without a graphics card.
- Analysis of badminton videos on your own computer: court calibration, player tracking,
  shuttle tracking, hits, rallies, landings and 3D flights.
- Shot types with the speed off the racket: short / long serve, smash, half smash, kill, clear, drop,
  cut slice, reverse slice, drive, push, block, lift, net shot, spin net.
- How every shot was played: forehand, backhand or around the head (the racket hand of each player is
  read from the video), straight, middle or cross-court, contact height against the net tape, and the
  height of the jump on smashes. Shown in the HUD, the rally table and the per-player statistics.
- Who hit: two hits in a row by the same side are no longer accepted when the shuttle was watched all
  the way and never came back from the other side (nobody can have replied in between).
- Edited videos (a broadcast, a montage): stretches shot by another camera are left out, jump cuts
  between rallies are found, and partners who look alike are told apart again after a cut by how tall
  they stand.
- Score read from the video with the rules of the game, with manual correction per rally.
- Singles: the serve is found from the two players alone (diagonal service courts, both still for a
  second), so points are counted even when the shuttle is hardly seen, as with a wide-angle camera
  far from the court.
- Hits and landings told apart by physics: a hit is a change of speed that free flight (gravity
  and air drag) cannot explain, so the top of a lob is no longer taken for a hit; the landing
  is read where the shuttle first touches the floor, not where it comes to rest after sliding.
- Coaching: point explanations, team priorities, per-player posture and footwork.
- Coaching, tactics: return of serve, who lifts first, high shuttles attacked or cleared,
  where the server, the receiver, the defenders and the front player stand, points lost
  within four shots; a game plan per side (the opponents' weaknesses turned into what to
  play against them); advice for beginners, intermediate and advanced players, picked from
  a level estimated for each player (the app can show another one).
- Custom HUD video: themes, colours, club logo, court map with an optional rally path.
- 3D replay of any point with a free camera and screenshots; a "?" button explains the
  camera controls, a drawing mode adds arrows, lines, rectangles, zones and notes on the
  frozen picture, and the sequence can be recorded as a video (MP4 or WebM).
- 3D replay, bodies and shuttle: players are no longer flat (shoulders and hips get their
  depth back, turned as for a player facing the net), keep a body while they are hidden,
  and no longer jump; the shuttle flies a continuous free flight between two hits where
  no 3D fit is reliable.
- Tracking: a second, zoomed detection pass for players who are small in the picture or
  were lost; partners exchanged after crossing get their names back (from their outfits);
  feet hidden behind somebody are no longer read at the bottom of the detection box.
- Video player: buttons and the J / K keys to jump 10 seconds back and forward.
- HUD: a smash radar at the bottom right shows the speed of the last smash for two seconds,
  with its hitter, a gauge and "record" for the fastest of the video (a HUD element like
  the others, on by default).
- Shot types: a drive cut off near the net is no longer taken for a drop. Drive or drop is
  decided by where the shuttle would come down if nobody touched it.
- Court corners out of the camera's view: placed in a margin around the picture, dragged past
  its edge, nudged pixel by pixel (arrow keys, or buttons and x / y fields on a phone), with undo.
- Out of memory: the analysis frees GPU memory between steps and after each job, retries
  with smaller batches, and the app says what to free (on Windows, often space on the system
  drive for the page file).
- Cancelling an analysis: a button on its page and in the list stops an analysis that is waiting
  or running, at any step and within seconds, and the next one starts. A cancelled analysis is
  not an error: the steps that had finished stay cached and it can be started again as it was,
  or deleted. An analysis that already had a result keeps it: the video and the statistics are
  now replaced only once the new ones are complete. Deleting the analysis in progress cancels
  it first.
- Public website: landing page, in-browser demo, install guide, legal notice; no cookies,
  no analytics, nothing loaded from other websites.
- Docker image (GPU and CPU), install scripts for Windows, macOS and Linux.
- Open-source project files: AGPL-3.0 licence, trademark policy, contribution and code
  guidelines, roadmap.

### Fixed

- Website: a direct link to one of its pages (`/docs`, `/demo`, `/legal`) answers 200 on
  GitHub Pages; the page was shown, but with the status 404.
