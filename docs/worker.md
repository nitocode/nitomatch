# Analysing for a server

The local app and the command line analyse the videos of the person in front of the
machine. `nitobad.worker` analyses the videos a server hands out: the hosted NitoMatch
service, or any server that speaks the same few calls. It is the same pipeline, with the
same results.

```bash
cd backend
NITOMATCH_WORKER_TOKEN=nmw_... python -m nitobad.worker --server https://app.nitomatch.com
```

On Windows (PowerShell): `$env:NITOMATCH_WORKER_TOKEN = "nmw_..."` first. The server's
address can also be given as `NITOMATCH_WORKER_SERVER`. Prefer the variable to `--token`:
a command line can be read by the other users of the machine.

| Option | What |
|---|---|
| `--server` | address of the server; `https` only, except for this very machine |
| `--token` | this worker's token, given by the server's owner |
| `--workdir` | where a video is kept while it is analysed (default: the temporary folder) |
| `--poll` | seconds between two questions when there is no work (default 10) |
| `--once` | stop after one analysis, or at once when there is none |
| `--sports` | the sports to take, e.g. `badminton` (default: `badminton,football,goalkeeper,padel,table_tennis,tennis,volleyball`; or `NITOMATCH_WORKER_SPORTS`) |

What to know before leaving it running:

- **It only makes outgoing calls.** Nothing has to be opened on the machine or its
  router: a laptop at home works as well as a rented graphics card.
- **It needs what an analysis needs**: the models (`python scripts/download_models.py`)
  and, to be of any use, a graphics card ([install.md](install.md)). It refuses to start
  without the shuttle weights rather than deliver less than what was asked (a worker for
  football alone, `--sports football`, does without them).
- **One analysis at a time**, and nothing is kept: the video and the results are removed
  from the machine as soon as they are sent, whatever happened.
- **Stopping it** (Ctrl+C, or SIGTERM on a rented machine) gives the analysis in progress
  back to the server at once, for another worker.
- **A failure says whose it was.** Out of memory, a full disk or a network cut are the
  machine's: the server may try again, here or elsewhere. Anything else is the video's or
  its settings': the server is told not to.

## On a rented graphics card

A rented machine starts from nothing each time, so `Dockerfile.worker` builds an image
of the worker alone, with the model weights inside: no web interface, and nothing to
download when it starts. It runs as user 42420 with `/workspace` as its home, which is
what OVHcloud AI Training requires; other hosts run it the same way.

```bash
docker build -f Dockerfile.worker -t nitomatch-worker .   # --build-arg DETECTOR=rfdetr: RF-DETR, no Ultralytics
docker run --rm --gpus all --shm-size=1g -e NITOMATCH_WORKER_SERVER=https://... -e NITOMATCH_WORKER_TOKEN=nmw_... nitomatch-worker --once
```

The image is about 4.6 GB to send to a registry. The host only needs the NVIDIA driver:
the PyTorch wheels bring their own CUDA libraries.

On OVHcloud AI Training, push the image to the project's registry (`ovhai registry
list`), then start one job per analysis. The job's command replaces the image's, so give
it whole:

```bash
ovhai job run --flavor l4-1-gpu --flavor-count 1 \
    -e NITOMATCH_WORKER_SERVER=https://... -e NITOMATCH_WORKER_TOKEN="$NITOMATCH_WORKER_TOKEN" \
    <registry>/nitomatch-worker:<tag> \
    -- bash -c "cd /workspace/backend && python -m nitobad.worker --once"
```

With `--once` the job ends after the analysis, and so does the billing. Measured once on
an NVIDIA L4: 92 s of 60 fps video analysed in 314 s, transfers included (427 s on an RTX
4060 laptop), after about a minute and a half to start the machine and fetch the image.

## The protocol

Every call is a `POST` with a JSON body under `<server>/api/worker/`, with the header
`Authorization: Bearer <token>`.

| Path | Body | Answer |
|---|---|---|
| `claim/` | `{"sports": ["badminton"], "kinds": ["analysis", "motion"], "version": "..."}` | `{"job": null}`, or `{"job": {...}}` now this worker's |
| `jobs/<id>/progress/` | `{"stage": "detect", "progress": 0.4}` | also the sign of life |
| `jobs/<id>/outputs/` | `{"name": "output.mp4", "content_type": "video/mp4"}` | `{"url", "method", "headers"}`: where to send that file |
| `jobs/<id>/done/` | `{"outputs": [{"name", "content_type"}], "summary": {...}}` | |
| `jobs/<id>/failed/` | `{"error": "...", "retry": true}` | |

A job is `{"id", "sport", "attempt", "settings", "video": {"url", "name", "size"},
"silence_seconds"}`. `settings` are the pipeline's `JobSettings` (`corners`, `mode`,
`init_time`, `player_names`, `hud`, `trim`...), as in `stats.json`. `video.url` and the
links to send results to hold their own authorisation; they may be relative to the server.

The worker reports every few seconds (stages `detect`, `shuttle`, `track`, `render`, then
`upload`). A worker silent for `silence_seconds` loses its job to another one; from then
on, and when the job was deleted, every call about it answers `409` and the worker drops
it. The results sent are `output.mp4`, `stats.json`, `tracks.npz` and `scene.npz`; the
summary holds the few figures a server shows next to the video (players' distance and top
speed, rallies, shots, score, and how long the run took on which device).

## Football

A football match is prepared before it is analysed: its composition (teams, players per
side, referee) and the calibration of each camera, with the app ([football.md](football.md)).
The server keeps that preparation as the match's **setup bundle** (the app's export, kind
`setup`) and hands the match out as one job:

| Field | What |
|---|---|
| `sport` | `"football"`: only given to a worker that claims it |
| `videos` | every camera: `[{"camera": "cam1", "url", "name", "size"}, ...]`, named as in the match file |
| `video` | the first camera, as for badminton |
| `setup` | `{"url", "size"}`: the bundle of the match. An `analysis` bundle also works: only what changed is computed again |
| `settings` | `{"lang": "fr", "minimap": false, "watch": false}`, all optional: the language of the steps' messages, a top-view video per camera, and a light copy of each camera's video |

The worker imports the bundle into a folder of the job's own, points each camera at the
video downloaded for it, and runs the analysis the way the app's Analysis tab does (`sync`
when two cameras are not lined up yet, then `detect`, `drift`, `teams`, `identify` per
camera, `scoreboard`, `fuse`, `events`, `stats`): those are the stages it reports, after
`download`. As a stage comes back for each camera, the `progress` sent with it is the whole
analysis's, not the stage's. It refuses a match whose cameras are not all calibrated or were cut on the
computer that prepared it (the cut copy stays there), and says so without a retry.

It sends back `analysis.zip` (the match with everything the analysis wrote, which the
app imports to name the players and correct the actions without analysing again),
`match.json`, `events.json`, `heatmaps.png`, and `minimap-<camera>.mp4` when asked. With
`"watch": true` it also sends `watch-<camera>.mp4`, a copy made to be watched on a web page: a 4K
video at 60 frames per second stops to load on an ordinary line and takes seconds to jump to
another action. The copy has the same clock as the video, in H.264, 1080 lines and 30 frames per
second at most, 6 Mbit/s at most, a key frame every second, ordinary colours. It is made beside
the analysis, by the card's own video circuits where it has them (before the analysis on a card of
less than 12 GB). There is none for a video that is light already, and one that cannot be made or
sent is left out without failing the job: a page then plays the video itself. The
summary holds the score (`score_end`, team A first), each team's goals, passes and shots,
and each player's distance and top speed.

A camera that follows play may come without its marks: the analysis measures its movement, then
finds them on the video (see "A camera that follows play" in `football.md`). When they are not
found the analysis fails (`retry` false) and, just before saying so, the worker sends the movement
it measured as `drift-<camera>.json` (`application/json`): the server may give it to the app that
prepares the match as the camera's measured movement (`.../motion/local`), whose marks are then
clicked without a `motion` job.

### The movement of a camera that follows play

A camera that turns and zooms from a fixed spot needs its movement measured (`drift`) before
its marks are clicked on several frames. A server that prepares matches without a graphics card
hands that out as a job of its own, to a worker that says it can (`"kinds"` holding `"motion"` in
`claim/`; the worker sends the kinds of the sports it was started with, `motion` with
football):

| Field | What |
|---|---|
| `kind` | `"motion"` (a job without `kind` is an analysis) |
| `sport` | `"football"` |
| `camera` | `cam1` to `cam99`: the camera measured |
| `video` | `{"url", "name", "size"}`: its video |

The worker downloads the video, measures its movement (stages `download`, then `drift`) and sends
one file, `drift.json`; the summary holds `camera`, `frames` and `keyframes`. The server gives it
to the app that prepares the match: `POST /api/football/matches/<match>/calibration/<camera>/motion/local`,
`{"path"}`, a file under the app's root or its video folders, checked (a movement of a camera
that follows play, as many frames as the camera's video) and taken as the camera's own. A job of
a kind this worker does not know goes back to the server (`failed/` with `retry: true`).

The shirt numbers are read only where the reader's weights are
(`football numbers-train`, see [football.md](football.md)): `Dockerfile.worker` does not
hold them yet, so its players are told apart by their looks alone.

## Goalkeeper

A goalkeeper session ([goalkeeper.md](goalkeeper.md)) needs no preparation: one video and what
its owner said of it.

| Field | What |
|---|---|
| `sport` | `"goalkeeper"`: only given to a worker that claims it |
| `video` | `{"url", "name", "size"}`: the session's one video |
| `settings` | all optional: `name`, `date`, `goalkeeper` (`{"name", "height_m"}`), `goal` (`{"format": "eleven"}`, `eight`, `five`, `futsal`, or `{"format": "custom", "width_m", "height_m"}`), `lang` |

The worker runs the analysis the way the app does: `scan` (the sequences and the views of the
video), `detect` (the goalkeeper and the ball, nearly all of the time) and `results`, the stages
it reports after `download`. A goal no pitch has is refused without a retry.

It sends back `analysis.zip`, the session's bundle (what was said, the sequences, what the
detector saw, the results and a picture of each view, never the video), and `match.json`. With
the bundle the app (`POST /api/goalkeeper/import/local`) shows the session, takes its
corrections, marks its goal and computes the results again in seconds, without a graphics card.
The summary holds the goalkeeper's name and the counts of the session: `actions`, `shots`,
`saves`, `goals`, `unknown` (shots whose end was not seen), `save_rate`, `dives`,
`distributions`, and `seconds` of video analysed.

## Tennis

A tennis match ([tennis.md](tennis.md)) is one video and the settings of the app.

| Field | What |
|---|---|
| `sport` | `"tennis"`: only given to a worker that claims it |
| `video` | `{"url", "name", "size"}`: the match's one video |
| `settings` | `corners` (needed: the court's four corners in the picture at `corners_t` seconds); optional: `mode`, `names`, `hands` (`{"A": "left"}`; a player left out is read from the video), `near_at_start`, `format` (1 to 7), `score_start`, `level`, `trim`, `init_time`, `focal`, `point_overrides`, `hud`, and the match's `name` |

The worker runs the analysis the way the app does; the stages it reports after `download` are
`detect` (the players and the ball), `track` (the shots, the points, the score) and `render`. Missing
corners or a format that does not exist are refused without a retry.

It sends back `output.mp4` (the part analysed, with the HUD), `match.json` and `analysis.zip`, the
analysis's bundle: the settings, the results, the points read and the players' places, never a video.
The app (`POST /api/tennis/import/local`) opens it, and takes corrections (names, hands, score, points)
in about a second, without a graphics card. The summary holds the `players` (`name`, `hand`,
`points_won`, `aces`, `winners`), the count of `points`, the `longest_rally` in shots and the `score`.

## Padel

A padel match ([padel.md](padel.md)) is a tennis job whose `sport` is `"padel"`: the same settings, stages,
files and summary, with these differences. `corners` are the four ends of the two **service lines** (near left,
near right, far right, far left), `mode` is always doubles, and `point_overrides` may also name shots
(`{"12.3": {"shots": {"14.20": "bajada"}}}`). The app opens the bundle with `POST /api/padel/import/local`.

## Table tennis

A table tennis match ([table-tennis.md](table-tennis.md)) is one video and the settings of the app.

| Field | What |
|---|---|
| `sport` | `"table_tennis"`: only given to a worker that claims it |
| `video` | `{"url", "name", "size"}`: the match's one video |
| `settings` | `corners` (needed: the table's four corners in the picture at `corners_t` seconds, in any order); optional: `names`, `hands` (`{"A": "left"}`; a player left out is read from the video), `end_at_start` (who plays from end 0, the nearest to the camera or on the left of the picture), `games_to_win` (1 to 4), `points` (11 or 21), `score_start`, `level`, `trim`, `point_overrides`, `hud` (the HUD's settings, [table-tennis.md](table-tennis.md#the-video)), and the match's `name` |

Its stages, its files and the way the app opens it (`POST /api/table-tennis/import/local`) are tennis's. The
summary holds the `players` (`name`, `hand`, `points_won`, `serve_won`, `receive_won`), the count of `points`, the `longest_rally` in
strokes and the `score`.

## Volleyball

A volleyball match ([volleyball.md](volleyball.md)) is one video and what its owner said of it.

| Field | What |
|---|---|
| `sport` | `"volleyball"`: only given to a worker that claims it |
| `video` | `{"url", "name", "size"}`: the match's one video |
| `settings` | all optional: `name`, `date`, `level` (`beginner`, `club`, `competitive`, `pro`), `court` (`{"kind": "indoor"}` or `beach`, `"net"`: `men`, `women`, `mixed` or a height in metres), `teams` (`{"A": {"name", "color"}, "B": {...}}`), `views` (`{"0": {"points": {...}, "lines": {...}}}`: the court marked on the first picture of the video, as the app's Court tab keeps it), `lang` |

The worker runs the analysis the way the app does: `detect` (people, postures, ball, the camera's
moves, nearly all of the time), then `results` when the court was marked, the stages it reports
after `download`. A net no court has, or marks that place no camera, are refused without a retry.

It always sends back `analysis.zip`, the match's bundle: what was said, what the detector saw, a
picture of each view and the marks, never the video. The app
(`POST /api/volleyball/import/local`) opens it: the court is marked or marked again on the
pictures, the rallies are corrected and the results computed in seconds, without the video and
without a graphics card (the video is only needed to watch it and to make an annotated video).
When the court was marked in `settings`, it also sends `match.json`; when it was not, the match
comes back to be marked and the summary says `marked: false`. The summary holds `marked`, the
`teams`' names, `points` and `sets`, the count of `rallies`, `longest_rally_s` and the count of
`highlights`.
