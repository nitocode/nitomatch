<div align="center">

# NitoMatch

**Open-source, local video analysis for racket sports, volleyball and football.**
Film your match from a fixed spot: NitoMatch tracks the players and the shuttle or the ball,
keeps score, measures speeds, explains points and renders a video-game style HUD —
all on your own PC.

[![CI](https://github.com/nitocode/nitomatch/actions/workflows/ci.yml/badge.svg)](https://github.com/nitocode/nitomatch/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

[Install](docs/install.md) · [Architecture](docs/architecture.md) · [Contributing](CONTRIBUTING.md)

</div>

## What it does

Badminton:

- **Players**: pose of every player (17 keypoints, YOLO11-pose or RF-DETR), tracking on the court,
  speed, distance, heatmaps, doubles formations, knee bend and footwork.
- **Shuttle**: TrackNetV3 tracking, hits and rallies, 3D flights (gravity + drag) from a
  single camera: speed off the racket, net clearance, landing in / out / net even when unseen.
- **Score**: the whole match is decoded with the rules of the game (winner serves,
  service courts, doubles rotation); you can give the final score or the score sheet,
  and fix any rally by hand.
- **Coaching**: why each point was won or lost, team priorities, per-player feedback with
  links to the moments in the video, from an editable knowledge base (`knowledge/`).
- **3D replay**: rebuild any point in 3D (players' positions and postures, shuttle path),
  orbit the camera, switch to TV / side / top views, step frame by frame and save captures
  for coaching notes.
- **HUD video**: themes, colours, ~20 elements, club name and logo, live preview, templates.
- **Real match videos**: a camera that moves a little is followed, the change of ends between
  games is found, and who serves is also read from the way the players stand.

Football (five- to eleven-a-side), from one or more fixed cameras, or one camera that follows play:

- **Players**: found and followed on every camera, named once per match (on their pictures or on
  the video), with or without bibs; distance, top speed, sprints, heat maps.
- **The pitch from above**: each camera calibrated from a few marks of the pitch, lens distortion
  corrected, several cameras fused into one position per player.
- **Actions**: passes, shots, goals and assists, interceptions and saves, from the ball and the
  players on the pitch; the score shown by a venue's camera is read; you can review every action.
- **Results and report**: rankings, speed profile, pass map, player cards, the top view drawn
  live on the video, and a report as a web page, a PDF, images or spreadsheet tables. For an
  eleven-a-side match, see [docs/football.md](docs/football.md): it is newer and less measured
  than five-a-side.

Goalkeeper (five-a-side and futsal to the full-size goal), from one camera behind or in the goal:

- **Every intervention**: dives, blocks, high balls, catches and distribution found in the video,
  each replayed with the goalkeeper's skeleton; save or goal in one key when the ball was not seen.
- **What a goalkeeper coach measures**: set position at the strike, reaction, time of the dive,
  reach, recovery, saves by side, height and zone of the goal; with the goal marked on the
  picture, the distance off the line and from the bisector of each shot.
- **Advice from the figures**, from an editable knowledge base (`knowledge/goalkeeper/`).

Volleyball (indoor six-a-side and beach), from one camera, a phone on a tripod or a broadcast:

- **Every rally**: serve, reception, set, attack, block and dig found in the video, who won the
  point and why; one click corrects a rally whose end was not seen, and everything follows.
- **The match sheet**: points, aces and serve errors, reception, attack efficiency, kills,
  blocks, digs, side-out and break-point, attack and setting by zone, runs, each player's line.
- **Coach, highlights, 3D, video**: advice from an editable knowledge base
  (`knowledge/volleyball/`), the longest rallies and the points that stand out, any rally
  replayed in 3D with drawing tools, and a video with the score, the players, the ball and the
  arrows of each rally drawn over the picture.

Tennis (singles), from one camera behind a baseline:

- **Every point**: the serve (first or second), each shot named (forehand, backhand, volley, smash,
  lob, drop shot) with its speed, its bounce and its height over the net, and the score kept by
  the rules (deuce or deciding point, tie-breaks, changes of ends); one click corrects a winner.
- **Statistics, advice, plan, video**: first serves, points won behind each serve, winners and
  errors, depth and direction, position; advice by level from an editable knowledge base
  (`knowledge/tennis/`), each point replayed on a plan, and a video with the score and the shots.
  First version: who won a point is often left to the owner's click (see docs/tennis.md).

Padel (doubles), from one camera behind a back glass:

- **Every point**: the serve, each shot with its family (volley, smash, lob...) and, when the video shows it,
  the glass it came off, the score kept by the rules; one click corrects a winner or a shot.
- **Statistics, advice, plan, video**: as for tennis, by pair. Beta: check the points (see docs/padel.md).

Table tennis (singles), from one camera behind the table or on its side:

- **Every point, stroke by stroke**: the serve, each stroke with its side, its kind and its speed, each
  bounce with its place on the table, how the point ended, and the score kept by the rules; live
  beside the video, and one click corrects a winner.
- **The statistics coaches use**: points won on serve and on receive, the three phases (serve and third
  ball, receive and fourth ball, rally), length of the rallies, where serves and rally balls land,
  forehand and backhand; advice by level with a drill (`knowledge/table_tennis/`).
- **Less to click**: the table is found by itself and you confirm it; a score board in the picture
  is read to help tell who won each point; each stroke says whether the ball was lifted or cut.
- **3D replay and video**: any rally in 3D with players who make the gestures, seen as on television
  or from behind a player; a video with a HUD of your own, the ball's trail and the bounces; and the
  condensed match, without the waiting between points. First version (see docs/table-tennis.md).

All:

- **Your data is yours**: every analysis exports as `match.json`, a documented format
  ([docs/match-format.md](docs/match-format.md)), and travels to another computer as one file:
  prepare a match here, analyse it on a faster machine, bring the results back.
- **Private by design**: the analysis runs locally, on your graphics card (NVIDIA, AMD,
  Intel Arc, Apple silicon) or on the CPU. Bilingual interface (French / English).
- **Command line too**: `analyse.ps1` / `analyse.sh` analyse a video without the interface.

The website (`/`) has a **demo** that runs the whole workflow on a synthetic match in the
browser — no install, no real video.

## Sports

| Sport | Status |
|---|---|
| Badminton (singles, doubles) | ✅ available |
| Football (five- to eleven-a-side, 1 to N cameras) | ✅ available |
| Goalkeeper (a part of football: one goalkeeper filmed in their goal) | ✅ available |
| Volleyball (indoor and beach, one camera) | ✅ available, first version |
| Tennis (singles, one camera) | ✅ available, first version |
| Table tennis (singles, one camera) | ✅ available, first version |
| Padel (doubles, one camera) | ✅ available, beta |
| Squash | 🔜 planned |

Every sport shares the app, the graphics card, the match format and the bundles; racket sports
will also share pose, tracking, court calibration and the HUD, each with its own court model,
ball tracker, flight physics, event rules, scoring rules and coaching knowledge. Football has an
engine of its own (several cameras, eleven steps). See [docs/architecture.md](docs/architecture.md).

## Quick start

| | Windows (direct install, recommended) | Linux / macOS | Docker (Linux + NVIDIA/AMD GPU, or CPU) |
|---|---|---|---|
| Needs | Python 3.12, Node 20+, ffmpeg, Git | Python 3.12, Node 20+, ffmpeg, Git | Docker (+ NVIDIA Container Toolkit for NVIDIA, AMD driver for AMD) |
| Install | `.\setup.ps1` | `./setup.sh` | `docker compose --profile nvidia up -d --build` |
| Run | `.\start.ps1` → <http://localhost:5173> | `./start.sh` → <http://localhost:5173> | <http://localhost:8000> |

```powershell
git clone https://github.com/nitocode/nitomatch.git nitomatch
cd nitomatch
.\setup.ps1
.\start.ps1
```

The installer picks the PyTorch build of your graphics card. Without the interface:
`.\analyse.ps1 C:\videos\match.mp4` asks a few questions, lets you click the court corners
and writes the HUD video and the statistics next to the video.

Videos and analyses go to `data/` in the project; choose another folder or disk on the **Storage**
page of the app, or with `.\setup.ps1 -DataDir E:\NitoMatch`.

Full guide, graphics cards, command line and troubleshooting: [docs/install.md](docs/install.md).

## No graphics card?

[app.nitomatch.com](https://app.nitomatch.com) is a hosted service built on this engine, in beta:
you send the video from your browser and the analysis runs on a server. It offers part of the
sports above, and it is paid (credits). The app in this repository stays free and complete.

## How it works

The badminton pipeline, the first one written; the other engines are described in their notes
below.

```
video ─► court calibration (4 corners → homography → 3D camera from the net height)
      ─► players: pose (YOLO11 or RF-DETR) ─► tracking (N players per side) ─► movement stats
      ─► shuttle: TrackNetV3 + InpaintNet ─► hits, rallies ─► 3D flights (gravity + drag)
      ─► events: shot types, landings ─► score decoder (rules of the game, dynamic programming)
      ─► coaching (rules in knowledge/*.yaml) ─► HUD video (ffmpeg) + stats JSON
      ─► 3D replay: keypoints lifted on the plane facing the camera, shuttle from the 3D flights (three.js)
```

```
backend/nitobad/                    badminton engine + FastAPI app (will become nitomatch/{core,sports/badminton})
backend/nitomatch/sports/football/  football engine, its application and its routes
backend/nitomatch/sports/football/goalkeeper/  the goalkeeper's analysis, a part of football
backend/nitomatch/sports/volleyball/  volleyball engine, its application and its routes
backend/nitomatch/sports/tennis/      tennis engine, its jobs and its routes
backend/nitomatch/sports/padel/       what padel changes of the tennis engine
backend/nitomatch/sports/table_tennis/  table tennis engine, its jobs and its routes
backend/nitomatch/exchange.py       match bundles, shared by every sport
backend/tests/                      tests that run without models or GPU
frontend/                           Vue 3 + Vite + vue-i18n: website (landing, demo, docs) and the analysis app
frontend/src/football/              the football screens
frontend/src/goalkeeper/            the goalkeeper screens
frontend/src/volleyball/            the volleyball screens
frontend/src/tennis/                the tennis and padel screens
frontend/src/table-tennis/          the table tennis screens
knowledge/                          knowledge bases (badminton, goalkeeper, volleyball, tennis, table tennis): what to recognise, thresholds and texts
schema/                             JSON schemas of the match format, one per sport
scripts/                            PyTorch and model download, commit message check
docs/                               install guide, architecture, engine notes, match format, development guidelines
```

Engine details: [docs/badminton.md](docs/badminton.md), [docs/football.md](docs/football.md),
[docs/goalkeeper.md](docs/goalkeeper.md), [docs/volleyball.md](docs/volleyball.md),
[docs/tennis.md](docs/tennis.md), [docs/padel.md](docs/padel.md),
[docs/table-tennis.md](docs/table-tennis.md).

## Contributing

Pull requests are welcome: bug fixes, new languages, better coaching rules, test videos
with score sheets, and help with new sports. Read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code guidelines](docs/development.md) first. Where the project is going: [ROADMAP.md](ROADMAP.md). Security issues: see
[SECURITY.md](SECURITY.md).

## License

NitoMatch is released under the [GNU AGPL-3.0](LICENSE). It builds on
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so the whole
stays AGPL: you may use, modify and share it, including as a hosted service, as long as
you publish your changes under the same licence. The detectors can also be
[RF-DETR](https://github.com/roboflow/rf-detr) (Apache-2.0): installed with
`--detector=rfdetr`, Ultralytics is then neither installed nor loaded
([docs/install.md](docs/install.md)); NitoMatch itself stays AGPL-3.0. Third-party components and their licences:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The name "NitoMatch" and its logo are not covered by the code licence: forks keep the
code, change the name ([TRADEMARKS.md](TRADEMARKS.md)).

## Credits

- Shuttle tracking: TrackNetV3 — Chen et al., *TrackNetV3: Enhancing ShuttleCock Tracking
  with Augmentations and Trajectory Rectification* (2023), MIT licence.
- Monocular 3D trajectories inspired by MonoTrack — Liu & Wang (CVPR Workshops 2022).
- Pose and detection: Ultralytics YOLO11, or RF-DETR (Roboflow, Apache-2.0).
- Football engine: born as NitoFoot, by the same author.
