# Roadmap

Where NitoMatch is going. Plans change with what users need; open an issue or a
discussion to weigh in. Status: ✅ done · 🔧 in progress · 🔜 next · 💭 later.

## ✅ Today: five sports, on your own computer

- Court calibration from 4 corners, 3D camera from the net height.
- Players: pose (YOLO11-pose), tracking, speed, distance, energy, doubles formation.
- Shuttle: TrackNetV3 tracking, hits, rallies, landings, 3D flights (gravity + drag).
- Shots: short / long serve, smash, half smash, kill, clear, drop, slices, drive, push, block, lift, net shot,
  spin net, with the speed off the racket and how each one was played (side, direction, contact height, jump).
- Score read from the video with the rules of the game; manual correction per rally.
- Coaching: why each point was won, priorities per team, posture and footwork per player.
- Custom HUD video (themes, colours, club logo, court map with the rally path).
- 3D replay of any point, free camera, screenshots.
- Website with an in-browser demo and an install guide; Docker image.
- Runs on NVIDIA, AMD, Intel Arc and Apple graphics, or on the CPU; analysis from the
  command line as well as from the interface.
- Football (five- to eleven-a-side) from one or more fixed cameras, or one camera that follows
  play: calibration from pitch marks, players named once per match, several cameras fused,
  passes, shots, goals, interceptions and saves, results, live top view on the video and a
  match report. A goalkeeper's analysis of its own.
- A first version of volleyball, tennis and table tennis: rallies, score, statistics and video.
- `match.json`, a documented export format shared by every sport, and a match carried from one
  computer to another as one file.

## ✅ 1. Open-source launch

- Public repository, AGPL-3.0, trademark policy, contribution and code guidelines.
- Website on **open.nitomatch.com** (the hosted service is at nitomatch.com).
- First tagged release, a beta (`v0.1.0-beta`, NitoMatch Beta) with a changelog.

## 🔜 2. A sturdier engine, ready for more sports

- More labelled test videos (singles, other halls and camera angles) and an accuracy
  report run on every engine change.
- Sturdier shot and serve detection, 3D flight fit less sensitive to where it starts.
- Faster analysis: hardware video encoding, batched inference, 1080p as the recommended
  input.
- Engine split into a shared core and one module per sport
  ([docs/architecture.md](docs/architecture.md)), Python package renamed `nitomatch`.

## 🔧 3. NitoMatch Cloud: analysis without a graphics card

Online in beta at [nitomatch.com](https://nitomatch.com), for players and clubs who
cannot run the analysis on their own computer:

- account (e-mail or Google), credits bought online, video uploaded from the browser;
- analysis on GPU servers, results in the same interface as the local app;
- data hosted in the European Union, videos deleted automatically after a set time;
- the same open-source engine: the service links to the source code of the version it
  runs.

Next: the sports and features of the local app that the service does not offer yet.

The local app stays free and complete.

## 💭 4. More sports

Tennis, table tennis and volleyball have a first version, to be made sturdier on more videos;
padel and squash come next, in the order users ask for them.
Each sport reuses the shared core and brings its ball, court and rules
([docs/architecture.md](docs/architecture.md)).

Football next: a HUD video and a demo on the website like badminton's, and the format of
`match.json` frozen as 1.0.
