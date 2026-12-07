# Changelog

Notable changes, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- A worker, `python -m nitobad.worker --server <address>`: the engine asks a server for videos to
  analyse, runs the usual pipeline and sends the results back. It only makes outgoing calls, so it
  runs behind a home router as well as on a rented graphics card. The few HTTP calls it makes are
  described in [docs/worker.md](docs/worker.md).
- `Dockerfile.worker`: an image of the worker alone, model weights included, for a rented
  graphics card that starts from nothing each time. Tried on an OVHcloud AI Training L4.
- The racket hand of a player can be corrected in the results ("Rallies & score" tab, next to their
  name), where the analysis took a left-hander for a right-hander or the other way round. Like a
  corrected winner, it is applied with "Apply corrections": forehands, backhands and the video are
  recomputed without running the detection again.

### Changed

- Faster badminton analysis on a graphics card, with the same results: the frames are prepared
  for the pose model on the graphics card (resized and padded there, not by the processor), the
  next frames are read while the model works, the zoomed second look at the players goes by
  batches of each half-court, the video is cut into takes while the detection runs, and the HUD of
  the video is drawn by several processes at once (`NITOMATCH_RENDER_WORKERS`, up to 4 by
  default). On an RTX 4060 laptop, 92 s of 1080p video at 60 frames per second: detection 150 →
  110 s, zoomed detection 118 → 90 s, video 53 → 36 s.
- Install guide for Windows, for people who never used PowerShell: one `winget` command installs
  the four requirements and accepts their licences, the project is fetched into the home folder
  from a PowerShell opened the normal way (not as administrator), and the troubleshooting table
  says what to do when `git` is not recognized.
- Install guide of the website: a command longer than its box is shown whole, on several lines cut
  between two words, where it had to be scrolled sideways.

### Fixed

- The app no longer stays on "Server offline" when it is opened before the server is ready: the
  page asks again until the server answers, `start.ps1` opens it once the server is ready (it takes
  several seconds to load), and a video that cannot be sent says what to check instead of
  "network error".
- The server no longer answers every request with an error (and the app no longer shows "Server
  offline") on an install made with OpenTelemetry 1.46.0, a library FastAPI uses: FastAPI is
  updated to 0.165.2, which works with it.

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
