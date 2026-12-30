# Install NitoMatch

NitoMatch is a web app that runs **on your PC**: a Python server does the analysis (on
the graphics card when possible) and the interface opens in your browser. Videos never
leave your machine. The same guide is on the website (`/docs`, in French and English).

## Which install?

| | Direct install | Docker |
|---|---|---|
| For | Windows (recommended), Linux, macOS | Linux with an NVIDIA or AMD GPU, servers, NAS |
| Needs | Python 3.12, Node 20+, ffmpeg, Git | Docker (+ NVIDIA Container Toolkit for NVIDIA, AMD driver for AMD) |
| Disk | ≈ 5 GB | ≈ 8 GB (NVIDIA image), ≈ 2.5 GB (CPU image), more for the AMD image |
| Pros | Fastest, direct access to your videos | One command, nothing installed on the host |

On Windows the direct install is simplest: Docker Desktop goes through WSL2, the GPU
image is heavy and reading large videos through a bind mount is slower. On Linux with an
NVIDIA or AMD card, Docker is very convenient.

## Minimum requirements

| | Minimum | Recommended |
|---|---|---|
| System | Windows, Linux or macOS, 64-bit | Windows 11 or Linux |
| Processor | 64-bit: Intel, AMD or Apple silicon | 8 cores, above all without a graphics card |
| Memory | 8 GB | 16 GB, above all without a graphics card |
| Graphics card | None: the analysis then runs on the processor, about ten times slower | NVIDIA, AMD, Intel Arc or Apple silicon, with 6 GB of memory or more (see [Graphics cards](#graphics-cards)) |
| Disk space | 5 GB for a direct install (8 GB with Docker), plus room for your videos | 20 GB free |
| Software | Python 3.11, Node.js 20.19, ffmpeg and Git (or Docker alone) | Python 3.12, the current Node.js LTS |
| Browser | An up-to-date Chrome, Edge, Firefox or Safari | – |
| Internet | For the install and the first run (the models are downloaded) | – |

Measured on a laptop (8-core Ryzen 7, 16 GB of memory, 8 GB RTX 4060, Windows 11) with a
1080p singles match at 60 frames per second:

- with the graphics card: about 4 minutes of computing per minute of video, less than
  3 GB of memory and up to 7 GB on the card;
- without a graphics card: about 45 minutes of computing per minute of video and up to
  6 GB of memory;
- a video at 30 frames per second takes about half that time.

With a card of less than 8 GB, the analysis lowers its batch sizes by itself: it completed
at the same speed with the card limited to 4 GB. Below 4 GB it is not tested.

## Windows

1. Requirements (once), e.g. with winget in PowerShell. One command installs the four
   (Python, Node, ffmpeg, Git) and accepts their licences without stopping to ask:

   ```powershell
   winget install Python.Python.3.12 OpenJS.NodeJS.LTS Gyan.FFmpeg Git.Git --accept-package-agreements --accept-source-agreements
   ```

2. Close PowerShell and reopen it the normal way (not "as administrator": it would start in
   `C:\WINDOWS\System32`), then get the project into your home folder and install it
   (Python environment with the PyTorch build of your graphics card, backend dependencies,
   TrackNetV3 weights, interface):

   ```powershell
   cd $HOME
   git clone https://github.com/nitocode/nitomatch.git nitomatch
   cd nitomatch
   .\setup.ps1
   ```

3. Start it. Two windows open (the server and the interface), then the app opens in your
   browser at <http://localhost:5173> once the server is ready, after a few seconds:

   ```powershell
   .\start.ps1
   ```

If PowerShell refuses to run scripts: `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
(same for `start.ps1`).

## Linux and macOS

Requirements: Python 3.12 with `venv`, Node 20+ ([nvm](https://github.com/nvm-sh/nvm) if
your distribution lags behind), ffmpeg, Git. On Ubuntu / Debian:

```bash
sudo apt install python3.12 python3.12-venv ffmpeg git
git clone https://github.com/nitocode/nitomatch.git nitomatch
cd nitomatch
./setup.sh
./start.sh          # then open http://localhost:5173
```

`setup.sh` looks at your graphics card and installs the PyTorch build that matches it:
NVIDIA, AMD, Intel Arc or Apple silicon, the CPU build otherwise.

## Where the videos and analyses go

The videos you send to NitoMatch and their analyses are kept in `data/`, in the project's
folder. They can be large: choose another folder, for example on a disk with more room.

- **In the app**: the disk icon at the top right (**Storage**) shows the folder in use and
  the room left on its disk. Type the full path of another folder, then restart NitoMatch.
- **With the setup**: `.\setup.ps1 -DataDir E:\NitoMatch`, or
  `./setup.sh --data-dir=/mnt/videos/nitomatch`.
- **By hand**: the choice is one line of a file named `.env` at the root of the project,
  `NITOMATCH_DATA_DIR=E:/NitoMatch`. It is the only setting NitoMatch reads there; an
  environment variable of the same name wins over it.

A video being sent is written once, straight in this folder, not in the system's temporary
folder. The model weights stay in the project (`NITOMATCH_MODELS_DIR` moves them), and
`analyse.ps1` / `analyse.sh` write next to the video, or in this folder with `--library`.

**Nothing is moved** when you change folder: the analyses you have stay in the former one
and come back if you choose it again. To take badminton and tennis along, close NitoMatch
and copy the `jobs` and `tennis` folders into the new one. Football, goalkeeper and
volleyball matches remember the full path of their video: export them, then import them
after the change.

### How much room

NitoMatch keeps a copy of each video you send, and adds the video with the HUD. When you
analyse only a part of a badminton or tennis video, that part is also written apart. For
**10 GB of video** (2.7K at 60 frames per second, about 13 minutes at 100 Mb/s):

| | Room |
|---|---|
| The copy of the video | 10 GB |
| The video with the HUD (badminton, tennis) | about 5 GB |
| The part analysed, when it is not the whole video | up to 9 GB |
| Detections and statistics | well under 1 GB |
| **To plan for** | **about 15 GB, up to 25 GB when a long part is chosen, plus 1 GB kept free** |

These come from one minute of tennis enlarged to 2.7K, with added noise; the room taken by
your videos depends on their picture and their bitrate. A video compressed a lot (from the
web, or already edited) is smaller to begin with, and what is made from it can be larger
than it is. Football draws its top view live and adds much less.

NitoMatch checks the room before a video is sent and before an analysis starts, and says how
much is needed. If the disk fills up on the way, what was being written is deleted.

If the disk is not plugged in, the server says so in its window and stops, instead of
starting an empty library.

## The detector family

The players, the ball and the poses are found by **Ultralytics YOLO** (AGPL-3.0) by
default, or by **RF-DETR** (Apache-2.0). The setup installs one of them:
`./setup.sh --detector=rfdetr` (Windows: `.\setup.ps1 -Detector rfdetr`), or by hand
`pip install -r backend/requirements-rfdetr.txt` in place of `requirements.txt`. With
RF-DETR alone installed it is used without any setting; with both, set
`NITOMATCH_DETECTOR=rfdetr`. RF-DETR finds the football players a crowd hides better; on
badminton both find the same points. An analysis made with the other family detects its
players again (the shuttle track is kept).

## Graphics cards

The analysis runs on the graphics card PyTorch can use. The installer
(`scripts/install_torch.py`, called by `setup`) picks the build by itself:

| Card | Windows | Linux | macOS |
|---|---|---|---|
| NVIDIA | automatic | automatic | – |
| AMD Radeon | AMD's own build, installed by hand (recent cards) | automatic (ROCm) | – |
| Intel Arc, Core Ultra | automatic | automatic | – |
| Apple (M1 and later) | – | – | automatic |
| None | CPU | CPU | CPU |

- **Windows with an AMD card**: the installer sets up the CPU build, which works at once.
  To use the card, install the PyTorch that AMD publishes into `backend\.venv` by following
  [its guide](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html)
  (recent cards only), then run `.\setup.ps1 -Torch skip` again.
- **Linux with an AMD card**: ROCm opens the card through `/dev/kfd` and `/dev/dri`, which
  belong to the `render` and `video` groups. Add your user to them
  (`sudo usermod -aG render,video $USER`), then log out and in again. The Docker image
  runs as root and does not need it.
- **Choosing yourself**: `.\setup.ps1 -Torch cpu` or `./setup.sh --torch=cpu`. Values:
  `cuda` (NVIDIA), `rocm` (AMD on Linux), `xpu` (Intel), `mps` (Apple), `cpu`, and `skip`
  to leave a PyTorch you installed yourself.
- **At run time**, `NITOMATCH_DEVICE` forces the CPU or a given card (`cpu`, `cuda:1`…).
  The header of the app shows the card in use, or "CPU".
- **Video encoding** uses the card's encoder when it works on your machine (NVIDIA NVENC,
  AMD AMF, Intel Quick Sync, Apple VideoToolbox), otherwise the CPU (`libx264`).

So far only NVIDIA cards are tested by the maintainers. The others go through the same
code and are supported by PyTorch: if something is wrong with yours, open an issue with
the card's name and the error.

## Command line

To analyse a video without opening the interface:

```powershell
.\analyse.ps1 C:\videos\match.mp4      # Windows
```

```bash
./analyse.sh ~/videos/match.mp4        # Linux, macOS
```

It asks what it needs (singles or doubles, names, language) and opens a window to click
the 4 court corners; on a machine without a screen the corners are typed. It writes, next
to the video, a folder with `output.mp4` (the video with the HUD), `stats.json` (players,
rallies, shots, score, coaching) and `court_check.jpg` (the court as it was understood).

| Option | Use |
|---|---|
| `--mode singles` / `doubles` | skip the question |
| `--corners "x,y;x,y;x,y;x,y"` | court corners in pixels: the two of one baseline, then the two of the other |
| `--names "Ana,Ben,Cleo,Dan"` | players, side A then side B |
| `--start 30 --end 300` | analyse only that part of the video (seconds) |
| `--final-score 21-15` | the known final score: points are more reliable |
| `--lang fr` | language of the HUD and of the coaching |
| `--library` | add the analysis to the interface's list (corrections, 3D replay) |
| `--yes` | ask nothing: take the defaults (needs `--corners`) |
| `--help` | every option |

The interface remains the complete tool (HUD design, corrections, 3D replay): the command
line is the quick way, with the default HUD.

Football has its own command, one step of the analysis at a time (`football.ps1 -h`,
`./football.sh -h`): see [football.md](football.md).

## Docker

With an NVIDIA card: on Linux install the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html);
on Windows, Docker Desktop (WSL2 engine) exposes the GPU by itself. With an AMD card,
install the AMD driver (`amdgpu`) on the host: Docker passes the card through as devices,
no toolkit is needed.

```bash
git clone https://github.com/nitocode/nitomatch.git nitomatch
cd nitomatch
docker compose --profile nvidia up -d --build        # NVIDIA GPU
docker compose --profile rocm   up -d --build        # or: AMD GPU
docker compose --profile cpu    up -d --build        # or: CPU only
```

The GPU image is for NVIDIA and AMD cards, and drives them through PyTorch. The AMD image
is the largest: PyTorch's ROCm build alone is a 6.2 GB download (its size once built was
not measured). Each image has its own profile, so a command only ever starts its own. An
Intel or Apple card is not driven in Docker: use the direct install, or the CPU image.

The detector family is chosen when the image is built (YOLO by default):
`DETECTOR=rfdetr docker compose --profile nvidia up -d --build` builds an image with
RF-DETR and nothing of Ultralytics.

Open <http://localhost:8000> (the server also serves the interface). Analyses are stored
in `./data` (same layout as a direct install; to keep them elsewhere, write
`NITOMATCH_DATA_DIR=/mnt/videos/nitomatch` in a file named `.env` next to
`docker-compose.yml`, then run the command again), model weights in the `models` volume,
downloaded on first start. Logs: `docker compose logs -f`.

## Models

| Model | Use | Licence | Where |
|---|---|---|---|
| YOLO11m-pose (Ultralytics) | players + 17 keypoints | AGPL-3.0 | downloaded on first analysis to `backend/models/` |
| TrackNetV3 + InpaintNet | shuttle | MIT | `scripts/download_models.py` → `backend/models/tracknetv3/` |
| TrackNetV3 fine-tuned on beach volleyball | volleyball vA: ball | MIT | `scripts/download_models.py --beach-volleyball` → `backend/models/tracknetv3-beach-volleyball/` |
| TrackNetV3 taught further on indoor volleyball (12 venues, Creative Commons BY videos) | volleyball vA: ball on an indoor court | MIT | `scripts/download_models.py --indoor-volleyball` → `backend/models/tracknetv3-indoor-volleyball/` |
| YOLO11n / s / m (Ultralytics) | football: players and ball (the size follows the graphics card) | AGPL-3.0 | downloaded on first analysis to `backend/models/` |
| RF-DETR Keypoint (Roboflow), with `rfdetr` | players + 17 keypoints (badminton, goalkeeper, shirt numbers, volleyball) | Apache-2.0 | downloaded on first analysis to `backend/models/`, checked against its MD5 |
| RF-DETR Nano / Medium / Large (Roboflow), with `rfdetr` | football: players and ball (the size follows the graphics card); volleyball: Large, people and ball; tennis: Large, the rackets | Apache-2.0 | downloaded on first analysis to `backend/models/`, checked against its MD5 |
| YOLO11m and YOLO11m-pose (Ultralytics) | volleyball: people, ball candidates and postures; tennis: the rackets (YOLO11m) | AGPL-3.0 | downloaded on first analysis to `backend/models/` |
| WASB, table tennis weights (University of Augsburg) | table tennis: ball | GPL-3.0 | `scripts/download_models.py` → `backend/models/wasb-table-tennis/` |
| Table finder: the weights of the University of Augsburg, taught further for NitoMatch | table tennis: the corners of the table, proposed (optional) | GPL-3.0 | `scripts/download_models.py` → `backend/models/wasb-table-tennis/table.pt` |
| Reader of the umpire's board, taught for NitoMatch on drawn numbers | table tennis: the score on the board (optional) | AGPL-3.0 | `scripts/download_models.py` → `backend/models/table-tennis-board/` |

If the TrackNetV3 download fails (Google Drive quota), get `TrackNetV3_ckpts.zip` from
[qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3) and put
`TrackNet_best.pt` and `InpaintNet_best.pt` in `backend/models/tracknetv3/`. Without them
the analysis runs without the shuttle (players and movement stats only).

## Settings

Environment variables:

| Variable | Default | Role |
|---|---|---|
| `NITOMATCH_DEVICE` | `auto` | where the models run: `auto`, `cpu`, `cuda`, `cuda:1`, `xpu`, `mps` |
| `NITOMATCH_DETECTOR` | `yolo` (`rfdetr` when only RF-DETR is installed) | the detector family of every sport: `yolo` (Ultralytics, AGPL-3.0) or `rfdetr` (RF-DETR, Apache-2.0; see [The detector family](#the-detector-family)). With `rfdetr`, football finds the players a crowd hides better, and the poses (badminton, goalkeeper, shirt numbers) come from RF-DETR's keypoint model |
| `NITOMATCH_POSE_MODEL` | `yolo11m-pose.pt` (`rfdetr-keypoint` with `rfdetr`) | badminton pose model (`yolo11l-pose.pt` is more precise, slower) |
| `NITOMATCH_POSE_IMGSZ` | `1280` (`576` with `rfdetr`) | inference resolution |
| `NITOMATCH_POSE_CONF` | `0.25` (`0.15` with `rfdetr`) | lowest score of a person (RF-DETR's scores run lower than YOLO's) |
| `NITOMATCH_BATCH_SIZE` | `8` | batch size (lower it when the card runs out of memory) |
| `NITOMATCH_ENCODER` | `auto` | `h264_nvenc`, `h264_amf`, `h264_qsv`, `h264_videotoolbox` or `libx264` |
| `NITOMATCH_PARALLEL_JOBS` | `1` | football: jobs of different matches computed together (a match has one at a time). Keep `1` on a computer, whose graphics card they share; a server whose jobs run on its processors (corrections, imports, clips) can take more, as its cores and memory allow |
| `NITOMATCH_RENDER_WORKERS` | `0` | processes drawing the result video: `0` = one per free core, at most 4; `1` = none |
| `NITOMATCH_DATA_DIR` | `data/` | where the videos sent and the analyses are stored (football: `data/football/`), see [Where the videos and analyses go](#where-the-videos-and-analyses-go) |
| `NITOMATCH_VIDEOS` | (none) | football: folders of videos on other disks, offered in the app without being copied (several: separated like `PATH` entries) |
| `NITOMATCH_VIDEOS_READONLY` | (none) | football: set when those folders cannot be written (a storage mounted read-only): the results and cuts of their matches stay in the data folder instead of going next to the videos |
| `NITOMATCH_MODELS_DIR` | `backend/models/` | model weights |
| `NITOMATCH_SERVICE_TOKEN` | (none) | runs the app as the service of another server: every `/api/` route but `/api/health` asks for `Authorization: Bearer <token>`, and badminton jobs can be made on a video lent through a web link (`POST /api/jobs/remote`, `{"url", "filename"}`; a new link: `PUT /api/jobs/<id>/remote`), read where it is instead of copied. The 3D replay of an analysis made by a worker: `POST /api/replay/lent`, `{"key", "stats", "scene", "tracks", "t0", "t1"}`, links to its `stats.json`, `scene.npz` and `tracks.npz`, copied once under `data/lent/<key>/` and deleted after 3 days unused. Its `match.json` and bundles: `POST /api/export/lent`, `{"key", "kind", "stats", "scene", "tracks", "settings", "video", "created_at"}` (`kind`: `match`, `setup` or `results`, the last without the HUD video). Leave it unset for the usual app |

## First analysis

Badminton:

1. **Import** the video (MP4, MOV, MKV, WEBM) on the Badminton page.
2. **Clip** (optional): keep only the match.
3. **Court**: click the 4 corners, **Snap to lines**, check the dashed blue net follows the tape.
4. **Players**: singles or doubles, detect, name them.
5. **HUD**: start from a template, tune it.
6. **Analysis**: starting score, optionally the final score or the score sheet → **Generate**.
7. **Results**: HUD video, stats, rallies (fix a winner by hand: everything is recomputed
   without re-running detection), coaching.

Filming: fixed camera on a tripod, up high, the whole court in frame, **1080p** (4K costs a
lot of time for almost no gain), main lens rather than ultra-wide, shuttle visible on the
floor at the end of rallies.

Football (five-a-side), on the Football page:

1. **New match**: the videos (one per camera, on this PC or sent from a phone), the two teams
   and the colour of their shirts or bibs; first names, final score and pitch size if you know them.
2. **Calibrate** each camera, once per position: link a few marks of the pitch between the plan
   and the picture.
3. **Run the analysis**: about an hour for 50 minutes of play with a graphics card. You can close
   the page; a stopped analysis is taken up where it was.
4. **Name the players** on their pictures or on the video, answer a few questions if you like.
5. **Results**, **Video** (the top view drawn live, the actions to jump to) and **Export** (a
   report, the data, or the match as one file for another computer).

Videos on another disk: set `NITOMATCH_VIDEOS` to their folder before starting NitoMatch, they
are offered without being copied. Filming and the rest: [football.md](football.md).

## Troubleshooting

| Problem | Fix |
|---|---|
| "git" is not recognized | Close and reopen PowerShell after step 1 of the Windows install (PATH), or run `winget install Git.Git` again and then reopen PowerShell. |
| The header badge says CPU | PyTorch does not see your graphics card: update its driver, run `setup` again (see [Graphics cards](#graphics-cards)). |
| "ffmpeg not found" | Install ffmpeg, reopen the terminal (PATH). |
| "The data folder … cannot be opened" in the server window | The disk you chose for the analyses is not plugged in, or the folder was renamed: see [Where the videos and analyses go](#where-the-videos-and-analyses-go). |
| "Not enough room on the disk", or `No space left on device` with an older version | Free some space, take a shorter part, or choose a folder on another disk: see [How much room](#how-much-room). Older versions left a hidden copy of the video behind; it is deleted when NitoMatch starts. |
| The processor works hard and the graphics card little | Expected at times, above all in 2.7K or 4K: the processor decodes the video, and cuts the part to analyse. The header must show your graphics card, not CPU; a 1080p video is much lighter. |
| No shuttle tracking | TrackNetV3 weights missing: `python scripts/download_models.py`. |
| Port 8000 / 5173 in use | Close the other app or change the port in `start.ps1` / `start.sh`. |
| "Server offline" in the header, or a video that cannot be sent | The analysis server is not answering. It takes a few seconds to start, and the page notices by itself when it is ready. If it stays offline, look at the server window (the one with "uvicorn"): it shows the error. Run `setup` again if the install was interrupted. |
| Slow video encoding | The graphics card's encoder needs a recent driver; otherwise the CPU (`libx264`) is used. |
| "out of memory" during the analysis | Close other programs using the graphics card, or lower `NITOMATCH_BATCH_SIZE`. |

Still stuck? Open an issue with the error message and your OS / GPU.
