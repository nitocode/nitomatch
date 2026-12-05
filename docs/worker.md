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

What to know before leaving it running:

- **It only makes outgoing calls.** Nothing has to be opened on the machine or its
  router: a laptop at home works as well as a rented graphics card.
- **It needs what an analysis needs**: the models (`python scripts/download_models.py`)
  and, to be of any use, a graphics card ([install.md](install.md)). It refuses to start
  without the shuttle weights rather than deliver less than what was asked.
- **One analysis at a time**, and nothing is kept: the video and the results are removed
  from the machine as soon as they are sent, whatever happened.
- **Stopping it** (Ctrl+C, or SIGTERM on a rented machine) gives the analysis in progress
  back to the server at once, for another worker.
- **A failure says whose it was.** Out of memory, a full disk or a network cut are the
  machine's: the server may try again, here or elsewhere. Anything else is the video's or
  its settings': the server is told not to.

## The protocol

Every call is a `POST` with a JSON body under `<server>/api/worker/`, with the header
`Authorization: Bearer <token>`.

| Path | Body | Answer |
|---|---|---|
| `claim/` | `{"sports": ["badminton"], "version": "..."}` | `{"job": null}`, or `{"job": {...}}` now this worker's |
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
