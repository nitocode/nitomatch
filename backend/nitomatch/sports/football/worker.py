"""A football job handed out by a server (nitobad/worker.py): the videos of every camera and the
match's setup bundle in, the analysis bundle and the results out.

The server prepared the match with this same engine (its composition, its calibrations) and
exported it as a bundle (exchange.py). Here the bundle is imported into a data folder of the
job's own, each camera is pointed at the video downloaded for it, and the analysis runs the
way the app's Analysis tab runs it (App.analyse): the same steps, the same commands, the same
time report. What it wrote goes back as an `analysis` bundle, for the server to keep working
on the match (naming, corrections) without analysing it again, and as a few files to show.

A job is the server's usual job (see nitobad/worker.py) with:

    "videos": [{"camera": "cam1", "url", "name", "size"}, ...]   every camera of the match
    "setup":  {"url", "size"}                                     the bundle of the match
    "settings": {"lang": "fr", "minimap": false, "video_lang": "en"}   all optional: video_lang, the
                                                                  language of the top view videos, is lang's
                                                                  when not given; "watch": true, a light copy of
                                                                  each camera's video too, for a web page (watch.py)

The bundle may also be an `analysis` one: only what changed since is computed again.

A `motion` job ("kind": "motion") is not an analysis: before the marks of a camera that follows play can be
clicked, its movement is measured frame by frame (drift.py, `measure_following`), which takes about as long as the
video on a processor. A server whose own processor serves many people hands that to a worker:

    "camera": "cam1", "video": {"url", "name", "size"}           the camera and its video

and gets back `drift.json`, which it gives to the app that prepares the match (`calibration/<camera>/motion/local`).
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Callable

# what goes back besides the bundle, with the type to announce
RESULTS = {"match.json": "application/json", "events.json": "application/json", "heatmaps.png": "image/png"}
BUNDLE = "analysis.zip"
CAMERA = re.compile(r"^cam\d{1,2}$")
POLL_S = 0.5  # how often the running analysis is looked at
# the share of the time each kind of step takes, roughly (two cameras, two minutes, a laptop card): the progress
# sent is the whole analysis's, as the steps of each camera bring a stage back ("detect" for cam1, then for cam2)
WEIGHTS = {
    "sync": 3,
    "detect": 25,
    "drift": 1,
    "teams": 2,
    "identify": 10,
    "scoreboard": 12,
    "fuse": 1,
    "events": 1,
    "stats": 1,
    "minimap": 15,
}
# a graphics card with less memory than this makes the light copies before the analysis, not beside it
ROOMY_CARD_GB = 12.0
STOP_WAIT_S = 30.0  # a stopped analysis: how long its last command is given to end
MOVEMENT = "drift.json"  # what a motion job sends back (drift.FILE)
LOG_LINES = 12  # of a failed step's log, in the error the server is told


class JobError(ValueError):
    """What the server sent cannot be analysed: another attempt would fail the same way."""


def log(text: str) -> None:
    print(f"[worker] {text}", flush=True)


def _suffix(name: str) -> str:
    from .app import VIDEO_SUFFIXES

    suffix = Path(str(name or "")).suffix.lower()
    return suffix if suffix in VIDEO_SUFFIXES else ".mp4"


def _videos(job: dict) -> dict[str, dict]:
    """The video of each camera, by camera: `videos`, or the job's one `video` as the first camera."""
    listed = job.get("videos") or [{"camera": "cam1", **(job.get("video") or {})}]
    found = {}
    for video in listed:
        camera = str(video.get("camera") or "") if isinstance(video, dict) else ""
        if not CAMERA.match(camera) or not video.get("url"):
            raise JobError(f"a video of the job has no camera or no link: {video!r}"[:300])
        found[camera] = video
    return found


def fetch_all(
    job: dict, folder: Path, fetch: Callable, progress: Callable[[str, float], None]
) -> tuple[Path, dict[str, Path]]:
    """Downloads the bundle and every camera's video into `folder`: (bundle, {camera: video})."""
    setup = job.get("setup")
    if not isinstance(setup, dict) or not setup.get("url"):
        raise JobError("a football job comes with the bundle of its match (setup.url)")
    videos = _videos(job)
    root = folder / "football"
    (root / "videos").mkdir(parents=True, exist_ok=True)
    bundle = folder / "setup.zip"
    progress("download", 0.0)
    fetch(setup["url"], bundle, setup.get("size"))
    paths = {}
    for index, (camera, video) in enumerate(sorted(videos.items())):
        # named after the camera: the names the server gives are only used for their suffix
        paths[camera] = root / "videos" / f"{camera}{_suffix(video.get('name'))}"
        fetch(video["url"], paths[camera], video.get("size"))
        progress("download", (index + 1) / len(videos))
    return bundle, paths


def prepare(root: Path, bundle: Path, videos: dict[str, Path]):
    """The match of the bundle imported into the data folder `root`, its cameras pointed at `videos`:
    (app, match). Refused when a camera has no video, or no calibration and cannot find its own marks."""
    from ...exchange import BundleError
    from .app import App
    from .exchange import import_match, relink_video

    app = App(root)
    try:
        match = import_match(app, bundle)["id"]
    except BundleError as error:
        raise JobError(f"the bundle of the match cannot be used: {error}") from None
    config = app.config(match)
    for camera in config.cameras:
        if camera.id not in videos:
            raise JobError(f"no video was sent for {camera.id}")
        if camera.source is not None or camera.cut:
            # the app's cut makes a copy of the video on the computer that prepared the match: not sent here
            raise JobError(f"{camera.id} was cut on the computer that prepared the match: send the match uncut")
        relink_video(app, match, camera.id, str(videos[camera.id]))
    config = app.config(match)
    # a camera that follows play may come without its marks: the analysis finds them (App.calibrates_itself)
    missing = [c.id for c in config.cameras if not app.calibrated(config, c) and not app.calibrates_itself(config, c)]
    if missing:
        raise JobError(f"not calibrated: {', '.join(missing)}")
    return app, match


def overall(steps) -> float:
    """How far the whole analysis is, from 0 to 1 (see WEIGHTS)."""
    weights = [WEIGHTS.get(s.kind, 1) for s in steps]
    done = sum(
        w * (1.0 if s.state == "done" else float(s.progress or 0.0) if s.state == "running" else 0.0)
        for s, w in zip(steps, weights)
    )
    return min(1.0, done / sum(weights)) if weights else 0.0


def run(
    app,
    match: str,
    minimap: bool,
    progress: Callable[[str, float], None],
    video_lang: str | None = None,
    indoor_v2: bool = False,
) -> None:
    """The analysis of the match, as the app runs it, followed until it ends: the stage sent is the kind of the
    step running, the progress the whole analysis's. Stopped with the worker's analysis (nitobad.cancel), it
    stops its command too."""
    from nitobad.cancel import Cancelled, checkpoint

    if indoor_v2:
        from .indoor_v2 import start

        job = start(app, match, minimap, video_lang)
    else:
        try:
            job = app.analyse(match, minimap=minimap, video_lang=video_lang)
        except ValueError:  # everything is up to date (an analysis bundle with nothing new)
            return
    current = None
    try:
        while job.state in ("waiting", "running"):
            checkpoint()
            step = next((s for s in job.steps if s.state == "running"), None)
            if step is not None:
                if step is not current:
                    current = step
                    log(f"{step.label}")
                progress(step.kind or "analyse", overall(job.steps))
            time.sleep(POLL_S)
    except BaseException:
        app.cancel(job.id)
        end = time.time() + STOP_WAIT_S
        while job.state in ("waiting", "running") and time.time() < end:
            time.sleep(0.1)
        raise
    log(
        f"analysis {job.state} in {job.duration_s:.0f} s: "
        + ", ".join(f"{s.label} {s.duration_s:.0f} s" for s in job.steps if s.duration_s is not None)
    )
    if job.state == "cancelled":
        raise Cancelled()
    if job.state != "done":
        # the end of the log says why (an out-of-memory card is told apart from it by the worker)
        tail = "\n".join(line for line in job.log[-LOG_LINES:] if line.strip())
        raise RuntimeError(f"{job.error or 'the analysis failed'}\n{tail}")


def light_copies(videos: dict[str, Path], folder: Path) -> list[tuple[str, Path, str]]:
    """The light copy of each camera's video that is worth one, as (name, path, type). One that cannot be made is
    left out: it is there to watch the match, the analysis does without it."""
    from nitobad.cancel import Cancelled

    from .watch import make

    made = []
    for camera, video in sorted(videos.items()):
        name, began = f"watch-{camera}.mp4", time.time()
        try:
            if make(video, folder / name) is None:
                log(f"{camera}: light already, no copy to watch")
                continue
        except Cancelled:
            raise
        except (Exception, SystemExit) as error:  # SystemExit: no ffmpeg here (video._need)
            log(f"{camera}: no light copy ({error})")
            (folder / name).unlink(missing_ok=True)
            continue
        log(f"{camera}: light copy, {(folder / name).stat().st_size / 1e6:.0f} MB in {time.time() - began:.0f} s")
        made.append((name, folder / name, "video/mp4"))
    return made


def _roomy_card() -> bool:
    """Whether the analysis leaves the card enough memory to read and write a video beside it."""
    from .hardware import system_info

    memory = system_info().get("vram_gb")
    return memory is None or memory >= ROOMY_CARD_GB


def analyse(
    job: dict, folder: Path, fetch: Callable, progress: Callable[[str, float], None]
) -> tuple[list[tuple[str, Path, str]], dict]:
    """The whole job: (the files to send, as (name, path, type), and the match's results, match.json)."""
    from nitobad.cancel import Background

    from .exchange import export_match
    from .i18n import set_lang, video_lang

    settings = job.get("settings") if isinstance(job.get("settings"), dict) else {}
    set_lang(settings.get("lang"))  # the steps' own messages, in the member's language
    bundle, videos = fetch_all(job, folder, fetch, progress)
    app, match = prepare(folder / "football", bundle, videos)
    indoor = settings.get("football_profile") == "indoor-v2"
    copies, beside = [], None
    if settings.get("watch"):
        if _roomy_card():
            beside = Background(light_copies, videos, folder)
        else:
            progress("watch", 0.0)
            copies = light_copies(videos, folder)
    try:
        extra = {"indoor_v2": True} if indoor else {}
        run(app, match, bool(settings.get("minimap")), progress, video_lang(settings.get("video_lang")), **extra)
        if beside:
            progress("watch", 1.0)
            copies = beside.result()
    except Exception as error:
        error.kept = kept_movements(app, match)  # sent back before the server is told (nitobad.worker.work)
        raise
    finally:
        if beside:
            beside.stop()  # over already, unless the analysis stopped: its folder is about to go
    config = app.config(match)
    results = app.run_dir(config)
    if not (results / "match.json").exists():
        raise RuntimeError("the analysis ended without its results (match.json)")
    sent = [(BUNDLE, export_match(app, match, "analysis", folder / BUNDLE), "application/zip")]
    if indoor:
        from .indoor_v2 import RESULT

        sent.append((RESULT, results / RESULT, "application/json"))
    sent += [(name, results / name, kind) for name, kind in RESULTS.items() if (results / name).is_file()]
    sent += [
        (f"minimap-{c.id}.mp4", results / c.id / "minimap.mp4", "video/mp4")
        for c in config.cameras
        if (results / c.id / "minimap.mp4").is_file()
    ]
    sent += copies
    return sent, json.loads((results / "match.json").read_text(encoding="utf-8"))


def kept_movements(app, match: str) -> list[tuple[str, Path, str]]:
    """What a stopped analysis measured that is worth keeping: the movement of each camera that was to find its
    own marks and did not (lines of the pitch too little seen), as (name, path, type). Back on the server it is the
    camera's measured movement (as a motion job's): its marks are clicked without measuring it again."""
    config = app.config(match)
    run = app.run_dir(config)
    return [
        (f"drift-{c.id}.json", run / c.id / MOVEMENT, "application/json")
        for c in config.cameras
        if app.calibrates_itself(config, c) and (run / c.id / MOVEMENT).is_file()
    ]


def _frames(video: Path) -> int:
    """How many frames the video says it holds (0 when it does not say)."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        return max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
    finally:
        capture.release()


def measure(
    job: dict, folder: Path, fetch: Callable, progress: Callable[[str, float], None]
) -> tuple[list[tuple[str, Path, str]], dict]:
    """A motion job: the movement of one camera that follows play, frame by frame. Returns (the file to send,
    a few figures): drift.json, as the app's own `drift` step writes it."""
    from nitobad.cancel import checkpoint

    from .drift import measure_following

    camera = str(job.get("camera") or "cam1")
    if not CAMERA.match(camera):
        raise JobError(f"not a camera: {camera!r}"[:100])
    video = job.get("video")
    if not isinstance(video, dict) or not video.get("url"):
        raise JobError("a motion job comes with the camera's video (video.url)")
    path = folder / f"{camera}{_suffix(video.get('name'))}"
    progress("download", 0.0)
    fetch(video["url"], path, video.get("size"))
    total = _frames(path)

    def measured(done: int) -> None:
        checkpoint()  # the server took the job back: stop here
        progress("drift", min(1.0, done / total) if total else 0.0)

    progress("drift", 0.0)
    log(f"movement of {camera}")
    found = measure_following(path, camera, on_frame=measured)
    target = folder / MOVEMENT
    found.save(target)
    return [(MOVEMENT, target, "application/json")], {
        "camera": camera,
        "frames": len(found.times),
        "keyframes": found.keyframes,
    }


def summary(match: dict) -> dict:
    """The few figures a server shows next to a football match; the rest is in match.json."""
    teams = [t for t in match.get("teams") or [] if isinstance(t, dict)]

    def total(key):
        values = [t.get(key) for t in teams if isinstance(t.get(key), (int, float))]
        return sum(values) if values else None

    players = []
    for player in match.get("players") or []:
        stats = player.get("stats") or {}
        players.append(
            {
                "name": player.get("name") or player.get("id") or "",
                "team": player.get("team"),
                "number": player.get("number"),
                "distance_m": round(stats.get("distance_m") or 0, 1),
                "max_speed_kmh": round(stats.get("top_speed_kmh") or 0, 1),
            }
        )
    return {
        "teams": [
            {
                "id": t.get("id"),
                "name": t.get("name"),
                "goals": t.get("goals"),
                "passes": t.get("passes"),
                "shots": t.get("shots"),
            }
            for t in teams
        ],
        "score_end": [t.get("goals") for t in teams] if teams else None,
        "passes_total": total("passes"),
        "shots_total": total("shots"),
        "players": players,
    }
