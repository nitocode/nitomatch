"""A goalkeeper session analysed for a server that hands out work (nitobad.worker).

The job is `{"id", "sport": "goalkeeper", "settings", "video": {"url", "name", "size"}}`, where `settings` is
what the owner said of the session: `{"name", "date", "goalkeeper": {"name", "height_m"}, "goal": {"format"}
or {"format": "custom", "width_m", "height_m"}, "lang"}`. The worker downloads the video, runs the analysis as
the app does (scan, detection, results) and sends back:

    analysis.zip   the session's bundle (exchange.py): everything needed to correct it, mark its goal and
                   compute it again elsewhere, without the video and without a graphics card
    match.json     the results (docs/match-format.md)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

WEIGHTS = {"scan": 1, "detect": 30, "results": 1}  # how long each step takes against the others
POLL_S = 0.5
STOP_WAIT_S = 30.0
LOG_LINES = 12
BUNDLE = "analysis.zip"


class JobError(ValueError):
    """The job cannot be analysed as it is; another attempt would fail the same way."""


def log(text: str) -> None:
    print(f"[worker] {text}", flush=True)


def overall(steps) -> float:
    """How far the whole analysis is, from 0 to 1 (see WEIGHTS)."""
    weights = [WEIGHTS.get(s.kind, 1) for s in steps]
    done = sum(
        w * (1.0 if s.state == "done" else float(s.progress or 0.0) if s.state == "running" else 0.0)
        for s, w in zip(steps, weights)
    )
    return min(1.0, done / sum(weights)) if weights else 0.0


def prepare(root: Path, video: Path, settings: dict):
    """The session of the job in the data folder `root`, on `video`: (app, session)."""
    from ..app import App as FootballApp
    from .app import App

    app = App(root / "goalkeeper", FootballApp(root / "football"))
    said = {key: settings[key] for key in ("name", "date", "goalkeeper", "goal") if settings.get(key)}
    try:
        session = app.create({**said, "video": str(video.relative_to(root / "football")).replace("\\", "/")})
    except ValueError as error:  # a goal no pitch has, a video that is not one
        raise JobError(str(error)) from None
    return app, session


def run(app, session: str, progress: Callable[[str, float], None]) -> None:
    """The analysis of the session, as the app runs it, followed until it ends: the stage sent is the kind of
    the step running, the progress the whole analysis's. Stopped with the worker's analysis (nitobad.cancel),
    it stops its command too."""
    from nitobad.cancel import Cancelled, checkpoint

    job = app.analyse(session)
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
        tail = "\n".join(line for line in job.log[-LOG_LINES:] if line.strip())
        raise RuntimeError(f"{job.error or 'the analysis failed'}\n{tail}")


def analyse(
    job: dict, folder: Path, fetch: Callable, progress: Callable[[str, float], None]
) -> tuple[list[tuple[str, Path, str]], dict]:
    """The whole job: (the files to send, as (name, path, type), and the session's results, match.json)."""
    from ..app import VIDEO_SUFFIXES
    from ..i18n import set_lang
    from .exchange import export_session

    settings = job.get("settings") if isinstance(job.get("settings"), dict) else {}
    set_lang(settings.get("lang"))  # the steps' own messages, in the member's language
    video = job.get("video")
    if not isinstance(video, dict) or not video.get("url"):
        raise JobError("a goalkeeper job comes with its video (video.url)")
    # the name comes from the server: only its suffix is used
    suffix = Path(str(video.get("name") or "")).suffix.lower()
    source = folder / "football" / "videos" / f"video{suffix if suffix in VIDEO_SUFFIXES else '.mp4'}"
    source.parent.mkdir(parents=True, exist_ok=True)
    progress("download", 0.0)
    fetch(video["url"], source, video.get("size"))
    progress("download", 1.0)
    app, session = prepare(folder, source, settings)
    run(app, session, progress)
    results = app.folder(session) / "match.json"
    if not results.is_file():
        raise RuntimeError("the analysis ended without its results (match.json)")
    sent = [
        (BUNDLE, export_session(app, session, folder / BUNDLE), "application/zip"),
        ("match.json", results, "application/json"),
    ]
    return sent, json.loads(results.read_text(encoding="utf-8"))


def summary(match: dict) -> dict:
    """The few figures a server shows next to a session; the rest is in match.json."""
    player = next((p for p in match.get("players") or [] if isinstance(p, dict)), {})
    stats = player.get("stats") or {}
    keys = ("actions", "shots", "saves", "goals", "unknown", "save_rate", "seconds")
    return {
        "goalkeeper": player.get("name"),
        **{key: stats.get(key) for key in keys},
        "dives": (stats.get("dives") or {}).get("count"),
        "distributions": (stats.get("distribution") or {}).get("count"),
    }
