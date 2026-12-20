"""A volleyball match analysed for a server that hands out work (nitobad.worker).

The job is `{"id", "sport": "volleyball", "settings", "video": {"url", "name", "size"}}`, where `settings` is
what the owner said of the match: `{"name", "date", "level", "court": {"kind", "net"}, "teams": {"A": {"name",
"color"}, "B": {...}}, "views": {"0": {"points": {...}, "lines": {...}}}, "lang"}`. `views` holds the court
marked on the first picture of the video (view 0), when the owner marked it before sending the video: the
results are then made here. Without it the worker only reads the video; the court is marked afterwards, on the
pictures the bundle carries, and the results are computed where the bundle is opened (no graphics card needed).

The worker downloads the video, runs the analysis as the app does and sends back:

    analysis.zip   the match's bundle (bundle.py): what the detector saw, the picture of each view, the marks:
                   everything needed to mark the court, correct the match and compute it again elsewhere,
                   without the video and without a graphics card
    match.json     the results (docs/match-format.md), when the court was marked
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

WEIGHTS = {"detect": 30, "results": 1}  # how long each step takes against the others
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
    """The match of the job in the data folder `root`, on `video`: (app, match)."""
    from .app import App

    app = App(root / "volleyball")
    said = {key: settings[key] for key in ("name", "date", "level", "court", "teams") if settings.get(key)}
    try:
        match = app.create({**said, "video": str(video.relative_to(root / "volleyball")).replace("\\", "/")})
        views = settings.get("views") if isinstance(settings.get("views"), dict) else {}
        if isinstance(views.get("0"), dict):
            app.save_view(match, 0, views["0"])  # the court marked on the first picture, before the video is read
    except (ValueError, LookupError) as error:  # a net no court has, marks that place no camera, no video
        raise JobError(str(error)) from None
    return app, match


def run(app, match: str, progress: Callable[[str, float], None]) -> None:
    """The analysis of the match, as the app runs it, followed until it ends: the stage sent is the kind of
    the step running, the progress the whole analysis's. Stopped with the worker's analysis (nitobad.cancel),
    it stops its command too."""
    from nitobad.cancel import Cancelled, checkpoint

    job = app.analyse(match)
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
    """The whole job: (the files to send, as (name, path, type), and the match's results, match.json; while
    the court is not marked, what is known of the match in the same envelope, without events)."""
    from .bundle import export_match
    from .i18n import set_lang
    from .library import VIDEO_SUFFIXES

    settings = job.get("settings") if isinstance(job.get("settings"), dict) else {}
    set_lang(settings.get("lang"))  # the steps' own messages, in the member's language
    video = job.get("video")
    if not isinstance(video, dict) or not video.get("url"):
        raise JobError("a volleyball job comes with its video (video.url)")
    # the name comes from the server: only its suffix is used
    suffix = Path(str(video.get("name") or "")).suffix.lower()
    source = folder / "volleyball" / "videos" / f"video{suffix if suffix in VIDEO_SUFFIXES else '.mp4'}"
    source.parent.mkdir(parents=True, exist_ok=True)
    progress("download", 0.0)
    fetch(video["url"], source, video.get("size"))
    progress("download", 1.0)
    app, match = prepare(folder, source, settings)
    run(app, match, progress)
    home = app.folder(match)
    if not (home / "detections.npz").is_file():
        raise RuntimeError("the analysis ended without what it read of the video (detections.npz)")
    sent = [(BUNDLE, export_match(app, match, folder / BUNDLE), "application/zip")]
    results = home / "match.json"
    if results.is_file():
        sent.append(("match.json", results, "application/json"))
        return sent, json.loads(results.read_text(encoding="utf-8"))
    info = app.info(match)
    waiting = {
        "format": "nitomatch.match",
        "sport": "volleyball",
        "match": {"name": info["name"], "views": info["views"]},
    }
    return sent, waiting


def summary(match: dict) -> dict:
    """The few figures a server shows next to a match; the rest is in match.json. `marked`: False while the
    court is still to be marked (no results yet)."""
    events = match.get("events")
    rallies = [e for e in events or [] if e.get("type") == "rally" and not e.get("ignored")]
    score = (match.get("match") or {}).get("score") or {}
    teams = {team.get("id"): team.get("name") for team in match.get("teams") or [] if isinstance(team, dict)}
    return {
        "marked": events is not None,
        "teams": teams or None,
        "points": score.get("points"),
        "sets": score.get("sets"),
        "rallies": len(rallies),
        "longest_rally_s": max((float(r.get("duration_s") or 0) for r in rallies), default=None),
        "highlights": len(match.get("highlights") or []),
    }
