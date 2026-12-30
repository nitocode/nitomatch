"""A badminton analysis as one file, to carry it to another computer (see nitomatch/exchange.py).

    job/settings.json   what was set before the analysis: court corners, mode, names, HUD, score sheet...
    run/...             what the analysis wrote: nothing for `setup`; the statistics, the 3D scene and the HUD
                        video for `results`; the caches too for `analysis` (changing a name or a point then
                        only renders the video again, without detecting again)

The match video is not in it. On the other computer it is dropped in NitoMatch as usual, then the bundle is
imported into the analysis it opened: the settings fill the set-up pages, or the results show at once. The
bundle says which video it was made from (picture size and length): another video is refused.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from nitomatch import exchange
from nitomatch.exchange import BundleError

from .export import match_document

SPORT = "badminton"
SETTINGS = "job/settings.json"
RESULTS = ("stats.json", "tracks.npz", "scene.npz", "output.mp4")
CACHES = (
    "cache_key.json",
    "detections.pkl",
    "detections_zoom.pkl",
    "shuttle.npy",
    "background.jpg",
    "takes.npz",
    "steady.json",  # not steady.mp4, which is the match video: it is made again there (steady.lost)
)
HUD_VIDEO = "run/output.mp4"  # the one video a bundle may hold: a result of the analysis, not the match video


def export_job(store, job_id: str, kind: str, version: str = "dev", target: Path | None = None) -> Path:
    """Writes the bundle of an analysis and returns where: `target`, or a file of its own next to the jobs."""
    if kind not in exchange.KINDS:
        raise ValueError(f"unknown kind of export: {kind}")
    job = store.get(job_id)
    folder = store.dir(job_id)
    # the settings of the result shown; before any result, those typed last
    settings = (
        job.get("settings") if job.get("status") == "done" else job.get("cancelled_settings") or job.get("settings")
    )
    if not settings:
        raise ValueError("nothing is set for this video yet: go through the set-up pages first")
    if kind != "setup" and (job.get("status") != "done" or not (folder / "stats.json").exists()):
        raise ValueError("this video has no results yet: export its preparation, or run the analysis first")
    meta = job.get("meta") or {}
    video = {
        "name": job.get("filename"),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "duration_s": meta.get("duration_s"),
        "fps": meta.get("fps"),
    }
    target = (
        target
        or store.root.parent / "exports" / f"nitomatch-badminton-{job_id}-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    )
    return write_bundle(folder, settings, kind, job_id, video, job.get("created_at"), version, target)


def write_bundle(
    folder: Path,
    settings: dict,
    kind: str,
    ident: str,
    video: dict,
    created_at: float | None,
    version: str,
    target: Path,
) -> Path:
    """Writes the bundle of the analysis whose files are in `folder`, made with `settings`, from the video
    described by `video` ({name, width, height, duration_s, fps}). Also for an analysis made by a worker,
    whose files a server lends (the app run as a service): what is not in `folder` is not in the bundle."""
    if kind not in exchange.KINDS:
        raise ValueError(f"unknown kind of export: {kind}")
    if kind != "setup" and not (folder / "stats.json").exists():
        raise ValueError("this video has no results yet: export its preparation, or run the analysis first")
    filename = video.get("name")
    info = exchange.manifest(SPORT, kind, ident, filename or ident, version, video=video)
    target.parent.mkdir(parents=True, exist_ok=True)
    made = [target.with_name(target.name + ".settings.json")]
    try:
        made[0].write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
        files = [(SETTINGS, made[0])]
        if kind != "setup":
            # the public file too: whoever opens the bundle finds the data without NitoMatch
            made.append(target.with_name(target.name + ".match.json"))
            stats = json.loads((folder / "stats.json").read_text(encoding="utf-8"))
            made[1].write_text(
                json.dumps(
                    match_document(stats, filename, created_at, version),
                    ensure_ascii=False,
                    indent=1,
                ),
                encoding="utf-8",
            )
            files.append(("match.json", made[1]))
            names = RESULTS + (CACHES if kind == "analysis" else ())
            files += [(f"run/{name}", folder / name) for name in names if (folder / name).exists()]
        return exchange.write(target, info, files, videos=(HUD_VIDEO,))
    finally:
        for path in made:
            path.unlink(missing_ok=True)


def _same_video(info: dict, job: dict) -> bool:
    """Was the bundle made from the video of this job? The same picture size, the same length to the second."""
    theirs, ours = info.get("video") or {}, job.get("meta") or {}
    if not theirs.get("width") or not ours.get("width"):
        return True  # an old bundle that does not say: trusted
    return (theirs.get("width"), theirs.get("height")) == (ours.get("width"), ours.get("height")) and abs(
        float(theirs.get("duration_s") or 0) - float(ours.get("duration_s") or 0)
    ) <= 1.0


def import_into(store, job_id: str, bundle: Path) -> dict:
    """Brings a bundle into the analysis `job_id` (made by dropping the same video on this computer) and returns
    the job. `setup`: its settings become those of the set-up pages. `results` and `analysis`: its files take
    the place of the results here, and the job shows them."""
    info = exchange.read(bundle, SPORT)
    job = store.get(job_id)
    if job.get("status") in ("queued", "processing"):
        raise RuntimeError("this video is being analysed: stop the analysis first")
    if not _same_video(info, job):
        theirs, ours = info.get("video") or {}, job.get("meta") or {}
        raise BundleError(
            f"this file was made from another video ({theirs.get('name')}: {theirs.get('width')}×{theirs.get('height')}, "
            f"{float(theirs.get('duration_s') or 0):.0f} s), not this one ({ours.get('width')}×{ours.get('height')}, "
            f"{float(ours.get('duration_s') or 0):.0f} s)"
        )
    import zipfile

    try:
        with zipfile.ZipFile(bundle) as archive:
            settings = json.loads(archive.read(SETTINGS).decode("utf-8"))
    except (KeyError, ValueError):
        raise BundleError("this file holds no settings") from None
    try:
        store.engine.validate(settings)
    except Exception as error:
        raise BundleError(f"the settings of this file cannot be used: {error}") from None
    if info["kind"] == "setup":
        if job.get("status") == "done":
            # the result here keeps its own settings; the imported ones are those the set-up pages open with
            return store.update(job_id, cancelled_settings=settings)
        return store.update(job_id, settings=settings, cancelled_settings=None)
    folder = store.dir(job_id)
    staging = folder / "import.tmp"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        exchange.extract(bundle, "run", staging, videos=(HUD_VIDEO,))
        if not (staging / "stats.json").exists():
            raise BundleError("this file holds no results")
        for name in RESULTS + CACHES:  # what the bundle does not have would not match what it brings
            (folder / name).unlink(missing_ok=True)
        (folder / "steady.mp4").unlink(missing_ok=True)
        for path in staging.iterdir():
            if path.is_file() and path.name in RESULTS + CACHES:
                path.replace(folder / path.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return store.update(
        job_id,
        settings=settings,
        status="done",
        stage="done",
        progress=1.0,
        error=None,
        error_memory=None,
        has_output=(folder / "output.mp4").exists(),
        finished_at=time.time(),
        result_settings=None,
        cancelling=False,
        cancelled_at=None,
        cancelled_settings=None,
        # the video that came with the results is taken as theirs
        video_settings=None,
        video_stale=False,
        video_at=None,
    )
