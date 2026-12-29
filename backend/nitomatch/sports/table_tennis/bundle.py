"""An analysed table tennis match in one file, to carry it from one computer to another (nitomatch.exchange).

    match/job.json     the settings, the video's name and size
    match/match.json   the results
    match/events.pkl   the rallies read from the video (cache.py): what a correction needs, without the video
    match/tracks.npz   the players' places and the ball in the picture

The video never travels in a bundle, nor the one drawn with the HUD: the importing computer is told where the match's
video is. The results can be corrected there (names, hands, score, points) in about a second, without a graphics card.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import cv2

from nitobad.jobs import write_job
from nitobad.video import read_frame

from ... import exchange
from ...images import write_image

SPORT = "table_tennis"
PREFIX = "match"
FILES = ("match.json", "events.pkl", "tracks.npz")
IDENT = re.compile(r"[0-9a-f]{8,64}")


def version() -> str:
    from .analyse import FORMAT_VERSION

    return FORMAT_VERSION


def export(folder: Path, settings: dict, meta: dict, filename: str, ident: str, target: Path, name: str = "") -> Path:
    """Writes the bundle of the analysis whose files are in `folder`, and returns where."""
    missing = [file for file in FILES if not (folder / file).is_file()]
    if missing:
        raise exchange.BundleError(f"the analysis is not finished: {', '.join(missing)} missing")
    target.parent.mkdir(parents=True, exist_ok=True)
    sheet = target.with_name(target.name + ".job.json")
    info = exchange.manifest(
        SPORT, "analysis", ident, name or Path(filename).stem, version(), videos=[{"name": filename}]
    )
    try:
        sheet.write_text(
            json.dumps({"filename": filename, "settings": settings, "meta": meta}, ensure_ascii=False), encoding="utf-8"
        )
        return exchange.write(
            target, info, [(f"{PREFIX}/job.json", sheet), *((f"{PREFIX}/{file}", folder / file) for file in FILES)]
        )
    finally:
        sheet.unlink(missing_ok=True)


def import_into(store, bundle: Path, video: Path, ident: str, replace: bool = False) -> dict:
    """Makes a finished job named `ident` of a bundle, its video read where it is, and returns the job. A job of that
    name already here is refused (FileExistsError), or gives way to the bundle's with `replace`."""
    from .analyse import TableTennisSettings

    exchange.read(bundle, SPORT)
    if not IDENT.fullmatch(ident):
        raise ValueError("name: 8 to 64 hexadecimal digits")
    folder = store.dir(ident)
    staging = store.root / f".import-{ident}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        exchange.extract(bundle, PREFIX, staging)
        sheet = staging / "job.json"
        if not sheet.is_file() or any(not (staging / file).is_file() for file in FILES):
            raise exchange.BundleError("this bundle does not hold an analysed table tennis match")
        said = json.loads(sheet.read_text(encoding="utf-8"))
        TableTennisSettings.from_dict(said["settings"])
        _thumbnail(video, staging / "thumb.jpg")
        now = time.time()
        job = {
            "id": ident,
            "filename": Path(str(said.get("filename") or video.name)).name,
            "video": str(video),  # where it is: an absolute path stays itself in JobStore.video_path
            "created_at": now,
            "updated_at": now,
            "finished_at": now,
            "status": "done",
            "stage": "done",
            "progress": 1.0,
            "error": None,
            "meta": said.get("meta") or {},
            "settings": said["settings"],
            "has_output": False,
        }
        with store.lock:
            if folder.exists():
                if not replace:
                    raise FileExistsError(f"a job named {ident} is already here")
                if store.get(ident)["status"] in ("queued", "processing"):
                    raise RuntimeError("this analysis is running: stop it first")
                shutil.rmtree(folder)
            _into_place(staging, folder)
            write_job(store.root, job)
        return job
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _thumbnail(video: Path, target: Path) -> None:
    try:
        picture = read_frame(video, 1.0)
        scale = 480 / max(picture.shape[:2])
        write_image(target, cv2.resize(picture, None, fx=scale, fy=scale), quality=85)
    except Exception:  # the video's first pictures cannot be read: the match is shown without one
        target.unlink(missing_ok=True)


def _into_place(staging: Path, folder: Path, tries: int = 40) -> None:
    """On Windows a scanner may hold a file just written for a moment: the rename is tried again for two seconds."""
    for left in range(tries - 1, -1, -1):
        try:
            staging.replace(folder)
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)
