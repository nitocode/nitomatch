"""A goalkeeper session in one file, to carry it from one computer to another (nitomatch.exchange).

One kind of bundle, `analysis`: everything the analysis wrote and the owner said, enough to look at the
session, correct it, mark its goal and compute it again without reading the video again:

    session/session.json    what the owner said (the video named, not located)
    session/scan.json       the sequences and the views
    session/detections.npz  what the detector saw
    session/match.json      the results as they were
    session/views/<n>.jpg   the picture of each view

The video itself never travels in a bundle: the importing computer is told where it is, or finds it by name
in football's video library.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from .... import exchange
from .. import __version__
from ..app import slug
from ..i18n import tr

SPORT = "goalkeeper"
PREFIX = "session"
FILES = ("scan.json", "detections.npz", "match.json")


def export_session(app, session: str, target: Path | None = None) -> Path:
    """Writes the bundle of an analysed session and returns where: `target`, or a file of its own in the data
    folder's `exports/`."""
    folder = app.folder(session)
    settings = app.settings(session)
    if not (folder / "detections.npz").is_file() or not (folder / "scan.json").is_file():
        raise ValueError(
            tr("this session is not analysed yet: nothing to export", "cette séance n'est pas encore analysée")
        )
    video = dict(settings.get("video") or {})
    name = video.get("name") or Path(str(video.get("path") or "")).name
    try:
        size = app.video(session).stat().st_size
    except (LookupError, ValueError, OSError):
        size = None
    info = exchange.manifest(
        SPORT,
        "analysis",
        session,
        settings.get("name") or session,
        __version__,
        date=settings.get("date"),
        videos=[{"name": name, "size_bytes": size}],
    )
    target = target or app.root / "exports" / f"nitomatch-goalkeeper-{session}-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    sheet = target.with_name(target.name + ".session.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        # the folders of this computer mean nothing elsewhere: the video is named only
        sheet.write_text(
            json.dumps({**settings, "video": {"name": name}}, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        files = [(f"{PREFIX}/session.json", sheet)]
        files += [(f"{PREFIX}/{file}", folder / file) for file in FILES if (folder / file).is_file()]
        files += [(f"{PREFIX}/views/{p.name}", p) for p in sorted((folder / "views").glob("*.jpg"))]
        return exchange.write(target, info, files)
    finally:
        sheet.unlink(missing_ok=True)


def import_session(app, bundle: Path, video: str | None = None, name: str | None = None, replace: bool = False) -> str:
    """Makes a session of a bundle and returns its id. `video`: where its video is on this computer (as the
    app names videos); else it is looked for by name in the video library. `name`: the id the session takes
    here (a server names its sessions itself), else one made from the session's own name. A session of that
    `name` already here is refused (FileExistsError), or with `replace` gives way to the bundle's."""
    info = exchange.read(Path(bundle), SPORT)
    wanted = (info.get("videos") or [{}])[0].get("name") or ""
    if video:
        path = app.videos.safe_video(video)
        told = video
    else:
        found = next((v for v in app.videos.videos() if Path(v["path"]).name == wanted), None) if wanted else None
        if found is None:
            raise LookupError(
                tr(
                    f"the video of this session ({wanted or 'unnamed'}) is not on this computer: add it first",
                    f"la vidéo de cette séance ({wanted or 'sans nom'}) n'est pas sur ce PC : ajoute-la d'abord",
                )
            )
        path = app.videos.safe_video(found["path"])
        told = found["path"]
    base = slug(name or str(info.get("name") or info["id"])) or "session"
    with app.lock:
        ident, number = base, 1
        while (app.sessions_dir / ident).exists():
            if name and replace:
                break
            if name:
                raise FileExistsError(tr(f"a session {ident} already exists", f"une séance {ident} existe déjà"))
            number += 1
            ident = f"{base}-{number}"
        folder = app.sessions_dir / ident
        if folder.exists() and app.running(ident):
            raise RuntimeError(tr("stop its analysis first", "arrête d'abord son analyse"))
        staging = app.sessions_dir / f".import-{ident}"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            exchange.extract(Path(bundle), PREFIX, staging)
            sheet = staging / "session.json"
            if not sheet.is_file() or not (staging / "detections.npz").is_file():
                raise exchange.BundleError("this bundle does not hold an analysed goalkeeper session")
            settings = json.loads(sheet.read_text(encoding="utf-8"))
            given = Path(str(told))
            settings["video"] = {"path": str(told) if not given.is_absolute() else path.as_posix(), "name": path.name}
            sheet.write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
            if folder.exists():
                shutil.rmtree(folder)
                app._tracks.pop(ident, None)
            staging.replace(folder)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    app.recompute(ident)  # the results and the tracks as this version reads them
    return ident
