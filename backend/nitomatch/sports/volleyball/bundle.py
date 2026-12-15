"""A volleyball match in one file, to carry it from one computer to another (nitomatch.exchange).

Everything the analysis wrote and the owner said, enough to look at the match, correct it, mark its court and
compute it again without reading the video again:

    match/info.json         what the owner said (the video named, not located)
    match/detections.npz    what the detector saw
    match/numbers.npz       the shirt numbers read (when a reader read them)
    match/views/<n>.json    the court marked on each view
    match/pictures/<n>.jpg  the picture each view is marked on (so the court can be marked without the video)
    match/review.json       what the owner corrected
    match/lineup.json       the players the owner confirmed (optional)
    match/hud.json          the match's HUD (optional)
    match/match.json        the results as they were

Its kind is `analysis` once the video is read, `setup` before (a match prepared here, analysed on a faster
computer). The video itself never travels in a bundle, nor the videos made of the match: the importing computer
is told where the video is, or finds it by name in its video library.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ... import exchange
from .i18n import tr
from .jobs import slug

SPORT = "volleyball"
PREFIX = "match"
FILES = ("detections.npz", "numbers.npz", "match.json", "review.json", "lineup.json", "hud.json")


def version() -> str:
    """The version of the volleyball engine, as its package says it."""
    from .. import volleyball

    return str(getattr(volleyball, "__version__", "0"))


def export_match(app, match: str, target: Path | None = None) -> Path:
    """Writes the bundle of a match and returns where: `target`, or a file of its own in the data folder's
    `exports/`."""
    folder = app.folder(match)
    info = app.read_info(match)
    name = Path(str(info.get("video") or "")).name
    try:
        size = app.video(match).stat().st_size
    except (LookupError, ValueError, OSError):
        size = None
    kind = "analysis" if (folder / "detections.npz").is_file() else "setup"
    sheet_of = exchange.manifest(
        SPORT, kind, match, info["name"], version(), date=info.get("date"), videos=[{"name": name, "size_bytes": size}]
    )
    target = target or app.root / "exports" / f"nitomatch-volleyball-{match}-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    sheet = target.with_name(target.name + ".info.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        # the folders of this computer mean nothing elsewhere: the video is named only
        sheet.write_text(json.dumps({**info, "video": name}, ensure_ascii=False, indent=1), encoding="utf-8")
        files = [(f"{PREFIX}/info.json", sheet)]
        files += [(f"{PREFIX}/{file}", folder / file) for file in FILES if (folder / file).is_file()]
        files += [(f"{PREFIX}/views/{p.name}", p) for p in sorted((folder / "views").glob("*.json"))]
        files += [(f"{PREFIX}/pictures/{p.name}", p) for p in sorted((folder / "pictures").glob("*.jpg"))]
        return exchange.write(target, sheet_of, files)
    finally:
        sheet.unlink(missing_ok=True)


def _into_place(staging: Path, folder: Path, tries: int = 40) -> None:
    """Renames the unpacked folder to its place. On Windows a scanner may hold a file just written for a
    moment, and the rename is refused meanwhile: it is tried again for a couple of seconds."""
    for left in range(tries - 1, -1, -1):
        try:
            staging.replace(folder)
            return
        except PermissionError:
            if not left:
                raise
            time.sleep(0.05)


def import_match(app, bundle: Path, video: str | None = None, name: str | None = None, replace: bool = False) -> str:
    """Makes a match of a bundle and returns its id. `video`: where its video is on this computer (as the
    library names videos); else it is looked for by name there. `name`: the id the match takes here, else one
    made from the match's own name. A match of that `name` already here is refused (FileExistsError), or with
    `replace` gives way to the bundle's."""
    sheet_of = exchange.read(Path(bundle), SPORT)
    wanted = (sheet_of.get("videos") or [{}])[0].get("name") or ""
    told = video or app.library.named(wanted)
    if not told:
        raise LookupError(tr("bundle_video_missing", name=wanted or "?"))
    path = app.library.safe_video(told)
    base = slug(name or str(sheet_of.get("name") or sheet_of["id"]))
    with app.lock:
        ident, number = base, 1
        while (app.matches_dir / ident).exists():
            if name and replace:
                break
            if name:
                raise FileExistsError(tr("match_exists", match=ident))
            number += 1
            ident = f"{base}-{number}"
        folder = app.matches_dir / ident
        if folder.exists() and app.running(ident):
            raise RuntimeError(tr("stop_first"))
        staging = app.matches_dir / f".import-{ident}"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            exchange.extract(Path(bundle), PREFIX, staging)
            sheet = staging / "info.json"
            if not sheet.is_file():
                raise exchange.BundleError(tr("bundle_empty"))
            info = json.loads(sheet.read_text(encoding="utf-8"))
            info.update(id=ident, video=path.as_posix())
            sheet.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            if folder.exists():
                shutil.rmtree(folder)
                app._forget(ident)
            _into_place(staging, folder)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    try:
        app.follow(ident)  # the results as this version reads them
    except Exception:  # the match is here with the results it came with: opening it says what is wrong
        pass
    return ident


def clean_exports(app, keep_s: float = 3600.0) -> None:
    """Removes the bundles written more than an hour ago (they are downloaded as soon as they are made)."""
    folder = app.root / "exports"
    if not folder.exists():
        return
    for path in folder.glob("*.zip*"):
        try:
            if time.time() - path.stat().st_mtime > keep_s:
                path.unlink()
        except OSError:
            pass
