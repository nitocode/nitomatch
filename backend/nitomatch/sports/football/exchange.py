"""A football match as one file, to carry it to another computer (see nitomatch/exchange.py).

    match/match.yaml        the match file
    match/calib/<camera>.*  the calibrations (and the clicks they were made from)
    run/...                 what the analysis wrote: for `setup` only the movement of a camera that
                            follows play (its calibration was made through it), the fused results for
                            `results`, everything for `analysis`

The videos are not in it. The bundle lists them by name; on import each camera's video is looked for
by that name in the folders this computer offers (data/football/videos, and those of NITOMATCH_VIDEOS).
A camera whose video is not found keeps its results: the video can be pointed at later.
"""

from __future__ import annotations

import json
import re
import time
import zipfile
from pathlib import Path

from ... import exchange
from ...exchange import BundleError
from . import __version__
from .i18n import tr

SPORT = "football"
# left where they are: what a step was still writing, and the results put aside by a cut or another video
SKIPPED_FOLDERS = ("before-cut-", "before-change-")
# the movement of a camera that follows play (drift.FILE), carried by a `setup` bundle: a 3x3 map per frame, about
# 150 bytes each, so some 20 MB for 90 minutes at 25 frames a second; a 4K match at 60 frames a second holds more
MOVEMENT = "drift.json"
MAX_MOVEMENT_BYTES = 200 * 1024 * 1024
CAMERA = re.compile(r"[A-Za-z0-9_-]{1,32}")


def _run_files(run: Path, kind: str) -> list[tuple[str, Path]]:
    """The files of the results folder that go in a bundle of this kind."""
    if kind == "setup" or not run.exists():
        return []
    found = []
    for path in sorted(run.rglob("*")):
        relative = path.relative_to(run)
        if not path.is_file() or ".part" in path.name or any(p.startswith(SKIPPED_FOLDERS) for p in relative.parts):
            continue
        if kind == "results" and len(relative.parts) > 1:  # the fused results only, not each camera's own files
            continue
        found.append((f"run/{relative.as_posix()}", path))
    return found


def _movement(app, config, camera) -> list[tuple[str, Path]]:
    """What a `setup` bundle carries of a camera that follows play, calibrated on several frames: the movement its
    calibration was made through (drift.json), measured once on the computer that prepared the match. Measured
    again elsewhere, its maps would not be quite the ones the marks were clicked through. Of one that finds its
    own marks during the analysis (App.calibrates_itself), the movement measured already: not measured again."""
    path = app.run_dir(config) / camera.id / MOVEMENT
    if not path.is_file() or not app.camera_follows(config, camera):
        return []
    if not app.calibrated(config, camera) and not app.calibrates_itself(config, camera):
        return []
    return [(f"run/{camera.id}/{MOVEMENT}", path)]


def _extract_movement(bundle: Path, run: Path, cameras: list[str]) -> list[str]:
    """The movement a `setup` bundle carries for its cameras (see `_movement`), written in their results
    folders: nothing else of `run/` is taken from such a bundle. Returns the cameras it came for."""
    done = []
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        for camera in cameras:
            name = f"run/{camera}/{MOVEMENT}"
            if not CAMERA.fullmatch(camera) or name not in names:
                continue
            if archive.getinfo(name).file_size > MAX_MOVEMENT_BYTES:
                raise BundleError(f"this bundle holds a file too big: {name!r}")
            (run / camera).mkdir(parents=True, exist_ok=True)
            (run / camera / MOVEMENT).write_bytes(archive.read(name))
            done.append(camera)
    return done


def export_match(app, match: str, kind: str, target: Path | None = None) -> Path:
    """Writes the bundle of a match and returns where: `target`, or a file of its own in the data folder's
    `exports/`. The match file goes in with its videos named only (their folders mean nothing elsewhere)."""
    import yaml

    if kind not in exchange.KINDS:
        raise ValueError(tr(f"unknown kind of export: {kind}", f"type d'export inconnu : {kind}"))
    config = app.config(match)
    run = app.run_dir(config)
    if kind != "setup" and not (run / "match.json").exists():
        raise ValueError(
            tr(
                "this match has no results yet: export its preparation, or run the analysis first",
                "ce match n'a pas encore de résultats : exporte sa préparation, ou lance d'abord l'analyse",
            )
        )
    fiche = Path(config.path)
    document = yaml.safe_load(fiche.read_text(encoding="utf-8"))
    document.get("match", {}).pop("runs", None)  # a folder of this computer
    videos, files = [], []
    for entry, camera in zip(document["cameras"], config.cameras):
        for key, path in (("file", camera.file), ("source", camera.source)):
            if path is None:
                continue
            entry[key] = Path(path).name
            size = Path(path).stat().st_size if Path(path).exists() else None
            videos.append({"camera": camera.id, "role": key, "name": Path(path).name, "size_bytes": size})
        entry.pop("calibration", None)  # always calib/<camera>.json in a bundle
        calibration = app.calibration_path(config, camera)
        for path in sorted(calibration.parent.glob(f"{calibration.stem}.*")) if calibration.exists() else []:
            if path.is_file() and ".before-" not in path.name:
                files.append((f"match/calib/{camera.id}{path.name[len(calibration.stem) :]}", path))
        if kind == "setup":
            files += _movement(app, config, camera)
    info = exchange.manifest(
        SPORT,
        kind,
        match,
        config.name,
        __version__,
        date=config.date,
        videos=videos,
        cameras=[c.id for c in config.cameras],
    )
    target = target or app.root / "exports" / f"nitomatch-football-{match}-{kind}-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    sheet = target.with_name(target.name + ".match.yaml")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        sheet.write_text(
            "# NitoMatch football match file (as exported: the videos are named, not located).\n"
            + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        exchange.keep_date(sheet, fiche.stat().st_mtime)  # the match file's own date, not the export's
        return exchange.write(target, info, [("match/match.yaml", sheet), *files, *_run_files(run, kind)])
    finally:
        sheet.unlink(missing_ok=True)


def _find_videos(app) -> dict[str, list[Path]]:
    """The videos this computer offers, by file name (lower case)."""
    found: dict[str, list[Path]] = {}
    for video in app.videos():
        path = app.safe_video(video["path"])
        found.setdefault(path.name.lower(), []).append(path)
    return found


def inspect(app, bundle: Path) -> dict:
    """What a bundle holds, before importing it: its manifest, whether the match already exists here, and
    which of its videos this computer has."""
    info = exchange.read(bundle, SPORT)
    here = _find_videos(app)
    videos = [{**v, "found": v["name"].lower() in here} for v in info.get("videos", []) if v.get("role") == "file"]
    return {
        "id": info["id"],
        "name": info.get("name") or info["id"],
        "kind": info["kind"],
        "made": info.get("made"),
        "exists": (app.matches_dir / str(info["id"]) / "match.yaml").exists(),
        "videos": videos,
    }


def import_match(
    app,
    bundle: Path,
    mode: str = "new",
    videos: dict[str, Path] | None = None,
    job: str | None = None,
    name: str | None = None,
) -> dict:
    """Brings the match of a bundle into this computer and says what was done: {id, name, kind, videos}.
    `mode`, when a match of the same name is already here: "new" refuses (the interface asks), "replace"
    puts the one here aside (in `replaced/`, nothing is deleted) and takes its place, "copy" imports the
    bundle next to it under another name. A `setup` bundle that replaces keeps the results here.
    `videos` ({camera: path}, checked by the caller): each camera's video, given instead of looked for by
    name in the video folders. `job`: the job doing this import, not counted as one at work on the match.
    `name`: the match's name here, instead of the bundle's."""
    import yaml

    from .app import slug
    from .config import ConfigError, from_dict

    info = exchange.read(bundle, SPORT)
    kind = info["kind"]
    match = slug(name or str(info["id"]))
    folder = app.matches_dir / match
    if folder.exists():
        if mode == "copy":
            base, n = match, 2
            while (app.matches_dir / match).exists():
                match, n = f"{base}-{n}", n + 1
            folder = app.matches_dir / match
        elif mode != "replace":
            raise FileExistsError(tr(f"the match {match!r} is already here", f"le match {match!r} existe déjà ici"))
        elif any(j.match == match and j.state in ("waiting", "running") and j.id != job for j in app.jobs.values()):
            raise RuntimeError(
                tr(
                    "this match is being analysed here: stop the analysis first",
                    "ce match est en cours d'analyse ici : arrête d'abord l'analyse",
                )
            )
    try:
        document = yaml.safe_load(_read(bundle, "match/match.yaml"))
        document.get("match", {}).pop("runs", None)
        here = _find_videos(app) if videos is None else {}
        found_videos = []
        for entry in document["cameras"]:
            entry.pop("calibration", None)
            for key in ("file", "source"):
                if not entry.get(key):
                    continue
                name = Path(str(entry[key])).name
                if videos is not None:
                    path = videos.get(str(entry.get("id")))
                else:
                    # the same name in several folders: the first one offered (data/football first)
                    path = (here.get(name.lower()) or [None])[0]
                entry[key] = str(path) if path else name
                if key == "file":
                    found_videos.append({"camera": str(entry.get("id")), "name": name, "found": path is not None})
        from_dict(document, base=folder)  # checked before anything is written
    except (ConfigError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        raise BundleError(
            tr(
                f"the match file of this bundle cannot be read: {error}",
                f"la fiche de match de ce fichier est illisible : {error}",
            )
        ) from None
    run = app.root / "runs" / match
    aside = app.root / "replaced" / f"{match}-{time.strftime('%Y%m%d-%H%M%S')}"
    if folder.exists():  # replace: what is here is put aside, whole
        try:
            previous = app.run_dir(app.config(match)).resolve()
        except Exception:  # a match file that cannot be read any more: its results are where they would be
            previous = run.resolve()
        aside.mkdir(parents=True)
        folder.replace(aside / "match")
        # results kept elsewhere (next to videos of another disk) stay there, untouched: the imported match
        # has its own in the data folder
        if kind != "setup" and previous == run.resolve() and run.exists():
            run.replace(aside / "run")
    folder.mkdir(parents=True)
    exchange.extract(bundle, "match", folder)
    with zipfile.ZipFile(bundle) as archive:
        dated = exchange.written(archive.getinfo("match/match.yaml"))
    (folder / "match.yaml").write_text(
        "# NitoMatch football match file (imported from another computer).\n"
        + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    exchange.keep_date(folder / "match.yaml", dated)  # written now, but no newer than it was: nothing to redo
    carried = None  # every camera's results came, or (a setup bundle) these cameras' movement only
    if kind != "setup":
        exchange.extract(bundle, "run", run)
    else:
        carried = set(_extract_movement(bundle, run, [str(c.get("id")) for c in document["cameras"]]))
    if kind != "setup" or carried:
        # the video each camera's results were made from: a copy of it on this computer is newer than they are,
        # and is still the same video (see app.same_video): nothing to analyse again
        from .app import VIDEO_MARK

        for video in info.get("videos", []):
            results = run / str(video.get("camera"))
            if carried is not None and str(video.get("camera")) not in carried:
                continue
            if video.get("role") == "file" and video.get("size_bytes") and results.is_dir():
                (results / VIDEO_MARK).write_text(
                    json.dumps({"name": video.get("name"), "size_bytes": video["size_bytes"]}), encoding="utf-8"
                )
    for key in [k for k in (*app._boxes, *app._people) if k[0] == match]:
        app._boxes.pop(key, None)
        app._people.pop(key, None)
    return {
        "id": match,
        "name": info.get("name") or match,
        "kind": kind,
        "videos": found_videos,
        "aside": aside.name if aside.exists() else None,
    }


def import_in_background(app, bundle: str, mode: str = "new", videos: dict | None = None, name: str | None = None):
    """A bundle already on this computer (in the data folder, or a folder given with NITOMATCH_VIDEOS), imported
    as a job: an analysis bundle weighs hundreds of megabytes, longer to unpack than a request may wait. For a
    server that keeps the bundles next to the videos (a bucket mounted as a folder): `videos` ({camera: path})
    names each camera's video, so that the folders are not searched (every video there may bear the same
    name), and `name` the match here (bundles from several computers may bear the same). Returns the job, of
    the match `name` or the bundle's."""
    from .app import Step, slug

    path = safe_bundle(app, bundle)
    info = exchange.read(path, SPORT)
    if mode not in ("new", "replace"):
        raise ValueError(f"unknown mode: {mode!r}")
    given = None
    if videos is not None:
        if not isinstance(videos, dict):
            raise ValueError("videos: {camera: path}")
        given = {str(camera): app.safe_video(str(video)) for camera, video in videos.items()}
    match = slug(name or str(info["id"]))
    if mode == "new" and (app.matches_dir / match).exists():
        raise FileExistsError(tr(f"the match {match!r} is already here", f"le match {match!r} existe déjà ici"))

    def run(job) -> None:
        import_match(app, path, mode, videos=given, job=job.id, name=match)

    label = tr("Import of the match", "Import du match")
    # no kind: not a step of the analysis, kept out of its time report
    return app.start(match, [Step(label, run)], "import", folder=app.root / "runs" / match)


def safe_bundle(app, path: str) -> Path:
    """A bundle the interface may name: a .zip in the data folder or a folder given with NITOMATCH_VIDEOS."""
    given = Path(path)
    full = (given if given.is_absolute() else app.root / path).resolve()
    allowed = [app.root.resolve(), *(Path(f).resolve() for f in app.video_folders)]
    if not any(base in full.parents for base in allowed) or not full.is_file() or full.suffix.lower() != ".zip":
        raise ValueError(tr(f"not a bundle NitoMatch may use: {path}", f"pas un fichier de match utilisable : {path}"))
    return full


def adopt_nitofoot(app, project: Path, match: str, link: bool = False, mode: str = "new") -> dict:
    """Brings in a match of a NitoFoot project folder (the project NitoMatch's football comes from:
    data/matches/<match>/match.yaml, runs/<match>/): its match file with the videos where they are, its
    calibrations and its results. The results are copied; with `link` they stay where they are and the match
    file points at them (nothing to copy, but the NitoFoot folder has to stay). `mode` as in import_match."""
    import shutil

    import yaml

    from .app import slug
    from .config import ConfigError, load

    project = Path(project).resolve()
    fiche = project / "data" / "matches" / match / "match.yaml"
    if not fiche.exists():
        found = ", ".join(sorted(p.parent.name for p in (project / "data" / "matches").glob("*/match.yaml"))) or "none"
        raise LookupError(
            tr(
                f"no match {match!r} in {project} (matches there: {found})",
                f"pas de match {match!r} dans {project} (matchs présents : {found})",
            )
        )
    try:
        config = load(fiche)
    except ConfigError as error:
        raise ValueError(tr(f"the match file cannot be read: {error}", f"fiche de match illisible : {error}")) from None
    results = Path(config.runs).resolve() if config.runs else project / "runs" / match
    name = slug(match)
    folder = app.matches_dir / name
    aside = app.root / "replaced" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    if folder.exists():
        if mode == "copy":
            base, n = name, 2
            while (app.matches_dir / name).exists():
                name, n = f"{base}-{n}", n + 1
            folder = app.matches_dir / name
        elif mode != "replace":
            raise FileExistsError(tr(f"the match {name!r} is already here", f"le match {name!r} existe déjà ici"))
    run = app.root / "runs" / name
    document = yaml.safe_load(fiche.read_text(encoding="utf-8"))
    document.setdefault("match", {}).pop("runs", None)
    if link:
        document["match"]["runs"] = str(results)
    videos = []
    for entry, camera in zip(document["cameras"], config.cameras):
        entry["file"] = str(Path(camera.file).resolve())
        if camera.source:
            entry["source"] = str(Path(camera.source).resolve())
        entry.pop("calibration", None)
        videos.append({"camera": camera.id, "name": Path(camera.file).name, "found": Path(camera.file).exists()})
    if folder.exists():  # replace: what is here is put aside, whole
        previous = app.run_dir(app.config(name)).resolve()
        aside.mkdir(parents=True)
        folder.replace(aside / "match")
        if previous == run.resolve() and run.exists():
            run.replace(aside / "run")
    (folder / "calib").mkdir(parents=True)
    for camera in config.cameras:
        calibration = Path(camera.calibration or fiche.parent / "calib" / f"{camera.id}.json")
        for path in sorted(calibration.parent.glob(f"{calibration.stem}.*")) if calibration.exists() else []:
            if path.is_file():
                shutil.copy2(path, folder / "calib" / f"{camera.id}{path.name[len(calibration.stem) :]}")
    (folder / "match.yaml").write_text(
        "# NitoMatch football match file (brought in from a NitoFoot project).\n"
        + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    exchange.keep_date(folder / "match.yaml", fiche.stat().st_mtime)  # no newer than it was: nothing to redo
    copied = 0
    if not link and results.exists():
        for path in sorted(results.rglob("*")):
            relative = path.relative_to(results)
            if not path.is_file() or ".part" in path.name or path.suffix.lower() in exchange.VIDEO_SUFFIXES:
                continue  # the videos made from the results (top view clips) are made again when asked
            target = run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    return {
        "id": name,
        "name": config.name,
        "videos": videos,
        "files": copied,
        "results": str(results if link else run),
        "aside": aside.name if aside.exists() else None,
    }


def _read(bundle: Path, name: str) -> str:
    with zipfile.ZipFile(bundle) as archive:
        return archive.read(name).decode("utf-8")


def relink_video(app, match: str, camera: str, video: str) -> str:
    """Points a camera at its video on this computer, nothing else: the match file's path changes, the
    results, the cut and the calibration stay. For a match brought from another computer."""
    import yaml

    full = app.safe_video(video)
    config = app.config(match)
    fiche = Path(config.path)
    data = yaml.safe_load(fiche.read_text(encoding="utf-8"))
    entry = next((c for c in data["cameras"] if str(c.get("id")) == camera), None)
    if entry is None:
        raise LookupError(f"no camera {camera!r}")
    entry["file"] = str(full)
    fiche.write_text(
        "# NitoMatch football match file (video located by the interface).\n"
        + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    app._lengths.pop(str(full), None)
    return camera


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
