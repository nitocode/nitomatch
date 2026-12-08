"""Match bundles: one file that carries a match from one computer to another.

A bundle is a .zip with `bundle.json` (what it is) and the files of the match, never the
videos of the match: they are several gigabytes and travel on their own (a USB drive, a
shared folder); the importing computer finds them by name, or is given them. Three kinds,
the same for every sport:

    setup      what is prepared before the analysis (videos chosen, court or pitch
               calibration, teams, players): prepare here, analyse on a faster computer
    results    what the analysis found, enough to look at it and export it
    analysis   everything the analysis wrote, to keep working on it (naming, corrections,
               computing again) without analysing again

Each sport says which files go in which kind (sports/<sport>/exchange.py); this module
only knows how to write and read a bundle safely.
"""

from __future__ import annotations

import json
import os
import time
import zipfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

FORMAT = "nitomatch.bundle"
VERSION = 1
KINDS = ("setup", "results", "analysis")
MANIFEST = "bundle.json"
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
# already compressed: stored as they are (compressing them again only takes time)
STORED = {".npz", ".npy", ".jpg", ".jpeg", ".png", ".webp", ".pkl", ".zip", ".pt"}
MAX_FILES = 20_000
MAX_BYTES = 20 * 1024**3  # what a bundle may unpack to: a real one is under a gigabyte


class BundleError(ValueError):
    """Not a bundle NitoMatch can read; the message says why."""


def manifest(sport: str, kind: str, ident: str, name: str, generator: str, **more) -> dict:
    """What `bundle.json` says: the sport, the kind, the match, when and by what it was made."""
    if kind not in KINDS:
        raise BundleError(f"unknown kind of bundle: {kind!r} (expected one of {', '.join(KINDS)})")
    return {
        "format": FORMAT,
        "version": VERSION,
        "sport": sport,
        "kind": kind,
        "id": ident,
        "name": name,
        "made": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "generator": {"name": "nitomatch", "version": generator},
        **more,
    }


def write(target: Path, info: dict, files: Iterable[tuple[str, Path]], videos: tuple[str, ...] = ()) -> Path:
    """Writes the bundle `target` from its manifest and (name in the bundle, file) pairs. Written under
    another name and renamed when complete: a bundle that exists is whole. A video is left out whatever
    asks for it, unless its name in the bundle is in `videos` (a video the analysis itself made)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            archive.writestr(MANIFEST, json.dumps(info, ensure_ascii=False, indent=1))
            for name, path in files:
                if path.suffix.lower() in VIDEO_SUFFIXES and name not in videos:
                    continue  # never the videos of a match
                how = zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                archive.write(path, name, compress_type=how)
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


def read(path: Path, sport: str | None = None) -> dict:
    """The manifest of a bundle, checked: a NitoMatch bundle, of a version this code reads, and of
    `sport` when one is given."""
    try:
        with zipfile.ZipFile(path) as archive:
            info = json.loads(archive.read(MANIFEST).decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError):
        raise BundleError("not a NitoMatch bundle (a .zip made by the export of a match is expected)") from None
    if not isinstance(info, dict) or info.get("format") != FORMAT:
        raise BundleError("not a NitoMatch bundle (a .zip made by the export of a match is expected)")
    if int(info.get("version") or 0) > VERSION:
        raise BundleError(
            f"this bundle was made by a newer NitoMatch (bundle version {info.get('version')}): "
            "update NitoMatch on this computer"
        )
    if info.get("kind") not in KINDS or not info.get("id"):
        raise BundleError("this bundle does not say what it holds")
    if sport is not None and info.get("sport") != sport:
        raise BundleError(
            f"this bundle is a {info.get('sport')} match, not a {sport} one: import it from "
            f"the {info.get('sport')} page"
        )
    return info


def members(path: Path, prefix: str) -> list[str]:
    """The files of a bundle under `prefix/`, as names relative to it."""
    with zipfile.ZipFile(path) as archive:
        return [
            name[len(prefix) + 1 :]
            for name in archive.namelist()
            if name.startswith(prefix + "/") and not name.endswith("/")
        ]


def extract(path: Path, prefix: str, dest: Path, videos: tuple[str, ...] = ()) -> int:
    """Unpacks the files under `prefix/` into `dest` and says how many. Nothing is written outside
    `dest` (a bundle comes from another computer: its names are not trusted), nor a video other than
    those named in `videos`, nor more than a bundle can reasonably hold."""
    dest = dest.resolve()
    done, size = 0, 0
    with zipfile.ZipFile(path) as archive:
        for item in archive.infolist():
            name = item.filename
            if item.is_dir() or not name.startswith(prefix + "/"):
                continue
            relative = PurePosixPath(name[len(prefix) + 1 :])
            if (
                not relative.parts
                or relative.is_absolute()
                or any(p in ("", ".", "..") or ":" in p or "\\" in p for p in relative.parts)
            ):
                raise BundleError(f"this bundle holds a file with an unsafe name: {name!r}")
            if relative.suffix.lower() in VIDEO_SUFFIXES and name not in videos:
                continue
            done, size = done + 1, size + item.file_size
            if done > MAX_FILES or size > MAX_BYTES:
                raise BundleError("this bundle holds more than a match can: not unpacked")
            target = (dest / Path(*relative.parts)).resolve()
            if dest not in target.parents:
                raise BundleError(f"this bundle holds a file with an unsafe name: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, open(target, "wb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
            keep_date(target, written(item))
    return done


def written(item: zipfile.ZipInfo) -> float | None:
    """When a file of a bundle was last written on the computer it comes from (to the two seconds a .zip keeps)."""
    try:
        return time.mktime((*item.date_time, 0, 0, -1))
    except (ValueError, OverflowError):
        return None


def keep_date(path: Path, when: float | None) -> None:
    """Gives a file the date it had where it comes from. The analysis reads these dates: a step is to do again
    when what it is made from is newer than its result, so files unpacked today must not all look new."""
    if when is not None:
        try:
            os.utime(path, (when, when))
        except OSError:
            pass
