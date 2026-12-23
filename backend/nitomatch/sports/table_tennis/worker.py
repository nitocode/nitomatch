"""A table tennis match analysed for a server that hands out work (nitobad.worker).

The job is `{"id", "sport": "table_tennis", "settings", "video": {"url", "name", "size"}}`, where `settings` are those of
the app (analyse.TableTennisSettings: the table's corners, the players' names and hands, the format, the score
at the start, the part of the video, the drawings), plus the match's `name`.

The worker downloads the video, runs the analysis as the app does and sends back:

    output.mp4     the part analysed, with the drawings
    match.json     the results (docs/match-format.md)
    analysis.zip   the match's bundle (bundle.py): what corrects it elsewhere, without a graphics card
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

BUNDLE = "analysis.zip"
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}


class JobError(ValueError):
    """The job cannot be analysed as it is; another attempt would fail the same way."""


def analyse(
    job: dict, folder: Path, fetch: Callable, progress: Callable[[str, float], None]
) -> tuple[list[tuple[str, Path, str]], dict]:
    """The whole job: (the files to send, as (name, path, type), and the match's results, match.json)."""
    from . import bundle
    from .analyse import TableTennisSettings, probe, run

    settings = job.get("settings") if isinstance(job.get("settings"), dict) else {}
    try:
        TableTennisSettings.from_dict(settings)
    except (TypeError, ValueError) as error:  # no corners, a format that does not exist
        raise JobError(str(error)) from None
    video = job.get("video")
    if not isinstance(video, dict) or not video.get("url"):
        raise JobError("a table tennis job comes with its video (video.url)")
    # the name comes from the server: only its suffix is used
    suffix = Path(str(video.get("name") or "")).suffix.lower()
    source = folder / f"video{suffix if suffix in VIDEO_SUFFIXES else '.mp4'}"
    out = folder / "out"
    out.mkdir(parents=True, exist_ok=True)
    progress("download", 0.0)
    fetch(video["url"], source, video.get("size"))
    progress("download", 1.0)
    match = run(source, out, settings, progress)
    kept = {key: value for key, value in settings.items() if key in TableTennisSettings.__dataclass_fields__}
    name = str(settings.get("name") or "")
    bundle.export(out, kept, probe(source), source.name, str(job.get("id") or "match"), folder / BUNDLE, name)
    return [
        ("output.mp4", out / "output.mp4", "video/mp4"),
        ("match.json", out / "match.json", "application/json"),
        (BUNDLE, folder / BUNDLE, "application/zip"),
    ], match


def summary(match: dict) -> dict:
    """The few figures a server shows next to a match; the rest is in match.json."""
    stats, hands = match.get("stats") or {}, match.get("hands") or {}
    names = match.get("names") or ["", ""]
    whole = stats.get("match") or {}
    return {
        "players": [
            {
                "name": names[side],
                "hand": (hands.get("AB"[side]) or {}).get("hand"),
                "points_won": (stats.get(str(side)) or {}).get("points_won"),
                "serve_won": ((stats.get(str(side)) or {}).get("serve_won") or {}).get("value"),
                "receive_won": ((stats.get(str(side)) or {}).get("receive_won") or {}).get("value"),
            }
            for side in (0, 1)
        ],
        "points": whole.get("points"),
        "longest_rally": whole.get("rally_max"),
        "score": (match.get("score") or {}).get("text"),
    }
