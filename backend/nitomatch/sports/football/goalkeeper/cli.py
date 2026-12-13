"""Command line of the goalkeeper analysis: goalkeeper <step> ...

`goalkeeper` stands for `python -m nitomatch.sports.football.goalkeeper`, run from the backend folder with its
virtual environment. The web app runs the same steps; this is for a step alone, or a machine without a browser.

    goalkeeper scan video.mp4 -o <run>                 the sequences and views of the video (scan.json)
    goalkeeper detect video.mp4 -o <run>               postures and ball on every frame (detections.npz): slow
    goalkeeper results <run> [--session session.json]  the actions, statistics and advice (match.json): seconds
    goalkeeper analyse video.mp4 -o <run> [--format futsal] [--height 1.85]   the three in a row
    goalkeeper fit <run> --view 1 --clicks clicks.json --format futsal        a goal marked by hand, checked
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def say(text: str) -> None:
    print(text, flush=True)


def cmd_scan(a):
    from . import scan

    found = scan.scan(Path(a.video))
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scan.json").write_text(json.dumps(found, indent=1), encoding="utf-8")
    kept = [s for s in found["sequences"] if not s["skip"]]
    say(f"  {len(kept)} sequences, {len(found['views'])} views, {found['duration_s']:.0f} s of video")


def cmd_detect(a):
    from . import detect

    out = Path(a.output)
    found = json.loads((out / "scan.json").read_text(encoding="utf-8"))
    detect.detect(Path(a.video), out / "detections.npz", found["sequences"], a.profile, say)


def _session(path: str | None, a=None) -> dict:
    if path:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    session = {}
    if a is not None and getattr(a, "format", None):
        session["goal"] = {"format": a.format}
    if a is not None and getattr(a, "height", None):
        session["goalkeeper"] = {"height_m": a.height}
    return session


def cmd_results(a):
    from . import analyse

    folder = Path(a.folder)
    document = analyse.results(folder, _session(a.session, a), say)
    analyse.write(document, folder / "match.json")


def cmd_analyse(a):
    cmd_scan(a)
    cmd_detect(a)
    a.folder, a.session = a.output, None
    cmd_results(a)


def cmd_fit(a):
    from . import camera
    from .goal import goal_of

    folder = Path(a.folder)
    found = json.loads((folder / "scan.json").read_text(encoding="utf-8"))
    goal = goal_of({"format": a.format})
    clicks = json.loads(Path(a.clicks).read_text(encoding="utf-8"))
    fitted = camera.from_clicks(goal, clicks, found["width"], found["height"])
    say(json.dumps(camera.to_json(fitted, goal), indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="goalkeeper", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    from .goal import GOALS

    def video(p):
        p.add_argument("video")
        p.add_argument("-o", "--output", required=True, help="the run folder")

    p = sub.add_parser("scan", help="the sequences and views of a video")
    video(p)
    p.set_defaults(func=cmd_scan)
    p = sub.add_parser("detect", help="postures and ball on every frame")
    video(p)
    p.add_argument("--profile", default="auto")
    p.set_defaults(func=cmd_detect)
    p = sub.add_parser("results", help="actions, statistics and advice")
    p.add_argument("folder", help="the run folder")
    p.add_argument("--session")
    p.add_argument("--format", choices=sorted(GOALS))
    p.add_argument("--height", type=float)
    p.set_defaults(func=cmd_results)
    p = sub.add_parser("analyse", help="scan, detect and results in a row")
    video(p)
    p.add_argument("--profile", default="auto")
    p.add_argument("--format", choices=sorted(GOALS))
    p.add_argument("--height", type=float)
    p.set_defaults(func=cmd_analyse)
    p = sub.add_parser("fit", help="fit the camera of a view on a goal marked by hand")
    p.add_argument("folder", help="the run folder")
    p.add_argument("--clicks", required=True)
    p.add_argument("--format", choices=sorted(GOALS), default="eleven")
    p.set_defaults(func=cmd_fit)
    a = ap.parse_args(argv)
    try:
        a.func(a)
    except (ValueError, FileNotFoundError) as error:
        print(f"goalkeeper: {error}", file=sys.stderr)
        return 1
    return 0
