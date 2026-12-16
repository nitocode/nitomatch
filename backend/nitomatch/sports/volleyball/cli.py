"""The volleyball analysis from the command line: the steps the application runs in the background (app.py), one
command each, usable by hand too.

    python -m nitomatch.sports.volleyball detect <video> <folder>
        reads the video once: the players and the ball on every frame read, in <folder>/detections.npz
    python -m nitomatch.sports.volleyball numbers <video> <folder>
        reads the players' shirt numbers (after `detect`, which reads them too), in <folder>/numbers.npz
    python -m nitomatch.sports.volleyball numbers-train [--thousands 600]
        teaches the reader of shirt numbers on drawn volleyball shirts (a few minutes on a graphics card)
    python -m nitomatch.sports.volleyball build <folder>
        the results (<folder>/match.json) from what was detected, the court marked (<folder>/views/) and what
        the owner said (<folder>/info.json, review.json)
    python -m nitomatch.sports.volleyball render <folder> <options.json> <out.mp4> [--video <video>]
        a video of the match with the score, the court plan, the players, the ball... drawn over it

The long ones print their progress, a line now and then ("  frame 1234 (41.1 s)"), which the application reads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .i18n import tr


def say(line) -> None:
    print(line, flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nitomatch.sports.volleyball", description="The steps of the volleyball analysis."
    )
    steps = parser.add_subparsers(dest="step", required=True)
    detect = steps.add_parser("detect", help="read a video: the players and the ball on every frame read")
    detect.add_argument("video", type=Path)
    detect.add_argument("folder", type=Path, help="the match folder (detections.npz is written there)")
    shirts = steps.add_parser("numbers", help="read the players' shirt numbers (after detect)")
    shirts.add_argument("video", type=Path)
    shirts.add_argument("folder", type=Path)
    lab = steps.add_parser("bokc", help="bokc's ball model and his tracker's colours (a match analysed with his work)")
    lab.add_argument("video", type=Path)
    lab.add_argument("folder", type=Path)
    teach = steps.add_parser("numbers-train", help="teach the reader of shirt numbers, on drawn shirts")
    teach.add_argument("--thousands", type=int, default=600, help="how many thousand shirts to draw")
    teach.add_argument("--workers", type=int, default=6, help="processes that draw them")
    build = steps.add_parser("build", help="the results (match.json) from what was detected")
    build.add_argument("folder", type=Path)
    render = steps.add_parser("render", help="a video of the match with the analysis drawn over it")
    render.add_argument("folder", type=Path)
    render.add_argument("options", type=Path, help="a JSON file: what the video shows (see RenderOptions)")
    render.add_argument("out", type=Path, help="the video to write (.mp4)")
    render.add_argument("--video", type=Path, help="the video of the match (default: the one info.json names)")
    args = parser.parse_args(argv)

    from . import analyse  # the engine: imported late, `--help` answers without it

    try:
        if args.step == "detect":
            if not args.video.is_file():
                raise LookupError(tr("not_a_video", path=args.video))
            args.folder.mkdir(parents=True, exist_ok=True)
            analyse.detect(args.video, args.folder, say)
        elif args.step == "numbers":
            if not args.video.is_file():
                raise LookupError(tr("not_a_video", path=args.video))
            if not analyse.read_numbers(args.video, args.folder, say):
                say(tr("no_numbers"))
        elif args.step == "bokc":
            if not args.video.is_file():
                raise LookupError(tr("not_a_video", path=args.video))
            if not analyse.read_bokc(args.video, args.folder, say):
                say("bokc: nothing to read")
        elif args.step == "numbers-train":
            from ..football.numbers_train import train
            from .numbers import reader_path

            train(reader_path(), args.thousands, args.workers, log=say, kit="volleyball")
        elif args.step == "build":
            if analyse.build(args.folder, say) is None:
                say(tr("court_not_marked"))
        else:
            video = args.video
            if video is None:
                info = json.loads((args.folder / "info.json").read_text(encoding="utf-8"))
                video = Path(str(info.get("video") or ""))
            if not video.is_file():
                raise LookupError(tr("video_gone", path=video))
            options = json.loads(args.options.read_text(encoding="utf-8"))
            args.out.parent.mkdir(parents=True, exist_ok=True)
            analyse.render(args.folder, video, options, args.out, say)
    except (LookupError, ValueError, RuntimeError, OSError) as error:
        print(f"!! {error}", file=sys.stderr, flush=True)
        return 1
    return 0
