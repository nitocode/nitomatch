"""Downloads the detection weights the engine uses on a graphics card, for the family NITOMATCH_DETECTOR picks: the
pose model (badminton, goalkeeper, shirt numbers), football's player and ball model, volleyball's two and
tennis's rackets. Used to build
the worker image (Dockerfile.worker), where the machine starts from nothing every time; elsewhere the weights come on
first use.

    python -m nitobad.detectors [model ...]

Fails when a file is missing or too small to be weights."""

from __future__ import annotations

import sys

from . import chosen, fetch


def wanted() -> list[str]:
    from nitomatch.sports.football.goalkeeper.detect import POSE_MODEL, RFDETR_POSE
    from nitomatch.sports.football.hardware import profiles
    from nitomatch.sports.football.numbers import pose_model
    from nitomatch.sports.tennis.racket import MODELS as RACKET
    from nitomatch.sports.volleyball.detect import models

    from ..config import settings

    goalkeeper = RFDETR_POSE if chosen() == "rfdetr" else POSE_MODEL["gpu"]
    named = [settings.pose_model, profiles()["gpu"].model, goalkeeper, pose_model(), *models(), RACKET[chosen()]]
    return list(dict.fromkeys(named))


def main(argv: list[str]) -> int:
    missing = []
    for model in argv or wanted():
        path = fetch(model)
        ok = path.is_file() and path.stat().st_size > 1_000_000
        print(f"{model}: {path}" if ok else f"{model}: missing ({path})", flush=True)
        missing += [] if ok else [model]
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
