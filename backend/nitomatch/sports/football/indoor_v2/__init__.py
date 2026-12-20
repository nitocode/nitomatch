"""Opt-in indoor five-a-side analysis for two fixed, calibrated cameras."""

import hashlib
import json
import os
from pathlib import Path
from .policy import validate, revise
from .pipeline import analyse
from .actions import process
from .strikes import improve
from .stereo import confirm
from .refine import CHECKSUM

RESULT = "indoor-v2.json"
VERSION = "2.1"  # 2.1: shots read from the strike (strikes.py)
HASHES = {"best.pth": CHECKSUM, "five.pt": "b6ccacbaa6ef08069f535aeb5818ec8e74d69159dc79230dae8f4b42b547f563"}


def weights():
    directory = os.getenv("NITOMATCH_INDOOR_WEIGHTS")
    if not directory:
        raise RuntimeError("Set NITOMATCH_INDOOR_WEIGHTS on the worker")
    folder = Path(directory).resolve()
    for name, expected in HASHES.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Incorrect indoor weight file {name}")
    return folder / "best.pth"


def start(app, match, minimap=False, video_lang=None):
    from ..app import Step

    cfg = validate(app, match)
    model = weights()
    steps = app.plan(match, {"detect"}, minimap, video_lang)
    first, second = [s for s in steps if s.kind == "detect"]
    first.run[3:4] = [__name__ + ".detect", str(model)]
    first.run.extend(["--second-view", second.run[5], second.run[second.run.index("-o") + 1]])
    steps.remove(second)
    for step in steps:
        if step.kind == "identify":
            step.run[3] = __name__ + ".identity"
    steps.insert(
        next(i for i, s in enumerate(steps) if s.kind == "fuse"),
        Step("Indoor stereo", lambda job: confirm(app, match, job), "stereo"),
    )

    def finish(job):
        doc = revise(app, match, analyse(app, match, job))
        rows = improve(app, doc, process(app, doc))
        if job.cancelled:
            return
        path = app.run_dir(cfg) / RESULT
        temp = path.with_suffix(".part")
        temp.write_text(
            json.dumps(
                dict(engine="indoor-v2", version=VERSION, start=doc["start"], end=doc["end"], window_s=2, items=rows),
                allow_nan=False,
            ),
            encoding="utf8",
        )
        temp.replace(path)

    steps.append(Step("Indoor V2", finish, "contacts"))
    return app.start(match, steps, "analyse")
