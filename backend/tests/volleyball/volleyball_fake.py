"""What the volleyball application is tested with: a tiny video, an engine that answers as analyse.py does as far
as the application can tell (no detector, no geometry), and commands that stand for the long steps."""

import json
import sys
import time
from pathlib import Path

import numpy as np

SIZE = (320, 180)
FPS = 30
FRAMES = 150
VIEWS = [
    {"id": 0, "at_s": 0.0, "seconds": 4.0, "share": 0.8},
    {"id": 1, "at_s": 4.2, "seconds": 1.0, "share": 0.2},
]
FLOOR = ("corner_a_left", "corner_a_right", "corner_b_left", "corner_b_right")
JPEG = b"\xff\xd8\xff\xe0 a picture \xff\xd9"

# the long steps, as commands: what `python -m nitomatch.sports.volleyball <step>` would leave behind
STEPS = """
import pathlib, sys, time
step, args = sys.argv[1], sys.argv[2:]
if step == "detect":
    part = pathlib.Path(args[1], "detections.npz.part")
    part.write_bytes(b"seen")
    print("  frame 75 (2.5 s)", flush=True)
    if "slow" in pathlib.Path(args[0]).stem:
        time.sleep(60)
    part.replace(part.with_name("detections.npz"))
elif step == "render":
    print("  frame 150 (5.0 s)", flush=True)
    if "broken" in pathlib.Path(args[1]).read_text():
        sys.exit(3)
    pathlib.Path(args[2]).write_bytes(b"a video")
"""


def write_video(path: Path, frames: int = FRAMES) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for _ in range(frames):
        writer.write(np.full((SIZE[1], SIZE[0], 3), (60, 130, 200), np.uint8))
    writer.release()
    return path


def clicks(points: int = 4) -> dict:
    """The corners of the court clicked, and one line."""
    places = [[40, 150], [280, 150], [90, 60], [230, 60]]
    return {
        "points": {name: places[k] for k, name in enumerate(FLOOR[:points])},
        "lines": {"net_tape": [[60, 100], [260, 100]]},
    }


class Engine:
    """Stands for analyse.py: the same functions, the same files written, simple answers."""

    def __init__(self):
        self.calls: list[str] = []

    def detect(self, video, folder, say=print):
        self.calls.append("detect")
        say("  frame 75 (2.5 s)")
        (Path(folder) / "detections.npz").write_bytes(b"seen")

    def facts(self, folder):
        if not (Path(folder) / "detections.npz").is_file():
            return None
        return {"fps": float(FPS), "size": list(SIZE), "duration_s": 5.0, "views": [dict(v) for v in VIEWS]}

    def picture(self, folder, video, view, enhanced=False):
        self.calls.append(f"picture {view} {'enhanced' if enhanced else 'plain'}")
        return JPEG + (b"+" if enhanced else b"")

    def marks(self, court):
        height = {"men": 2.43, "women": 2.24, "mixed": 2.35}.get(court["net"], court["net"])
        beach = court["kind"] == "beach"
        size = {"length": 16.0 if beach else 18.0, "width": 8.0 if beach else 9.0}
        return {
            "court": {**size, "net_height": height, "attack_line": None if beach else 3.0},
            "marks": [{"name": name, "x": 0.0, "y": 0.0, "z": 0.0} for name in FLOOR],
            "lines": [{"name": "net_tape", "a": [0.0, 9.0, height], "b": [9.0, 9.0, height]}],
        }

    def fit(self, court, clicks, size):
        self.calls.append("fit")
        points = clicks.get("points") or {}
        if len(points) < 4:
            raise ValueError("click at least 4 marks on the floor")
        if court["kind"] == "beach" and "net_tape" in (clicks.get("lines") or {}):
            raise ValueError("these clicks are not a beach court's")
        return {
            "fit": {
                "rms_px": 2.5,
                "quality": "good",
                "points": [{"name": name, "error_px": 2.5, "error_m": 0.03} for name in points],
                "lines": [{"name": name, "rms_px": 1.0} for name in clicks.get("lines") or {}],
                "camera": {"position": [4.5, -8.0, 5.0], "fov_deg": 70.0},
            },
            "outline": [{"name": "sideline_left", "px": [[40, 150], [90, 60]]}],
        }

    def _document(self, folder: Path) -> dict | None:
        marked = sorted((folder / "views").glob("*.json"))
        if not marked:
            (folder / "match.json").unlink(missing_ok=True)
            return None
        info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
        review = folder / "review.json"
        corrections = json.loads(review.read_text(encoding="utf-8"))["corrections"] if review.is_file() else []
        rallies = [
            {"type": "rally", "id": 1, "t": 1.0, "end_t": 7.5, "duration_s": 6.5, "winner": "A", "ignored": False},
            {"type": "rally", "id": 2, "t": 10.0, "end_t": 13.0, "duration_s": 3.0, "winner": "B", "ignored": False},
            {"type": "rally", "id": 3, "t": 20.0, "end_t": 24.0, "duration_s": 4.0, "winner": "A", "ignored": False},
        ]
        for correction in corrections:
            for rally in rallies:
                if "t" in correction and "set" in correction and abs(rally["t"] - correction["t"]) < 0.5:
                    rally.update(correction["set"])
        counted = [r for r in rallies if not r["ignored"]]
        points = {team: sum(r["winner"] == team for r in counted) for team in "AB"}
        document = {
            "format": "nitomatch.match",
            "version": "0.10",
            "sport": "volleyball",
            "match": {
                "name": info["name"],
                "level": info.get("level"),
                "court": info["court"],
                "views": [{"id": int(p.stem), "marked": True} for p in marked],
                "score": {"points": points, "sets": [points], "sets_won": {"A": 0, "B": 0}},
            },
            "teams": [{"id": team, **info["teams"][team]} for team in "AB"],
            "players": [{"id": "A1", "team": "A", **(info["players"].get("A1") or {"name": None, "number": None})}],
            "events": rallies,
            "advice": [],
            "highlights": [],
        }
        (folder / "match.json").write_text(json.dumps(document), encoding="utf-8")
        return document

    def build(self, folder, say=print):
        self.calls.append("build")
        say("building")
        return self._document(Path(folder))

    def rescore(self, folder):
        self.calls.append("rescore")
        return self._document(Path(folder))

    def lineup_at(self, folder, t):
        self.calls.append(f"lineup {t:g}")
        if not (Path(folder) / "match.json").is_file():
            return None
        saved = Path(folder) / "lineup.json"
        named = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else None
        first = "A3" if named else "A1"  # as if the line-up had been followed
        frame = min(FRAMES - 1, round(t * FPS))
        return {
            "t": frame / FPS,
            "frame": frame,
            "view": 0,
            "people": [{"box": [10.0, 20.0, 30.0, 80.0], "id": first}, {"box": [100.0, 20.0, 120.0, 80.0], "id": None}],
        }

    def tracks(self, folder, start, end):
        self.calls.append(f"tracks {start:g} {end:g}")
        frames = [f for f in range(FRAMES) if start * FPS <= f < end * FPS]
        return {
            "fps": float(FPS),
            "start": start,
            "end": end,
            "frames": frames,
            "t": [f / FPS for f in frames],
            "players": [[{"id": "A1", "team": "A", "box": [10, 20, 30, 80], "court": [4.5, 3.0]}] for _ in frames],
            "ball": [[160.0, 40.0] for _ in frames],
            "ball_court": [None for _ in frames],
        }

    def scene(self, folder, rally):
        if rally not in (1, 2, 3):
            raise LookupError(f"no such rally: {rally}")
        return {
            "rally": {"id": rally},
            "fps": 15.0,
            "t": [1.0],
            "players": [],
            "ball": [[4.5, 9.0, 2.5]],
            "touches": [],
        }

    def preview(self, folder, video, options, t):
        self.calls.append(f"preview {t} {options['score_pos']} {options['plan_pos']} {options['scale']}")
        return JPEG

    def render(self, folder, video, options, out, say=print):
        self.calls.append("render")
        say("  frame 150 (5.0 s)")
        Path(out).write_bytes(b"a video")


def project(root: Path, monkeypatch, videos=()):
    """A data folder with one small video in the library, the application on it, and the fake engine in the
    place of analyse.py: (app, engine)."""
    from nitomatch.sports.volleyball import app as app_module
    from nitomatch.sports.volleyball import library

    engine = Engine()
    monkeypatch.setattr(app_module, "analyse", engine)
    monkeypatch.setattr(library, "gpu", lambda: None)  # no PyTorch looked for
    write_video(root / "volleyball" / "videos" / "a.avi")
    app = app_module.App(root / "volleyball", videos)
    app.cli = lambda *args: [sys.executable, "-u", "-c", STEPS, *map(str, args)]
    return app, engine


def wait(job, seconds: float = 30.0):
    """Waits for a job to end, and gives it back."""
    until = time.time() + seconds
    while job.state in ("waiting", "running") and time.time() < until:
        time.sleep(0.02)
    return job
