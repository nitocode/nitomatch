"""The goalkeeper application: sessions, their analysis, their goal marked, their results corrected.

A *session* is one video of a goalkeeper (a training session, a match, a best-of) with what the owner says of it:
who keeps the goal and how tall they are, which goal it is. Each has its folder, `sessions/<id>/`:

    session.json     what the owner said: name, goalkeeper, goal, video, the goal marked on each view, where they
                     clicked the goalkeeper, what they corrected
    scan.json        the sequences and views of the video (scan.py)
    detections.npz   postures and ball on every frame (detect.py): the long step, done once
    tracks.npz       the goalkeeper and the ball on every frame, for the interface to draw
    match.json       the results (analyse.py): actions, statistics, advice

The analysis runs in the background as football's does (its `Job` and `Step`), one at a time on the computer
whatever the sport. Everything after the detection takes seconds (`recompute`): it is done again, while the
owner waits, each time they mark a goal, click the goalkeeper or correct an action.

The videos are football's own (its data folder and those given with NITOMATCH_VIDEOS): a match already analysed
there can be given to the goalkeeper analysis without a copy.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import uuid
from datetime import date
from pathlib import Path

import numpy as np

from nitobad.pace import StepPace

from ..app import App as FootballApp
from ..app import Job, Step, kill_tree, run_job, slug, then
from ..i18n import lang, tr
from . import analyse, camera
from .goal import GOALS, goal_of

API = "/api/goalkeeper"
WINDOW_S = 40.0  # the interface asks what to draw for at most this many seconds of video at once
SETTINGS = ("name", "date", "goalkeeper", "goal")
LENSES = tuple(camera.LENSES)


class App:
    def __init__(self, root: Path, videos: FootballApp):
        self.root = Path(root).resolve()
        self.videos = videos  # football's application: where the videos are, how they are received
        self.jobs: dict[str, Job] = {}
        self.pace = StepPace(self.root / "pace.json")
        self.busy = None  # the other sports share the graphics card: says whether one of them is analysing
        self.lock = threading.Lock()
        self.computing_lock = threading.Lock()  # one recompute at a time
        self._tracks = {}  # session -> (mtime, tracks.npz read)

    # ---- sessions ---------------------------------------------------------------------------------------------
    @property
    def sessions_dir(self) -> Path:
        return self.root / "sessions"

    def folder(self, session: str) -> Path:
        folder = self.sessions_dir / slug(session)
        if not session or slug(session) != session or not (folder / "session.json").is_file():
            raise LookupError(tr(f"no such session: {session}", f"séance introuvable : {session}"))
        return folder

    def settings(self, session: str) -> dict:
        return json.loads((self.folder(session) / "session.json").read_text(encoding="utf-8"))

    def write_settings(self, session: str, settings: dict):
        path = self.folder(session) / "session.json"
        part = path.with_name(path.name + ".part")
        part.write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
        part.replace(path)

    def video(self, session: str) -> Path:
        path = (self.settings(session).get("video") or {}).get("path") or ""
        try:
            return self.videos.safe_video(path)
        except ValueError:
            raise LookupError(
                tr(
                    f"the video of this session is not here any more: {path}",
                    f"la vidéo de cette séance n'est plus là : {path}",
                )
            ) from None

    def scan_of(self, session: str) -> dict | None:
        path = self.folder(session) / "scan.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def status(self, folder: Path) -> str:
        """Where a session is: "new", "scanned" (its views are known), "detected" or "analysed" (results)."""
        if (folder / "match.json").is_file() and (folder / "detections.npz").is_file():
            return "analysed"
        if (folder / "detections.npz").is_file():
            return "detected"
        return "scanned" if (folder / "scan.json").is_file() else "new"

    def running(self, session: str) -> Job | None:
        return next((j for j in self.jobs.values() if j.match == session and j.state in ("waiting", "running")), None)

    def summary(self, folder: Path) -> dict | None:
        """The few figures of a session shown in the list."""
        path = folder / "match.json"
        if not path.is_file():
            return None
        try:
            stats = json.loads(path.read_text(encoding="utf-8"))["players"][0]["stats"]
        except (ValueError, KeyError, IndexError):
            return None
        return {k: stats.get(k) for k in ("shots", "saves", "goals", "unknown", "save_rate")}

    def sessions(self) -> list[dict]:
        out = []
        for path in sorted(self.sessions_dir.glob("*/session.json")):
            try:
                settings = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            job = self.running(path.parent.name)
            out.append(
                {
                    "id": path.parent.name,
                    "name": settings.get("name") or path.parent.name,
                    "date": settings.get("date"),
                    "goalkeeper": (settings.get("goalkeeper") or {}).get("name"),
                    "goal": (settings.get("goal") or {}).get("format"),
                    "video": (settings.get("video") or {}).get("name"),
                    "status": self.status(path.parent),
                    "job": job.id if job else None,
                    "summary": self.summary(path.parent),
                }
            )
        return sorted(out, key=lambda s: (s["date"] or "", s["id"]), reverse=True)

    def info(self, session: str) -> dict:
        """A session as the interface shows it: what was said of it, where its analysis is, its views."""
        folder = self.folder(session)
        settings = self.settings(session)
        scan = self.scan_of(session)
        saved = settings.get("views") or {}
        job = self.running(session)
        views = []
        for view in (scan or {}).get("views", []):
            fit = (saved.get(str(view["id"])) or {}).get("fit")
            views.append(
                {
                    "id": view["id"],
                    "seconds": view["seconds"],
                    "sequences": len(view["sequences"]),
                    "at_s": view["at_s"],
                    "marked": bool(fit),
                    "rms_px": (fit or {}).get("rms_px"),
                    "camera": (fit or {}).get("camera"),
                }
            )
        video = settings.get("video") or {}
        return {
            "id": session,
            **{key: settings.get(key) for key in SETTINGS},
            "video": {"name": video.get("name"), "path": video.get("path"), "url": f"{API}/sessions/{session}/video"},
            "status": self.status(folder),
            "job": job.to_json() if job else None,
            "fps": (scan or {}).get("fps"),
            "size": [scan["width"], scan["height"]] if scan else None,
            "duration_s": (scan or {}).get("duration_s"),
            "sequences": [
                {k: s.get(k) for k in ("id", "start_s", "end_s", "view", "skip")}
                for s in (scan or {}).get("sequences", [])
            ],
            "views": sorted(views, key=lambda v: -v["seconds"]),
            "pins": settings.get("pins") or [],
            "corrections": settings.get("corrections") or [],
        }

    @staticmethod
    def _said(data: dict, before: dict | None = None) -> dict:
        """What a form says of a session, checked: name, date, goalkeeper {name, height_m}, goal {format...}."""
        out = dict(before or {})
        if "name" in data:
            name = str(data.get("name") or "").strip()
            if not name:
                raise ValueError(tr("give the session a name", "donne un nom à la séance"))
            out["name"] = name[:80]
        if "date" in data:
            try:
                out["date"] = date.fromisoformat(str(data["date"])).isoformat() if data["date"] else None
            except ValueError:
                raise ValueError(tr("the date is not a date", "la date n'est pas une date")) from None
        if "goalkeeper" in data:
            keeper = data.get("goalkeeper") or {}
            height = keeper.get("height_m")
            if height not in (None, ""):
                height = analyse.height_of(height) if isinstance(height, int | float | str) else None
            out["goalkeeper"] = {"name": str(keeper.get("name") or "").strip()[:60] or None, "height_m": height or None}
        if "goal" in data:
            goal = data.get("goal") or {}
            goal_of(goal)  # refuses a size that is not a goal's
            kind = str(goal.get("format") or "eleven")
            out["goal"] = (
                {"format": kind}
                if kind in GOALS
                else {"format": "custom", "width_m": float(goal["width_m"]), "height_m": float(goal["height_m"])}
            )
        return out

    def create(self, data: dict) -> str:
        """A new session from {name, video (path), date, goalkeeper, goal}: its id."""
        video = self.videos.safe_video(str(data.get("video") or ""))
        said = self._said({"date": None, "goalkeeper": {}, "goal": {}, **data, "name": data.get("name") or video.stem})
        base = slug(said["name"]) or "session"
        with self.lock:
            name, number = base, 1
            while (self.sessions_dir / name).exists():
                number += 1
                name = f"{base}-{number}"
            folder = self.sessions_dir / name
            folder.mkdir(parents=True)
            given = Path(str(data["video"]))
            settings = {
                **said,
                "date": said.get("date") or date.today().isoformat(),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "video": {
                    "path": str(data["video"]) if not given.is_absolute() else video.as_posix(),
                    "name": video.name,
                },
                "views": {},
                "pins": [],
                "corrections": [],
            }
            (folder / "session.json").write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
        return name

    def update(self, session: str, data: dict) -> dict:
        """Changes what was said of a session ({name, date, goalkeeper, goal}); the results follow."""
        settings = self.settings(session)
        before = {key: settings.get(key) for key in ("goalkeeper", "goal")}
        settings = self._said({k: v for k, v in data.items() if k in SETTINGS}, settings)
        if settings.get("goal") != before["goal"]:
            settings["views"] = {}  # marked on another goal: to mark again
        self.write_settings(session, settings)
        if any(settings.get(key) != before[key] for key in before):
            self.recompute(session)
        return self.info(session)

    def delete(self, session: str):
        folder = self.folder(session)
        if self.running(session):
            raise RuntimeError(tr("stop its analysis first", "arrête d'abord son analyse"))
        shutil.rmtree(folder)
        self._tracks.pop(session, None)

    # ---- analysis ---------------------------------------------------------------------------------------------
    def cli(self, *args) -> list[str]:
        return [sys.executable, "-u", "-m", "nitomatch.sports.football.goalkeeper", *map(str, args)]

    def steps(self, session: str, redo: bool = False) -> list[Step]:
        folder, video = self.folder(session), self.video(session)
        frames, seconds = self.videos.length(video)
        steps = []
        if redo or not (folder / "scan.json").is_file():
            steps.append(
                then(
                    Step(
                        tr("Finding the sequences of the video", "Repérage des séquences de la vidéo"),
                        self.cli("scan", video, "-o", folder),
                        "scan",
                        video_s=seconds,
                    ),
                    lambda: self.write_pictures(session),
                )
            )
        if redo or not (folder / "detections.npz").is_file():
            steps.append(
                Step(
                    tr("Reading the goalkeeper and the ball", "Lecture du gardien et du ballon"),
                    self.cli("detect", video, "-o", folder),
                    "detect",
                    video_s=seconds,
                    total_frames=frames,
                )
            )
        steps.append(
            Step(
                tr("Actions, statistics and advice", "Actions, statistiques et conseils"),
                lambda job: self.recompute(session, job.say),
                "results",
            )
        )
        return steps

    def analyse(self, session: str, redo: bool = False) -> Job:
        """Starts (or takes up) the analysis of a session, in the background."""
        steps = self.steps(session, redo)
        folder = self.folder(session)
        with self.lock:
            if any(j.state in ("waiting", "running") for j in self.jobs.values()):
                raise RuntimeError(
                    tr(
                        "an analysis is already running: wait for it to end, or stop it",
                        "une analyse tourne déjà : attends qu'elle finisse ou arrête-la",
                    )
                )
            if self.busy is not None and self.busy():
                raise RuntimeError(
                    tr(
                        "an analysis of another sport is running: wait for it to end, or stop it",
                        "une analyse d'un autre sport tourne : attends qu'elle finisse ou arrête-la",
                    )
                )
            job = Job(uuid.uuid4().hex[:8], session, "goalkeeper", steps, folder, lang=lang(), pace=self.pace)
            self.jobs[job.id] = job
        threading.Thread(target=run_job, args=(job,), daemon=True).start()
        return job

    def computing(self) -> bool:
        return any(j.state in ("waiting", "running") for j in list(self.jobs.values()))

    def job(self, job_id: str) -> Job:
        found = self.jobs.get(job_id)
        if not found:
            raise LookupError("no such job")
        return found

    def cancel(self, job_id: str) -> Job:
        job = self.job(job_id)
        if job.state in ("waiting", "running"):
            job.cancelled = True
            if job.process is not None:
                kill_tree(job.process)
        return job

    def state(self) -> dict:
        state = self.videos.state()
        return {**state, "jobs": [j.to_json() for j in self.jobs.values() if j.state in ("waiting", "running")]}

    def recompute(self, session: str, say=None) -> dict | None:
        """The results again, from what was detected and what the owner says now. None before the detection."""
        folder = self.folder(session)
        if not (folder / "detections.npz").is_file() or not (folder / "scan.json").is_file():
            return None
        with self.computing_lock:
            document = analyse.results(folder, self.settings(session), say or (lambda line: None))
            analyse.write(document, folder / "match.json")
        return document

    def results(self, session: str) -> dict:
        folder = self.folder(session)
        path = folder / "match.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        document = self.recompute(session)
        if document is None:
            raise LookupError(tr("this session is not analysed yet", "cette séance n'est pas encore analysée"))
        return document

    def file(self, session: str, name: str) -> Path:
        path = self.folder(session) / name
        if name not in ("match.json",) or not path.is_file():
            raise LookupError(tr("no such file", "fichier introuvable"))
        return path

    # ---- what the owner corrects ------------------------------------------------------------------------------
    def save_review(self, session: str, data: dict) -> dict:
        """Saves the owner's corrections and the places they clicked the goalkeeper ({corrections: [...],
        pins: [{frame, x, y}]}: each list replaces the one saved, when given), and gives the results again."""
        settings = self.settings(session)
        if "corrections" in data:
            kept = []
            for item in data.get("corrections") or []:
                if not isinstance(item, dict) or not isinstance(item.get("t"), int | float):
                    continue
                if isinstance(item.get("set"), dict):
                    kept.append({"t": round(float(item["t"]), 3), "set": item["set"]})
                elif isinstance(item.get("add"), dict):
                    kept.append(
                        {
                            "t": round(float(item["t"]), 3),
                            "sequence": self._sequence_at(session, item["t"]),
                            "add": item["add"],
                        }
                    )
            settings["corrections"] = kept
        if "pins" in data:
            pins = []
            for pin in data.get("pins") or []:
                try:
                    pins.append(
                        {"frame": int(pin["frame"]), "x": round(float(pin["x"]), 1), "y": round(float(pin["y"]), 1)}
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            settings["pins"] = pins
        self.write_settings(session, settings)
        return {"session": self.info(session), "results": self.recompute(session)}

    def _sequence_at(self, session: str, at: float) -> int | None:
        for item in (self.scan_of(session) or {}).get("sequences", []):
            if item["start_s"] <= at < item["end_s"]:
                return item["id"]
        return None

    # ---- the goal, marked on a view ---------------------------------------------------------------------------
    def _view(self, session: str, view: int) -> dict:
        found = next((v for v in (self.scan_of(session) or {}).get("views", []) if v["id"] == view), None)
        if found is None:
            raise LookupError(tr(f"no such view: {view}", f"vue introuvable : {view}"))
        return found

    def write_pictures(self, session: str):
        """The picture of every view, made in one reading of the video (in frame order): done once after the
        scan, so that the list of the views shows at once."""
        import cv2

        folder = self.folder(session)
        (folder / "views").mkdir(exist_ok=True)
        capture = cv2.VideoCapture(str(self.video(session)))
        try:
            for view in sorted((self.scan_of(session) or {}).get("views", []), key=lambda v: v["frame"]):
                capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(view["frame"])))
                ok, image = capture.read()
                if ok:
                    cv2.imwrite(str(folder / "views" / f"{view['id']}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        finally:
            capture.release()

    def picture(self, session: str, view: int) -> bytes:
        """The picture of a view the goal is marked on (JPEG), kept once made."""
        import cv2

        from . import scan

        found = self._view(session, view)
        path = self.folder(session) / "views" / f"{view}.jpg"
        if not path.is_file():
            image = scan.frame_at(self.video(session), found["frame"])
            if image is None:
                raise LookupError(tr("this picture cannot be read", "image illisible"))
            path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return path.read_bytes()

    def frame(self, session: str, at_s: float) -> bytes:
        """One picture of the video at a given time (JPEG)."""
        import cv2

        from . import scan

        fps = (self.scan_of(session) or {}).get("fps") or 25.0
        image = scan.frame_at(self.video(session), int(round(max(0.0, at_s) * fps)))
        if image is None:
            raise LookupError(tr("this picture cannot be read", "image illisible"))
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

    def _fitted(self, session: str, clicks: dict) -> dict:
        scan = self.scan_of(session)
        goal = goal_of(self.settings(session).get("goal"))
        fitted = camera.from_clicks(goal, clicks, scan["width"], scan["height"])
        return {"fit": camera.to_json(fitted, goal), "outline": camera.outline(fitted.model, goal)}

    def view_state(self, session: str, view: int) -> dict:
        """What the marking screen needs for a view: its picture, what can be clicked, what was."""
        found = self._view(session, view)
        settings = self.settings(session)
        goal = goal_of(settings.get("goal"))
        saved = (settings.get("views") or {}).get(str(view)) or {}
        fit, outline = saved.get("fit"), None
        if fit:
            from ..lens import CameraModel

            outline = camera.outline(CameraModel.from_dict(fit["model"]), goal)
        scan = self.scan_of(session)
        return {
            "id": view,
            "picture": f"{API}/sessions/{session}/views/{view}/picture",
            "size": [scan["width"], scan["height"]],
            "at_s": found["at_s"],
            "seconds": found["seconds"],
            "goal": goal.to_json(),
            "marks": list(goal.marks()),
            "lines": list(goal.lines()),
            "lenses": list(LENSES),
            "clicks": saved.get("clicks") or {"lens": camera.DEFAULT_LENS, "side": "behind", "marks": {}, "lines": {}},
            "fit": fit,
            "outline": outline,
        }

    def preview_view(self, session: str, view: int, clicks: dict) -> dict:
        """The camera the clicks give, not saved: {fit, outline, error}, `error` saying why when they cannot
        place one yet (fit and outline are then None)."""
        self._view(session, view)
        try:
            return {**self._fitted(session, clicks), "error": None}
        except ValueError as error:
            return {"fit": None, "outline": None, "error": str(error)}

    def save_view(self, session: str, view: int, clicks: dict) -> dict:
        """Saves the goal marked on a view; the results follow."""
        self._view(session, view)
        fitted = self._fitted(session, clicks)
        settings = self.settings(session)
        settings.setdefault("views", {})[str(view)] = {"clicks": clicks, "fit": fitted["fit"]}
        self.write_settings(session, settings)
        self.recompute(session)
        return self.view_state(session, view)

    def clear_view(self, session: str, view: int) -> dict:
        settings = self.settings(session)
        if (settings.get("views") or {}).pop(str(view), None) is not None:
            self.write_settings(session, settings)
            self.recompute(session)
        return self.view_state(session, view)

    # ---- what the interface draws over the video --------------------------------------------------------------
    def _tracks_of(self, session: str) -> dict | None:
        """tracks.npz of a session, read once while it does not change; None before the analysis."""
        path = self.folder(session) / "tracks.npz"
        if not path.is_file():
            return None
        stamp = path.stat().st_mtime
        cached = self._tracks.get(session)
        if not cached or cached[0] != stamp:
            with np.load(path) as data:
                cached = (stamp, {k: data[k] for k in data.files})
            self._tracks[session] = cached
        return cached[1]

    def replay(self, session: str, t0: float, t1: float) -> dict:
        """A moment of the video in 3D (replay.py), within one sequence: the one at the middle of t0..t1. Its
        view must have its goal marked."""
        from . import keeper, replay
        from .measure import View

        scan = self.scan_of(session)
        data = self._tracks_of(session)
        if not scan or data is None:
            raise LookupError(tr("this session is not analysed yet", "cette séance n'est pas encore analysée"))
        fps = scan.get("fps") or 25.0
        t0, t1 = float(t0), float(t1)
        if not (t1 > t0):
            raise ValueError(tr("the moment ends before it starts", "le moment finit avant de commencer"))
        middle = (t0 + t1) / 2 * fps
        sequence = next((s for s in scan["sequences"] if s["start"] <= middle < s["end"]), None)
        if sequence is None:
            raise LookupError(tr("nothing was analysed at that moment", "rien n'a été analysé à ce moment"))
        saved = (self.settings(session).get("views") or {}).get(str(sequence["view"])) or {}
        view = View.load(saved.get("fit"))
        if view is None:
            raise ValueError(
                tr(
                    "mark the goal of this view first: the 3D replay places everything in front of it",
                    "marque d'abord le but de cette vue : le replay 3D place tout devant lui",
                )
            )
        t0 = max(t0, sequence["start"] / fps)
        t1 = min(t1, sequence["end"] / fps, t0 + replay.MAX_SPAN_S)
        keep = (data["frame"] >= t0 * fps) & (data["frame"] < t1 * fps) & (data["sequence"] == sequence["id"])
        if keep.sum() < 2:
            raise LookupError(tr("the goalkeeper was not followed then", "le gardien n'a pas été suivi à ce moment"))
        rows = {k: data[k][keep] for k in ("frame", "box", "points", "state", "ball")}
        height = (self.settings(session).get("goalkeeper") or {}).get("height_m") or keeper.HEIGHT_M
        events = self.results(session).get("events", [])
        return replay.scene(view, rows, fps, t0, t1, events, float(height))

    def tracks(self, session: str, start: float, end: float) -> dict:
        """The goalkeeper and the ball between two times of the video (at most WINDOW_S): per frame analysed,
        the goalkeeper's box and points, whether they are down, the ball."""
        data = self._tracks_of(session)
        if data is None:
            return {"fps": None, "frames": []}
        fps = (self.scan_of(session) or {}).get("fps") or 25.0
        end = min(end, start + WINDOW_S)
        keep = (data["frame"] >= start * fps) & (data["frame"] < end * fps)

        def numbers(values, digits=0):
            rounded = np.round(values.astype(float), digits)
            return [None if not np.isfinite(row).all() else [float(v) for v in row] for row in rounded]

        points = data["points"][keep]
        return {
            "fps": fps,
            "start": start,
            "end": end,
            "frames": data["frame"][keep].tolist(),
            "boxes": numbers(data["box"][keep]),
            "points": [
                [None if not np.isfinite(p).all() else [float(round(p[0])), float(round(p[1]))] for p in body]
                for body in points
            ],
            "down": (data["state"][keep] < 0).tolist(),
            "ball": numbers(data["ball"][keep], 1),
        }
