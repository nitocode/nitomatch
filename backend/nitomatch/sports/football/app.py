"""The football application behind the web interface: matches, their videos, the analysis taken up where it
stopped, the players to name, the questions the analysis asks, the results. No HTTP here (see api.py): every
method takes and returns plain data, so that it can be tested without a server.

Everything lives under one folder, `root` (data/football in NitoMatch):

    matches/<match>/match.yaml   the match file, and calib/<camera>.json next to it
    runs/<match>/                what the analysis writes (one folder per camera, then the fused results)
    videos/                      videos sent from the browser
    clips/<match>/               videos cut in the interface

Videos of another disk are used where they are (folders given to the server): never copied.
"""

import functools
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .i18n import lang, set_lang, tr
from .review import COMPOSITION_FILE as COMPOSITION  # the teams, players and colours given, in the run folder

BACKEND = Path(__file__).resolve().parents[3]  # the folder that holds the `nitomatch` package
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
VIDEO_FOLDERS = ("videos", "clips")
NEXT_TO_VIDEOS = Path("nitomatch") / "football"  # results and cuts of a video of another disk go next to it, there
UPLOAD_MARGIN = 1_000_000_000  # bytes kept free on the data disk when a video is sent (the analysis needs room)
TIMINGS = "timings.jsonl"  # in the run folder: one line per job (analysis, recompute, video), with its step times
PEOPLE_WINDOW_S = 30.0  # the "on the video" screen asks the boxes of at most this many seconds at once
CROPS_KEPT = 600  # pictures of players kept in memory (about 10 KB each): the cards of a few matches
# a movement measured on another machine (`take_motion`): a 3x3 map per frame, some 20 MB for 90 minutes at 25 frames
# a second, more for a long match filmed at 60
MOTION_MAX_BYTES = 200 * 1024 * 1024
VIDEO_MARK = "video.json"  # in a camera's results brought from another computer: the video they were made from
DOUBT_CLIP_S = 4.0  # a question shows the video this long before and after the moment of doubt
API = "/api/football"  # where api.py serves this application: the addresses it gives (videos, pictures) start there


# ---- jobs: an analysis runs step after step, in the background; it can be stopped at any time -----------------


@dataclass
class Step:
    label: str
    run: object  # a command (list of arguments) or a Python function taking the job
    kind: str = ""  # sync, detect, teams, identify, fuse, stats, minimap (for the time report)
    camera: str | None = None
    video_s: float | None = None  # seconds of video the step goes through: gives "seconds per minute of video"
    state: str = "waiting"  # waiting, running, done, failed, cancelled
    progress: float | None = None
    total_frames: int | None = None
    started: float | None = None
    finished: float | None = None

    @property
    def duration_s(self) -> float | None:
        return None if self.started is None else round((self.finished or time.time()) - self.started, 1)

    def to_json(self) -> dict:
        return {
            "label": self.label,
            "kind": self.kind,
            "camera": self.camera,
            "state": self.state,
            "progress": self.progress,
            "duration_s": self.duration_s,
            "video_s": self.video_s,
        }


@dataclass
class Job:
    id: str
    match: str
    kind: str
    steps: list[Step]
    folder: Path | None = None  # the run folder: the time report goes there, unfinished files are removed there
    state: str = "waiting"  # waiting, running, done, failed, cancelled
    log: list[str] = field(default_factory=list)
    error: str | None = None
    result: str | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None
    cancelled: bool = False
    lang: str = "en"  # the language of the request that started it: its log is written in it
    process: object = field(default=None, repr=False)  # the command running now
    on_done: object = field(default=None, repr=False)  # called when every step went well
    also_clean: list = field(default_factory=list)  # other folders where a stopped step may leave *.part files
    pace: object = field(default=None, repr=False)  # nitobad.pace.StepPace: the job then says the time it still takes

    def say(self, line: str):
        self.log.append(line.rstrip())
        del self.log[:-400]

    @property
    def duration_s(self) -> float:
        return round((self.finished or time.time()) - self.started, 1)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "match": self.match,
            "kind": self.kind,
            "state": self.state,
            "error": self.error,
            "result": self.result,
            "log": self.log[-60:],
            "started": self.started,
            "finished": self.finished,
            "duration_s": self.duration_s,
            "steps": [s.to_json() for s in self.steps],
            **(
                {"left": self.pace.left(self.steps) if self.state in ("waiting", "running") else None}
                if self.pace
                else {}
            ),
        }

    def report(self, state: str) -> dict:
        """What goes in timings.jsonl."""
        return {
            "id": self.id,
            "kind": self.kind,
            "state": state,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.started)),
            "duration_s": self.duration_s,
            "machine": machine(),
            "steps": [{k: v for k, v in s.to_json().items() if k != "progress"} for s in self.steps],
        }


class Cancelled(Exception):
    pass


def parallel_jobs() -> int:
    """How many jobs of different matches run together (NITOMATCH_PARALLEL_JOBS): 1 by default, the graphics
    card's share on a computer; a server whose jobs run on its processors (corrections, imports, clips) takes
    more. A match has one job at a time whatever it says."""
    try:
        return max(1, int(os.environ.get("NITOMATCH_PARALLEL_JOBS", "1")))
    except ValueError:
        return 1


FRAME = re.compile(r"frame (\d+) \(|frame=\s*(\d+)")  # our steps' progress lines, and ffmpeg's


def run_job(job: Job):
    set_lang(job.lang)  # this thread's own: the steps and the log speak the language of who asked
    job.state, final = "running", "done"
    try:
        for step in job.steps:
            if job.cancelled:
                raise Cancelled()
            step.state, step.started = "running", time.time()
            job.say(f"== {step.label}")
            try:
                step.run(job) if callable(step.run) else run_command(job, step)
            except Exception:
                step.state, step.finished = "cancelled" if job.cancelled else "failed", time.time()
                raise
            step.state, step.progress, step.finished = "done", 1.0, time.time()
            if job.pace:
                job.pace.learn(step)
    except Exception as error:  # the job reports it; the server keeps going
        if job.cancelled:
            final = "cancelled"
            job.say(tr("!! stopped", "!! arrêtée"))
        else:
            final, job.error = "failed", str(error)
            job.say(f"!! {error}")
        remove_unfinished(job)
    job.finished, job.process = time.time(), None
    if final == "done" and job.on_done:
        try:
            job.on_done()
        except Exception as error:
            job.say(tr(f"(after the run: {error})", f"(fin de calcul : {error})"))
    write_report(job, final)
    job.state = final  # last: whoever sees the job finished finds its report written


def run_command(job: Job, step: Step, command: list | None = None):
    """Runs the command of a step (`command`: of a step that does something more after it, see `then`)."""
    # the engine is found whatever folder the server was started from
    env = {
        **os.environ,
        "NITOMATCH_LANG": job.lang,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(BACKEND), os.environ.get("PYTHONPATH")])),
    }
    process = subprocess.Popen(
        command or step.run,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
        env=env,
    )
    job.process = process
    if job.cancelled:  # stopped while it was starting
        kill_tree(process)
    for line in process.stdout:
        job.say(line)
        found = FRAME.search(line)
        if found and step.total_frames:
            step.progress = min(1.0, int(found.group(1) or found.group(2)) / step.total_frames)
    code = process.wait()
    job.process = None
    if job.cancelled:
        raise Cancelled()
    if code != 0:
        raise RuntimeError(f"{step.label}: failed (see the log)")


def then(step: Step, after) -> Step:
    """The same step, a command, followed by `after()` once it went well (a check of what it found)."""
    command = step.run

    def run(job: Job):
        run_command(job, step, command)
        after()

    step.run = run
    return step


def kill_tree(process):
    """Stops a command and what it started (the ffmpeg writing a video, for instance)."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def remove_unfinished(job: Job):
    """Files a stopped step was still writing (*.part, see detect, track and video): a stopped analysis leaves
    the previous results as they were."""
    folders = [f for f in [job.folder, *job.also_clean] if f is not None and Path(f).exists()]
    for path in (p for f in folders for p in Path(f).rglob("*.part*")):
        if not (path.name.endswith(".part") or ".part." in path.name) or path.stat().st_mtime < job.started - 1:
            continue
        for _ in range(20):  # Windows: the file stays locked a moment after its writer is stopped
            try:
                path.unlink()
                break
            except PermissionError:
                time.sleep(0.1)
            except FileNotFoundError:
                break


@functools.cache
def machine() -> dict:
    """The computer the times were measured on."""
    try:
        from .hardware import pick_profile, system_info

        info = system_info()
        return {"gpu": info["gpu"], "profile": pick_profile(info["cuda"], info["vram_gb"]).name}
    except Exception:  # the report is written anyway
        return {}


def write_report(job: Job, state: str):
    if job.folder is None or not any(s.kind and s.started for s in job.steps):
        return
    try:
        job.folder.mkdir(parents=True, exist_ok=True)
        with (job.folder / TIMINGS).open("a", encoding="utf-8") as f:
            f.write(json.dumps(job.report(state), ensure_ascii=False) + "\n")
    except OSError as error:
        job.say(tr(f"(time report not written: {error})", f"(rapport des temps non écrit : {error})"))


def camera_drift(folder: Path) -> dict | None:
    """What step `drift` found for a camera (drift.json in its folder): whether it moved since its calibration, by
    how many pixels at most, how many times it turned for good and how many times it only shook. None when not
    measured."""
    try:
        found = json.loads((folder / "drift.json").read_text(encoding="utf-8")).get("summary") or {}
        return {
            "moved": bool(found.get("moved")),
            "max_px": found.get("max_px"),
            "max_deg": found.get("max_deg"),
            "turns": len(found.get("turns") or []),
            "shakes": len(found.get("shakes") or []),
            "follows": bool(found.get("follows")),
        }  # a camera that follows play: where it looks on every frame
    except (OSError, ValueError, AttributeError):
        return None


def read_timings(folder: Path) -> list[dict]:
    path = folder / TIMINGS
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def rates(records: list[dict]) -> dict[str, dict]:
    """Seconds of computing per minute of video, for each kind of step: the latest measure made on at least a minute
    of video (a short clip mostly measures the start-up), else the latest one."""
    found = {}
    for record in records:  # oldest first: later measures win
        for s in record.get("steps", []):
            if s.get("state") != "done" or not s.get("kind") or not s.get("video_s") or s.get("duration_s") is None:
                continue
            long = s["video_s"] >= 60
            if s["kind"] not in found or long or not found[s["kind"]]["long"]:
                found[s["kind"]] = {
                    "s_per_min": round(60 * s["duration_s"] / s["video_s"], 1),
                    "long": long,
                    "measured": record.get("started"),
                    "machine": record.get("machine", {}),
                }
    return found


def actions_check(run: Path) -> dict | None:
    """The `check` block of the actions computed for a match (events.json); None when there are none."""
    try:
        return json.loads((run / "events.json").read_text(encoding="utf-8")).get("check") or {}
    except (OSError, ValueError):
        return None


def same_video(folder: Path, video: Path) -> bool:
    """Is `video` the one a camera's results were made from on another computer? `folder` (the camera's results)
    then holds its mark, written by the import: the same video when it has the same weight, to the byte."""
    try:
        known = json.loads((folder / VIDEO_MARK).read_text(encoding="utf-8"))
        return bool(known.get("size_bytes")) and video.stat().st_size == known["size_bytes"]
    except (OSError, ValueError, AttributeError):
        return False


def put_aside(folder: Path, why: str) -> Path | None:
    """Moves the files of a camera's results folder into a dated sub-folder (nothing deleted)."""
    old = [p for p in folder.iterdir() if p.is_file()] if folder.exists() else []
    if not old:
        return None
    aside = folder / time.strftime(f"{why}-%Y%m%d-%H%M%S")
    aside.mkdir()
    for p in old:
        p.replace(aside / p.name)
    return aside


# ---- the application ------------------------------------------------------------------------------------------


def slug(text: str) -> str:
    import unicodedata

    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "match"


class App:
    def __init__(self, root: Path, video_folders=(), videos_read_only: bool = False):
        self.root = Path(root).resolve()
        self.video_folders = [Path(f).resolve() for f in video_folders if Path(f).is_dir()]  # NITOMATCH_VIDEOS
        # those folders cannot be written (NITOMATCH_VIDEOS_READONLY: another server's storage, mounted read-only):
        # the results and cuts of their videos stay in the data folder instead of going next to them
        self.videos_read_only = videos_read_only
        self.jobs: dict[str, Job] = {}
        # the other sports share the graphics card: a function that says whether one of them is analysing now
        self.busy = None
        self.lock = threading.Lock()
        # what the owner says of the players (names.yaml, cards.json) is read, changed and written back: one
        # at a time (a page saves each first name as it is typed, two requests can come together)
        self.saying = threading.Lock()
        self._boxes = {}  # (match, camera) -> (mtime, boxes per track)
        # the pictures of players already cut (crop): the naming page shows the same ones again and again, and each
        # one opens the video and reads a frame. The last CROPS_KEPT, in memory.
        self._crops = OrderedDict()  # (match, camera, track, frame, height, video, mtime of the tracks) -> JPEG
        self._crops_lock = threading.Lock()
        self._people = {}  # (match, camera) -> (mtime, every box in time order, pieces of teams.csv)
        self._lengths = {}  # video -> (mtime, frames, seconds)
        self._drifts = {}  # drift.json -> (mtime, what `camera_drift` says of it)
        self._motions = {}  # drift.json of a camera that follows play -> (mtime, its drift.Drift)
        self._fits = {}  # (match, camera) -> (the clicks it was made from, the fit): see calibration_preview

    # export templates: the owner's own report models (sections, format, charts), the same for every match ------
    @property
    def templates_path(self) -> Path:
        return self.root / "export-templates.json"

    def templates(self) -> list[dict]:
        path = self.templates_path
        try:
            found = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        except json.JSONDecodeError:
            found = []
        return found if isinstance(found, list) else []

    def save_template(self, data: dict) -> list[dict]:
        """Adds or replaces (same name) a report template: {name, sections, format, metrics, who}."""
        name = str(data.get("name") or "").strip()
        if not 1 <= len(name) <= 60:
            raise ValueError(
                tr("give the template a name (60 characters at most)", "donne un nom au modèle (60 caractères au plus)")
            )
        words = lambda key: [str(v)[:40] for v in (data.get(key) or [])][:40]  # noqa: E731
        template = {
            "name": name,
            "sections": words("sections"),
            "metrics": words("metrics"),
            "format": str(data.get("format") or "html")[:10],
            "who": str(data.get("who") or "all")[:20],
        }
        if not template["sections"]:
            raise ValueError(tr("choose at least one part of the report", "choisis au moins une partie du rapport"))
        return self._write_templates([t for t in self.templates() if t.get("name") != name] + [template])

    def delete_template(self, name: str) -> list[dict]:
        return self._write_templates([t for t in self.templates() if t.get("name") != name])

    def _write_templates(self, found: list[dict]) -> list[dict]:
        self.templates_path.parent.mkdir(parents=True, exist_ok=True)
        self.templates_path.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        return found

    # matches -------------------------------------------------------------------------------------------------
    @property
    def matches_dir(self) -> Path:
        return self.root / "matches"

    def config(self, match: str):
        from .config import load

        path = self.matches_dir / match / "match.yaml"
        if not path.exists() or "/" in match or "\\" in match or match.startswith("."):
            raise LookupError(f"no match {match!r}")
        return load(path)

    def run_dir(self, config) -> Path:
        from .review import run_dir_of

        return run_dir_of(config, self.root)

    def calibration_path(self, config, camera) -> Path:
        return Path(camera.calibration or Path(config.path).parent / "calib" / f"{camera.id}.json")

    # a camera that follows play (it turns and zooms from one place): said in the match file, or seen by `drift` --
    def drift_of(self, folder: Path) -> dict | None:
        """What step `drift` found for a camera (`camera_drift`), read once per file written: the file of a camera
        that follows play holds a line per frame."""
        path = Path(folder) / "drift.json"
        try:
            stamp = path.stat().st_mtime
        except OSError:
            self._drifts.pop(str(path), None)
            return None
        cached = self._drifts.get(str(path))
        if not cached or cached[0] != stamp:
            cached = (stamp, camera_drift(Path(folder)))
            self._drifts[str(path)] = cached
        return cached[1]

    def camera_follows(self, config, camera) -> bool:
        """Does this camera follow play? What the owner said of it (the match file), else what `drift` saw."""
        if camera.follows is not None:
            return camera.follows
        return bool((self.drift_of(self.run_dir(config) / camera.id) or {}).get("follows"))

    def motion_of(self, config, camera):
        """How a camera that follows play moved, frame by frame (drift.Drift); None when not measured yet."""
        from .track import camera_motion

        path = self.run_dir(config) / camera.id / "drift.json"
        try:
            stamp = path.stat().st_mtime
        except OSError:
            return None
        cached = self._motions.get(str(path))
        if not cached or cached[0] != stamp:
            cached = (stamp, camera_motion(path.parent))
            self._motions = {str(path): cached}  # one at a time: a match is thousands of 3x3 maps
        return cached[1]

    def calibrates_itself(self, config, camera) -> bool:
        """A camera said to follow play and not calibrated yet: the analysis finds its marks on the video itself
        (autocalib.py), once its movement is measured, instead of stopping for them to be clicked."""
        return camera.follows is True and not self.calibrated(config, camera)

    def calibrated(self, config, camera) -> bool:
        """Is this camera calibrated? A camera that follows play needs its own kind of calibration, made from
        marks clicked on several frames: one made on a single frame, as for a fixed camera, does not count."""
        from .pitch import Calibration

        path = self.calibration_path(config, camera)
        if not path.exists():
            return False
        if not self.camera_follows(config, camera):
            return True
        try:
            return Calibration.load(path).reference is not None
        except (ValueError, KeyError, OSError):
            return False

    def matches(self) -> list[dict]:
        out = []
        for path in sorted(self.matches_dir.glob("*/match.yaml")):
            try:
                out.append(self.match_info(path.parent.name))
            except Exception as error:  # a broken match file: shown, not hidden
                out.append({"id": path.parent.name, "name": path.parent.name, "error": str(error)})
        return out

    def match_info(self, match: str) -> dict:
        config = self.config(match)
        run = self.run_dir(config)
        from .review import fused_players

        cameras = []
        for c in config.cameras:
            folder = run / c.id
            cameras.append(
                {
                    "id": c.id,
                    "file": str(c.file),
                    "video_found": Path(c.file).exists(),
                    "offset_s": c.offset_s,
                    "calibrated": self.calibrated(config, c),
                    # ...or will be by the analysis itself: a camera said to follow play, its marks found on the video
                    "calibrates_itself": self.calibrates_itself(config, c),
                    "follows": self.camera_follows(config, c),
                    "drift": self.drift_of(folder),
                    "detected": (folder / "tracks.csv").exists(),
                    "teams": (folder / "teams.csv").exists(),
                    "identified": (folder / "players.json").exists(),
                    "video_url": f"{API}/matches/{match}/video/{c.id}",
                    # cutting: the original video, what is kept of it, its length
                    "source": str(c.source) if c.source else None,
                    "cut": list(c.cut) if c.cut else None,
                    "source_url": f"{API}/matches/{match}/source/{c.id}",
                    "source_s": self.length(c.source or c.file)[1],
                    "colours": c.colours,
                }
            )
        players = fused_players(run)
        from . import cards
        from .naming import TAG
        from .review import pending

        # the names as the owner sees them: the ones he saved count, computed or not
        shown = cards.names_of(players, cards.read(run))
        named = [n for n in (shown.get(p["id"]) or p.get("name") for p in players) if n and not n.startswith(TAG)]
        jobs = [j for j in self.jobs.values() if j.match == match]
        job = max(jobs, key=lambda j: j.started) if jobs else None
        from .formats import MAX_PLAYERS, MIN_PLAYERS
        from .formats import of as game_of

        game = game_of(config)
        return {
            "id": match,
            "name": config.name,
            "date": config.date,
            "cameras": cameras,
            # the game: players of a team on the pitch (`players_per_side`: None when the match file does not
            # say, `players` is then the five-a-side default), the kind of pitch that follows, and the referee
            # (`referee`: None when not said, `has_referee` is then whether a colour is given for one)
            "game": {
                "players_per_side": config.players_per_side,
                "players": game.players,
                "min": MIN_PLAYERS,
                "max": MAX_PLAYERS,
                "pitch": game.pitch.name,
                "referee": config.referee,
                "has_referee": config.has_referee,
                "referee_colour": config.referee_colour,
            },
            "teams": [
                {
                    "id": t.id,
                    "name": t.name,
                    "colour": t.colour,
                    "goalkeeper": t.goalkeeper,
                    "goalkeeper_colour": t.goalkeeper_colour,
                    "size": t.size,
                    "players": config.team_size(t.id),
                    "squad": game.squad(config, t.id),
                }
                for t in config.teams
            ],
            "roster": [
                {"name": p.name, "team": p.team, "number": p.number, "goalkeeper": p.goalkeeper, "note": p.note}
                for p in config.players
            ],
            "fused": (run / "positions.csv").exists(),
            "results": (run / "match.json").exists(),
            "players": len(players),
            "named": len(named),
            # names, answers or the composition saved since the results were computed: to compute again
            "pending": pending(run),
            "warnings": self.placement_warnings(config),
            "known": {
                "score": config.known.score,
                "goals": [
                    {"t": g.t, "team": g.team, "scorer": g.scorer, "assist": g.assist} for g in config.known.goals
                ],
                "start": config.known.start,
                "end": config.known.end,
            },
            "job": job.to_json() if job else None,
        }

    def create_match(self, data: dict) -> str:
        import yaml

        name = (data.get("name") or "").strip() or time.strftime("match-%Y-%m-%d")
        base = slug(name)
        match, n = base, 2
        while (self.matches_dir / match).exists():
            match, n = f"{base}-{n}", n + 1
        videos = [self.safe_video(v) for v in data.get("videos", [])]
        if not videos:
            raise ValueError(tr("choose at least one video", "choisis au moins une vidéo"))
        teams = []
        for k, t in enumerate(data.get("teams") or [{}, {}]):
            team = {
                "id": "AB"[k],
                "name": t.get("name") or (tr("Team A", "Équipe A"), tr("Team B", "Équipe B"))[k],
                "goalkeeper": t.get("goalkeeper") or "rotating",
            }
            if t.get("colour"):
                team["colour"] = t["colour"]
            if t.get("goalkeeper_colour"):
                team["goalkeeper_colour"] = t["goalkeeper_colour"]
            teams.append(team)
        document = {
            "match": {"name": name, "date": data.get("date") or time.strftime("%Y-%m-%d")},
            "cameras": [
                {"id": f"cam{k + 1}", "file": str(v), "offset_s": 0.0 if k == 0 else None} for k, v in enumerate(videos)
            ],
            "teams": teams,
        }
        if data.get("game") is not None:
            self.say_game(document["match"], data["game"])
        players = [
            {"name": p["name"].strip(), "team": p["team"]}
            for p in data.get("players", [])
            if p.get("name", "").strip() and p.get("team") in ("A", "B")
        ]
        if players:
            document["players"] = players
        pitch = {k: float(v) for k, v in (data.get("pitch") or {}).items() if v}
        if pitch:
            document["pitch"] = pitch
        # videos of another disk (NITOMATCH_VIDEOS): the results go next to them, not on the data disk
        if self.root not in videos[0].parents and not self.videos_read_only:
            document["match"]["runs"] = str(videos[0].parent / NEXT_TO_VIDEOS / match)
        score = (data.get("known") or {}).get("score") or {}
        if any(score.get(t) not in (None, "") for t in ("A", "B")):  # the final score, if the owner knows it
            document["known"] = {"score": {t: int(score.get(t) or 0) for t in ("A", "B")}}
        from .config import ConfigError, from_dict

        try:
            from_dict(document)  # checked before writing anything
        except ConfigError as error:
            raise ValueError(str(error)) from None
        folder = self.matches_dir / match
        folder.mkdir(parents=True)
        (folder / "match.yaml").write_text(
            "# Match file written by NitoMatch (football).\n"
            + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return match

    def delete_match(self, match: str):
        """Removes a match: its file, its calibrations, its cut videos and what the analysis wrote. The videos it
        was made from stay where they are. Refused while something is being computed for it."""
        config = self.config(match)
        with self.lock:
            if any(j.match == match and j.state in ("waiting", "running") for j in self.jobs.values()):
                raise RuntimeError(
                    tr(
                        "this match is being analysed: stop the analysis first",
                        "ce match est en cours d'analyse : arrête d'abord l'analyse",
                    )
                )
        run = self.run_dir(config).resolve()
        # the results folder is removed only where NitoMatch itself put it (never a folder given by hand in `runs`)
        ours = self.root / "runs" in run.parents or run.parts[-3:] == (*NEXT_TO_VIDEOS.parts, match)
        for folder in (run if ours else None, self.root / "clips" / match, self.matches_dir / match):
            if folder is not None and folder.exists():
                shutil.rmtree(folder, ignore_errors=True)
        for key in [k for k in (*self._boxes, *self._people) if k[0] == match]:
            self._boxes.pop(key, None)
            self._people.pop(key, None)
        with self._crops_lock:
            for key in [k for k in self._crops if k[0] == match]:
                del self._crops[key]

    # videos ----------------------------------------------------------------------------------------------------
    def videos(self) -> list[dict]:
        out = []
        for folder in VIDEO_FOLDERS:
            for path in sorted((self.root / folder).glob("*")):
                if path.suffix.lower() in VIDEO_SUFFIXES:
                    out.append(
                        {
                            "path": str(path.relative_to(self.root)).replace("\\", "/"),
                            "name": path.name,
                            "folder": folder,
                            "size_mb": round(path.stat().st_size / 1e6, 1),
                        }
                    )
        # folders given with NITOMATCH_VIDEOS (another disk...): used where they are, never copied; sub-folders too
        for extra in self.video_folders:
            for path in sorted(extra.rglob("*")):
                if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
                    out.append(
                        {
                            "path": path.as_posix(),
                            "name": path.name,
                            "folder": str(path.parent.relative_to(extra.parent)).replace("\\", "/"),
                            "size_mb": round(path.stat().st_size / 1e6, 1),
                        }
                    )
        return out

    def safe_video(self, path: str) -> Path:
        """A video the interface may use: in the data folder, or in a folder given with NITOMATCH_VIDEOS.
        Anything else is refused (the interface can be reached from the Wi-Fi)."""
        given = Path(path)
        full = (given if given.is_absolute() else self.root / path).resolve()
        allowed = [self.root] + self.video_folders
        if (
            not any(base in full.parents for base in allowed)
            or not full.is_file()
            or full.suffix.lower() not in VIDEO_SUFFIXES
        ):
            raise ValueError(
                tr(f"not a video NitoMatch may use: {path}", f"pas une vidéo utilisable par NitoMatch : {path}")
            )
        return full

    # analysis --------------------------------------------------------------------------------------------------
    def cli(self, *args) -> list[str]:
        # -u: lines arrive as they are printed (progress bars, log), not in blocks at the end
        return [sys.executable, "-u", "-m", "nitomatch.sports.football.cli", *map(str, args)]

    def length(self, video) -> tuple[int | None, float | None]:
        """Frames and seconds of a video (read once)."""
        import cv2

        path = Path(video)
        if not path.exists():
            return None, None
        stamp = path.stat().st_mtime
        cached = self._lengths.get(str(path))
        if not cached or cached[0] != stamp:
            capture = cv2.VideoCapture(str(path))
            frames, fps = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            cached = (stamp, int(frames) or None, round(frames / fps, 1) if frames > 0 and fps > 0 else None)
            self._lengths[str(path)] = cached
        return cached[1], cached[2]

    def match_seconds(self, config) -> float | None:
        found = [s for s in (self.length(c.file)[1] for c in config.cameras) if s]
        return max(found) if found else None

    def stages(self, match: str, redo=frozenset(), minimap: bool = False, video_lang: str | None = None) -> list[dict]:
        """Every step of the analysis, in order, with its state, so that an analysis can be taken up where it
        stopped: "done" (its result is there, newer than what it comes from), "todo" (no result yet), "stale" (what
        it comes from changed, or a step before it is going to run), "redo" (asked for). `redo`: step keys
        ("detect:cam2") or kinds ("detect": every camera). `video_lang`: the language of the texts drawn on the
        top view videos, the job's (who asked) when None."""
        config = self.config(match)
        run = self.run_dir(config)
        fiche = Path(config.path)
        calib = self.calibration_path(config, config.cameras[0])
        seconds = self.match_seconds(config)
        items = []  # (key, label, kind, camera, result file or None, inputs, after keys, step)
        synced = all(c.offset_s is not None for c in config.cameras)
        items.append(
            (
                "sync",
                "Sync the cameras",
                "sync",
                None,
                None if not synced else True,
                [],
                [],
                lambda: Step("Sync the cameras", lambda job: self.sync_clock(match, job), kind="sync"),
            )
        )
        for c in config.cameras:
            folder, cid = run / c.id, c.id
            frames, length = self.length(c.file)
            cal = self.calibration_path(config, c)
            # a camera that follows play is measured before it is calibrated (its calibration is made from marks
            # clicked on several frames, which only make sense once its movement is known): its movement does not
            # depend on its calibration, and what places its players does
            follows = self.camera_follows(config, c)
            itself = self.calibrates_itself(config, c)
            items += [
                (
                    f"detect:{cid}",
                    f"Detect ({cid})",
                    "detect",
                    cid,
                    folder / "tracks.csv",
                    [Path(c.file)],
                    [],
                    lambda c=c, folder=folder, frames=frames, length=length, follows=follows: Step(
                        f"Detect ({c.id})",
                        # the match file says the pitch: on a full-size one the detector works in tiles. A camera
                        # that follows play has its movement measured at the same time, for the next step
                        self.cli(
                            "detect",
                            c.file,
                            "-o",
                            folder / "tracks.csv",
                            "--match",
                            fiche,
                            *(["--movement"] if follows else []),
                        ),
                        "detect",
                        c.id,
                        length,
                        total_frames=frames,
                    ),
                ),
                # has the camera moved since its calibration? (a ball in its net): everything placed after it follows
                (
                    f"drift:{cid}",
                    f"Camera movement ({cid})",
                    "drift",
                    cid,
                    folder / "drift.json",
                    [Path(c.file)] if follows else [Path(c.file), cal],
                    [],
                    lambda c=c, folder=folder, frames=frames, length=length: Step(
                        f"Camera movement ({c.id})",
                        self.cli("drift", folder / "tracks.csv", "--match", fiche, "--camera", c.id),
                        "drift",
                        c.id,
                        length,
                        total_frames=frames,
                    ),
                ),
            ]
            if itself:
                # its marks found on the video once its movement is known: what places its players comes after
                items.append(
                    (
                        f"calibrate:{cid}",
                        f"Find the marks ({cid})",
                        "calibrate",
                        cid,
                        None,
                        [],
                        [f"drift:{cid}"],
                        lambda c=c: self.found_marks_step(match, c.id),
                    )
                )
            items += [
                (
                    f"teams:{cid}",
                    f"Teams ({cid})",
                    "teams",
                    cid,
                    folder / "teams.csv",
                    [folder / "tracks.csv", folder / "names.yaml", run / COMPOSITION, folder / "drift.json"]
                    + ([cal] if follows or itself else []),
                    [f"detect:{cid}", f"drift:{cid}", f"calibrate:{cid}"],
                    lambda c=c, folder=folder, length=length: Step(
                        f"Teams ({c.id})",
                        self.cli("teams", folder / "tracks.csv", "--match", fiche, "--camera", c.id),
                        "teams",
                        c.id,
                        length,
                    ),
                ),
                (
                    f"identify:{cid}",
                    f"Identities ({cid})",
                    "identify",
                    cid,
                    folder / "players.json",
                    [folder / "teams.csv", folder / "names.yaml", cal, run / COMPOSITION],
                    [f"teams:{cid}"],
                    lambda c=c, folder=folder, length=length: Step(
                        f"Identities ({c.id})",
                        self.cli("identify", folder / "tracks.csv", "--match", fiche, "--camera", c.id),
                        "identify",
                        c.id,
                        length,
                    ),
                ),
            ]
        cams = [c.id for c in config.cameras]
        first = config.cameras[0]
        frames, length = self.length(first.file)
        items += [
            # the score shown on the video, when there is one: the surest goal count (each change is a goal)
            (
                "scoreboard",
                "Read the score shown",
                "scoreboard",
                None,
                run / "scoreboard.json",
                [Path(c.file) for c in config.cameras],
                [],
                lambda: Step(
                    "Read the score shown",
                    self.cli("scoreboard", "--match", fiche, "-o", run / "scoreboard.json"),
                    "scoreboard",
                    None,
                    length,
                    total_frames=frames,
                ),
            ),
            (
                "fuse",
                "Fuse the cameras",
                "fuse",
                None,
                run / "positions.csv",
                [run / c / "players.json" for c in cams] + [fiche],
                ["sync"] + [f"identify:{c}" for c in cams],
                lambda: Step("Fuse the cameras", self.cli("fuse", run, "--match", fiche), "fuse", None, seconds),
            ),
            # the match file too: goals known in advance (known) change the actions
            (
                "events",
                "Actions (passes, shots, goals)",
                "events",
                None,
                run / "events.json",
                [run / "positions.csv", run / "scoreboard.json", fiche],
                ["fuse", "scoreboard"],
                lambda: Step(
                    "Actions (passes, shots, goals)", self.cli("events", run, "--match", fiche), "events", None, seconds
                ),
            ),
            (
                "stats",
                "Statistics",
                "stats",
                None,
                run / "match.json",
                [run / "events.json"],
                ["events"],
                lambda: Step(
                    "Statistics",
                    self.cli(
                        "stats", run / "positions.csv", "--calib", calib, "--match", fiche, "-o", run / "match.json"
                    ),
                    "stats",
                    None,
                    seconds,
                ),
            ),
        ]
        for c in config.cameras:
            if minimap or f"minimap:{c.id}" in redo:
                items.append(
                    (
                        f"minimap:{c.id}",
                        f"Top view video ({c.id})",
                        "minimap",
                        c.id,
                        run / c.id / "minimap.mp4",
                        [run / "events.json"],
                        ["stats"],
                        lambda c=c: Step(
                            f"Top view video ({c.id})",
                            self.cli(
                                "minimap",
                                run,
                                "--match",
                                fiche,
                                "--camera",
                                c.id,
                                *(("--lang", video_lang) if video_lang else ()),
                            ),
                            "minimap",
                            c.id,
                            self.length(c.file)[1],
                            total_frames=self.length(c.file)[0],
                        ),
                    )
                )
        asked = {k for k in redo if ":" in k or k == "sync" or k in ("scoreboard", "fuse", "events", "stats")}
        asked |= {key for key, _, kind, *_ in items if kind in redo}
        videos = {Path(c.file): c.id for c in config.cameras}

        def newer(source, result) -> bool:
            """Is `source` newer than the result made from it? Not a video that came with its results from another
            computer: a copy is dated of the day it was made, the video is still the same."""
            source = Path(source)
            if not source.exists() or source.stat().st_mtime <= result.stat().st_mtime:
                return False
            return not (source in videos and same_video(run / videos[source], source))

        out, moving = [], set()
        for key, label, kind, camera, result, inputs, after, build in items:
            if result is True:
                state = "redo" if key in asked else "done"
            elif result is None:
                state = "todo"
            elif key in asked:
                state = "redo"
            elif not result.exists():
                state = "todo"
            elif any(newer(i, result) for i in inputs):
                state = "stale"
            else:
                state = "done"
            if state == "done" and kind == "teams":
                # made for another time of play than the match file gives now (known.start, known.end)
                from .teams import played

                made_for = played(result.parent)
                if made_for is not None and tuple(made_for) != tuple(config.play_of(camera)):
                    state = "stale"
            if state == "done" and kind == "drift":
                # measured as another kind of camera than the owner says it is (fixed, or following play)
                said = next(c.follows for c in config.cameras if c.id == camera)
                if said is not None and bool((self.drift_of(result.parent) or {}).get("follows")) != said:
                    state = "stale"
            if state == "done" and kind == "events":
                # made with other known facts (score, goals, the owner's corrections) than the match file gives
                # now: the interface saves those without changing the date of the match file, as nothing else
                # depends on them (see save_corrections)
                from .config import known_marks

                made = (actions_check(run) or {}).get("known")
                if made is not None and made != known_marks(config.known):
                    state = "stale"
            if state == "done" and moving & set(after):
                state = "stale"
            if state != "done":
                moving.add(key)
            out.append({"key": key, "label": label, "kind": kind, "camera": camera, "state": state, "build": build})
        return out

    def plan(self, match: str, redo=frozenset(), minimap: bool = False, video_lang: str | None = None) -> list[Step]:
        """The steps still to do for a match: those not done or asked again (see stages)."""
        config = self.config(match)
        itself = {c.id for c in config.cameras if self.calibrates_itself(config, c)}
        missing = [c.id for c in config.cameras if not self.calibrated(config, c) and c.id not in itself]
        if missing:

            def stop(job, missing=missing):
                raise RuntimeError(
                    tr(
                        f"camera(s) {', '.join(missing)} not calibrated yet: calibrate them, then "
                        "start the analysis again",
                        f"caméra(s) {', '.join(missing)} pas encore calibrée(s) : calibre-les, puis relance l'analyse",
                    )
                )

            return [Step("Calibration", stop)]
        steps = [s["build"]() for s in self.stages(match, set(redo), minimap, video_lang) if s["state"] != "done"]
        # `drift` may find that a camera calibrated as a fixed one follows play: what comes after it would place
        # everybody with a calibration that means nothing
        return [
            then(s, lambda camera=s.camera: self.check_follows(match, camera))
            if s.kind == "drift" and s.camera not in itself
            else s
            for s in steps
        ]

    def found_marks_step(self, match: str, camera: str) -> Step:
        """The step of an analysis that calibrates a camera that follows play by itself (`calibrate --auto`): when
        the lines of the pitch do not hold it, the analysis stops and says to click its marks, its movement kept."""
        config = self.config(match)
        label = tr(f"Find the marks ({camera})", f"Trouver les repères ({camera})")
        step = Step(
            label,
            self.cli("calibrate", "--match", config.path, "--camera", camera, "--no-window", "--auto"),
            "calibrate",
            camera,
        )
        step.total_frames = 100  # its progress lines count to a hundred
        command = step.run

        def run(job: Job):
            try:
                run_command(job, step, command)
            except RuntimeError:
                if job.cancelled:
                    raise
                raise RuntimeError(
                    tr(
                        f"the marks of {camera} were not found on the video (lines of the pitch too little seen): "
                        "its movement is measured, click its marks (Calibrate), then start the analysis again",
                        f"les repères de {camera} n'ont pas été trouvés sur la vidéo (lignes du terrain trop peu "
                        "visibles) : son mouvement est mesuré, clique ses repères (Calibrer), puis relance "
                        "l'analyse",
                    )
                ) from None

        step.run = run
        return step

    def check_follows(self, match: str, camera: str):
        """After `drift`: a camera found to follow play needs its calibration on several frames first."""
        config = self.config(match)
        cam = next(c for c in config.cameras if c.id == camera)
        if self.camera_follows(config, cam) and not self.calibrated(config, cam):
            raise RuntimeError(
                tr(
                    f"{camera} follows play (it turns, it zooms): its movement is now measured. Calibrate it again "
                    "(Calibrate, in the list of cameras): its marks are clicked on several frames. Then start the "
                    "analysis again. If it does not move, say so on that page.",
                    f"{camera} suit le jeu (elle tourne, elle zoome) : son mouvement est maintenant mesuré. "
                    "Recalibre-la (Calibrer, dans la liste des caméras) : ses repères se cliquent sur plusieurs "
                    "images. Puis relance l'analyse. Si elle ne bouge pas, dis-le sur cette page.",
                )
            )

    def fuse_steps(self, match: str) -> list[Step]:
        config = self.config(match)
        run, fiche = self.run_dir(config), Path(config.path)
        calib = self.calibration_path(config, config.cameras[0])
        seconds = self.match_seconds(config)
        return [
            Step("Fuse the cameras", self.cli("fuse", run, "--match", fiche), "fuse", None, seconds),
            Step("Actions (passes, shots, goals)", self.cli("events", run, "--match", fiche), "events", None, seconds),
            Step(
                "Statistics",
                self.cli("stats", run / "positions.csv", "--calib", calib, "--match", fiche, "-o", run / "match.json"),
                "stats",
                None,
                seconds,
            ),
        ]

    def actions_steps(self, match: str) -> list[Step]:
        """After a correction of the actions, or other known facts (score, goals): the actions and the statistics
        again, from the positions as they are. Seconds: nothing is read from the videos."""
        if not (self.run_dir(self.config(match)) / "positions.csv").exists():
            raise LookupError("no positions yet: run the analysis")
        return self.fuse_steps(match)[1:]

    def recompute(self, match: str) -> list[Step]:
        """After names, answers, the composition or colours: the teams (the named players are examples of their
        colours) and the identities again (seconds once the video was read: the crops and looks are kept), then
        fusion and stats."""
        config = self.config(match)
        run, fiche = self.run_dir(config), Path(config.path)
        steps = []
        for c in config.cameras:
            tracks = run / c.id / "tracks.csv"
            if not tracks.exists():
                continue
            seconds = self.length(c.file)[1]
            steps += [
                Step(
                    f"Teams ({c.id})",
                    self.cli("teams", tracks, "--match", fiche, "--camera", c.id),
                    "teams",
                    c.id,
                    seconds,
                ),
                Step(
                    f"Identities ({c.id})",
                    self.cli("identify", tracks, "--match", fiche, "--camera", c.id),
                    "identify",
                    c.id,
                    seconds,
                ),
            ]
        return steps + self.fuse_steps(match)

    def sync_clock(self, match: str, job: Job):
        import yaml

        from .sync import SURE_MARGIN, clock_offset_anywhere, sound_offset_of

        config = self.config(match)
        path = Path(config.path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        first = config.cameras[0]
        base = first.offset_s or 0.0  # the first camera's own offset (a cut video may have one)
        for k, c in enumerate(config.cameras):
            if c.offset_s is not None:
                continue
            if k == 0:
                data["cameras"][k]["offset_s"] = 0.0
                continue
            # the sound first (two action cameras started minutes apart: the kicks and shouts line them up), then
            # the clock shown on the picture (cameras of a complex, without sound)
            try:
                heard = sound_offset_of(Path(first.file), Path(c.file))
            except (OSError, SystemExit, subprocess.CalledProcessError, ValueError):
                heard = None
            if heard is not None and heard.sure:
                data["cameras"][k]["offset_s"] = round(base + heard.offset_s, 3)
                job.say(
                    tr(
                        f"{c.id}: offset {heard.offset_s:+.2f} s (sound: {heard.agreeing} five-minute slices out "
                        f"of {heard.pieces} agree)",
                        f"{c.id}: décalage {heard.offset_s:+.2f} s (son : {heard.agreeing} tranches de 5 min sur "
                        f"{heard.pieces} d'accord)",
                    )
                )
                continue
            found = clock_offset_anywhere(Path(first.file), Path(c.file), log=job.say)
            if found is None or found.margin < SURE_MARGIN:
                raise RuntimeError(
                    tr(
                        f"{c.id}: no shared sound and no readable clock, even further into the video; cut the start "
                        "that has no clock, or set offset_s by hand in the match file",
                        f"{c.id} : ni son commun ni chrono lisible, même plus loin dans la vidéo ; découpe le début "
                        "sans chrono ou mets offset_s à la main dans la fiche",
                    )
                )
            data["cameras"][k]["offset_s"] = round(base + found.offset_s, 3)
            job.say(
                tr(
                    f"{c.id}: offset {found.offset_s:+.2f} s (the clocks match at {found.score:.0%})",
                    f"{c.id}: décalage {found.offset_s:+.2f} s (chronos identiques à {found.score:.0%})",
                )
            )
        path.write_text(
            "# NitoMatch football match file (camera offsets found by the interface).\n"
            + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def set_offset(self, match: str, camera: str, at_s=None, first_at_s=None) -> dict:
        """A camera lined up by hand on the first one: one moment seen by both (a kick-off, a ball going out),
        `at_s` seconds into this camera's video and `first_at_s` into the first camera's. Its offset is then known
        and the sync step leaves it as it is (a camera without sound, a complex without a clock on the picture).
        Both times None: the offset is forgotten, the sync step looks for it again. The match file changes, so
        what was fused from the old offset is to make again."""
        import yaml

        config = self.config(match)
        ids = [c.id for c in config.cameras]
        if camera not in ids:
            raise LookupError(f"no camera {camera!r}")
        if camera == ids[0]:
            raise ValueError(
                tr(
                    "the first camera is the match's clock: line the others up on it",
                    "la première caméra donne l'heure du match : cale les autres sur elle",
                )
            )
        path = Path(config.path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        entry = next(c for c in data["cameras"] if str(c.get("id")) == camera)
        if at_s is None and first_at_s is None:
            entry["offset_s"] = None
        else:
            try:
                at, first_at = float(at_s), float(first_at_s)
            except (TypeError, ValueError):
                raise ValueError(
                    tr(
                        "give the moment in both videos (at_s and first_at_s, in seconds)",
                        "donne le moment dans les deux vidéos (at_s et first_at_s, en secondes)",
                    )
                ) from None
            for t, cam in ((at, next(c for c in config.cameras if c.id == camera)), (first_at, config.cameras[0])):
                total = self.length(cam.file)[1]
                if not math.isfinite(t) or t < 0 or (total and t > total + 0.5):
                    raise ValueError(
                        tr(
                            f"{cam.id}: {t:g} s is not in its video",
                            f"{cam.id} : {t:g} s n'est pas dans sa vidéo",
                        )
                    )
            # time in this video + offset = match time, the first camera's own offset being its start (a cut video)
            entry["offset_s"] = round((config.cameras[0].offset_s or 0.0) + first_at - at, 3)
        path.write_text(
            "# NitoMatch football match file (camera offset set by the interface).\n"
            + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return {"camera": camera, "offset_s": entry["offset_s"]}

    # cutting a video: keep a part of a camera's original video (an advert at the start, the warm-up...) --------
    def save_known(self, match: str, data: dict) -> dict:
        """What the owner knows before the analysis (all optional): the final score, the goals (time in the
        analysed video, team, scorer), when the play starts and ends. Written in the match file (`known`). Another
        time of play: the teams, the fusion, the actions and the stats are to redo. The score and the goals alone:
        the actions and the stats only (seconds), told by their marks; the match file then keeps its date."""
        import yaml

        from .config import ConfigError, from_dict, parse_clock

        config = self.config(match)
        fiche = Path(config.path)
        document = yaml.safe_load(fiche.read_text(encoding="utf-8"))
        known = {}
        score = data.get("score") or {}
        if any(score.get(t.id) not in (None, "") for t in config.teams):
            known["score"] = {t.id: int(score.get(t.id) or 0) for t in config.teams}
        goals = []
        for g in data.get("goals") or []:
            if g.get("t") in (None, "") and not g.get("team"):
                continue
            goal = {}
            if g.get("t") not in (None, ""):
                try:
                    seconds = parse_clock(g["t"])
                except ConfigError as error:
                    raise ValueError(str(error)) from None
                goal["t"] = f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"
            for key in ("team", "scorer", "assist"):
                if g.get(key):
                    goal[key] = g[key]
            goals.append(goal)
        if goals:
            known["goals"] = sorted(goals, key=lambda g: parse_clock(g["t"]) if "t" in g else 1e9)
        for key in ("start", "end"):  # the play: before and after, nothing counted
            if data.get(key) not in (None, ""):
                try:
                    seconds = parse_clock(data[key])
                except ConfigError as error:
                    raise ValueError(str(error)) from None
                known[key] = f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"
        kept = (document.get("known") or {}).get("corrections")  # the owner's corrections are not on this form
        if kept:
            known["corrections"] = kept
        if known:
            document["known"] = known
        else:
            document.pop("known", None)
        try:
            after = from_dict(document, base=fiche.parent)  # checked before writing anything
        except ConfigError as error:
            raise ValueError(str(error)) from None
        same_play = (after.known.start, after.known.end) == (config.known.start, config.known.end)
        self.write_known(config, document, keep_date=same_play)
        return self.match_info(match)

    def write_known(self, config, document: dict, keep_date: bool):
        """The match file written with other known facts. `keep_date`: only what the actions read changed (score,
        goals, corrections), so the file keeps its date and no other step is to redo; the actions are told by
        their marks (config.known_marks). Actions computed before the marks were kept, and up to date, get the
        marks of what the match file says now (before it changes): their file keeps its date too."""
        from .config import known_marks

        fiche = Path(config.path)
        date = fiche.stat().st_mtime
        actions = self.run_dir(config) / "events.json"
        if keep_date and actions.exists() and actions.stat().st_mtime >= date:
            found = json.loads(actions.read_text(encoding="utf-8"))
            if "known" not in (found.get("check") or {}):
                made = actions.stat().st_mtime
                found.setdefault("check", {})["known"] = known_marks(config.known)
                part = actions.with_name(actions.name + ".part")
                part.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                part.replace(actions)
                os.utime(actions, (made, made))
        self.write_fiche(config, document, "facts given by the owner, written by the interface")
        if keep_date:
            os.utime(fiche, (date, date))

    # ---- the owner's corrections of the actions (the Video tab) -----------------------------------------------

    def corrections(self, match: str) -> dict:
        """The owner's corrections of the actions (match file, known.corrections), each with what became of it in
        the actions computed last: `state` "applied" (with the type and time of the action it changed or added,
        none when it removed one), "failed" (and why), or "pending" (saved since: compute the actions again).
        `pending`: how many changes the actions do not have yet (corrections added, changed or removed, the score
        or the goals given); `seconds`: about how long computing them again takes on this PC."""
        from dataclasses import asdict

        from .config import known_marks

        config = self.config(match)
        run = self.run_dir(config)
        now = known_marks(config.known)
        check = actions_check(run)
        made = (check or {}).get("known")
        report = (check or {}).get("corrections_report") or []
        items, waiting = [], 0
        for k, c in enumerate(config.known.corrections):
            item = {**asdict(c), "state": "applied", "event": None, "why": None}
            if check is None:
                item["state"] = "pending"
            elif made is not None:
                at = (
                    made["corrections"].index(now["corrections"][k])
                    if now["corrections"][k] in made["corrections"]
                    else None
                )
                if at is None:
                    item["state"] = "pending"
                elif at < len(report):
                    told = report[at]
                    item["state"] = "applied" if told.get("applied") else "failed"
                    item["why"] = told.get("why")
                    if told.get("type"):
                        item["event"] = {"type": told["type"], "t": told["t"]}
            waiting += item["state"] == "pending"
            items.append(item)
        if made is not None:
            waiting += sum(1 for mark in made["corrections"] if mark not in now["corrections"])
            waiting += made["facts"] != now["facts"]
        elif check is not None and (run / "events.json").stat().st_mtime < Path(config.path).stat().st_mtime:
            waiting = max(waiting, 1)  # no marks (computed by an older version) and a newer match file
        stats = run / "match.json"
        if check is not None and not (
            stats.exists() and stats.stat().st_mtime >= (run / "events.json").stat().st_mtime
        ):
            waiting = max(waiting, 1)  # the statistics are older than the actions (computed from a terminal)
        found = rates(read_timings(run))
        seconds = self.match_seconds(config)
        estimate = None
        if seconds and all(k in found for k in ("events", "stats")):
            estimate = round(sum(found[k]["s_per_min"] for k in ("events", "stats")) * seconds / 60)
        return {
            "corrections": items,
            "pending": int(waiting),
            "computed": check is not None,
            "positions": (run / "positions.csv").exists(),
            "seconds": estimate,
        }

    def save_corrections(self, match: str, items: list) -> dict:
        """The owner's corrections, as the interface holds them (the fields of config.Correction), written in the
        match file in the order of the match. Only the actions and the statistics depend on them: the match file
        keeps its date, so nothing else is to redo (see write_known)."""
        import yaml

        from .config import Correction, correction_entry

        config = self.config(match)
        fields = set(Correction.__dataclass_fields__)
        found = []
        for k, item in enumerate(items or []):
            if not isinstance(item, dict) or not isinstance(item.get("t"), (int, float)) or not item.get("kind"):
                raise ValueError(
                    tr(
                        f"correction {k + 1}: its time (t, in seconds) and its kind are needed",
                        f"correction {k + 1} : il faut son moment (t, en secondes) et son type",
                    )
                )
            found.append(Correction(**{key: value for key, value in item.items() if key in fields}))
        found.sort(key=lambda c: c.t)  # a stable sort: two corrections of the same moment keep their order
        document = yaml.safe_load(Path(config.path).read_text(encoding="utf-8"))
        known = dict(document.get("known") or {})
        known.pop("corrections", None)
        if found:
            known["corrections"] = [correction_entry(c) for c in found]
        if known:
            document["known"] = known
        else:
            document.pop("known", None)
        self.write_known(config, document, keep_date=True)
        return self.corrections(match)

    def cut(self, match: str, camera: str, start, end) -> tuple[list[Step], Path]:
        """The steps that make data/clips/<match>/<camera>.mp4 from the original video, between start and end
        (seconds of the original; end None = to the end), then point the match file at it."""
        config = self.config(match)
        cam = next((c for c in config.cameras if c.id == camera), None)
        if cam is None:
            raise LookupError(f"no camera {camera!r}")
        source = Path(cam.source or cam.file)
        frames, total = self.length(source)
        if not total:
            raise ValueError(
                tr(f"{camera}: video not found ({source.name})", f"{camera} : vidéo introuvable ({source.name})")
            )
        start = max(0.0, float(start or 0.0))
        end = None if end in (None, "") or float(end) >= total - 0.5 else float(end)
        kept = (end if end is not None else total) - start
        if kept < 10:
            raise ValueError(tr("keep at least 10 seconds of video", "garde au moins 10 secondes de vidéo"))
        clip = self.root / "clips" / match / f"{camera}.mp4"
        # a video of another disk: its cut copy stays on that disk, unless that disk cannot be written
        if self.root not in source.resolve().parents and not self.videos_read_only:
            clip = source.resolve().parent / NEXT_TO_VIDEOS / match / f"{camera}.mp4"
        # the same picture size (the calibration stays right), H.264, a key frame every second (quick to seek)
        args = ["prepare", source, "-o", clip, "--height", 0, "--start", round(start, 3)]
        if end is not None:
            args += ["--duration", round(kept, 3)]
        args.append("--gpu")  # the graphics card's encoder when it has one that works (several times faster)
        fps = frames / total if frames else 25.0
        return [
            Step(f"Cut ({camera})", self.cli(*args), "cut", camera, round(kept, 1), total_frames=int(kept * fps)),
            Step("Update the match file", lambda job: self.apply_cut(match, camera, start, end, clip, job)),
        ], clip

    def apply_cut(self, match: str, camera: str, start: float, end: float | None, clip: Path, job: Job):
        """The match file points at the cut video (the original is kept as `source`); its offset keeps each moment
        at the same match time (the first camera's time staying the match time); what was computed on the old video
        (tracks, teams, names...) is put aside: its frames are not the new video's."""
        import yaml

        config = self.config(match)
        path = Path(config.path)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        entry = next(c for c in data["cameras"] if str(c.get("id")) == camera)
        cam = next(c for c in config.cameras if c.id == camera)
        before = cam.cut[0] if cam.cut else 0.0
        entry.setdefault("source", entry["file"])
        entry["file"] = str(clip)
        entry["cut"] = [round(start, 3), None if end is None else round(end, 3)]
        if entry.get("offset_s") is not None:
            entry["offset_s"] = round(float(entry["offset_s"]) - before + start, 3)
        first = data["cameras"][0].get("offset_s")
        if first:
            for c in data["cameras"]:
                if c.get("offset_s") is not None:
                    c["offset_s"] = round(float(c["offset_s"]) - float(first), 3)
        path.write_text(
            "# NitoMatch football match file (video cut by the interface; the original is `source`).\n"
            + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        source = Path(entry["source"]).name
        job.say(
            tr(
                f"{camera}: keeps {start:.1f} s → {'the end' if end is None else f'{end:.1f} s'} of {source}",
                f"{camera}: garde {start:.1f} s → {'la fin' if end is None else f'{end:.1f} s'} de {source}",
            )
        )
        aside = put_aside(self.run_dir(config) / camera, "before-cut")
        if aside:
            job.say(
                tr(
                    f"{camera}: the previous results of this camera are kept in {aside.name}",
                    f"{camera}: les anciens résultats de cette caméra sont rangés dans {aside.name}",
                )
            )

    def replace_video(self, match: str, camera: str | None, video: str) -> str:
        """Another video for a camera of the match (or a new camera when `camera` is empty or "new"): the match
        file points at it (no cut, time offset to compute again), the camera's old results are put aside, its
        calibration kept when the picture size is the same (the camera has not moved, it is the same model)."""
        import cv2
        import yaml

        from .pitch import Calibration

        full = self.safe_video(video)
        config = self.config(match)
        fiche = Path(config.path)
        data = yaml.safe_load(fiche.read_text(encoding="utf-8"))
        cams = data["cameras"]
        ids = [str(c.get("id")) for c in cams]
        if not camera or camera == "new":
            n = len(cams) + 1
            while f"cam{n}" in ids:
                n += 1
            camera = f"cam{n}"
            cams.append({"id": camera, "file": str(full), "offset_s": None})
        elif camera not in ids:
            raise LookupError(f"no camera {camera!r}")
        else:
            k = ids.index(camera)
            entry = cams[k]
            entry["file"] = str(full)
            entry.pop("source", None)
            entry.pop("cut", None)
            if k == 0:  # the match's clock: the others are to line up again on it
                for c in cams:
                    c["offset_s"] = None
                entry["offset_s"] = 0.0
            else:
                entry["offset_s"] = None
        fiche.write_text(
            "# NitoMatch football match file (video changed by the interface).\n"
            + yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        cam = next((c for c in config.cameras if c.id == camera), None)
        if cam is not None:
            path = self.calibration_path(config, cam)
            if path.exists():
                capture = cv2.VideoCapture(str(full))
                size = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
                capture.release()
                model = Calibration.load(path).model
                if (model.width, model.height) != size:  # another picture size: clicks to make again
                    path.replace(path.with_name(f"{path.stem}.before-{time.strftime('%Y%m%d-%H%M%S')}.json"))
        put_aside(self.run_dir(config) / camera, "before-change")
        return camera

    def placement_warnings(self, config) -> list[str]:
        """Cameras the calibration puts at the same place (a left/right mix-up while clicking): everything they
        see lands in one half of the pitch, kick-offs and goals are missed."""
        import numpy as np

        from .pitch import Calibration

        spots = {}
        for c in config.cameras:
            path = self.calibration_path(config, c)
            try:
                cal = Calibration.load(path)
            except Exception:  # not calibrated yet
                continue
            spots[c.id] = (cal.model.position()[:2] / [cal.length_m, cal.width_m], cal.length_m)
        out, ids = [], list(spots)
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if np.linalg.norm(spots[a][0] - spots[b][0]) < 0.15:
                    out.append(
                        tr(
                            f"{a} and {b} are calibrated at the same spot of the pitch: are they really side by side? "
                            "If not, one of them was calibrated the wrong way round (left and right goals swapped): "
                            "calibrate it again.",
                            f"{a} et {b} sont calibrées au même endroit du terrain : sont-elles vraiment au même "
                            "endroit ? Sinon, une des deux a été calibrée à l'envers (but de gauche et de droite "
                            "inversés) : recalibre-la.",
                        )
                    )
        return out

    def start(self, match: str, steps: list[Step], kind: str, clean: tuple = (), folder: Path | None = None) -> Job:
        """Runs `steps` in the background, one job at a time on this computer (parallel_jobs: more, of different
        matches). `folder`: the results folder, for a job that brings a match not here yet (an import); else the
        match's own."""
        folder = folder or self.run_dir(self.config(match))
        with self.lock:
            active = [j for j in self.jobs.values() if j.state in ("waiting", "running")]
            if any(j.match == match for j in active):
                raise RuntimeError(
                    tr(
                        "this match is already being computed: wait for it to end, or stop it",
                        "ce match est déjà en calcul : attends qu'il finisse ou arrête-le",
                    )
                )
            if len(active) >= parallel_jobs():
                raise RuntimeError(
                    tr(
                        "something is already being computed: wait for it to end, or stop it (Analysis tab)",
                        "un calcul tourne déjà : attends qu'il finisse ou arrête-le (onglet Analyse)",
                    )
                )
            if self.busy is not None and self.busy():
                raise RuntimeError(
                    tr(
                        "an analysis of another sport is running: wait for it to end, or stop it",
                        "une analyse d'un autre sport tourne : attends qu'elle finisse ou arrête-la",
                    )
                )
            job = Job(uuid.uuid4().hex[:8], match, kind, steps, folder, also_clean=list(clean), lang=lang())
            if kind in ("analyse", "names", "answers") and folder.exists():
                # identities are computed with the names and answers saved now: remembered when all went well
                from .review import mark_computed, names_fingerprint

                seen = names_fingerprint(folder)

                def done():
                    mark_computed(folder, seen)
                    if folder == self.run_dir(self.config(match)):
                        from . import cards

                        cards.refresh(folder, self.config(match))  # the players found, as the owner sees them now

                job.on_done = done
            self.jobs[job.id] = job
        threading.Thread(target=run_job, args=(job,), daemon=True).start()
        return job

    def computing(self) -> bool:
        """Is a job running or about to? (the other sports wait for the graphics card)"""
        return any(j.state in ("waiting", "running") for j in list(self.jobs.values()))

    def cancel(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise LookupError("no such job")
        if job.state in ("waiting", "running"):
            job.cancelled = True
            if job.process is not None:
                kill_tree(job.process)
        return job

    def timings(self, match: str) -> dict:
        config = self.config(match)
        records = read_timings(self.run_dir(config))
        return {
            "records": records[::-1][:60],
            "rates": rates(records),
            "cameras": len(config.cameras),
            "match_s": self.match_seconds(config),
        }

    def calibrate(self, match: str, camera: str):
        """Opens the calibration window on this PC (clicks on the video and the pitch plan)."""
        config = self.config(match)
        subprocess.Popen(self.cli("calibrate", "--match", config.path, "--camera", camera))

    # calibration in the browser: a frame, the marks to click, a quick fit to check, then the real one as a job ------
    def _calibration_parts(self, match: str, camera: str):
        import cv2

        from .calibrate import PitchSize

        config = self.config(match)
        cam = next((c for c in config.cameras if c.id == camera), None)
        if cam is None:
            raise LookupError(f"no camera {camera!r}")
        capture = cv2.VideoCapture(str(cam.file))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if not width:
            raise ValueError(
                tr(
                    f"the video of {camera} cannot be read: {Path(cam.file).name}",
                    f"vidéo de {camera} illisible : {Path(cam.file).name}",
                )
            )
        size = PitchSize.of_match(config)  # with its kind, when the match file says how many play
        output = self.calibration_path(config, cam)
        return config, cam, size, output, output.with_name(output.stem + ".points.yaml"), width, height

    def calibration_state(self, match: str, camera: str) -> dict:
        """What the calibration page needs: the picture's size and which second to show, the marks and lines with
        their place on the plan, the clicks so far, and where the other calibrated cameras stand.
        A camera that follows play (`follows`: said by the owner, `said`, or seen by `drift`) is clicked on several
        frames once its movement is measured (`motion`): each click then has its second (`at_s`), and `checks`
        are the pictures the last calibration drew to check it. A reduced or a full-size pitch (formats.py) offers
        its own marks and lines too (`size.full`; those of its areas run from `span[0]` to `span[1]`): to a camera
        that follows play, and to any camera once the match file says how many play. `size.circle_m` is the radius
        of the centre circle to draw on the plan."""
        from .calibrate import LINE_LABELS, MARK_LABELS, Clicks, click_times, label_of, line_spans
        from .formats import PITCHES, SMALL
        from .pitch import Calibration

        config, cam, size, output, points, width, height = self._calibration_parts(match, camera)
        clicks = Clicks.load(points, size) if points.exists() else None
        nominal = size.nominal()
        follows = self.camera_follows(config, cam)
        full = size.offers(follows)
        marks, spans = size.landmarks(full), line_spans(size) if full else {}
        others = []
        for c in config.cameras:
            path = self.calibration_path(config, c)
            if c.id != camera and path.exists():
                cal = Calibration.load(path)
                xyz = cal.model.position()
                others.append(
                    {
                        "camera": c.id,
                        "x": round(float(xyz[0] / cal.length_m), 3),
                        "y": round(float(xyz[1] / cal.width_m), 3),
                    }
                )
        rms = Calibration.load(output).rms_px if output.exists() else None
        seconds = self.length(cam.file)[1] or 0.0
        first = clicks.at_s if clicks else 5.0
        if follows and clicks and clicks.count():  # the first frame that was clicked
            first = click_times(clicks)[0]
        at_s = min(first, max(0.0, seconds - 1.0))  # a short video: its last second

        def when(entry):  # a click of a camera that follows play: the second of the video it was made on
            return {"at_s": clicks.at_s if entry.at_s is None else entry.at_s} if follows else {}

        return {
            "camera": camera,
            "width": width,
            "height": height,
            "seconds": seconds,
            "at_s": round(at_s, 1),
            "calibrated": output.exists(),
            "rms_px": rms,
            "size": {
                "length_m": nominal.length_m,
                "width_m": nominal.width_m,
                "goal_width_m": nominal.goal_width_m,
                "known": size.known(),
                "full": full,
                "kind": size.layout().name,
                "circle_m": size.layout().circle_drawn_m if full else PITCHES[SMALL].circle_drawn_m,
            },
            "marks": [
                {"name": n, "label": label_of(MARK_LABELS, n), "x": xy[0], "y": xy[1]} for n, xy in marks.items()
            ],
            "lines": [
                {
                    "name": n,
                    "label": label_of(LINE_LABELS, n),
                    "axis": a,
                    "value": v,
                    **({"span": list(spans[n])} if n in spans else {}),
                }
                for n, (a, v) in size.lines(full).items()
            ],
            "clicks": {
                "points": [{"name": p.name, "px": list(p.pixel), **when(p)} for p in clicks.points] if clicks else [],
                "lines": [{"name": ln.name, "px": [list(px) for px in ln.pixels], **when(ln)} for ln in clicks.lines]
                if clicks
                else [],
            },
            "others": others,
            "follows": follows,
            "said": cam.follows,
            "motion": follows and self.motion_of(config, cam) is not None,
            # said to follow play, its marks not clicked yet: the analysis finds them itself
            "calibrates_itself": self.calibrates_itself(config, cam),
            "checks": self.calibration_checks(match, camera) if follows else [],
        }

    def set_follows(self, match: str, camera: str, follows) -> dict:
        """The owner says whether a camera follows play (it turns and zooms from one place) or stands still:
        written in the match file (cameras[].follows; None: the video tells). Returns the calibration page's state."""
        import yaml

        config, cam, *_ = self._calibration_parts(match, camera)
        document = yaml.safe_load(Path(config.path).read_text(encoding="utf-8"))
        entry = next(c for c in document["cameras"] if str(c.get("id")) == camera)
        if follows is None:
            entry.pop("follows", None)
        else:
            entry["follows"] = bool(follows)
        self.write_fiche(config, document, "kind of camera said by the owner, written by the interface")
        return self.calibration_state(match, camera)

    def measure_motion(self, match: str, camera: str, detect: bool = True) -> Job:
        """Before a camera that follows play can be calibrated: its players detected, then its movement measured
        frame by frame (`detect`, `drift`), as a job. Only what is not done yet. `detect` False: the movement alone,
        for a server without a graphics card (its players are detected later, with the analysis, and their tracks
        then follow the movement measured here)."""
        config, cam, *_ = self._calibration_parts(match, camera)
        if not self.camera_follows(config, cam):
            raise ValueError(
                tr(
                    f"{camera} does not follow play: it is calibrated on one frame",
                    f"{camera} ne suit pas le jeu : elle se calibre sur une seule image",
                )
            )
        steps = [
            s["build"]()
            for s in self.stages(match)
            if s["key"] in ((f"detect:{camera}",) if detect else ()) + (f"drift:{camera}",) and s["state"] != "done"
        ]
        if not steps:
            raise ValueError(
                tr(
                    f"the movement of {camera} is already measured: click its marks",
                    f"le mouvement de {camera} est déjà mesuré : clique ses repères",
                )
            )
        return self.start(match, steps, "motion")

    def find_marks(self, match: str, camera: str) -> Job:
        """A camera that follows play, its movement measured: its marks and lines found on its video (the painted
        lines, autocalib.py) instead of clicked, written as its clicks, then fitted as when they are saved (`calibrate
        --auto --no-window`), as a job. The page shows them after: each can be moved, taken away or added to."""
        config, cam, *_ = self._calibration_parts(match, camera)
        if not self.camera_follows(config, cam):
            raise ValueError(
                tr(
                    f"{camera} does not follow play: its marks are clicked on one frame",
                    f"{camera} ne suit pas le jeu : ses repères se cliquent sur une seule image",
                )
            )
        if self.motion_of(config, cam) is None:
            raise ValueError(
                tr(
                    f"{camera} follows play: its movement is to be measured first",
                    f"{camera} suit le jeu : son mouvement est à mesurer d'abord",
                )
            )
        step = Step(
            tr(f"Marks found ({camera})", f"Repères trouvés ({camera})"),
            self.cli("calibrate", "--match", config.path, "--camera", camera, "--no-window", "--auto"),
            "calibrate",
            camera,
        )
        step.total_frames = 100  # its progress lines count to a hundred
        return self.start(match, [step], "calibrate")

    def take_motion(self, match: str, camera: str, path: str) -> dict:
        """The movement of a camera that follows play measured on another machine (a server's worker: a `motion`
        job, see worker.py) and left in the data folder or a folder given with NITOMATCH_VIDEOS: checked, then
        written as the camera's drift.json, as `measure_motion` would have. Returns the calibration page's state."""
        import shutil

        from .drift import FILE, MEASURED, Drift

        config, cam, *_ = self._calibration_parts(match, camera)
        if not self.camera_follows(config, cam):
            raise ValueError(
                tr(
                    f"{camera} does not follow play: it is calibrated on one frame",
                    f"{camera} ne suit pas le jeu : elle se calibre sur une seule image",
                )
            )
        given = Path(path)
        full = (given if given.is_absolute() else self.root / path).resolve()
        allowed = [Path(self.root).resolve(), *(Path(f).resolve() for f in self.video_folders)]
        refused = ValueError(
            tr(f"not a movement NitoMatch may use: {path}", f"pas un mouvement utilisable par NitoMatch : {path}")
        )
        if not path or not any(base in full.parents for base in allowed) or full.suffix.lower() != ".json":
            raise refused
        if not full.is_file() or full.stat().st_size > MOTION_MAX_BYTES:
            raise refused
        try:
            found = Drift.load(full)
        except (ValueError, OSError, KeyError, IndexError, TypeError):
            raise refused from None
        frames, _ = self.length(cam.file)
        if (
            not found.follows
            or found.maps is None
            or (frames and abs(len(found.times) - frames) > max(5, 0.02 * frames))
        ):
            raise ValueError(
                tr(
                    f"this movement was not measured on the video of {camera}",
                    f"ce mouvement n'a pas été mesuré sur la vidéo de {camera}",
                )
            )
        target = self.run_dir(config) / cam.id / FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        shutil.copyfile(full, part)
        part.replace(target)  # dated now: newer than the video, so not measured again
        target.with_name(MEASURED).unlink(missing_ok=True)  # of an earlier measure (drift.as_measured)
        self._drifts.pop(str(target), None)
        self._motions.pop(str(target), None)
        return self.calibration_state(match, camera)

    def calibration_checks(self, match: str, camera: str) -> list[dict]:
        """The pictures the last calibration of a camera drew to check it (calibrate.py): the pitch over each
        frame that was clicked (`at_s`: which second), then every frame seen from above in one picture. Those of an
        earlier calibration are left out."""
        from .calibrate import Clicks, click_times

        config, cam, size, output, points, *_ = self._calibration_parts(match, camera)
        if not output.exists():
            return []
        made = output.stat().st_mtime
        times = click_times(Clicks.load(points, size)) if points.exists() else []
        names = [f"{output.stem}.check.jpg"] + [f"{output.stem}.check-{n}.jpg" for n in range(2, len(times) + 1)]
        out = []
        for n, name in enumerate([*names, f"{output.stem}.top.jpg"]):
            path = output.with_name(name)
            if path.exists() and path.stat().st_mtime >= made - 1:
                top = n == len(names)
                out.append(
                    {
                        "name": name,
                        "kind": "top" if top else "frame",
                        "at_s": None if top or n >= len(times) else times[n],
                        "url": f"{API}/matches/{match}/calibration/{camera}/picture/{name}"
                        f"?v={int(path.stat().st_mtime)}",
                    }
                )
        return out

    def calibration_picture(self, match: str, camera: str, name: str) -> Path:
        """One of the check pictures of a camera's calibration (see calibration_checks)."""
        config, cam, _, output, *_ = self._calibration_parts(match, camera)
        path = output.with_name(name)
        if not re.fullmatch(re.escape(output.stem) + r"\.(check(-\d+)?|top)\.jpg", name) or not path.is_file():
            raise LookupError("no such picture")
        return path

    def video_size(self, match: str, camera: str) -> list[int]:
        import cv2

        config = self.config(match)
        cam = next((c for c in config.cameras if c.id == camera), None)
        if cam is None:
            raise LookupError(f"no camera {camera!r}")
        capture = cv2.VideoCapture(str(cam.file))
        size = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        capture.release()
        return size

    def frame(self, match: str, camera: str, at_s: float) -> bytes:
        import cv2

        from .calibrate import read_frame

        _, cam, *_ = self._calibration_parts(match, camera)
        seconds = self.length(cam.file)[1] or 0.0
        at_s = min(max(0.0, at_s), max(0.0, seconds - 0.5)) if seconds else max(0.0, at_s)
        ok, data = cv2.imencode(".jpg", read_frame(Path(cam.file), at_s), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return data.tobytes()

    def _following_clicks(self, match: str, camera: str, data: dict):
        """The clicks the page sends for a camera that follows play (made on several frames), how the camera
        moved, and the fit made from them: kept until the clicks change, the page asks for it again each time
        another frame is shown. (None, None, None) for a fixed camera."""
        from .calibrate import clicks_from, fit_following, refusal

        config, cam, size, _, _, width, height = self._calibration_parts(match, camera)
        if not self.camera_follows(config, cam):
            return None, None, None
        motion = self.motion_of(config, cam)
        if motion is None:
            raise ValueError(
                tr(
                    f"{camera} follows play: its movement is to be measured before its marks are clicked",
                    f"{camera} suit le jeu : son mouvement est à mesurer avant de cliquer ses repères",
                )
            )
        clicks = clicks_from(data, camera, width, height, str(Path(cam.file).resolve()), size, several=True)
        key = json.dumps(
            [[p.name, p.pixel, p.at_s] for p in clicks.points]
            + [[ln.name, ln.pixels, ln.at_s] for ln in clicks.lines]
            + [clicks.at_s, size.values(), id(motion)]
        )
        cached = self._fits.get((match, camera))
        if not cached or cached[0] != key:
            try:
                cached = (key, fit_following(clicks, size, motion))
            except ValueError as error:
                raise refusal(error) from None
            self._fits[(match, camera)] = cached
        return clicks, motion, cached[1]

    def calibration_preview(self, match: str, camera: str, data: dict) -> dict:
        """A quick fit of the clicks the page holds, to lay the pitch over the picture. A camera that follows play:
        over the frame the page shows (`view_s`)."""
        from .calibrate import clicks_from, preview

        _, cam, size, _, _, width, height = self._calibration_parts(match, camera)
        clicks, motion, result = self._following_clicks(match, camera, data)
        if clicks is not None:
            view = float(data.get("view_s") if data.get("view_s") is not None else clicks.at_s)
            return {**preview(clicks, size, motion, view, result), "view_s": view}
        return preview(clicks_from(data, camera, width, height, str(Path(cam.file).resolve()), size), size)

    def save_calibration(self, match: str, camera: str, data: dict) -> Job:
        """The clicks written to <camera>.points.yaml (as the window would), then `calibrate --no-window` as a job:
        the fit, the pitch size measured on the players when it is not in the match file, the check pictures."""
        from .calibrate import clicks_from, preview

        config, cam, size, _, points, width, height = self._calibration_parts(match, camera)
        clicks, *_ = self._following_clicks(match, camera, data)  # refused here, with the reason, as below
        if clicks is None:
            clicks = clicks_from(data, camera, width, height, str(Path(cam.file).resolve()), size)
            preview(clicks, size)  # refused here, with the reason, rather than in the job
        clicks.save(points)
        step = Step(
            f"Calibrage ({camera})",
            self.cli("calibrate", "--match", config.path, "--camera", camera, "--no-window"),
            "calibrate",
            camera,
        )
        return self.start(match, [step], "calibrate")

    # pictures --------------------------------------------------------------------------------------------------
    def boxes(self, match: str, camera: str) -> dict:
        from .review import boxes

        run = self.run_dir(self.config(match))
        path = run / camera / "tracks.csv"
        stamp = path.stat().st_mtime
        cached = self._boxes.get((match, camera))
        if not cached or cached[0] != stamp:
            cached = (stamp, boxes(run, camera))
            self._boxes[(match, camera)] = cached
        return cached[1]

    def crop(self, match: str, camera: str, track: int, frame: int, height: int = 200) -> bytes:
        """A JPEG of a player: their box in that frame, with a little room around, dimmed (another player standing
        close by is not taken for them)."""
        import cv2
        import numpy as np

        config = self.config(match)
        video = next(c.file for c in config.cameras if c.id == camera)
        rows = self.boxes(match, camera).get(track)
        if rows is None:
            raise LookupError("no such track")
        row = rows[np.argmin(np.abs(rows[:, 0] - frame))]
        key = (match, camera, int(track), int(row[0]), int(height), str(video), self._boxes[(match, camera)][0])
        with self._crops_lock:
            kept = self._crops.get(key)
            if kept is not None:
                self._crops.move_to_end(key)
                return kept
        capture = cv2.VideoCapture(str(video))
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(row[0]))
        ok, image = capture.read()
        capture.release()
        if not ok:
            raise LookupError("frame not found")
        bx1, by1, bx2, by2 = (int(round(v)) for v in row[2:6])
        w, h = bx2 - bx1, by2 - by1
        x1, x2 = int(max(0, bx1 - 0.25 * w)), int(min(image.shape[1], bx2 + 0.25 * w))
        y1, y2 = int(max(0, by1 - 0.1 * h)), int(min(image.shape[0], by2 + 0.05 * h))
        crop = image[y1:y2, x1:x2]
        box = (slice(max(0, by1 - y1), max(0, by2 - y1)), slice(max(0, bx1 - x1), max(0, bx2 - x1)))
        person = crop[box].copy()
        crop = (crop * 0.45).astype(np.uint8)
        crop[box] = person
        scale = height / max(crop.shape[0], 1)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), height), interpolation=cv2.INTER_CUBIC)
        picture = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        with self._crops_lock:
            self._crops[key] = picture
            while len(self._crops) > CROPS_KEPT:
                self._crops.popitem(last=False)
        return picture

    def players(self, match: str, views: int = 4) -> list[dict]:
        """The players found, with a few views of each (`views` at most, taken where the player spends his time:
        review.picks): the picture, the piece of track it comes from and what the owner said of that piece (a player
        found can be several people: each view can be named on its own). `name` is the one the owner sees: the one he saved, computed or not (`computed`: the one the
        results were made with); `state` says a card he set aside ("none": not a player, "spare": one too many);
        `together`: the other players found seen at the same time as this one (id -> seconds): two people."""
        from . import cards
        from .naming import NOT_A_PLAYER, TAG
        from .review import fused_players, picks, together

        config = self.config(match)
        rows = {
            c.id: self.boxes(match, c.id)
            for c in config.cameras
            if (self.run_dir(config) / c.id / "tracks.csv").exists()
        }
        found = fused_players(self.run_dir(config))
        shown = cards.names_of(found, cards.read(self.run_dir(config)))
        seen_with = together(found, rows)
        views = max(1, min(int(views), 12))
        known = {}  # camera -> (pieces per track, {(track, piece): who})
        for camera in rows:
            try:
                _, pieces = self.people_index(match, camera)
                said = {
                    (t["track"], t["piece"]): t["who"]
                    for t in self.camera_tags(match, camera)
                    if not t["refused"] and t["piece"] is not None
                }
            except (LookupError, OSError):
                pieces, said = {}, {}
            known[camera] = (pieces, said)
        out = []
        for p in found:
            mine = []
            for v in picks(p, rows, views):
                pieces, said = known[v["camera"]]
                piece = self.piece_at(pieces, v["track"], v["time"])
                mine.append(
                    {
                        "camera": v["camera"],
                        "track": v["track"],
                        "time": v["time"],
                        "piece": piece,
                        "said": said.get((v["track"], piece)),
                        "picture": f"{API}/matches/{match}/crop?camera={v['camera']}&track={v['track']}"
                        f"&frame={v['frame']}",
                    }
                )
            name = shown.get(p["id"]) or p.get("name")
            state = {NOT_A_PLAYER: "none", cards.SPARE: "spare"}.get(name)
            out.append(
                {
                    "id": p["id"],
                    "name": None if name and name.startswith(TAG) else name,
                    "computed": p.get("name"),
                    "state": state,
                    "team": p.get("team"),
                    "role": p.get("role"),
                    "cameras": sorted(p.get("pieces", {})),
                    "views": mine,
                    "pictures": [v["picture"] for v in mine],
                    "together": seen_with.get(p["id"], {}),
                }
            )
        return out

    def player_views(self, match: str, player: str, limit: int = 24) -> list[dict]:
        """One view per piece of track of a player found, his longest pieces first chosen, in time order: to say
        which ones are not him (`tag`). Each with its picture, how long its piece lasts and what was said of it."""
        from .review import fused_players, piece_views

        config = self.config(match)
        found = next((p for p in fused_players(self.run_dir(config)) if p["id"] == player), None)
        if found is None:
            raise LookupError(tr("no such player", "ce joueur n'existe pas"))
        rows, known = {}, {}
        for camera in found.get("pieces", {}):
            if not (self.run_dir(config) / camera / "tracks.csv").exists():
                continue
            rows[camera] = self.boxes(match, camera)
            _, pieces = self.people_index(match, camera)
            tags = [t for t in self.camera_tags(match, camera) if t["piece"] is not None]
            known[camera] = (
                pieces,
                {(t["track"], t["piece"]): t["who"] for t in tags if not t["refused"]},
                {(t["track"], t["piece"]): t["who"] for t in tags if t["refused"]},
            )
        out = []
        for v in piece_views(found, rows, max(1, min(int(limit), 60))):
            pieces, said, refused = known[v["camera"]]
            piece = self.piece_at(pieces, v["track"], v["time"])
            out.append(
                {
                    **v,
                    "piece": piece,
                    "said": said.get((v["track"], piece)),
                    "refused": refused.get((v["track"], piece)),
                    "picture": f"{API}/matches/{match}/crop?camera={v['camera']}&track={v['track']}&frame={v['frame']}",
                }
            )
        return out

    # the composition: teams and players, written in the match file ------------------------------------------------
    def mark_composition(self, config) -> bool:
        """Writes runs/<match>/composition.json when the teams, players or colours changed: the teams and identities
        are then to do again (see stages). Returns whether it changed."""
        run = self.run_dir(config)
        found = {
            "teams": [
                {
                    "id": t.id,
                    "name": t.name,
                    "colour": t.colour,
                    "goalkeeper": t.goalkeeper,
                    "goalkeeper_colour": t.goalkeeper_colour,
                    "size": t.size,
                }
                for t in config.teams
            ],
            "players": [
                {"name": p.name, "team": p.team, "number": p.number, "goalkeeper": p.goalkeeper} for p in config.players
            ],
            "colours": {c.id: c.colours for c in config.cameras},
        }
        # the game, once the match file says it (a file that does not keeps the composition it had: nothing to do
        # again): who is set aside, how many players are looked for and the thresholds of the actions follow it
        if config.players_per_side is not None or config.referee is not None:
            found["game"] = {
                "players_per_side": config.players_per_side,
                "referee": config.referee,
                "referee_colour": config.referee_colour,
            }
        path = run / COMPOSITION
        text = json.dumps(found, ensure_ascii=False, sort_keys=True)
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return False
        if path.exists() or (run / "players.json").exists() or any(run.glob("*/teams.csv")):
            run.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            return True
        return False

    @staticmethod
    def say_game(block: dict, game: dict):
        """What the interface says of the game, in the `match` block of a match file: `players_per_side` (the
        players of a team on the pitch, 5 to 11; empty: not said, the key is removed), `referee` (true or false;
        None: not said, the key and the colour are left as they are) and `referee_colour` (kept only with a
        referee; empty: their colour is not known)."""
        per_side = game.get("players_per_side")
        if per_side in (None, "", 0, "0"):
            block.pop("players_per_side", None)
        else:
            try:
                block["players_per_side"] = int(per_side)
            except (TypeError, ValueError):
                block["players_per_side"] = per_side  # refused when the match file is checked, with why
        referee = game.get("referee")
        if referee is None:
            block.pop("referee", None)
            return
        block["referee"] = bool(referee)
        colour = str(game.get("referee_colour") or "").strip()
        if referee and colour:
            block["referee_colour"] = colour
        else:
            block.pop("referee_colour", None)

    def write_fiche(self, config, document: dict, why: str):
        """The match file written back (checked first), with a line saying what wrote it."""
        import yaml

        from .config import ConfigError, from_dict

        fiche = Path(config.path)
        try:
            from_dict(document, base=fiche.parent)
        except ConfigError as error:
            raise ValueError(str(error)) from None
        fiche.write_text(
            f"# NitoMatch football match file ({why}).\n"
            + yaml.safe_dump(document, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def save_composition(self, match: str, data: dict) -> dict:
        """The teams (name, colour, goalkeeper, number of players) and the players (first name, team, bib number,
        fixed goalkeeper, note) of a match, and its game when given (`game`: see `say_game`). A player renamed
        ({"name": "Léo", "was": "Leo"}) keeps what names.yaml said of them. The teams and identities are then to do
        again."""
        import yaml

        from .naming import load_names_file, save_names_file

        config = self.config(match)
        fiche = Path(config.path)
        document = yaml.safe_load(fiche.read_text(encoding="utf-8")) or {}
        old = {t["id"]: t for t in document.get("teams") or []}
        teams = []
        for t in data.get("teams") or []:
            team = dict(old.get(t.get("id"), {"id": t.get("id")}))
            team["name"] = str(t.get("name") or team.get("name") or team["id"]).strip()
            for key in ("colour", "goalkeeper_colour"):
                if t.get(key):
                    team[key] = str(t[key])
                else:
                    team.pop(key, None)
            team["goalkeeper"] = t.get("goalkeeper") or team.get("goalkeeper") or "rotating"
            if t.get("size") not in (None, "", 0, "0"):
                team["size"] = int(t["size"])
            else:
                team.pop("size", None)
            teams.append(team)
        if teams:
            document["teams"] = teams
        players, renamed = [], {}
        for player in data.get("players") or []:
            name = str(player.get("name") or "").strip()
            if not name:
                continue
            entry = {"name": name, "team": player.get("team")}
            if player.get("number") not in (None, ""):
                entry["number"] = int(player["number"])
            if player.get("goalkeeper"):
                entry["goalkeeper"] = True
            if str(player.get("note") or "").strip():
                entry["note"] = str(player["note"]).strip()
            players.append(entry)
            if player.get("was") and player["was"] != name:
                renamed[str(player["was"])] = name
        if players:
            document["players"] = players
        else:
            document.pop("players", None)
        if data.get("game") is not None:
            if not isinstance(document.get("match"), dict):
                document["match"] = {}
            self.say_game(document["match"], data["game"])
        self.write_fiche(config, document, "teams and players, written by the interface")
        if renamed:  # what names.yaml said of a player follows their new name
            run = self.run_dir(config)
            for camera in config.cameras:
                path = run / camera.id / "names.yaml"
                entries = load_names_file(path)
                if any(k in entries for k in renamed):
                    moved = {}
                    for key, values in entries.items():
                        moved.setdefault(renamed.get(key, key), []).extend(values)
                    save_names_file(path, {k: list(dict.fromkeys(v)) for k, v in moved.items()}, camera.id)
        self.mark_composition(self.config(match))
        return self.match_info(match)

    # naming on the video: every box at a moment, with who the analysis thinks it is; a tap tells who it is ----------
    def _camera(self, config, camera: str):
        found = next((c for c in config.cameras if c.id == camera), None)
        if found is None:
            raise LookupError(f"no camera {camera!r}")
        return found

    def people_index(self, match: str, camera: str):
        """Every followed box of a camera in time order (time, track, x1, y1, x2, y2, frame), and the pieces of
        teams.csv per track (first frame, last frame, first time, last time); kept while tracks.csv is the same."""
        import numpy as np

        from .teams import read

        config = self.config(match)
        folder = self.run_dir(config) / camera
        tracks = folder / "tracks.csv"
        if not tracks.exists():
            raise LookupError(
                tr(
                    "no player followed on this camera yet: run the analysis",
                    "pas encore de joueurs suivis pour cette caméra : lance l'analyse",
                )
            )
        stamp = (
            tracks.stat().st_mtime,
            (folder / "teams.csv").stat().st_mtime if (folder / "teams.csv").exists() else 0,
        )
        cached = self._people.get((match, camera))
        if not cached or cached[0] != stamp:
            rows = self.boxes(match, camera)
            every = (
                np.concatenate([np.c_[r[:, 1], np.full(len(r), t), r[:, 2:6], r[:, 0]] for t, r in rows.items()])
                if rows
                else np.zeros((0, 7))
            )
            every = every[np.argsort(every[:, 0], kind="stable")]
            pieces = {}
            for track, found in read(folder / "teams.csv").items():
                r = rows.get(track)
                if r is None:
                    continue
                pieces[track] = [
                    (
                        p["first_frame"],
                        p["last_frame"],
                        float(np.interp(p["first_frame"], r[:, 0], r[:, 1])),
                        float(np.interp(p["last_frame"], r[:, 0], r[:, 1])),
                    )
                    for p in found
                ]
            cached = (stamp, every, pieces)
            self._people[(match, camera)] = cached
        return cached[1], cached[2]

    @staticmethod
    def piece_at(pieces: dict, track: int, at: float | None) -> int | None:
        """The first frame of the piece of `track` seen at `at` seconds (its longest piece when no time)."""
        found = pieces.get(track) or []
        if not found:
            return None
        if at is None:
            return max(found, key=lambda p: p[3] - p[2])[0]
        return min(found, key=lambda p: 0 if p[2] <= at <= p[3] else min(abs(at - p[2]), abs(at - p[3])))[0]

    def camera_tags(self, match: str, camera: str) -> list[dict]:
        """What names.yaml of a camera says, line by line: {who, track, at, refused, piece}."""
        from .naming import load_names_file, parse_anchor

        config = self.config(match)
        _, pieces = self.people_index(match, camera)
        out = []
        for who, values in load_names_file(self.run_dir(config) / camera / "names.yaml").items():
            for value in values:
                try:
                    track, at = parse_anchor(value.lstrip("!"))
                except ValueError:
                    continue
                out.append(
                    {
                        "who": who,
                        "track": track,
                        "at": at,
                        "refused": value.startswith("!"),
                        "piece": self.piece_at(pieces, track, at),
                    }
                )
        return out

    def people(self, match: str, camera: str, start: float, end: float) -> dict:
        """The boxes of a camera between two moments, each with who the analysis thinks it is (players.json of the
        match, else of the camera) and what the owner said of its piece (names.yaml)."""
        from .identify import read as read_camera_players
        from .review import fused_players

        config = self.config(match)
        self._camera(config, camera)
        run = self.run_dir(config)
        every, pieces = self.people_index(match, camera)
        end = min(end, start + PEOPLE_WINDOW_S)
        part = every[(every[:, 0] >= start - 0.05) & (every[:, 0] <= end + 0.05)]
        players = fused_players(run)
        spans = {}  # track -> [(first, last, player index)]
        if players:
            listed = [(p, p.get("pieces", {}).get(camera, [])) for p in players]
        else:
            found = read_camera_players(run / camera / "players.json") or {}
            players = found.get("players", [])
            listed = [(p, p.get("pieces", [])) for p in players]
        for k, (_, mine) in enumerate(listed):
            for track, first, last in mine:
                spans.setdefault(int(track), []).append((first, last, k))
        tags = self.camera_tags(match, camera)
        said = {}
        for k, tag in enumerate(tags):
            if not tag["refused"] and tag["piece"] is not None:
                said[(tag["track"], tag["piece"])] = k
        rows = []
        for t, track, x1, y1, x2, y2, frame in part.tolist():
            track, frame = int(track), int(frame)
            who = next((k for a, b, k in spans.get(track, []) if a <= frame <= b), -1)
            piece = next((a for a, b, *_ in pieces.get(track, []) if a <= frame <= b), -1)
            rows.append(
                [
                    round(t, 2),
                    track,
                    round(x1, 1),
                    round(y1, 1),
                    round(x2, 1),
                    round(y2, 1),
                    who,
                    piece,
                    said.get((track, piece), -1),
                ]
            )
        return {
            "camera": camera,
            "start": start,
            "end": end,
            "size": self.video_size(match, camera),
            "players": [
                {
                    "id": p["id"],
                    "name": p.get("name"),
                    "number": p.get("number"),
                    "team": p.get("team"),
                    "role": p.get("role"),
                }
                for p in players
            ],
            "rows": rows,
            "tags": tags,
        }

    def tag(self, match: str, camera: str, track: int, at: float, who: str) -> list[dict]:
        """The owner says who the box of `track` at `at` seconds is: a first name, "@A" (someone of team A), "@none"
        (not a player), "!Léo" (not Léo: someone else, the analysis finds who), or "" (forget what was said of
        that piece). One line of names.yaml; whatever was said of the same piece before goes (a piece is one
        person)."""
        from .naming import NOT_A_PLAYER, TAG, load_names_file, parse_anchor, save_names_file

        config = self.config(match)
        self._camera(config, camera)
        who = str(who or "").strip()
        refused = who.startswith("!")
        who = who.lstrip("!").strip()
        teams = {t.id for t in config.teams}
        if who.startswith(TAG) and (refused or who not in {NOT_A_PLAYER} | {TAG + t for t in teams}):
            raise ValueError(tr(f"{who}: not a team", f"{who}: pas une équipe"))
        path = self.run_dir(config) / camera / "names.yaml"
        _, pieces = self.people_index(match, camera)
        piece = self.piece_at(pieces, int(track), float(at))
        with self.saying:
            entries = load_names_file(path)
            for key, values in entries.items():  # what was said of that piece goes, for or against anyone
                kept = []
                for value in values:
                    try:
                        t, a = parse_anchor(value.lstrip("!"))
                    except ValueError:
                        kept.append(value)
                        continue
                    if t != int(track) or self.piece_at(pieces, t, a) != piece:
                        kept.append(value)
                entries[key] = kept
            if who:
                entries.setdefault(who, []).append(f"{'!' if refused else ''}{int(track)}@{float(at):.1f}")
            save_names_file(path, {k: list(dict.fromkeys(v)) for k, v in entries.items() if v}, camera)
        return self.camera_tags(match, camera)

    # the colours each camera sees, group by group: the owner can say which team each one is --------------------------
    def colour_groups(self, match: str) -> list[dict]:
        """Per camera, the colour groups `teams` found (teams.csv): their colour, how long they are seen, a few
        pictures, the team they went to, and the colours the owner gave for this camera."""
        import numpy as np

        from .teams import hex_of, read

        config = self.config(match)
        run = self.run_dir(config)
        out = []
        for c in config.cameras:
            path = run / c.id / "teams.csv"
            if not path.exists():
                continue
            rows = self.boxes(match, c.id) if (run / c.id / "tracks.csv").exists() else {}
            fps = 25.0
            groups = {}
            for track, found in read(path).items():
                for p in found:
                    if p["role"] in ("sideline", "unknown") or not p["L"]:
                        continue
                    g = groups.setdefault(
                        p["group"],
                        {
                            "group": p["group"],
                            "team": p["team"],
                            "role": p["role"],
                            "labs": [],
                            "weights": [],
                            "frames": 0,
                            "pieces": [],
                        },
                    )
                    g["labs"].append([float(p["L"]), float(p["a"]), float(p["b"])])
                    g["weights"].append(p["samples"])
                    g["frames"] += p["last_frame"] - p["first_frame"] + 1
                    g["pieces"].append((p["last_frame"] - p["first_frame"], track, p["first_frame"], p["last_frame"]))
            r0 = next(iter(rows.values()), None)
            if r0 is not None and len(r0) > 1 and r0[-1, 1] > r0[0, 1]:
                fps = (r0[-1, 0] - r0[0, 0]) / (r0[-1, 1] - r0[0, 1])
            found = []
            for g in sorted(groups.values(), key=lambda g: -g["frames"]):
                lab = np.average(np.array(g["labs"]), axis=0, weights=np.maximum(g["weights"], 1))
                pictures = []
                for _, track, first, last in sorted(g["pieces"], reverse=True)[:6]:
                    pictures.append(
                        f"{API}/matches/{match}/crop?camera={c.id}&track={track}&frame={(first + last) // 2}&height=140"
                    )
                found.append(
                    {
                        "group": g["group"],
                        "team": g["team"],
                        "role": g["role"],
                        "hex": hex_of(lab),
                        "minutes": round(g["frames"] / fps / 60, 1),
                        "pieces": len(g["pieces"]),
                        "pictures": pictures,
                    }
                )
            out.append({"camera": c.id, "groups": found, "given": c.colours})
        return out

    def save_colours(self, match: str, camera: str, chosen: dict[str, str]) -> dict:
        """The owner says which team each colour group of a camera is ({group: team id, "other" for not a
        player, "" to let the analysis decide}): their colours become the camera's `colours` in the match file."""
        import yaml

        config = self.config(match)
        self._camera(config, camera)
        groups = {g["group"]: g for c in self.colour_groups(match) if c["camera"] == camera for g in c["groups"]}
        teams = {t.id for t in config.teams} | {"other"}
        colours = {}
        for group, team in chosen.items():
            if not team:
                continue
            if team not in teams or group not in groups:
                raise ValueError(
                    tr(f"{group} → {team}: unknown group or team", f"{group} → {team} : groupe ou équipe inconnus")
                )
            colours.setdefault(team, [])
            if groups[group]["hex"] not in colours[team]:
                colours[team].append(groups[group]["hex"])
        fiche = Path(config.path)
        document = yaml.safe_load(fiche.read_text(encoding="utf-8")) or {}
        for entry in document.get("cameras") or []:
            if str(entry.get("id")) == camera:
                if colours:
                    entry["colours"] = colours
                else:
                    entry.pop("colours", None)
        self.write_fiche(config, document, "colours seen by the cameras, given in the interface")
        self.mark_composition(self.config(match))
        return self.match_info(match)

    # results ---------------------------------------------------------------------------------------------------
    def positions(self, match: str) -> dict:
        from .fuse import BALL, read_positions
        from .minimap import team_colours
        from .pitch import Calibration
        from .review import fused_players

        config = self.config(match)
        run = self.run_dir(config)
        path = run / "positions.csv"
        if not path.exists():
            raise LookupError("no positions yet: run the analysis")
        found = read_positions(path, ball=True)
        fused = fused_players(run)
        roles = {p["id"]: p.get("role") for p in fused}
        worn = {p["id"]: p.get("number") for p in fused}  # the shirt numbers read on the video
        calib = Calibration.load(self.calibration_path(config, config.cameras[0]))
        colours = {k: "#%02x%02x%02x" % (v[2], v[1], v[0]) for k, v in team_colours(config).items()}
        cameras = {}
        for c in config.cameras:
            cal = Calibration.load(self.calibration_path(config, c))
            cameras[c.id] = {
                "offset_s": c.offset_s or 0.0,
                "position": [round(float(v), 2) for v in cal.model.position()[:2]],
                "video_url": f"{API}/matches/{match}/video/{c.id}",
            }
        players = {
            pid: {
                "name": p["name"],
                "number": worn.get(pid),
                "team": p["team"],
                "role": roles.get(pid),
                "rows": [[round(float(t), 2), round(float(x), 2), round(float(y), 2)] for t, x, y in p["rows"]],
            }
            for pid, p in found.items()
            if pid != BALL
        }
        ball = [
            [round(float(t), 2), round(float(x), 2), round(float(y), 2)]
            for t, x, y in found.get(BALL, {}).get("rows", [])
        ]
        return {
            "pitch": {"length_m": calib.length_m, "width_m": calib.width_m, "goal_width_m": calib.goal_width_m},
            "teams": [{"id": t.id, "name": t.name} for t in config.teams],
            "colours": colours,
            "cameras": cameras,
            "players": players,
            "ball": ball,
            "events": self.actions(match),
        }

    def actions(self, match: str) -> list[dict]:
        """The actions computed last (events.json), as the video screen lists them: read again alone after a
        correction, without the positions."""
        path = self.run_dir(self.config(match)) / "events.json"
        events = json.loads(path.read_text(encoding="utf-8")).get("events", []) if path.exists() else []
        return [{k: v for k, v in e.items() if k != "name"} for e in events]

    def results(self, match: str) -> dict:
        from .review import pending, timeline

        config = self.config(match)
        run = self.run_dir(config)
        path = run / "match.json"
        if not path.exists():
            raise LookupError("no results yet: run the analysis")
        document = json.loads(path.read_text(encoding="utf-8"))
        from .review import fused_players

        roles = {p["id"]: p.get("role") for p in fused_players(run)}
        for p in document.get("players", []):
            p["role"] = roles.get(p["id"])
        return {
            "match": document,
            "timeline": timeline(run),
            "name": config.name,
            "date": config.date,
            "teams": [{"id": t.id, "name": t.name} for t in config.teams],
            "pending": pending(run),
        }

    def file(self, match: str, relative: str) -> Path:
        run = self.run_dir(self.config(match)).resolve()
        path = (run / relative).resolve()
        if run not in path.parents or not path.is_file():
            raise LookupError("no such file")
        return path

    # what the interface asks in one go -----------------------------------------------------------------------
    def state(self) -> dict:
        """The computer (graphics card, detection profile, ffmpeg) and the jobs running now."""
        from .hardware import pick_profile, system_info

        info = system_info()
        profile = pick_profile(info["accelerated"], info["vram_gb"])
        return {
            "gpu": info["gpu"],
            "profile": profile.name,
            "ffmpeg": bool(info["ffmpeg"]),
            "jobs": [j.to_json() for j in self.jobs.values() if j.state in ("waiting", "running")],
        }

    def analyse(self, match: str, redo=(), minimap: bool = False, video_lang: str | None = None) -> Job:
        """Takes the analysis up where it is: only the steps not done (see stages), plus those asked again."""
        steps = self.plan(match, set(redo or ()), minimap, video_lang)
        if not steps:
            raise ValueError(
                tr(
                    "everything is up to date: tick a step to run it again if needed",
                    "tout est déjà à jour : coche une étape à refaire si besoin",
                )
            )
        return self.start(match, steps, "analyse")

    def stages_view(self, match: str, redo=(), minimap: bool = False) -> list[dict]:
        return [{k: v for k, v in s.items() if k != "build"} for s in self.stages(match, set(redo or ()), minimap)]

    def job(self, job_id: str) -> Job:
        found = self.jobs.get(job_id)
        if not found:
            raise LookupError("no such job")
        return found

    def camera_video(self, match: str, camera: str, original: bool = False) -> Path:
        """A camera's video; `original`: before any cut."""
        config = self.config(match)
        found = next((c for c in config.cameras if c.id == camera), None)
        path = None if found is None else Path((found.source or found.file) if original else found.file)
        if path is None or not path.exists():
            raise LookupError("no such video")
        return path

    def questions(self, match: str) -> dict:
        """The questions the analysis asks, each with the moment of doubt: the camera's video around it and the
        player's box to follow on it."""
        from .review import pending, questions

        config = self.config(match)
        run = self.run_dir(config)
        found = questions(run, config)
        sizes = {}
        for q in found:
            q["picture"] = f"{API}/matches/{match}/crop?camera={q['camera']}&track={q['track']}&frame={q['frame']}"
            q["video_url"] = f"{API}/matches/{match}/video/{q['camera']}"
            if q["camera"] not in sizes:
                sizes[q["camera"]] = self.video_size(match, q["camera"])
            q["size"] = sizes[q["camera"]]
            rows = self.boxes(match, q["camera"]).get(q["track"])
            near = (
                rows[(rows[:, 1] >= q["time"] - DOUBT_CLIP_S) & (rows[:, 1] <= q["time"] + DOUBT_CLIP_S)][::2]
                if rows is not None
                else []
            )
            q["boxes"] = [[round(float(r[1]), 2), *(round(float(v), 1) for v in r[2:6])] for r in near]
            q["clip"] = [max(0.0, q["time"] - DOUBT_CLIP_S + 1), q["time"] + DOUBT_CLIP_S - 1]
        return {"questions": found, "pending": pending(run)}

    def answer(self, match: str, answers: list[dict]) -> int:
        """Answers saved in names.yaml (recomputed when the owner asks)."""
        from .review import apply_answer

        config = self.config(match)
        for a in answers:
            apply_answer(self.run_dir(config), config, a["question"], a["choice"])
        return len(answers)

    def undo_answer(self, match: str, question: dict, choice) -> dict:
        from .review import pending, undo_answer

        config = self.config(match)
        run = self.run_dir(config)
        undo_answer(run, config, question, choice)
        return {"ok": True, "pending": pending(run)}

    def skip_question(self, match: str, question_id: str, back: bool = False) -> dict:
        from .review import skip_question

        skip_question(self.run_dir(self.config(match)), question_id, back=back)
        return {"ok": True}

    def save_names(self, match: str, names: dict, recompute: bool = True) -> Job | dict:
        """The first names the owner gives the players found (id -> name: review.apply_names), then the results
        computed again with them; or only saved (`recompute` false: the owner names them one by one, and computes
        once at the end): {"saved", "pending"}."""
        from .review import apply_names, pending

        config = self.config(match)
        run = self.run_dir(config)
        if not recompute:
            if any(j.match == match and j.state in ("waiting", "running") for j in list(self.jobs.values())):
                raise RuntimeError(
                    tr(
                        "this match is being computed: wait for it to end before naming",
                        "ce match est en calcul : attends qu'il finisse avant de nommer",
                    )
                )
            with self.saying:
                return {"saved": apply_names(run, config, names or {}), "pending": pending(run)}
        with self.saying:
            apply_names(run, config, names or {})
        return self.start(match, self.recompute(match), "names")

    def tag_and_pending(self, match: str, camera: str, track: int, at: float, who) -> dict:
        """Who a box is, saved in names.yaml; recomputed when the owner asks."""
        from .review import pending

        tags = self.tag(match, camera, track, at, who)
        return {"tags": tags, "pending": pending(self.run_dir(self.config(match)))}

    def minimap(
        self,
        match: str,
        camera: str | None = None,
        start: float = 0.0,
        duration: float | None = None,
        video_lang: str | None = None,
    ) -> Job:
        """A video of a camera with the top view drawn on it, as a job; its result is the file's address. Its texts
        are in `video_lang` (the job's language when None)."""
        config = self.config(match)
        run = self.run_dir(config)
        camera = camera or config.cameras[0].id
        name = f"minimap-{camera}-{int(start)}s" + (f"-{int(duration)}s" if duration else "") + ".mp4"
        args = ["minimap", run, "--match", config.path, "--camera", camera, "--start", start, "-o", run / name]
        if duration:
            args += ["--duration", float(duration)]
        if video_lang:
            args += ["--lang", video_lang]
        video = next((c.file for c in config.cameras if c.id == camera), None)
        frames, total = self.length(video) if video else (None, None)
        seconds = float(duration) if duration else (max(0.0, total - start) if total else None)
        if total and seconds:
            seconds = min(seconds, max(0.0, total - start))
        count = int(seconds * frames / total) if frames and total and seconds else None
        job = self.start(
            match,
            [Step(f"Top view video ({camera})", self.cli(*args), "minimap", camera, seconds, total_frames=count)],
            "minimap",
        )
        job.result = f"{API}/matches/{match}/files/{name}"
        return job

    def check_video(self, path: str) -> dict:
        """Is this video good enough? The checks of the `check` step, and the detection time on this computer."""
        from .check import advice
        from .video import probe_any

        video = self.safe_video(path)
        return {"path": path, "name": video.name, **advice(probe_any(video), machine().get("profile"))}

    @property
    def uploads(self) -> Path:
        return self.root / "videos"

    def disk(self) -> dict:
        """Room left for videos sent from the browser (the margin kept for the analysis taken off)."""
        self.uploads.mkdir(parents=True, exist_ok=True)
        return {
            "free_bytes": max(0, shutil.disk_usage(self.uploads).free - UPLOAD_MARGIN),
            "video_folders": [str(f) for f in self.video_folders],
        }

    def upload_target(self, name: str, size: int) -> tuple[Path, Path]:
        """Where a video sent from the browser goes, and the name it has while it is being written (not listed as
        a video until complete). A copy that cannot fit is refused before it starts: it would fill the disk and
        stop halfway. A video of another disk is better used where it is (NITOMATCH_VIDEOS)."""
        name = re.sub(r"[^\w.\- ]+", "_", Path(name or "video.mp4").name)
        if Path(name).suffix.lower() not in VIDEO_SUFFIXES:
            raise ValueError(tr("send a video file (mp4, mov, avi, mkv)", "envoie une vidéo (mp4, mov, avi, mkv)"))
        self.uploads.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.uploads).free
        if size + UPLOAD_MARGIN > free:
            room = max(0, free - UPLOAD_MARGIN) / 1e9
            raise ValueError(
                tr(
                    f"not enough room on the data disk: {size / 1e9:.1f} GB to copy, {room:.1f} GB free. If the video "
                    "is on another disk, give its folder to NitoMatch (NITOMATCH_VIDEOS): it is then offered without "
                    "being copied.",
                    f"pas assez de place sur le disque des données : {size / 1e9:.1f} Go à copier, {room:.1f} Go "
                    "disponibles. Si la vidéo est sur un autre disque, donne son dossier à NitoMatch "
                    "(NITOMATCH_VIDEOS) : elle est alors proposée sans être copiée.",
                )
            )
        target = self.uploads / name
        return target, target.with_name(target.name + ".part")

    def uploaded(self, target: Path) -> dict:
        return {"path": str(target.relative_to(self.root)).replace("\\", "/"), "name": target.name}
