"""The volleyball application behind the web interface: matches, their analysis, their court marked, their
results corrected, the videos made of them. No HTTP here (see api.py): every method takes and returns plain
data, so that it can be tested without a server.

A *match* is one video of a volleyball match (or a set, a training game) with what the owner says of it: the two
teams, the court and its net, the level. Each has its folder, `matches/<id>/`:

    info.json        what the owner said: name, date, level, court, teams, players' names, where the video is
    detections.npz   the players and the ball on every frame read (analyse.detect): the long step, done once
    views/<n>.json   the court marked on view n: the clicks as the interface sent them, and the camera they give
    review.json      what the owner corrected: {"corrections": [...]}
    lineup.json      the players the owner confirmed (optional): {"moments": {view: {frame, players, others}}}
    hud.json         the match's HUD (optional): what its videos show and how (the options of a video, its scope
                     aside); a video asked without some option takes it from here
    match.json       the results (analyse.build): rallies, touches, statistics, advice, highlights
    renders/         the videos made of the match (<name>.mp4), each with its options (<name>.json)

The long steps run in the background (jobs.py), one at a time on the computer whatever the sport. Everything
after the detection takes seconds: it is done again, while the owner waits, each time they mark the court or
correct a rally (`rebuild`).

The engine is one module, analyse.py: this file only calls it.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
import uuid
from datetime import date
from pathlib import Path

from nitobad.pace import StepPace

from . import library
from .i18n import lang, tr
from .jobs import Job, Step, kill_tree, run_job, slug
from .library import Library

from . import analyse

API = "/api/volleyball"  # where api.py serves this application: the addresses it gives start there
DETECTIONS, RESULTS, INFO, REVIEW = "detections.npz", "match.json", "info.json", "review.json"
LINEUP = "lineup.json"
HUD = "hud.json"
LINEUP_MOST = 8  # players of a team on one picture of the line-up at most (six, the libero, one to spare)
WINDOW_S = 40.0  # the interface asks what to draw for at most this many seconds of video at once
REBUILD_NOW_S = 45.0  # of video: past it, finding the rallies again takes too long to make a request wait
SETTINGS = ("name", "date", "level", "court", "teams", "players")
LEVELS = ("beginner", "club", "competitive", "pro")
COURTS = ("indoor", "beach")
NETS = ("men", "women", "mixed")
NET_M = (1.5, 3.0)  # a net height given in metres is between these
TEAMS = ("A", "B")
# the two versions of the analysis, each shown as a sport of its own: vB ours (the default), vA bokc's tracker
# and ball model (bokc.py); a match keeps the one it was created with
ENGINES = ("vb", "va")
COLOURS = {"A": "#f2b705", "B": "#1f6feb"}
COLOUR = re.compile(r"^#[0-9a-fA-F]{6}$")
PLAYER = re.compile(r"^[AB](?:[1-9]|1[0-9])$")
SCOPES = ("match", "rallies", "highlights")
SWITCHES = {  # what a video shows, and whether it does when nothing is said
    "score": True,
    "court": True,
    "players": True,
    "names": True,
    "ball_trail": True,
    "arrows": False,
    "touches": True,
    "speed": True,
    "titles": True,
    # the details of each of the above (shown when it is)
    "sets": True,  # scoreboard: the sets won
    "serving": True,  # scoreboard: who serves
    "rings": True,  # players: the ring at their feet
    "numbers": True,  # players: the shirt number in their tag
    "trail": True,  # ball: its trail
    "plan_players": True,  # plan: the players' dots
    "plan_ball": True,  # plan: the ball
}
LOOKS = {"scale": (0.6, 1.6, 1.0), "opacity": (0.2, 1.0, 1.0)}  # how big and how opaque: lowest, highest, default
CORNERS = ("TL", "TR", "BL", "BR")
# the corners of the scoreboard, of the plan of the court and of the club's logo and name
PLACES = {"score_pos": "TL", "plan_pos": "BR", "logo_pos": "TR"}
THEMES = ("esport", "broadcast", "minimal")
HUD_COLOURS = {"accent": "#4fd8ff", "panel": "#0e1822", "text": "#f5f5f5", "ball_color": "#ffdc3c"}
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
ASSET = re.compile(r"^[0-9a-f]{0,32}$")
TEMPLATES = "hud_templates.json"  # the HUDs saved by name, in the volleyball folder
TEMPLATE_NAME = 40


def engine():
    """The engine (analyse.py). Tests put a fake in its place: `app.analyse = fake`."""
    if analyse is None:
        raise RuntimeError(tr("engine_missing"))
    return analyse


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, document) -> None:
    """Written under another name and renamed when complete: a file that exists is whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    part.replace(path)


class App:
    def __init__(self, root: Path, videos=(), videos_read_only: bool = False):
        self.root = Path(root).resolve()
        self.library = Library(self.root, videos, videos_read_only)  # where the videos are, how they are received
        self.video_folders = self.library.video_folders
        self.jobs: dict[str, Job] = {}
        self.pace = StepPace(self.root / "pace.json")
        self.busy = None  # the other sports share the graphics card: says whether one of them is analysing
        self.lock = threading.Lock()
        self.computing_lock = threading.Lock()  # one `rebuild` at a time
        self._summaries = {}  # match -> (mtime of match.json, summary)
        self._pictures = {}  # (match, view, enhanced) -> (stamp, JPEG)

    # ---- matches ------------------------------------------------------------------------------------------------
    @property
    def matches_dir(self) -> Path:
        return self.root / "matches"

    def folder(self, match: str) -> Path:
        folder = self.matches_dir / slug(match or "")
        if not match or slug(match) != match or not (folder / INFO).is_file():
            raise LookupError(tr("no_match", match=match))
        return folder

    def read_info(self, match: str) -> dict:
        return self._whole(_read(self.folder(match) / INFO), match)

    @staticmethod
    def _whole(info: dict, match: str) -> dict:
        """A match file with everything the rest of the code reads (one written by hand may miss some)."""
        teams = info.get("teams") or {}
        return {
            **info,
            "id": match,
            "name": info.get("name") or match,
            "date": info.get("date"),
            "level": info.get("level") if info.get("level") in LEVELS else None,
            "court": {"kind": "indoor", "net": "men", **(info.get("court") or {})},
            "teams": {
                team: {"name": tr(f"team_{team.lower()}"), "color": COLOURS[team], **(teams.get(team) or {})}
                for team in TEAMS
            },
            "players": info.get("players") or {},
            "engine": info.get("engine") if info.get("engine") in ENGINES else "vb",
        }

    def write_info(self, match: str, info: dict) -> None:
        _write(self.folder(match) / INFO, info)

    def video(self, match: str) -> Path:
        path = str(self.read_info(match).get("video") or "")
        try:
            return self.library.safe_video(path)
        except ValueError:
            # the data folder was moved (another disk, Docker): the same video, where the library has it now
            found = self.library.named(Path(path).name)
            if found:
                return self.library.safe_video(found)
            raise LookupError(tr("video_gone", path=path)) from None

    def status(self, folder: Path) -> str:
        """Where a match is: "new", "detected" (the video is read, no results yet: the court is not marked) or
        "analysed" (results)."""
        if (folder / RESULTS).is_file():
            return "analysed"
        return "detected" if (folder / DETECTIONS).is_file() else "new"

    def running(self, match: str) -> Job | None:
        return next((j for j in list(self.jobs.values()) if j.match == match and j.active), None)

    def summary(self, folder: Path) -> dict | None:
        """The few figures of a match shown in the list."""
        path = folder / RESULTS
        if not path.is_file():
            return None
        stamp = path.stat().st_mtime
        cached = self._summaries.get(folder.name)
        if cached and cached[0] == stamp:
            return cached[1]
        try:
            document = _read(path)
            score = document["match"]["score"]
            rallies = [e for e in document.get("events", []) if e.get("type") == "rally" and not e.get("ignored")]
            lengths = [e["duration_s"] for e in rallies if _number(e.get("duration_s"))]
            found = {
                "score": {team: int(score["points"].get(team) or 0) for team in TEAMS},
                "sets": list(score.get("sets") or []),
                "rallies": len(rallies),
                "longest_rally_s": max(lengths) if lengths else None,
            }
        except (ValueError, KeyError, TypeError, AttributeError):
            found = None
        self._summaries[folder.name] = (stamp, found)
        return found

    def _card(self, match: str, info: dict, folder: Path) -> dict:
        return {
            "id": match,
            "name": info["name"],
            "date": info["date"],
            "teams": info["teams"],
            "status": self.status(folder),
            "engine": info["engine"],
        }

    def matches(self) -> list[dict]:
        out = []
        for path in sorted(self.matches_dir.glob(f"*/{INFO}")):
            match = path.parent.name
            try:
                info = self._whole(_read(path), match)
            except ValueError:
                continue
            job = self.running(match)
            card = {
                **self._card(match, info, path.parent),
                "video": Path(str(info.get("video") or "")).name or None,
                "job": job.id if job else None,
                "summary": self.summary(path.parent),
            }
            out.append((info["date"] or "", str(info.get("created") or ""), match, card))
        return [card for *_, card in sorted(out, key=lambda item: item[:3], reverse=True)]

    def facts(self, match: str) -> dict:
        """{"fps", "size", "duration_s", "views"} of a match: what the detection found, else what the video file
        says, with the one view there is before the video is read (0: its first picture)."""
        folder = self.folder(match)
        found = engine().facts(folder) if (folder / DETECTIONS).is_file() else None
        if found is not None:
            return found
        try:
            video = self.library.facts(self.video(match))
        except LookupError:
            video = {"fps": None, "size": None, "duration_s": None}
        return {
            "fps": video["fps"],
            "size": video["size"],
            "duration_s": video["duration_s"],
            "views": [{"id": 0, "at_s": 0.0, "seconds": None, "share": None}],
        }

    def info(self, match: str) -> dict:
        """A match as the interface shows it: what was said of it, where its analysis is, its views."""
        folder = self.folder(match)
        info = self.read_info(match)
        facts = self.facts(match)
        job = self.running(match)
        views = []
        for view in facts["views"]:
            saved = self._saved_view(folder, view["id"])
            fit = (saved or {}).get("fit") or {}
            views.append(
                {
                    "id": view["id"],
                    "at_s": view.get("at_s") or 0.0,
                    "seconds": view.get("seconds"),
                    "share": view.get("share"),
                    "marked": saved is not None,
                    "rms_px": fit.get("rms_px"),
                    "quality": fit.get("quality"),
                }
            )
        path = str(info.get("video") or "")
        return {
            **self._card(match, info, folder),
            "level": info["level"],
            "court": info["court"],
            "players": info["players"],
            "video": {"name": Path(path).name or None, "path": path, "url": f"{API}/matches/{match}/video"},
            "job": job.to_json() if job else None,
            "fps": facts["fps"],
            "size": facts["size"],
            "duration_s": facts["duration_s"],
            "views": views,
            "corrections": self.corrections(match),
        }

    @staticmethod
    def _said(data: dict, before: dict) -> dict:
        """What a form says of a match, checked, over what was said before: name, date, level, court {kind, net},
        teams {A: {name, color}, B: ...}, players {A1: {name, number}...} (the whole map: a player left out, or
        given without name nor number, is forgotten)."""
        out = dict(before)
        if "name" in data:
            name = str(data.get("name") or "").strip()
            if not name:
                raise ValueError(tr("name_needed"))
            out["name"] = name[:80]
        if "date" in data:
            try:
                out["date"] = date.fromisoformat(str(data["date"])).isoformat() if data["date"] else None
            except ValueError:
                raise ValueError(tr("bad_date")) from None
        if "level" in data:
            level = data.get("level") or None
            if level is not None and level not in LEVELS:
                raise ValueError(tr("bad_level", level=level))
            out["level"] = level
        if "court" in data:
            court = {**(before.get("court") or {}), **(data.get("court") or {})}
            kind, net = court.get("kind") or "indoor", court.get("net") or "men"
            if isinstance(net, str) and net not in NETS:
                try:
                    net = float(net.replace(",", "."))
                except ValueError:
                    raise ValueError(tr("bad_court")) from None
            if kind not in COURTS or not (net in NETS or (_number(net) and NET_M[0] <= net <= NET_M[1])):
                raise ValueError(tr("bad_court"))
            out["court"] = {"kind": kind, "net": net if net in NETS else round(float(net), 3)}
        if "teams" in data:
            teams = {team: dict((before.get("teams") or {}).get(team) or {}) for team in TEAMS}
            for team in TEAMS:
                given = (data.get("teams") or {}).get(team) or {}
                if "name" in given:
                    teams[team]["name"] = str(given.get("name") or "").strip()[:60] or tr(f"team_{team.lower()}")
                if given.get("color"):
                    if not COLOUR.match(str(given["color"])):
                        raise ValueError(tr("bad_colour", colour=given["color"]))
                    teams[team]["color"] = str(given["color"]).lower()
            out["teams"] = teams
        if "players" in data:
            players = {}
            for player, given in (data.get("players") or {}).items():
                if not PLAYER.match(str(player)):
                    raise ValueError(tr("bad_player", player=player))
                given = given or {}
                name = str(given.get("name") or "").strip()[:60] or None
                number = given.get("number")
                try:
                    number = int(number) if number not in (None, "") else None
                except (TypeError, ValueError):
                    number = None
                if name is not None or number is not None:
                    players[player] = {"name": name, "number": number}
            out["players"] = players
        return out

    def create(self, data: dict) -> str:
        """A new match from {name, video (path), date, level, court, teams, engine ("vb" when not said)}: its id."""
        video = self.library.safe_video(str(data.get("video") or ""))
        version = data.get("engine") or "vb"
        if version not in ENGINES:
            raise ValueError(tr("bad_engine", engine=version))
        start = {
            "level": None,
            "court": {"kind": "indoor", "net": "men"},
            "teams": {team: {"name": tr(f"team_{team.lower()}"), "color": COLOURS[team]} for team in TEAMS},
            "players": {},
        }
        given = {key: data[key] for key in SETTINGS if key in data and key != "players"}
        said = self._said({**given, "name": data.get("name") or video.stem}, start)
        base = slug(said["name"])
        with self.lock:
            match, number = base, 1
            while (self.matches_dir / match).exists():
                number += 1
                match = f"{base}-{number}"
            folder = self.matches_dir / match
            folder.mkdir(parents=True)
            info = {
                "id": match,
                **said,
                "date": said.get("date") or date.today().isoformat(),
                "video": video.as_posix(),
                "engine": version,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            (folder / INFO).write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        return match

    def update(self, match: str, data: dict) -> dict:
        """Changes what was said of a match (any of name, date, level, court, teams, players); the results
        follow: computed again when the court changed, else only told again."""
        before = self.read_info(match)
        after = self._said({key: value for key, value in data.items() if key in SETTINGS}, before)
        self.write_info(match, after)
        if after["court"] != before["court"]:
            self._refit(match)  # the same clicks, on another court
            self.follow(match)
        elif any(after.get(key) != before.get(key) for key in SETTINGS):
            self.rebuild(match, fast=True)
        return self.info(match)

    def delete(self, match: str) -> None:
        """Removes a match from NitoMatch: what was said of it, what the analysis wrote, the videos made of it.
        Its own video stays where it is."""
        folder = self.folder(match)
        if self.running(match):
            raise RuntimeError(tr("stop_first"))
        shutil.rmtree(folder)
        self._forget(match)

    def _forget(self, match: str) -> None:
        self._summaries.pop(match, None)
        for key in [key for key in self._pictures if key[0] == match]:
            self._pictures.pop(key, None)

    # ---- analysis -----------------------------------------------------------------------------------------------
    def cli(self, *args) -> list[str]:
        # -u: lines arrive as they are printed (progress), not in blocks at the end
        return [sys.executable, "-u", "-m", "nitomatch.sports.volleyball", *map(str, args)]

    def results_step(self, match: str) -> Step:
        """The step that makes the results from what was detected (no video needed)."""

        def build(job: Job):
            while True:  # again when a court was marked while it ran: the results are those of the marks kept
                marks = self._marks(match)
                if self.rebuild(match, job.say) is None:
                    job.say(tr("court_not_marked"))
                if marks == self._marks(match):
                    break

        return Step(tr("step_build"), build, "results")

    def steps(self, match: str, redo: bool = False) -> list[Step]:
        folder, video = self.folder(match), self.video(match)
        frames, seconds = self.library.length(video)
        steps = []
        if redo or not (folder / DETECTIONS).is_file():
            steps.append(
                Step(
                    tr("step_detect"),
                    self.cli("detect", video, folder),
                    "detect",
                    video_s=seconds,
                    total_frames=frames,
                )
            )
        elif video.is_file():
            if getattr(engine(), "bokc_wanted", lambda folder: False)(folder):
                # a vA match (bokc.py) detected before his tracker and ball model read the video: they read it now
                steps.append(Step(tr("step_va"), self.cli("bokc", video, folder), "bokc"))
            if getattr(engine(), "numbers_wanted", lambda folder: False)(folder):
                # analysed before the shirt numbers could be read (or with another reader): only they are read
                steps.append(Step(tr("step_numbers"), self.cli("numbers", video, folder), "numbers"))
        steps.append(self.results_step(match))
        return steps

    def start(self, match: str, steps: list[Step], kind: str, result: str | None = None, on_stop=None) -> Job:
        """Runs `steps` in the background, one job at a time on this computer whatever the sport."""
        folder = self.folder(match)
        with self.lock:
            if any(j.active for j in self.jobs.values()):
                raise RuntimeError(tr("already_running"))
            if self.busy is not None and self.busy():
                raise RuntimeError(tr("other_sport_running"))
            job = Job(
                uuid.uuid4().hex[:8],
                match,
                kind,
                steps,
                folder,
                lang=lang(),
                result=result,
                on_stop=on_stop,
                pace=self.pace,
            )
            self.jobs[job.id] = job
        threading.Thread(target=run_job, args=(job,), daemon=True).start()
        return job

    def analyse(self, match: str, redo: bool = False) -> Job:
        """Starts (or takes up) the analysis of a match, in the background: the video is read (once, unless
        `redo`), then the results are made."""
        return self.start(match, self.steps(match, redo), "analysis")

    def computing(self) -> bool:
        """Is something being computed, or about to? (the other sports wait for the graphics card)"""
        return self.computing_lock.locked() or any(j.active for j in list(self.jobs.values()))

    def job(self, job_id: str) -> Job:
        found = self.jobs.get(job_id)
        if not found:
            raise LookupError(tr("no_job"))
        return found

    def cancel(self, job_id: str) -> Job:
        job = self.job(job_id)
        if job.active:
            job.cancelled = True
            if job.process is not None:
                kill_tree(job.process)
        return job

    def state(self) -> dict:
        """The computer (graphics card, ffmpeg) and the jobs running now."""
        return {
            "gpu": library.gpu(),
            "ffmpeg": bool(library.ffmpeg()),
            "jobs": [j.to_json() for j in list(self.jobs.values()) if j.active],
        }

    def rebuild(self, match: str, say=None, fast: bool = False) -> dict | None:
        """The results again, from what was detected and what the owner says now; `fast`: only what they
        corrected or named is applied again (analyse.rescore). None before the detection, and while no view is
        marked."""
        folder = self.folder(match)
        if not (folder / DETECTIONS).is_file():
            return None
        with self.computing_lock:
            document = engine().rescore(folder) if fast else engine().build(folder, say or (lambda line: None))
        self._summaries.pop(match, None)
        return document

    def _marks(self, match: str) -> list:
        """What says whether the marked courts changed: each view's file and when it was written."""
        folder = self.folder(match)
        said = [*(folder / "views").glob("*.json"), folder / LINEUP]
        return sorted((path.name, path.stat().st_mtime_ns) for path in said if path.is_file())

    def follow(self, match: str) -> Job | None:
        """The results again after a court changed. A short video is computed at once. A long one takes
        minutes: it is computed in the background, as a job the interface follows like an analysis (given
        back); when this match is being analysed already, its results are made with the marks as they are at
        the end."""
        folder = self.folder(match)
        if not (folder / DETECTIONS).is_file():
            return None
        facts = engine().facts(folder) or {}
        if float(facts.get("duration_s") or 0.0) > REBUILD_NOW_S:
            try:
                return self.start(match, [self.results_step(match)], "analysis")
            except RuntimeError:  # something is being computed here
                if any(j.active and j.match == match and j.kind == "analysis" for j in list(self.jobs.values())):
                    return None
        self.rebuild(match)
        return None

    def results(self, match: str) -> dict:
        path = self.folder(match) / RESULTS
        if not path.is_file():
            raise LookupError(tr("not_analysed"))
        return _read(path)

    # ---- what the owner corrects ----------------------------------------------------------------------------------
    def corrections(self, match: str) -> list[dict]:
        path = self.folder(match) / REVIEW
        try:
            found = _read(path).get("corrections") if path.is_file() else []
        except (ValueError, AttributeError):
            found = []
        return found if isinstance(found, list) else []

    def save_review(self, match: str, data: dict) -> dict:
        """Saves the owner's corrections ({corrections: [...]}: the list replaces the one saved) and gives the
        match and its results again. A correction names a rally by its start time ({t, set: {...}}), adds one
        ({t, add: {...}}) or names a touch by its time ({touch, set: {...}})."""
        folder = self.folder(match)
        if not isinstance(data.get("corrections"), list):
            raise ValueError(tr("bad_review"))
        kept = []
        for item in data["corrections"]:
            if not isinstance(item, dict):
                continue
            if _number(item.get("touch")) and isinstance(item.get("set"), dict):
                kept.append({"touch": float(item["touch"]), "set": item["set"]})
            elif _number(item.get("t")) and isinstance(item.get("set"), dict):
                kept.append({"t": float(item["t"]), "set": item["set"]})
            elif _number(item.get("t")) and isinstance(item.get("add"), dict):
                kept.append({"t": float(item["t"]), "add": item["add"]})
        _write(folder / REVIEW, {"corrections": kept})
        results = self.rebuild(match, fast=True)
        if results is None and (folder / RESULTS).is_file():
            results = _read(folder / RESULTS)
        return {"match": self.info(match), "results": results}

    # ---- the line-up: the players confirmed on a picture (optional) -------------------------------------------------
    def saved_lineup(self, match: str) -> dict:
        path = self.folder(match) / LINEUP
        try:
            found = _read(path) if path.is_file() else {}
        except ValueError:
            found = {}
        moments = found.get("moments") if isinstance(found, dict) else None
        return {"moments": moments if isinstance(moments, dict) else {}}

    def lineup(self, match: str, t: float) -> dict:
        """Everybody seen on the picture nearest to `t`, with the player the analysis made of each one (null:
        not a player), and the moments of the line-up saved (one per view at most)."""
        folder = self.folder(match)
        seen = engine().lineup_at(folder, float(t)) if (folder / DETECTIONS).is_file() else None
        if seen is None:
            raise RuntimeError(tr("not_analysed"))
        saved = self.saved_lineup(match)["moments"]
        fps = self.facts(match)["fps"] or 30.0
        return {
            **seen,
            "saved": [
                {"view": int(view), "frame": int(m["frame"]), "t": round(int(m["frame"]) / fps, 3)}
                for view, m in sorted(saved.items(), key=lambda item: int(item[0]))
            ],
        }

    def save_lineup(self, match: str, data: dict) -> dict:
        """Saves who plays on one picture ({view, frame, players: [{box, id}], others: [{box}]}: it replaces
        what was said on that view) and computes the results again (`follow`). The people of the picture left
        out of both lists are left to the analysis."""
        folder = self.folder(match)
        if not (folder / DETECTIONS).is_file():
            raise RuntimeError(tr("not_analysed"))

        def box(value) -> list[float]:
            if not isinstance(value, list | tuple) or len(value) != 4 or not all(_number(v) for v in value):
                raise ValueError(tr("bad_lineup"))
            x1, y1, x2, y2 = (float(v) for v in value)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(tr("bad_lineup"))
            return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]

        view, frame = data.get("view"), data.get("frame")
        if not _number(view) or not _number(frame) or frame < 0 or view < 0:
            raise ValueError(tr("bad_lineup"))
        players, ids = [], set()
        for item in data.get("players") or []:
            label = item.get("id") if isinstance(item, dict) else None
            if not isinstance(label, str) or not PLAYER.match(label) or label in ids:
                raise ValueError(tr("bad_lineup"))
            ids.add(label)
            players.append({"box": box(item.get("box")), "id": label})
        for team in TEAMS:
            if sum(label[0] == team for label in ids) > LINEUP_MOST:
                raise ValueError(tr("lineup_too_many", n=LINEUP_MOST))
        others = [
            {"box": box(item.get("box") if isinstance(item, dict) else None)} for item in data.get("others") or []
        ]
        moments = self.saved_lineup(match)["moments"]
        if players or others:
            moments[str(int(view))] = {"frame": int(frame), "players": players, "others": others}
        else:
            moments.pop(str(int(view)), None)
        if moments:
            _write(folder / LINEUP, {"moments": moments})
        else:
            (folder / LINEUP).unlink(missing_ok=True)
        job = self.follow(match)
        return {"job": job.to_json() if job else None, "match": self.info(match)}

    def clear_lineup(self, match: str) -> dict:
        """Back to the analysis alone: the line-up is forgotten and the results computed again."""
        (self.folder(match) / LINEUP).unlink(missing_ok=True)
        job = self.follow(match)
        return {"job": job.to_json() if job else None, "match": self.info(match)}

    # ---- the court, marked on a view ------------------------------------------------------------------------------
    def _view(self, match: str, view: int) -> dict:
        found = next((v for v in self.facts(match)["views"] if v["id"] == view), None)
        if found is None:
            raise LookupError(tr("no_view", view=view))
        return found

    @staticmethod
    def _saved_view(folder: Path, view: int) -> dict | None:
        path = folder / "views" / f"{int(view)}.json"
        try:
            found = _read(path) if path.is_file() else None
        except ValueError:
            return None
        return found if isinstance(found, dict) else None

    @staticmethod
    def _clicks(data: dict) -> dict:
        """The clicks of the marking screen, checked: {points: {name: [x, y]}, lines: {name: [[x, y], ...]}}."""

        def pixel(value) -> list[float]:
            if not isinstance(value, list | tuple) or len(value) != 2 or not all(_number(v) for v in value):
                raise ValueError(tr("bad_clicks"))
            return [round(float(value[0]), 2), round(float(value[1]), 2)]

        points, lines = data.get("points") or {}, data.get("lines") or {}
        if not isinstance(points, dict) or not isinstance(lines, dict):
            raise ValueError(tr("bad_clicks"))
        out = {"points": {}, "lines": {}}
        for name, value in points.items():
            out["points"][str(name)[:40]] = pixel(value)
        for name, values in lines.items():
            if not isinstance(values, list | tuple):
                raise ValueError(tr("bad_clicks"))
            if values:
                out["lines"][str(name)[:40]] = [pixel(value) for value in values]
        return out

    def _fitted(self, match: str, clicks: dict) -> dict:
        """{"fit", "outline"} of clicks on the court of the match (ValueError when they cannot place a camera)."""
        size = self.facts(match)["size"]
        if not size:
            raise LookupError(tr("video_gone", path=self.read_info(match).get("video") or ""))
        found = engine().fit(self.read_info(match)["court"], clicks, size)
        return {"fit": found.get("fit"), "outline": found.get("outline")}

    def view_state(self, match: str, view: int) -> dict:
        """What the marking screen needs for a view: its picture, what can be clicked, what was."""
        folder = self.folder(match)
        found = self._view(match, view)
        marks = engine().marks(self.read_info(match)["court"])
        saved = self._saved_view(folder, view) or {}
        picture = f"{API}/matches/{match}/views/{view}/picture"
        return {
            "id": view,
            "picture": picture,
            "picture_enhanced": f"{picture}?enhanced=1",
            "size": self.facts(match)["size"],
            "at_s": found.get("at_s") or 0.0,
            "seconds": found.get("seconds"),
            "court": marks["court"],
            "marks": marks["marks"],
            "lines": marks["lines"],
            "clicks": {"points": saved.get("points") or {}, "lines": saved.get("lines") or {}},
            "fit": saved.get("fit"),
            "outline": saved.get("outline"),
        }

    def picture(self, match: str, view: int, enhanced: bool = False) -> bytes:
        """The reference picture of a view (JPEG), the one the court is marked on; `enhanced`: its contrast
        raised. Kept in memory: the marking screen asks for it again and again."""
        folder = self.folder(match)
        self._view(match, view)
        try:
            video = self.video(match)
        except LookupError:
            if not (folder / "pictures" / f"{int(view)}.jpg").is_file():
                raise
            video = None  # the video is not here, the picture kept when it was read is
        detections = folder / DETECTIONS
        stamp = (detections.stat().st_mtime if detections.is_file() else 0.0, str(video))
        key = (match, int(view), bool(enhanced))
        cached = self._pictures.get(key)
        if not cached or cached[0] != stamp:
            cached = (stamp, engine().picture(folder, video, int(view), bool(enhanced)))
            while len(self._pictures) >= 12:
                self._pictures.pop(next(iter(self._pictures)))
            self._pictures[key] = cached
        return cached[1]

    def preview_view(self, match: str, view: int, clicks: dict) -> dict:
        """The camera the clicks give, not saved: {fit, outline, error}, `error` saying why when they cannot
        place one yet (fit and outline are then None)."""
        self._view(match, view)
        try:
            return {**self._fitted(match, self._clicks(clicks)), "error": None}
        except ValueError as error:
            return {"fit": None, "outline": None, "error": str(error)}

    def save_view(self, match: str, view: int, clicks: dict) -> dict:
        """Saves the court marked on a view (refused when the clicks cannot place a camera); the results
        follow: at once on a short video, as a job on a long one (see `follow`)."""
        folder = self.folder(match)
        self._view(match, view)
        clicks = self._clicks(clicks)
        fitted = self._fitted(match, clicks)
        _write(folder / "views" / f"{int(view)}.json", {**clicks, **fitted})
        self.follow(match)
        return self.view_state(match, view)

    def clear_view(self, match: str, view: int) -> dict:
        folder = self.folder(match)
        path = folder / "views" / f"{int(view)}.json"
        if path.is_file():
            path.unlink()
            self.follow(match)
        return self.view_state(match, view)

    def _refit(self, match: str) -> None:
        """The cameras of the views marked, again (the court changed): a view whose clicks do not place a camera
        on the new court keeps them, without a camera."""
        folder = self.folder(match)
        for path in sorted((folder / "views").glob("*.json")):
            saved = self._saved_view(folder, int(path.stem)) if path.stem.isdigit() else None
            if saved is None:
                continue
            clicks = {"points": saved.get("points") or {}, "lines": saved.get("lines") or {}}
            try:
                fitted = self._fitted(match, clicks)
            except ValueError:
                fitted = {"fit": None, "outline": None}
            _write(path, {**clicks, **fitted})

    # ---- what the interface draws over the video ------------------------------------------------------------------
    def frame(self, match: str, at_s: float) -> bytes:
        """One picture of the video at a given time (JPEG)."""
        return self.library.frame(self.video(match), at_s)

    def tracks(self, match: str, start: float, end: float) -> dict:
        """The players and the ball between two times of the video (at most WINDOW_S)."""
        folder = self.folder(match)
        if end - start > WINDOW_S + 1e-6:
            raise ValueError(tr("window_too_long", seconds=int(WINDOW_S)))
        if not (folder / DETECTIONS).is_file() or end <= start:
            return {
                "fps": self.facts(match)["fps"],
                "start": start,
                "end": max(start, end),
                "frames": [],
                "t": [],
                "players": [],
                "ball": [],
                "ball_court": [],
            }
        return engine().tracks(folder, float(start), float(end))

    def replay(self, match: str, rally: int) -> dict:
        """The 3D scene of one rally."""
        folder = self.folder(match)
        if not (folder / RESULTS).is_file():
            raise LookupError(tr("not_analysed"))
        return engine().scene(folder, int(rally))

    # ---- the videos made of a match -------------------------------------------------------------------------------
    @staticmethod
    def _options(data: dict) -> dict:
        """The options of a video, checked and whole (see RenderOptions in the interface)."""
        scope = data.get("scope") or "match"
        if scope not in SCOPES:
            raise ValueError(tr("bad_option", option=f"scope={scope}"))
        language = data.get("lang") or lang()
        if language not in ("en", "fr"):
            raise ValueError(tr("bad_option", option=f"lang={language}"))
        options = {"lang": language, "scope": scope}
        for name, default in SWITCHES.items():
            options[name] = bool(data[name]) if name in data and data[name] is not None else default
        for name, (low, high, default) in LOOKS.items():
            value = data.get(name, default)
            if value is None:
                value = default
            if not _number(value) or not low <= value <= high:
                raise ValueError(tr("bad_option", option=f"{name}={value}"))
            options[name] = round(float(value), 2)
        for name, default in PLACES.items():
            value = data.get(name) or default
            if value not in CORNERS:
                raise ValueError(tr("bad_option", option=f"{name}={value}"))
            options[name] = value
        theme = data.get("theme") or "esport"
        if theme not in THEMES:
            raise ValueError(tr("bad_option", option=f"theme={theme}"))
        options["theme"] = theme
        for name, default in HUD_COLOURS.items():
            value = data.get(name) or default
            if not isinstance(value, str) or not HEX.match(value):
                raise ValueError(tr("bad_option", option=f"{name}={value}"))
            options[name] = value.lower()
        teams = data.get("team_colors") or ["", ""]
        if not isinstance(teams, list | tuple) or len(teams) != 2:
            raise ValueError(tr("bad_option", option="team_colors"))
        for value in teams:
            if value and not (isinstance(value, str) and HEX.match(value)):
                raise ValueError(tr("bad_option", option=f"team_colors={value}"))
        options["team_colors"] = [str(value).lower() if value else "" for value in teams]
        club = data.get("club_name") or ""
        logo = data.get("logo") or ""
        if not isinstance(club, str) or len(club) > 40:
            raise ValueError(tr("bad_option", option="club_name"))
        if not isinstance(logo, str) or not ASSET.match(logo):
            raise ValueError(tr("bad_option", option="logo"))
        options["club_name"], options["logo"] = club.strip(), logo
        most = data.get("highlights_max")
        if most not in (None, ""):
            if not _number(most) or not 1 <= most <= 100:
                raise ValueError(tr("bad_option", option=f"highlights_max={most}"))
            options["highlights_max"] = int(most)
        return options

    # ---- the HUD of a match: what its videos show and how --------------------------------------------------------
    def _look(self, data: dict) -> dict:
        """A HUD checked and whole: the options of a video but which pieces of the match it shows."""
        look = self._options({**(data or {}), "scope": "match"})
        look.pop("scope", None)
        look.pop("highlights_max", None)
        return look

    def _saved_hud(self, match: str) -> dict:
        path = self.folder(match) / HUD
        try:
            return self._look(_read(path)) if path.is_file() else {}
        except ValueError:  # written by another version, or by hand: the defaults
            return {}

    def hud(self, match: str) -> dict:
        """{saved, hud}: the match's HUD, the defaults when none was saved."""
        saved = self._saved_hud(match)
        return {"saved": bool(saved), "hud": saved or self._look({})}

    def save_hud(self, match: str, data: dict) -> dict:
        look = self._look(data)
        _write(self.folder(match) / HUD, look)
        return {"saved": True, "hud": look}

    # ---- the HUDs saved by name (a club's colours and logo...), for every match -------------------------------
    def templates(self) -> list[dict]:
        path = self.root / TEMPLATES
        try:
            found = _read(path) if path.is_file() else []
        except ValueError:
            found = []
        return [item for item in found if isinstance(item, dict) and isinstance(item.get("hud"), dict)]

    def save_template(self, data: dict) -> list[dict]:
        """Saves (or replaces) a HUD under a name: {name, hud} (what a video shows and how, not which video)."""
        name = str(data.get("name") or "").strip()
        if not name or len(name) > TEMPLATE_NAME:
            raise ValueError(tr("bad_template"))
        look = self._options({**(data.get("hud") or {}), "scope": "match"})
        look.pop("scope", None)
        look.pop("highlights_max", None)
        items = [item for item in self.templates() if item.get("name") != name]
        items.append({"name": name, "hud": look})
        items.sort(key=lambda item: item["name"].lower())
        _write(self.root / TEMPLATES, items)
        return items

    def delete_template(self, name: str) -> list[dict]:
        items = [item for item in self.templates() if item.get("name") != name]
        _write(self.root / TEMPLATES, items)
        return items

    def render(self, match: str, data: dict) -> Job:
        """Starts making a video of the match (the score, the court plan, the players, the ball... drawn over
        it), in the background."""
        folder = self.folder(match)
        if not (folder / RESULTS).is_file():
            raise RuntimeError(tr("not_analysed"))
        options = self._options({**self._saved_hud(match), **data})
        video = self.video(match)
        frames, seconds = self.library.length(video)
        renders = folder / "renders"
        renders.mkdir(exist_ok=True)
        base = f"{options['scope']}-{time.strftime('%Y%m%d-%H%M%S')}"
        name, number = base, 1
        while (renders / f"{name}.mp4").exists() or (renders / f"{name}.json").exists():
            number += 1
            name = f"{base}-{number}"
        out, sheet = renders / f"{name}.mp4", renders / f"{name}.json"

        def forget():  # failed or stopped: nothing half made is left
            out.unlink(missing_ok=True)
            sheet.unlink(missing_ok=True)

        _write(sheet, options)
        step = Step(
            tr("step_render"),
            self.cli("render", folder, sheet, out, "--video", video),
            "video",
            video_s=seconds,
            total_frames=frames,
        )
        try:
            return self.start(match, [step], "video", f"{API}/matches/{match}/files/{out.name}", forget)
        except Exception:
            forget()
            raise

    def preview_render(self, match: str, data: dict) -> bytes:
        """One picture of the video at `data["t"]` seconds, drawn as a video made with these options would be
        (JPEG): what the Video tab shows while the options are chosen."""
        folder = self.folder(match)
        if not (folder / RESULTS).is_file():
            raise RuntimeError(tr("not_analysed"))
        options = self._options(data)
        t = data.get("t", 0.0)
        if not _number(t) or t < 0:
            raise ValueError(tr("bad_option", option=f"t={t}"))
        return engine().preview(folder, self.video(match), options, float(t))

    def _being_made(self, match: str) -> set[str]:
        return {Path(j.result).name for j in list(self.jobs.values()) if j.active and j.match == match and j.result}

    def renders(self, match: str) -> list[dict]:
        """The videos made of a match, newest first."""
        folder = self.folder(match) / "renders"
        being_made = self._being_made(match)
        out = []
        for path in folder.glob("*.mp4"):
            if path.name in being_made:
                continue
            sheet = path.with_suffix(".json")
            try:
                options = _read(sheet) if sheet.is_file() else {}
            except ValueError:
                options = {}
            stat = path.stat()
            out.append(
                (
                    stat.st_mtime,
                    {
                        "name": path.name,
                        "url": f"{API}/matches/{match}/files/{path.name}",
                        "size_mb": round(stat.st_size / 1e6, 1),
                        "made": round(stat.st_mtime, 1),  # seconds since 1970
                        "options": options,
                    },
                )
            )
        return [item for _, item in sorted(out, key=lambda pair: (pair[0], pair[1]["name"]), reverse=True)]

    def _render(self, match: str, name: str) -> Path:
        path = self.folder(match) / "renders" / str(name)
        if Path(str(name)).name != name or path.suffix.lower() != ".mp4" or not path.is_file():
            raise LookupError(tr("no_render", name=name))
        return path

    def delete_render(self, match: str, name: str) -> None:
        path = self._render(match, name)
        if path.name in self._being_made(match):
            raise RuntimeError(tr("render_running"))
        path.unlink()
        path.with_suffix(".json").unlink(missing_ok=True)

    def file(self, match: str, name: str) -> Path:
        """A file of the match the interface may download: its results, or a video made of it."""
        if name == RESULTS:
            path = self.folder(match) / RESULTS
            if not path.is_file():
                raise LookupError(tr("no_file"))
            return path
        try:
            return self._render(match, name)
        except LookupError:
            raise LookupError(tr("no_file")) from None
