"""Jobs: what takes long (reading a video, making one) runs step after step in the background, and can be
stopped at any time.

Volleyball's own small copy of what football does (a sport never imports another sport's code): the same
shapes for the interface (`Job.to_json`), the same progress read from the lines a command prints
("  frame 1234 (41.1 s)", or ffmpeg's "frame= 1234").
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .i18n import set_lang, tr

BACKEND = Path(__file__).resolve().parents[3]  # the folder that holds the `nitomatch` package
FRAME = re.compile(r"frame (\d+) \(|frame=\s*(\d+)")  # our steps' progress lines, and ffmpeg's
ACTIVE = ("waiting", "running")


@dataclass
class Step:
    label: str
    run: object  # a command (list of arguments) or a Python function taking the job
    kind: str = ""  # detect, results, video
    video_s: float | None = None  # seconds of video the step goes through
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
            "state": self.state,
            "progress": self.progress,
            "duration_s": self.duration_s,
            "video_s": self.video_s,
        }


@dataclass
class Job:
    id: str
    match: str
    kind: str  # analysis, video
    steps: list[Step]
    folder: Path | None = None  # the match folder: unfinished files are removed there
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
    on_stop: object = field(default=None, repr=False)  # called when it failed or was stopped
    pace: object = field(default=None, repr=False)  # nitobad.pace.StepPace, for the time left

    def say(self, line: str):
        self.log.append(str(line).rstrip())
        del self.log[:-400]

    @property
    def active(self) -> bool:
        return self.state in ACTIVE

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


class Cancelled(Exception):
    pass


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
            job.say(tr("stopped"))
        else:
            final, job.error = "failed", str(error)
            job.say(f"!! {error}")
        remove_unfinished(job)
    job.finished, job.process = time.time(), None
    after = job.on_done if final == "done" else job.on_stop
    if after:
        try:
            after()
        except Exception as error:
            job.say(tr("after_run", error=error))
    job.state = final  # last: whoever sees the job finished finds everything written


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
        raise RuntimeError(tr("step_failed", step=step.label))


def then(step: Step, after) -> Step:
    """The same step, a command, followed by `after()` once it went well."""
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
    """Files a stopped step was still writing (*.part): a stopped analysis leaves the previous results as they
    were."""
    if job.folder is None or not Path(job.folder).exists():
        return
    for path in Path(job.folder).rglob("*.part*"):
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


def slug(text: str) -> str:
    """A name that is safe as a folder and in an address: "Finale régionale" -> "finale-regionale"."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "match"
