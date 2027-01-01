"""Very small persistent job store + a single GPU worker thread.

Jobs are analysed one at a time, in the order they were started. The user can cancel one
at any moment: a job that waits leaves the queue at once, the one being analysed is asked
to stop (see cancel.py) and the worker moves on to the next.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
import traceback
import uuid
from collections import deque
from pathlib import Path

import cv2

from . import room
from .cancel import Cancelled, CancelToken, cancellable
from .config import JOBS_DIR
from .memory import free_gpu, is_out_of_memory, memory_report
from .pace import Pace, pixels
from .video import probe, read_frame, trim_name

# what is sent is written to the disk by pieces of this size
PIECE = 4 * 1024 * 1024
# a copy without a record that nothing has written to for this long was cut short (the server or the PC stopped)
ABANDONED_S = 3600.0
# Windows refuses to replace a file somebody is reading: the record is tried again for this long
HELD_S, HELD_STEP_S = 5.0, 0.02

STAGE_WEIGHTS = {"detect": (0.0, 0.48), "shuttle": (0.48, 0.12), "track": (0.6, 0.12), "render": (0.72, 0.28)}
# a run that does not draw the video (a correction of the results, from the caches)
QUICK_WEIGHTS = {"detect": (0.0, 0.03), "shuttle": (0.03, 0.03), "track": (0.06, 0.94)}
# a run that only draws the video again (the results come from the caches): its progress is the drawing's
REDRAW_WEIGHTS = {"detect": (0.0, 0.01), "shuttle": (0.01, 0.01), "track": (0.02, 0.06), "render": (0.08, 0.92)}
# what the owner may change once the analysis is done, without analysing the video again
CORRECTABLE = (
    "rally_overrides",
    "hit_overrides",
    "team_names",
    "player_names",
    "score_start",
    "score_final",
    "score_sequence",
    "handed",
)


def said(settings: dict | None) -> dict:
    """What settings say, to compare two of them: a field left empty is the same as a field left out (settings
    saved before a field existed do not have it)."""
    return {k: v for k, v in (settings or {}).items() if v not in (None, "", [], {})}


def write_job(root: Path, job: dict) -> None:
    """Save a job's record, in one move so that a reader never sees half a file."""
    path = root / job["id"] / "job.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
    until = time.monotonic() + HELD_S
    while True:
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if time.monotonic() > until:
                raise
            time.sleep(HELD_STEP_S)


def new_job(root: Path, filename: str, src_stream) -> dict:
    """Create a job folder from a video stream: the copy of the video, its thumbnail and
    its record. Used by the web app (upload) and by the command line (`--library`)."""
    job_id = uuid.uuid4().hex[:12]
    d = root / job_id
    d.mkdir(parents=True)
    ext = Path(filename).suffix.lower() or ".mp4"
    video = d / f"input{ext}"
    try:
        with open(video, "wb") as fh:
            shutil.copyfileobj(src_stream, fh, length=PIECE)
    except BaseException as exc:
        shutil.rmtree(d, ignore_errors=True)  # half a video (a full disk): gigabytes nobody would see
        if room.is_no_room(exc):
            raise room.NoRoom(root) from exc
        raise
    return _register(root, d, filename, video, {"video": video.name})


async def receive_job(root: Path, filename: str, pieces, size: int = 0) -> dict:
    """The same from the raw body of a request (`pieces`), `size` bytes long (0: not said). It is written once,
    straight where it stays, where a form is first written whole in the temporary folder. Refused before anything is
    written when it cannot fit; an upload cut short leaves nothing behind."""
    room.check(root, size)
    job_id = uuid.uuid4().hex[:12]
    d = root / job_id
    d.mkdir(parents=True)
    video = d / f"input{Path(filename).suffix.lower() or '.mp4'}"
    got = 0
    try:
        with open(video, "wb") as fh:
            waiting = bytearray()
            async for piece in pieces:
                got += len(piece)
                waiting += piece
                if len(waiting) >= PIECE:
                    await asyncio.to_thread(fh.write, waiting)
                    waiting = bytearray()
            await asyncio.to_thread(fh.write, waiting)
        if got < size:
            raise ValueError("the upload stopped before the end: nothing was kept")
        return await asyncio.to_thread(_register, root, d, filename, video, {"video": video.name})
    except BaseException as exc:
        shutil.rmtree(d, ignore_errors=True)
        if room.is_no_room(exc):  # another program filled the disk meanwhile
            raise room.NoRoom(root, size + room.MARGIN) from exc
        raise


def drop_abandoned(root: Path) -> int:
    """Delete the copies of videos that never became jobs, which the interface does not show; the bytes given back.
    Only folders of ours that hold nothing else than the copy (and its thumbnail), not one being written now (the
    command line copies in this folder too)."""
    freed = 0
    for d in root.iterdir():
        if len(d.name) != 12 or any(c not in "0123456789abcdef" for c in d.name) or not d.is_dir():
            continue
        try:
            files = {f.name: f.stat() for f in d.iterdir()}
        except OSError:
            continue
        copies = [name for name in files if name.startswith("input.")]
        if len(copies) != 1 or set(files) - {copies[0], "thumb.jpg"}:
            continue
        if time.time() - max(s.st_mtime for s in files.values()) < ABANDONED_S:
            continue
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists():
            freed += sum(s.st_size for s in files.values())
            print(f"[nitobad] {d}: copy of a video cut short, deleted")
    return freed


def new_remote_job(root: Path, filename: str, url: str) -> dict:
    """Create a job whose video stays where it is, read through a link (`video_url`): for a
    server that keeps the videos elsewhere and lends them to this app (NITOMATCH_SERVICE_TOKEN).
    The video is read a frame at a time, never copied; the link can be replaced when it expires."""
    job_id = uuid.uuid4().hex[:12]
    d = root / job_id
    d.mkdir(parents=True)
    return _register(root, d, filename, url, {"video": None, "video_url": url})


def _register(root: Path, d: Path, filename: str, video: str | Path, where: dict) -> dict:
    """The thumbnail and the record of a new job, whose video is `video`; the folder goes if it
    is not a video that can be read."""
    try:
        meta = probe(video)
        thumb = read_frame(video, min(1.0, meta["duration_s"] / 2))
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    h, w = thumb.shape[:2]
    scale = 480 / max(w, h)
    cv2.imwrite(
        str(d / "thumb.jpg"), cv2.resize(thumb, (int(w * scale), int(h * scale))), [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    now = time.time()
    job = {
        "id": d.name,
        "filename": filename,
        **where,
        "created_at": now,
        "updated_at": now,
        "status": "uploaded",
        "stage": None,
        "progress": 0.0,
        "error": None,
        "meta": meta,
        "settings": None,
        "has_output": False,
    }
    write_job(root, job)
    return job


class Engine:
    """The analysis, as the store sees it. The pipeline loads PyTorch and the models: it is
    imported when first needed, so that the store (queue, cancelling, job files) can be
    used, and tested, without them."""

    # the stages `run` says in `progress`, in order, and those that do not go at one speed: for the time left (pace.py)
    stages: tuple[str, ...] = ("detect", "shuttle", "track", "render")
    uneven: tuple[str, ...] = ()

    def validate(self, settings: dict) -> None:
        from .pipeline import JobSettings

        JobSettings.from_dict(settings)

    def run(self, video: Path, out_dir: Path, settings: dict, progress, render: bool = True) -> None:
        from .pipeline import JobSettings, run

        run(video, out_dir, JobSettings.from_dict(settings), progress, render=render)


class JobStore:
    def __init__(self, root: Path = JOBS_DIR, engine: Engine | None = None) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.engine = engine or Engine()
        self.pace = Pace(
            root / "pace.json",
            stages=getattr(self.engine, "stages", Engine.stages),
            uneven=getattr(self.engine, "uneven", Engine.uneven),
        )
        self.lock = threading.RLock()
        # the jobs waiting for the worker, first in first out; `wake` tells it one has come
        self.pending: deque[str] = deque()
        self.wake = threading.Condition(self.lock)
        # the job being analysed and the token that stops it
        self.running: tuple[str, CancelToken] | None = None
        # another sport shares the graphics card: when set, a function saying whether it is
        # computing now. The worker waits for it instead of starting a second analysis.
        self.hold = None
        self._recover()
        self.worker = threading.Thread(target=self._work, daemon=True, name="nitobad-worker")
        self.worker.start()

    def _recover(self) -> None:
        """Jobs interrupted when the server stopped go back to the queue, the one that was
        being analysed first. Not those the user was getting rid of: a cancel or a delete
        the pipeline had no time to obey is carried out now."""
        drop_abandoned(self.root)
        resumed = []
        for job in self.list():
            if job.get("deleting"):
                shutil.rmtree(self.dir(job["id"]), ignore_errors=True)
            elif job["status"] == "processing" and job.get("cancelling"):
                self._cancelled(job["id"])
            elif job["status"] in ("queued", "processing"):
                resumed.append(job)
        resumed.sort(key=lambda j: (j["status"] != "processing", j.get("queued_at") or j.get("updated_at", 0)))
        for job in resumed:
            self.update(job["id"], status="queued", stage=None, progress=0.0)
            self.pending.append(job["id"])

    # ----------------------------------------------------------- storage
    def dir(self, job_id: str) -> Path:
        if not job_id or any(c not in "0123456789abcdef" for c in job_id):
            raise KeyError(job_id)
        return self.root / job_id

    def get(self, job_id: str) -> dict:
        path = self.dir(job_id) / "job.json"
        if not path.exists():
            raise KeyError(job_id)
        with self.lock:
            return json.loads(path.read_text(encoding="utf-8"))

    def _save(self, job: dict) -> None:
        self.dir(job["id"])  # refuses an id that is not one of ours
        write_job(self.root, job)

    def update(self, job_id: str, **fields) -> dict:
        with self.lock:
            job = self.get(job_id)
            job.update(fields)
            job["updated_at"] = time.time()
            self._save(job)
            return job

    def list(self) -> list[dict]:
        jobs = []
        for d in self.root.iterdir():
            if (d / "job.json").exists():
                try:
                    jobs.append(json.loads((d / "job.json").read_text(encoding="utf-8")))
                except Exception:
                    continue
        return sorted(jobs, key=lambda j: -j.get("created_at", 0))

    def with_left(self, job: dict) -> dict:
        """The job as the interface sees it: with the time its analysis still takes, while it runs (pace.py)."""
        return {**job, "left": self.pace.left(job["id"]) if job["status"] == "processing" else None}

    def create(self, filename: str, src_stream) -> dict:
        return new_job(self.root, filename, src_stream)

    async def receive(self, filename: str, pieces, size: int = 0) -> dict:
        return await receive_job(self.root, filename, pieces, size)

    def check_room(self, job: dict, settings: dict) -> None:
        """Refuse (room.NoRoom) an analysis whose videos would not fit on the disk."""
        meta, trim = job.get("meta") or {}, settings.get("trim")
        if not all(meta.get(k) for k in ("width", "height", "fps", "duration_s")):
            return
        whole = float(meta["duration_s"])
        start = max(0.0, float(trim[0] or 0.0)) if trim else 0.0
        end = min(whole, float(trim[1])) if trim and len(trim) > 1 and trim[1] else whole
        cut = trim_name(start, end) if end - start < whole - 0.05 else None
        folder = self.dir(job["id"])
        source = folder / job["video"] if job.get("video") else None
        size = source.stat().st_size if source is not None and source.is_file() else None
        made = cut is not None and (folder / cut).exists()
        room.check(self.root, room.analysis_bytes(meta, size, max(0.0, end - start), cut is not None, made))

    def delete(self, job_id: str) -> bool:
        """Delete a job and its files. The job being analysed is cancelled first, and deleted
        by the worker once the pipeline has let go of its files: False is returned then, and
        the job stays listed, with `deleting` set, for the few seconds that takes."""
        with self.lock:
            job = self.get(job_id)
            if self.running and self.running[0] == job_id:
                self.running[1].cancel()
                self.update(job_id, cancelling=True, deleting=True)
                return False
            self._not_run_elsewhere(job)
            if job_id in self.pending:
                self.pending.remove(job_id)
            shutil.rmtree(self.dir(job_id), ignore_errors=True)
            return True

    def create_remote(self, filename: str, url: str) -> dict:
        return new_remote_job(self.root, filename, url)

    def video_path(self, job_id: str) -> Path | str:
        """The job's video: its file, or the link it is read through (new_remote_job)."""
        job = self.get(job_id)
        return job["video_url"] if job.get("video_url") else self.dir(job_id) / job["video"]

    # ------------------------------------------------------------- queue
    def enqueue(self, job_id: str, settings: dict, render: bool = True, redraw: bool = False) -> dict:
        """Queue the analysis of a job. `render=False`: a correction of its results, which leaves the HUD
        video as it is (see pipeline.run); only for a job that has a result. `redraw`: the run only draws
        the video of the results it has (the interface keeps them on screen meanwhile)."""
        with self.lock:
            job = self.get(job_id)
            if job["status"] in ("queued", "processing"):
                raise RuntimeError("job already queued")
            if not render and job["status"] != "done":
                raise RuntimeError("the analysis is not finished: nothing to correct yet")
            self.engine.validate(settings)  # validate early
            if render:  # a correction only writes the results
                self.check_room(job, settings)
            # A finished result stays on disk until the new one is complete (see outputs.py).
            # The settings that made it are kept: they come back with it if this run is cancelled.
            shown = job["settings"] if job["status"] == "done" else None
            # the settings the video on disk was drawn with: a job analysed before they were kept has the
            # video of its result
            drawn = job.get("video_settings") or (
                shown if job.get("has_output") and not job.get("video_stale") else None
            )
            job = self.update(
                job_id,
                settings=settings,
                result_settings=shown,
                status="queued",
                stage=None,
                progress=0.0,
                error=None,
                error_memory=None,
                error_room=None,
                queued_at=time.time(),
                cancelling=False,
                cancelled_at=None,
                cancelled_settings=None,
                render=bool(render),
                redraw=bool(redraw and render),
                correct_error=None,
                video_settings=drawn,
                video_at=job.get("video_at") or job.get("finished_at"),
            )
            self.pending.append(job_id)
            self.wake.notify()
            return job

    def correct(self, job_id: str, changes: dict) -> dict:
        """The results of a finished job computed again with what the owner corrects (`changes`: some of
        CORRECTABLE, the rest stays), without drawing the video: `video_stale` then says whether the video
        still shows what the statistics say."""
        with self.lock:
            job = self.get(job_id)
            if job["status"] != "done" or not job.get("settings"):
                raise RuntimeError("the analysis is not finished: nothing to correct yet")
            unknown = sorted(set(changes) - set(CORRECTABLE))
            if unknown:
                raise ValueError(f"cannot be corrected without a new analysis: {', '.join(unknown)}")
            return self.enqueue(job_id, {**job["settings"], **changes}, render=False)

    def redraw(self, job_id: str) -> dict:
        """The HUD video of a finished job drawn again from its current settings (after corrections)."""
        with self.lock:
            job = self.get(job_id)
            if job["status"] != "done" or not job.get("settings"):
                raise RuntimeError("the analysis is not finished: no video to draw yet")
            return self.enqueue(job_id, job["settings"], redraw=True)

    def cancel(self, job_id: str) -> dict:
        """Stop the analysis of a job; returns the job as it is afterwards.

        A job that waits leaves the queue at once. The one being analysed is asked to stop:
        it stays `processing`, with `cancelling` set, for the few seconds the pipeline takes
        to notice. Nothing happens to a job that is neither (the analysis may just have
        finished when the user clicked)."""
        with self.lock:
            job = self.get(job_id)
            if self.running and self.running[0] == job_id:
                self.running[1].cancel()
                return self.update(job_id, cancelling=True)
            if job["status"] == "queued":
                if job_id in self.pending:
                    self.pending.remove(job_id)
                return self._cancelled(job_id)
            self._not_run_elsewhere(job)
            return job

    @staticmethod
    def _not_run_elsewhere(job: dict) -> None:
        """A job marked `processing` that this store is not running is being analysed by
        another program: the command line with `--library` works in the same folder. It
        cannot be stopped from here, and its files must not go from under it."""
        if job["status"] == "processing":
            raise RuntimeError("this analysis is running in another program (the command line): stop it there")

    def _cancelled(self, job_id: str) -> dict:
        """What a job becomes once its analysis is cancelled: `cancelled`, which is not an
        error. A job that had a result before this run is `done` again and shows that result,
        which the cancelled run did not touch, with the settings that made it. The settings
        of the cancelled run are kept apart, to start it again without entering them twice.
        The caches of the steps that had finished stay in both cases."""
        with self.lock:
            job = self.get(job_id)
            fields = dict(
                status="cancelled",
                stage=None,
                progress=0.0,
                cancelling=False,
                cancelled_at=time.time(),
                cancelled_settings=job["settings"],
                result_settings=None,
            )
            if job.get("result_settings") is not None:
                fields.update(status="done", stage="done", progress=1.0, settings=job["result_settings"])
            return self.update(job_id, **fields)

    # ------------------------------------------------------------ worker
    def _work(self) -> None:
        while True:
            with self.wake:
                while not self.pending:
                    self.wake.wait()
            while self.hold is not None and self.hold():  # one analysis at a time, whatever the sport
                time.sleep(1.0)
            with self.wake:
                if not self.pending:  # cancelled while it waited
                    continue
                job_id = self.pending.popleft()
                token = self._begin(job_id)
            if token is None:
                continue
            try:
                self._process(job_id, token)
            except Exception:
                traceback.print_exc()
            finally:
                with self.lock:
                    self.running = None

    def _begin(self, job_id: str) -> CancelToken | None:
        """Mark the next job of the queue as being analysed (with the lock held: a cancel
        sees it either waiting or running, never in between)."""
        try:
            job = self.get(job_id)
        except KeyError:
            return None
        if job["status"] != "queued":
            return None
        token = CancelToken()
        self.running = (job_id, token)
        self.update(job_id, status="processing", stage="detect", progress=0.0, started_at=time.time())
        return token

    def _run(self, job_id: str, settings: dict, progress, render: bool) -> None:
        """The work of one run, a sport's store may add its own."""
        if render:
            self.engine.run(self.video_path(job_id), self.dir(job_id), settings, progress)
        else:
            self.engine.run(self.video_path(job_id), self.dir(job_id), settings, progress, render=False)

    def _process(self, job_id: str, token: CancelToken) -> None:
        last = [0.0]
        render = self.get(job_id).get("render", True) is not False
        weights = QUICK_WEIGHTS if not render else REDRAW_WEIGHTS if self.get(job_id).get("redraw") else STAGE_WEIGHTS

        def progress(stage: str, frac: float) -> None:
            start, span = weights.get(stage, (0.0, 1.0))
            total = start + span * frac
            now = time.time()
            if now - last[0] > 0.5 or frac >= 1.0:
                last[0] = now
                self.update(job_id, stage=stage, progress=round(total, 4))

        cancelled = timed = False
        end: dict = {}

        def told(stage: str, frac: float) -> None:
            self.pace.told(stage, frac)
            progress(stage, frac)

        try:
            job = self.get(job_id)
            settings = job["settings"]
            meta = job.get("meta") or {}
            if render and all(meta.get(k) for k in ("width", "height", "fps", "duration_s")):  # a correction: a second
                timed = True
                self.pace.begin(job_id, pixels(meta, settings.get("trim")))
            with cancellable(token):  # the pipeline stops at its next checkpoint once the token is set
                self._run(job_id, settings, told if timed else progress, render)
            # also when a cancel came too late for the pipeline to see it: the result is complete
            end = dict(status="done", stage="done", progress=1.0, finished_at=time.time())
            if render:
                end.update(has_output=True, video_settings=settings, video_stale=False, video_at=end["finished_at"])
            else:
                # the video of the previous run stays: it is stale when it was drawn with other settings
                has_video = (self.dir(job_id) / "output.mp4").exists()
                end.update(
                    has_output=has_video,
                    video_stale=has_video and said(settings) != said(self.get(job_id).get("video_settings")),
                )
        except Cancelled:
            cancelled = True
        except Exception as exc:
            traceback.print_exc()
            # the app explains out-of-memory errors (and what to free) instead of the raw message
            memory = memory_report() if is_out_of_memory(exc) else None
            # and a full disk; what the run was writing is already deleted, so the room told is what is left now
            full = room.NoRoom(self.root) if room.is_no_room(exc) else None
            end = dict(
                status="error",
                error=str(full or exc),
                error_memory=memory,
                error_room=full.told() if full else None,
            )
            shown = self.get(job_id).get("result_settings")
            if not render and shown is not None:
                # a correction that fails: the result it was correcting is whole, and stays shown
                end = dict(
                    status="done",
                    stage="done",
                    progress=1.0,
                    settings=shown,
                    correct_error=str(exc) or type(exc).__name__,
                )
        finally:
            if timed:  # only an analysis that went to its end teaches its speed
                self.pace.end(not cancelled and end.get("status") == "done")
            free_gpu()
        with self.lock:
            self.running = None
            if self.get(job_id).get("deleting"):
                shutil.rmtree(self.dir(job_id), ignore_errors=True)
            elif cancelled:
                self._cancelled(job_id)
            else:
                self.update(job_id, **end, cancelling=False, result_settings=None)
