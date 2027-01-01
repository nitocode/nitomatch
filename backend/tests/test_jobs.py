"""The job queue: one analysis at a time, and what cancelling or deleting one does.

The store runs here with a stand-in for the pipeline (no model, no video), which "analyses"
until the test lets it finish, with a checkpoint in its loop as the real ones have."""

import json
import threading
import time
from pathlib import Path

import pytest

from nitobad import jobs
from nitobad.cancel import checkpoint
from nitobad.jobs import JobStore
from nitobad.outputs import StagedResult

S1 = {"corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "mode": "doubles"}
S2 = {**S1, "mode": "singles"}


class FakeEngine:
    def __init__(self) -> None:
        self.ran: list[str] = []  # job ids, in the order they were analysed
        self.gates: dict[str, threading.Event] = {}  # jobs held until the test opens their gate
        self.deaf = False  # True: a pipeline without a checkpoint
        self.fail = False

    def hold(self, job_id: str) -> None:
        self.gates[job_id] = threading.Event()

    def release(self, job_id: str) -> None:
        self.gates[job_id].set()

    def validate(self, settings: dict) -> None:
        if "corners" not in settings:
            raise TypeError("corners")

    def run(self, video, out_dir, settings: dict, progress, render: bool = True) -> None:
        job_id = out_dir.name
        self.ran.append(job_id)
        progress("detect", 1.0)
        (out_dir / "detections.pkl").write_bytes(b"cache")  # a finished step leaves its cache
        if self.fail:
            raise RuntimeError("no player found")
        if not render:  # a correction: the statistics, not the video
            progress("track", 0.5)
            with StagedResult(out_dir, keep=("output.mp4",)) as staged:
                staged.path("stats.json").write_text(json.dumps({"settings": settings}), encoding="utf-8")
            return
        with StagedResult(out_dir) as staged:
            staged.path("stats.json").write_text(json.dumps({"settings": settings}), encoding="utf-8")
            staged.path("output.mp4").write_bytes(b"half a video")
            gate = self.gates.get(job_id)
            while gate is not None and not gate.wait(0.005):  # "rendering"
                if not self.deaf:
                    checkpoint()
            staged.path("output.mp4").write_bytes(b"video " + settings["mode"].encode())


def add_job(root: Path, job_id: str, **fields) -> str:
    """A job as the upload leaves it (the store only needs its job.json here)."""
    d = root / job_id
    d.mkdir()
    now = time.time()
    job = {
        "id": job_id,
        "filename": f"{job_id}.mp4",
        "video": "input.mp4",
        "created_at": now,
        "updated_at": now,
        "status": "uploaded",
        "stage": None,
        "progress": 0.0,
        "error": None,
        "meta": {},
        "settings": None,
        "has_output": False,
        **fields,
    }
    (d / "job.json").write_text(json.dumps(job), encoding="utf-8")
    return job_id


def wait_for(cond, timeout: float = 5.0) -> None:
    end = time.time() + timeout
    while not cond():
        assert time.time() < end, "timed out"
        time.sleep(0.005)


def status(store: JobStore, job_id: str) -> str:
    return store.get(job_id)["status"]


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def store(tmp_path, engine) -> JobStore:
    return JobStore(tmp_path, engine)


def test_jobs_are_analysed_one_at_a_time_in_the_order_they_were_started(store, engine):
    a, b, c = (add_job(store.root, k) for k in ("a1", "b2", "c3"))
    engine.hold(a)
    for k in (a, b, c):
        store.enqueue(k, S1)
    wait_for(lambda: status(store, a) == "processing")
    assert status(store, b) == status(store, c) == "queued"
    engine.release(a)
    wait_for(lambda: status(store, c) == "done")
    assert engine.ran == [a, b, c]
    job = store.get(a)
    assert job["has_output"] and job["progress"] == 1.0 and job["stage"] == "done"
    assert (store.dir(a) / "output.mp4").read_bytes() == b"video doubles"


def test_a_correction_computes_the_results_again_and_keeps_the_video(store):
    a = add_job(store.root, "a1")
    with pytest.raises(RuntimeError):
        store.correct(a, {"rally_overrides": {"30": 1}})  # nothing to correct before a result
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert job["video_stale"] is False and job["video_settings"] == S1
    drawn = job["video_at"]

    store.correct(a, {"rally_overrides": {"30": 1}, "team_names": ["Reds", "Blues"]})
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert job["settings"] == {**S1, "rally_overrides": {"30": 1}, "team_names": ["Reds", "Blues"]}
    assert json.loads((store.dir(a) / "stats.json").read_text(encoding="utf-8"))["settings"] == job["settings"]
    assert (store.dir(a) / "output.mp4").read_bytes() == b"video doubles"  # the video of the first run
    assert job["has_output"] and job["video_stale"] is True and job["video_at"] == drawn
    assert job["render"] is False

    # the corrections taken back: the video says what the results say again
    store.correct(a, {"rally_overrides": {}, "team_names": []})
    wait_for(lambda: status(store, a) == "done")
    assert store.get(a)["video_stale"] is False

    # ... and what needs the video analysed again is not a correction
    with pytest.raises(ValueError):
        store.correct(a, {"mode": "singles"})


def test_the_video_is_drawn_again_from_the_corrected_results(store):
    a = add_job(store.root, "a1")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    assert store.correct(a, {"player_names": ["Tom", "Sam"]})["redraw"] is False
    wait_for(lambda: status(store, a) == "done")
    assert store.get(a)["video_stale"] is True
    assert store.redraw(a)["redraw"] is True  # the interface keeps the results on screen
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert job["video_stale"] is False and job["render"] is True
    assert job["video_settings"] == job["settings"] == {**S1, "player_names": ["Tom", "Sam"]}


def test_a_racket_hand_is_a_correction_too(store):
    a = add_job(store.root, "a1")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    store.correct(a, {"handed": {"1": "left"}})
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert job["settings"] == {**S1, "handed": {"1": "left"}}
    assert job["video_stale"] is True  # forehands and backhands of the HUD changed


def test_a_correction_that_is_cancelled_leaves_the_result_and_its_settings(store, engine):
    a, b = add_job(store.root, "a1"), add_job(store.root, "b2")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    engine.hold(b)
    store.enqueue(b, S1)  # another analysis runs: the correction waits
    wait_for(lambda: status(store, b) == "processing")
    store.correct(a, {"rally_overrides": {"30": 0}})
    assert status(store, a) == "queued"
    job = store.cancel(a)
    assert job["status"] == "done" and job["settings"] == S1 and not job.get("video_stale")
    engine.release(b)
    wait_for(lambda: status(store, b) == "done")


def test_a_correction_that_fails_leaves_the_result_shown(store, engine):
    a = add_job(store.root, "a1")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    engine.fail = True
    store.correct(a, {"score_start": [3, 2]})
    wait_for(lambda: status(store, a) == "done" and store.get(a).get("correct_error"))
    job = store.get(a)
    assert job["settings"] == S1 and job["correct_error"] == "no player found" and not job.get("video_stale")
    assert (store.dir(a) / "output.mp4").read_bytes() == b"video doubles"
    engine.fail = False
    store.correct(a, {"score_start": [3, 2]})  # the next one forgets the error
    wait_for(lambda: status(store, a) == "done" and store.get(a)["settings"] != S1)
    assert store.get(a)["correct_error"] is None


def test_a_job_cannot_be_started_twice(store, engine):
    a = add_job(store.root, "a1")
    engine.hold(a)
    store.enqueue(a, S1)
    with pytest.raises(RuntimeError):
        store.enqueue(a, S1)
    engine.release(a)


def test_a_cancelled_job_that_waited_leaves_the_queue_at_once(store, engine):
    a, b, c = (add_job(store.root, k) for k in ("a1", "b2", "c3"))
    engine.hold(a)
    for k in (a, b, c):
        store.enqueue(k, S1)
    wait_for(lambda: status(store, a) == "processing")
    job = store.cancel(b)
    assert job["status"] == "cancelled" and not job["cancelling"] and job["cancelled_settings"] == S1
    assert b not in store.pending
    engine.release(a)
    wait_for(lambda: status(store, c) == "done")
    assert engine.ran == [a, c]  # b was never analysed
    assert status(store, b) == "cancelled"


def test_cancelling_the_job_being_analysed_stops_it_and_starts_the_next(store, engine):
    a, b = add_job(store.root, "a1"), add_job(store.root, "b2")
    engine.hold(a)
    store.enqueue(a, S1)
    store.enqueue(b, S2)
    wait_for(lambda: status(store, a) == "processing")
    job = store.cancel(a)
    assert job["status"] == "processing" and job["cancelling"]  # until the pipeline notices
    wait_for(lambda: status(store, a) == "cancelled")
    wait_for(lambda: status(store, b) == "done")
    job = store.get(a)
    assert job["error"] is None and not job["cancelling"] and not job["has_output"]
    assert job["cancelled_at"] and job["cancelled_settings"] == S1 and job["settings"] == S1
    d = store.dir(a)
    assert (d / "detections.pkl").exists()  # the cache of the finished step stays
    assert sorted(p.name for p in d.iterdir()) == ["detections.pkl", "job.json"]  # no half result


def test_a_cancelled_job_can_be_started_again(store, engine):
    a = add_job(store.root, "a1")
    engine.hold(a)
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "processing")
    store.cancel(a)
    wait_for(lambda: status(store, a) == "cancelled")
    engine.release(a)
    job = store.enqueue(a, S2)
    assert job["cancelled_at"] is None and job["cancelled_settings"] is None
    wait_for(lambda: status(store, a) == "done")
    assert (store.dir(a) / "output.mp4").read_bytes() == b"video singles"


def test_a_job_that_had_a_result_shows_it_again_when_a_new_run_is_cancelled(store, engine):
    a = add_job(store.root, "a1")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    finished = store.get(a)["finished_at"]
    engine.hold(a)
    assert store.enqueue(a, S2)["result_settings"] == S1
    wait_for(lambda: status(store, a) == "processing")
    wait_for(lambda: (store.dir(a) / "output.new.mp4").exists())  # the new run is rendering
    store.cancel(a)
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert job["settings"] == S1 and job["cancelled_settings"] == S2 and job["result_settings"] is None
    assert job["has_output"] and job["progress"] == 1.0 and job["finished_at"] == finished
    d = store.dir(a)
    assert (d / "output.mp4").read_bytes() == b"video doubles"  # the result of the first run, whole
    assert json.loads((d / "stats.json").read_text(encoding="utf-8"))["settings"] == S1
    assert not list(d.glob("*.new.*"))


def test_cancelling_does_nothing_to_a_job_that_is_not_being_analysed(store, engine):
    a, b = add_job(store.root, "a1"), add_job(store.root, "b2")
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "done")
    before = store.get(a)
    assert store.cancel(a) == before
    assert store.cancel(b)["status"] == "uploaded"
    with pytest.raises(KeyError):
        store.cancel("ffff")


def test_a_cancel_that_comes_too_late_leaves_the_finished_result(store, engine):
    a = add_job(store.root, "a1")
    engine.hold(a)
    engine.deaf = True
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "processing")
    assert store.cancel(a)["cancelling"]
    engine.release(a)
    wait_for(lambda: status(store, a) == "done")
    job = store.get(a)
    assert not job["cancelling"] and job["has_output"] and job.get("cancelled_at") is None


def test_deleting_the_job_being_analysed_cancels_it_first(store, engine):
    a, b = add_job(store.root, "a1"), add_job(store.root, "b2")
    engine.hold(a)
    store.enqueue(a, S1)
    store.enqueue(b, S1)
    wait_for(lambda: status(store, a) == "processing")
    assert store.delete(a) is False  # not yet: the pipeline still holds its files
    job = store.get(a)
    assert job["deleting"] and job["cancelling"]
    wait_for(lambda: not store.dir(a).exists())
    wait_for(lambda: status(store, b) == "done")
    assert [j["id"] for j in store.list()] == [b]


def test_deleting_a_job_that_waits_takes_it_out_of_the_queue(store, engine):
    a, b, c = (add_job(store.root, k) for k in ("a1", "b2", "c3"))
    engine.hold(a)
    for k in (a, b, c):
        store.enqueue(k, S1)
    wait_for(lambda: status(store, a) == "processing")
    assert store.delete(b) is True
    assert not store.dir(b).exists()
    engine.release(a)
    wait_for(lambda: status(store, c) == "done")
    assert engine.ran == [a, c]


def test_an_analysis_run_by_the_command_line_is_not_ours_to_stop_or_delete(store, engine):
    """`analyse --library` works in the app's job folder, in another program: the job is
    `processing` there while this store runs nothing."""
    a = add_job(store.root, "a1", status="processing", settings=S1)
    with pytest.raises(RuntimeError):
        store.cancel(a)
    with pytest.raises(RuntimeError):
        store.delete(a)
    assert store.dir(a).exists() and status(store, a) == "processing"


def test_an_analysis_that_fails_is_an_error_not_a_cancel(store, engine):
    a, b = add_job(store.root, "a1"), add_job(store.root, "b2")
    engine.fail = True
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "error")
    assert store.get(a)["error"] == "no player found" and store.get(a).get("cancelled_at") is None
    engine.fail = False
    store.enqueue(b, S1)  # the worker goes on
    wait_for(lambda: status(store, b) == "done")


def _held(monkeypatch, times: int) -> None:
    """A record somebody is reading, as Windows sees it: it cannot be replaced, `times` times."""
    replace, left = Path.replace, [times]

    def refuse(self, target):
        if self.name == "job.tmp" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "Access is denied")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", refuse)


def test_a_record_being_read_is_saved_a_moment_later(store, monkeypatch):
    job_id = add_job(store.root, "aa")
    _held(monkeypatch, 3)
    store.update(job_id, progress=0.5)
    assert store.get(job_id)["progress"] == 0.5


def test_a_record_that_can_never_be_replaced_is_an_error(store, monkeypatch):
    job_id = add_job(store.root, "aa")
    monkeypatch.setattr(jobs, "HELD_S", 0.05)
    _held(monkeypatch, 10**6)
    with pytest.raises(PermissionError):
        store.update(job_id, progress=0.5)


def test_a_restart_resumes_the_queue_but_not_what_the_user_was_stopping(tmp_path):
    engine, root = FakeEngine(), tmp_path
    waiting = add_job(root, "a1", status="queued", settings=S1, queued_at=20.0)
    running = add_job(root, "b2", status="processing", stage="render", progress=0.8, settings=S1, queued_at=30.0)
    stopping = add_job(
        root, "c3", status="processing", cancelling=True, settings=S2, result_settings=S1, has_output=True
    )
    removing = add_job(root, "d4", status="processing", cancelling=True, deleting=True, settings=S1)
    store = JobStore(root, engine)
    wait_for(lambda: status(store, waiting) == "done")
    assert engine.ran == [running, waiting]  # the interrupted one first, then the queue
    job = store.get(stopping)
    assert job["status"] == "done" and job["settings"] == S1 and job["cancelled_settings"] == S2
    assert not store.dir(removing).exists()


def test_the_time_left_is_given_while_a_job_is_analysed(store, engine):
    """Every sport built on the store says how long its analysis still takes (pace.py)."""
    meta = {"width": 1280, "height": 720, "fps": 30.0, "duration_s": 60.0}
    a = add_job(store.root, "a1", meta=meta)
    engine.hold(a)
    store.enqueue(a, S1)
    wait_for(lambda: status(store, a) == "processing" and engine.ran == [a])
    assert store.with_left(store.get(a))["left"] == {"s": None, "sure": False}  # a first analysis: nothing to say yet
    assert "left" not in store.get(a)  # told, never written
    engine.release(a)
    wait_for(lambda: status(store, a) == "done")
    assert store.with_left(store.get(a))["left"] is None
