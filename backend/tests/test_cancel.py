"""Cancelling an analysis: the token and its checkpoints, and the pieces of the pipeline that
stop on it without leaving a process running, a file open or half a result."""
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pytest

from nitobad.cancel import Background, Cancelled, CancelToken, cancellable, checkpoint, run_process
from nitobad.config import settings
from nitobad.outputs import StagedResult
from nitobad.scoring import Candidate, decode
from nitobad.takes import scan
from nitobad.video import VideoWriter, prefetch

SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def cancelled_token() -> CancelToken:
    token = CancelToken()
    token.cancel()
    return token


# ------------------------------------------------------------------- token
def test_a_checkpoint_stops_the_analysis_once_its_token_is_set():
    token = CancelToken()
    with cancellable(token):
        checkpoint()                               # nothing asked: carry on
        token.cancel()
        with pytest.raises(Cancelled):
            checkpoint()


def test_a_checkpoint_does_nothing_outside_a_cancellable_run():
    checkpoint()                                   # command line, tools, tests
    with cancellable(cancelled_token()):
        pass
    checkpoint()                                   # the run is over: its token is forgotten


def test_a_token_only_stops_the_thread_that_runs_its_analysis():
    """The API rebuilds a 3D scene with the same functions, in another thread, while a job runs."""
    seen = []

    def other_thread():
        try:
            checkpoint()
            seen.append("went on")
        except Cancelled:
            seen.append("stopped")

    with cancellable(cancelled_token()):
        th = threading.Thread(target=other_thread)
        th.start()
        th.join()
    assert seen == ["went on"]


def test_an_inner_run_gives_the_token_back_to_the_outer_one():
    outer = CancelToken()
    with cancellable(outer):
        with cancellable(CancelToken()):
            outer.cancel()
            checkpoint()                           # the inner run was not cancelled
        with pytest.raises(Cancelled):
            checkpoint()


# -------------------------------------------------------------- background
def _until_cancelled(started: threading.Event) -> str:
    started.set()
    for _ in range(500):                           # 5 s at most
        checkpoint()
        time.sleep(0.01)
    return "never cancelled"


def test_a_background_task_gives_its_result_or_its_error():
    assert Background(lambda a, b: a + b, 2, 3).result() == 5

    def broken():
        raise ValueError("bad video")

    with pytest.raises(ValueError, match="bad video"):
        Background(broken).result()


def test_a_background_task_is_cancelled_with_the_analysis_that_started_it():
    token, started = CancelToken(), threading.Event()
    with cancellable(token):
        task = Background(_until_cancelled, started)
        started.wait(5)
        token.cancel()
        with pytest.raises(Cancelled):
            task.result()


def test_stopping_a_background_task_ends_it_at_its_next_checkpoint():
    started = threading.Event()
    task = Background(_until_cancelled, started)   # outside any analysis: only stop() ends it
    started.wait(5)
    t0 = time.perf_counter()
    task.stop()
    assert time.perf_counter() - t0 < 1
    with pytest.raises(Cancelled):
        task.result()


# ----------------------------------------------------------------- process
def test_a_cancel_kills_the_process_being_waited_for():
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    t0 = time.time()
    with cancellable(token), pytest.raises(Cancelled):
        run_process(SLEEP)
    assert time.time() - t0 < 10                   # not the minute the process wanted


def test_a_process_that_ends_is_waited_for_and_its_failure_reported():
    with cancellable(CancelToken()):
        run_process([sys.executable, "-c", "pass"])
    with pytest.raises(subprocess.CalledProcessError):
        run_process([sys.executable, "-c", "raise SystemExit(3)"])


# ---------------------------------------------------------------- prefetch
def numbers(n: int, closed: list):
    try:
        yield from range(n)
    finally:
        closed.append(True)


def test_prefetch_gives_every_frame_in_order():
    closed: list = []
    assert list(prefetch(numbers(50, closed), depth=4)) == list(range(50))
    assert closed


def test_closing_prefetch_stops_its_thread_and_closes_the_video():
    closed: list = []
    before = threading.active_count()
    frames = prefetch(numbers(10_000, closed), depth=4)
    assert next(frames) == 0
    time.sleep(0.05)                               # the thread fills the queue and waits for room
    frames.close()
    assert closed                                  # the source was closed (a video file: released)
    assert threading.active_count() == before


# ------------------------------------------------------------ result files
def write_result(staged: StagedResult, tag: bytes, scene: bool = True) -> None:
    staged.path("stats.json").write_bytes(b"stats " + tag)
    staged.path("tracks.npz").write_bytes(b"tracks " + tag)
    if scene:
        staged.path("scene.npz").write_bytes(b"scene " + tag)
    staged.path("output.mp4").write_bytes(b"video " + tag)


def read_result(d) -> dict:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


def test_a_result_gets_its_names_when_the_run_ends(tmp_path):
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"1")
        assert not (tmp_path / "output.mp4").exists()          # nothing to show before the end
    assert read_result(tmp_path) == {"output.mp4": b"video 1", "scene.npz": b"scene 1", "stats.json": b"stats 1",
                                     "tracks.npz": b"tracks 1"}


def test_a_run_that_is_cancelled_leaves_the_previous_result_whole(tmp_path):
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"1")
    before = read_result(tmp_path)
    with pytest.raises(Cancelled):
        with StagedResult(tmp_path) as staged:
            write_result(staged, b"2")
            raise Cancelled()
    assert read_result(tmp_path) == before


def test_a_file_the_new_run_did_not_make_does_not_stay_from_the_previous_one(tmp_path):
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"1")
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"2", scene=False)                # no shuttle this time: no 3D scene
    assert read_result(tmp_path) == {"output.mp4": b"video 2", "stats.json": b"stats 2", "tracks.npz": b"tracks 2"}


def test_a_run_that_does_not_draw_the_video_keeps_the_one_it_has(tmp_path):
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"1")
    with StagedResult(tmp_path, keep=("output.mp4",)) as staged:   # a correction of the results
        staged.path("stats.json").write_bytes(b"stats 2")
        staged.path("tracks.npz").write_bytes(b"tracks 2")
        staged.path("scene.npz").write_bytes(b"scene 2")
    assert read_result(tmp_path) == {"output.mp4": b"video 1", "scene.npz": b"scene 2", "stats.json": b"stats 2",
                                     "tracks.npz": b"tracks 2"}


def test_what_a_killed_run_left_is_not_taken_for_the_new_result(tmp_path):
    (tmp_path / "scene.new.npz").write_bytes(b"left by a run killed with the server")
    with StagedResult(tmp_path) as staged:
        write_result(staged, b"1", scene=False)
    assert "scene.npz" not in read_result(tmp_path)


# ------------------------------------------------------------------- video
def small_video(path, n: int = 40) -> bool:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 90))
    if not out.isOpened():
        return False
    for k in range(n):
        out.write(np.full((90, 160, 3), 4 * k, np.uint8))
    out.release()
    return True


def test_the_scan_of_the_takes_stops_and_caches_nothing(tmp_path):
    video, cache = tmp_path / "clip.avi", tmp_path / "takes.npz"
    if not small_video(video):
        pytest.skip("this OpenCV build cannot write a test video")
    background = np.zeros((90, 160, 3), np.uint8)
    with cancellable(cancelled_token()), pytest.raises(Cancelled):
        scan(video, background, cache)
    assert not cache.exists()
    sim, diff = scan(video, background, cache)
    assert len(sim) == len(diff) == 40 and cache.exists()


def test_the_score_decoding_stops():
    """The longest step that is not a loop over the frames: minutes on a long match."""
    cands = [Candidate(real_p=0.9, win_p=(0.8, 0.2)) for _ in range(6)]
    with cancellable(cancelled_token()), pytest.raises(Cancelled):
        decode(cands, start_known=True, first_server=0)
    assert len(decode(cands, start_known=True, first_server=0).winner) == 6     # and runs to its end otherwise


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_an_aborted_video_writer_leaves_no_ffmpeg_running(tmp_path, monkeypatch):
    # the CPU encoder: the one of a graphics card may refuse a picture this small
    monkeypatch.setattr(settings, "encoder", "libx264")
    writer = VideoWriter(tmp_path / "out.mp4", 160, 90, 25.0)
    for _ in range(5):
        writer.write(np.zeros((90, 160, 3), np.uint8))
    writer.abort()
    assert writer.proc.poll() is not None          # killed, not left to finish the file
    writer.abort()                                 # harmless twice,
    writer.close()                                 # and close() has nothing left to wait for
