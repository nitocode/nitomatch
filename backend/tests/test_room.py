"""A disk that is full, or would be: what is refused, what is said, and that nothing half written stays."""

import asyncio
import errno
import os
import shutil
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from nitobad import room
from nitobad.jobs import ABANDONED_S, JobStore, drop_abandoned, new_job, receive_job
from nitobad.outputs import whole
from nitobad.video import VideoWriter, drop_cuts, trim_name

GB = 10**9
Usage = namedtuple("Usage", "total used free")
META = {"width": 2704, "height": 1520, "fps": 60.0, "duration_s": 800.0}  # 800 s at 100 Mb/s: 10 GB


@pytest.fixture
def disk(monkeypatch):
    """disk(n): the disk says it has n bytes left."""

    def left(free: int) -> None:
        monkeypatch.setattr(shutil, "disk_usage", lambda _path: Usage(500 * GB, 500 * GB - free, free))

    return left


class Engine:
    error: Exception | None = None

    def validate(self, settings: dict) -> None:
        pass

    def run(self, video, out_dir, settings, progress, render=True) -> None:
        if self.error:
            raise self.error


def job(store: JobStore, **fields) -> str:
    folder = store.root / "0123456789ab"
    folder.mkdir()
    (folder / "input.mp4").write_bytes(b"video")
    store._save(
        {"id": folder.name, "video": "input.mp4", "status": "uploaded", "settings": None, "meta": META, **fields}
    )
    return folder.name


def finished(store: JobStore, job_id: str) -> dict:
    for _ in range(400):
        if (got := store.get(job_id))["status"] in ("done", "error") and store.running is None:
            return got
        time.sleep(0.01)
    raise AssertionError(got)


async def _pieces(*pieces, then: Exception | None = None):
    for piece in pieces:
        yield piece
    if then:
        raise then


def test_a_video_that_cannot_fit_is_refused_before_it_is_written(tmp_path, disk):
    disk(10 * GB)
    with pytest.raises(room.NoRoom) as refused:
        asyncio.run(receive_job(tmp_path, "a.mp4", _pieces(b"x"), 16 * GB))
    assert refused.value.told() == {"code": "no_room", "folder": str(tmp_path), "needed": 17 * GB, "free": 10 * GB}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "pieces, size, error",
    [
        (_pieces(b"x" * 10, then=OSError(errno.ENOSPC, "No space left on device")), 100, OSError),  # the disk fills up
        (_pieces(b"x" * 10, then=ConnectionError()), 100, ConnectionError),  # the page is closed
        (_pieces(b"x" * 10), 100, ValueError),  # cut short
        (_pieces(b"not a video"), 11, ValueError),
    ],
)
def test_an_upload_that_fails_leaves_nothing(tmp_path, pieces, size, error):
    with pytest.raises(error):
        asyncio.run(receive_job(tmp_path, "a.mp4", pieces, size))
    assert not list(tmp_path.iterdir())


def test_a_copy_that_fails_leaves_nothing(tmp_path):
    class Full:
        sent = 0

        def read(self, size):
            self.sent += 1
            if self.sent > 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return b"0" * 1000

    with pytest.raises(OSError):
        new_job(tmp_path, "a.mp4", Full())
    assert not list(tmp_path.iterdir())


def test_copies_cut_short_by_an_earlier_version_are_deleted(tmp_path):
    old = time.time() - ABANDONED_S - 60

    def folder(name: str, *files: str, at: float = old) -> Path:
        (tmp_path / name).mkdir()
        for file in files:
            (tmp_path / name / file).write_bytes(b"12345")
            os.utime(tmp_path / name / file, (at, at))
        return tmp_path / name

    gone = folder("aaaaaaaaaaaa", "input.mp4")
    kept = [
        folder("bbbbbbbbbbbb", "input.mp4", at=time.time()),  # being copied now
        folder("cccccccccccc", "input.mp4", "job.json"),
        folder("dddddddddddd", "input.mp4", "notes.txt"),  # not only ours
        folder("holidays-2026", "input.mp4"),
        folder("eeeeeeeeeeee"),
    ]
    assert drop_abandoned(tmp_path) == 5
    assert not gone.exists() and all(d.exists() for d in kept)


def test_what_an_analysis_writes_is_estimated():
    whole_video = room.analysis_bytes(META, 10 * GB, 800, cut=False)
    assert 3 * GB < whole_video < 6 * GB
    part = room.analysis_bytes(META, 10 * GB, 400, cut=True)
    assert whole_video < part < 2 * whole_video
    assert room.analysis_bytes(META, 10 * GB, 400, cut=True, cut_made=True) == pytest.approx(whole_video / 2, rel=0.01)
    # a video from the web, much more compressed: what is made from it is smaller too
    assert room.analysis_bytes(META, GB // 2, 800, cut=False) < whole_video / 2


def test_an_analysis_that_cannot_fit_does_not_start(tmp_path, disk):
    store = JobStore(tmp_path / "jobs", Engine())
    job_id = job(store)
    (store.dir(job_id) / "input.mp4").write_bytes(b"0" * 1000)
    disk(GB)  # just the margin
    with pytest.raises(room.NoRoom):
        store.enqueue(job_id, {"trim": [0, 60]})
    assert store.get(job_id)["status"] == "uploaded"
    disk(100 * GB)
    store.enqueue(job_id, {"trim": [0, 60]})
    assert finished(store, job_id)["status"] == "done"


def test_a_disk_that_fills_up_on_the_way_is_told(tmp_path, disk):
    engine = Engine()
    engine.error = OSError(errno.ENOSPC, "No space left on device")
    store = JobStore(tmp_path / "jobs", engine)
    job_id = job(store)
    disk(100 * GB)
    store.enqueue(job_id, {})
    end = finished(store, job_id)
    assert end["status"] == "error" and "Errno" not in end["error"]
    assert end["error_room"]["needed"] is None and end["error_room"]["folder"] == str(store.root)
    engine.error = RuntimeError("no player found")
    store.enqueue(job_id, {})
    assert finished(store, job_id)["error_room"] is None


def test_a_cache_is_written_whole_or_not_at_all(tmp_path):
    cache = tmp_path / "people.pkl"
    cache.write_bytes(b"before")
    with pytest.raises(OSError):
        with whole(cache) as new:
            new.write_bytes(b"hal")
            raise OSError(errno.ENOSPC, "No space left on device")
    assert cache.read_bytes() == b"before" and list(tmp_path.iterdir()) == [cache]
    with whole(cache) as new:
        new.write_bytes(b"after")
    assert cache.read_bytes() == b"after" and list(tmp_path.iterdir()) == [cache]


def test_the_words_of_ffmpeg_are_understood():
    assert room.is_no_room(RuntimeError("ffmpeg failed (1): av_interleaved_write_frame(): No space left on device"))
    assert not room.is_no_room(RuntimeError("ffmpeg failed (1): Invalid data found"))


def test_a_cache_still_being_read_is_replaced(tmp_path):
    cache = tmp_path / "ball.npz"
    np.savez(cache, a=np.arange(3))
    with np.load(cache) as before:  # Windows refuses to replace a file that is open
        assert before["a"].sum() == 3
        with whole(cache) as new:
            np.savez(new, a=np.arange(5))
    with np.load(cache) as after:
        assert len(after["a"]) == 5
    assert list(tmp_path.iterdir()) == [cache]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_video_that_stops_on_a_full_disk_says_so(tmp_path, disk):
    disk(100 * GB)
    frame = np.zeros((90, 160, 3), np.uint8)

    def write() -> None:
        writer = VideoWriter(tmp_path / "missing" / "out.mp4", 160, 90, 25.0)  # ffmpeg cannot write there
        try:
            for _ in range(200):
                writer.write(frame)
            writer.close()
        finally:
            writer.abort()

    with pytest.raises((OSError, RuntimeError)) as other:
        write()
    assert not isinstance(other.value, room.NoRoom)
    disk(0)
    with pytest.raises(room.NoRoom):
        write()


def test_the_part_cut_by_an_earlier_run_goes(tmp_path):
    (tmp_path / trim_name(0, 40)).write_bytes(b"cut")
    (tmp_path / "input.mp4").write_bytes(b"video")
    drop_cuts(tmp_path)
    assert [f.name for f in tmp_path.iterdir()] == ["input.mp4"]
