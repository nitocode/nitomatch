"""The app run as the service of another server: its token, and the videos it lends through
links instead of uploading them (service.py, jobs.new_remote_job)."""
import json

import cv2
import numpy as np
import pytest

from nitobad import service
from nitobad.jobs import JobStore


class NoEngine:
    def validate(self, settings: dict) -> None:
        pass

    def run(self, *args, **kwargs) -> None:
        raise AssertionError("nothing is analysed here")


def _video(path, frames: int = 50) -> str:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    for i in range(frames):
        writer.write(np.full((180, 320, 3), i * 4 % 255, np.uint8))
    writer.release()
    return str(path)


def test_a_lent_video_is_read_where_it_is(tmp_path):
    # OpenCV reads a web link as it reads a file: the test lends a file of its own
    source = _video(tmp_path / "match.avi")
    store = JobStore(tmp_path / "jobs", engine=NoEngine())
    job = store.create_remote("match.mp4", source)

    assert job["video_url"] == source and job["video"] is None
    assert job["meta"]["width"] == 320 and job["meta"]["height"] == 180
    assert (store.dir(job["id"]) / "thumb.jpg").is_file()
    # nothing of the video was copied
    assert sorted(p.name for p in store.dir(job["id"]).iterdir()) == ["job.json", "thumb.jpg"]
    assert store.video_path(job["id"]) == source

    # a new link to the same video, once the first one has expired
    store.update(job["id"], video_url="https://example.org/match.mp4?signed=2")
    assert store.video_path(job["id"]) == "https://example.org/match.mp4?signed=2"
    saved = json.loads((store.dir(job["id"]) / "job.json").read_text(encoding="utf-8"))
    assert saved["video_url"] == "https://example.org/match.mp4?signed=2"


def test_a_link_that_is_not_a_video_leaves_nothing(tmp_path):
    store = JobStore(tmp_path / "jobs", engine=NoEngine())
    (tmp_path / "notes.txt").write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError):
        store.create_remote("match.mp4", str(tmp_path / "notes.txt"))
    assert list((tmp_path / "jobs").iterdir()) == []


def test_an_uploaded_video_is_still_a_file(tmp_path):
    store = JobStore(tmp_path / "jobs", engine=NoEngine())
    with open(_video(tmp_path / "match.avi"), "rb") as fh:
        job = store.create("match.avi", fh)
    assert "video_url" not in job
    assert store.video_path(job["id"]) == store.dir(job["id"]) / "input.avi"


def test_the_token_guards_the_service_only():
    assert service.allowed(None, None)                       # the local app: open as before
    assert service.allowed("Bearer anything", None)
    assert service.allowed("Bearer s3cret", "s3cret")
    assert not service.allowed(None, "s3cret")
    assert not service.allowed("Bearer wrong", "s3cret")
    assert not service.allowed("s3cret", "s3cret")


def test_only_web_links_are_lent():
    assert service.link_ok("https://bucket.example.org/v.mp4?X-Amz-Signature=abc")
    assert service.link_ok("http://api:8000/api/storage/token/")
    assert not service.link_ok("/etc/passwd")
    assert not service.link_ok("file:///etc/passwd")
    assert not service.link_ok("https://x.org/a b")
    assert not service.link_ok("https://x.org/a\r\nHost: evil")
