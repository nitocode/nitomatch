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
    assert service.allowed(None, None)  # the local app: open as before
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


# ------------------------------------------------- what an analysis made, lent back (3D replay)
class _Response:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def read(self, n: int) -> bytes:
        chunk = self.data[self.at : self.at + n]
        self.at += n
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_lent_files_are_copied_once(tmp_path):
    asked = []

    def opener(url, timeout):
        asked.append(url)
        return _Response(url.encode())

    links = {"stats.json": "https://s/stats", "scene.npz": "https://s/scene"}
    service.fetch_lent(links, tmp_path / "k1", opener=opener)
    service.fetch_lent(links, tmp_path / "k1", opener=opener)

    assert asked == ["https://s/stats", "https://s/scene"]
    assert (tmp_path / "k1" / "scene.npz").read_bytes() == b"https://s/scene"


def test_a_lent_file_too_large_leaves_nothing(tmp_path):
    def opener(url, timeout):
        return _Response(b"x" * 5000)

    with pytest.raises(ValueError):
        service.fetch_lent({"tracks.npz": "https://s/t"}, tmp_path / "k", opener=opener, limit=1000)
    assert list((tmp_path / "k").iterdir()) == []


def test_lent_files_unused_for_days_go(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    now = new.stat().st_mtime
    service.prune_lent(tmp_path, keep_s=3600, now=now + 1800)
    assert old.exists() and new.exists()
    service.prune_lent(tmp_path, keep_s=3600, now=now + 7200)
    assert not old.exists() and not new.exists()


def test_the_replay_of_lent_files_is_for_the_service_only(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # the whole app is imported (the CI has no torch)
    from fastapi.testclient import TestClient

    from nitobad import api

    body = {
        "key": "a1",
        "stats": "https://s/stats.json",
        "scene": "https://s/scene.npz",
        "tracks": "https://s/tracks.npz",
        "t0": 2.0,
        "t1": 6.0,
    }
    client = TestClient(api.app)
    monkeypatch.setattr(api, "SERVICE_TOKEN", None)
    assert client.post("/api/replay/lent", json=body).status_code == 404  # the local app

    monkeypatch.setattr(api, "SERVICE_TOKEN", "s3cret")
    monkeypatch.setattr(api, "LENT_DIR", tmp_path)
    auth = {"Authorization": "Bearer s3cret"}
    assert client.post("/api/replay/lent", json=body).status_code == 401

    def fetch(links, folder):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "stats.json").write_text(json.dumps({"events": {"hits": []}}), encoding="utf-8")

    built = []
    monkeypatch.setattr(api.service, "fetch_lent", fetch)
    monkeypatch.setattr(api.replay, "build", lambda d, stats, t0, t1: built.append((d.name, t0, t1)) or {"ok": 1})
    r = client.post("/api/replay/lent", json=body, headers=auth)
    assert r.status_code == 200 and r.json() == {"ok": 1}
    assert built == [("a1", 2.0, 6.0)]

    assert client.post("/api/replay/lent", json={**body, "key": "../x"}, headers=auth).status_code == 422
    assert (
        client.post("/api/replay/lent", json={**body, "scene": "file:///etc/passwd"}, headers=auth).status_code == 400
    )
    assert client.post("/api/replay/lent", json={**body, "t1": 1.0}, headers=auth).status_code == 400


def test_the_export_of_lent_files_needs_the_service_token(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from fastapi.testclient import TestClient

    from nitobad import api

    body = {"key": "a1", "kind": "match", "stats": "https://s/stats.json"}
    client = TestClient(api.app)
    monkeypatch.setattr(api, "SERVICE_TOKEN", None)
    assert client.post("/api/export/lent", json=body).status_code == 404  # the local app

    monkeypatch.setattr(api, "SERVICE_TOKEN", "s3cret")
    monkeypatch.setattr(api, "LENT_DIR", tmp_path / "lent")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    auth = {"Authorization": "Bearer s3cret"}
    assert client.post("/api/export/lent", json=body).status_code == 401

    def fetch(links, folder):
        folder.mkdir(parents=True, exist_ok=True)
        if "stats.json" in links:
            (folder / "stats.json").write_text(json.dumps({"players": []}), encoding="utf-8")

    monkeypatch.setattr(api.service, "fetch_lent", fetch)
    r = client.post("/api/export/lent", json=body, headers=auth)
    assert r.status_code == 200 and r.json()["sport"] == "badminton"
    assert client.post("/api/export/lent", json={**body, "stats": None}, headers=auth).status_code == 400
    assert (
        client.post("/api/export/lent", json={**body, "stats": "file:///etc/passwd"}, headers=auth).status_code == 400
    )
    setup = {"key": "a1", "kind": "setup", "settings": {"mode": "singles"}, "video": {"name": "../final.mp4"}}
    r = client.post("/api/export/lent", json=setup, headers=auth)
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert client.post("/api/export/lent", json={**setup, "settings": {}}, headers=auth).status_code == 400
    assert not list((tmp_path / "exports").iterdir())  # the bundle goes once sent
