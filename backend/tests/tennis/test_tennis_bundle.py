"""An analysed tennis match carried to another computer (bundle.py), corrected there without its video, and the job of a
worker (worker.py)."""

import json
import pickle
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from nitomatch import exchange
from nitomatch.sports.tennis import analyse, bundle, cache, worker
from nitomatch.sports.tennis.api import build_router
from nitomatch.sports.tennis.court import Court
from nitomatch.sports.tennis.events import Hit, Point, Rally
from nitomatch.sports.tennis.jobs import TennisStore

CORNERS = [[219.9, 597.7], [1783.6, 624.6], [1149.3, 369.1], [810.1, 364.5]]
IDENT = "0123456789abcdef0123456789abcdef"
META = {"width": 1920, "height": 1080, "fps": 30.0, "duration_s": 4.0, "frames": 120}


def write_video(path, size=None):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    for _ in range(60):
        out.write(np.full((180, 320, 3), 90, np.uint8))
    out.release()


@pytest.fixture
def analysed(tmp_path, monkeypatch):
    """A job's folder after an analysis: the points are kept, build() is short."""

    def build(points, rallies, pl, cam, court, job, sps, meta, step):
        return {
            "video": {"duration_s": meta["duration_s"]},
            "names": job.names,
            "hands": {side: {"hand": job.hands.get(side, "right")} for side in "AB"},
            "points": [{"id": i} for i in range(len(points))],
            "stats": {"0": {"points_won": 1, "aces": 0, "winners": 0}, "match": {"points": 1, "rally_max": 2}},
            "score": {"text": "15-0"},
        }

    monkeypatch.setattr(analyse, "build", build)
    out = tmp_path / "made"
    out.mkdir()
    settings = {"corners": CORNERS, "names": ["Ana", "Bo"], "trim": [1.0, 3.0]}
    job = analyse.TennisSettings.from_dict(settings)
    court = Court(np.asarray(CORNERS))
    hits = [Hit(10, 0, 0, np.array([5.0, -0.5]), np.array([900.0, 500.0]), 2.0, serve=True)]
    rally = Rally(hits, 60, trust=4.0)
    got = {"key": analyse._events_key(job), "meta": META, "court": court, "cam": None, "players": None, "sps": 30.0, "step": 1,
           "rallies": [rally], "points": [Point([rally])]}  # fmt: skip
    cache.save(out, got)
    np.savez_compressed(out / "tracks.npz", sps=30.0)
    match = {"video": {"offset_s": 1.0, "source": "final.mp4"}, "timings": {"render_s": 7.0}}
    (out / "match.json").write_text(json.dumps(match), encoding="utf-8")
    return out, settings


def client(store):
    app = FastAPI()
    app.include_router(build_router(store))
    return TestClient(app)


def test_a_match_opened_elsewhere_is_corrected_without_its_video(analysed, tmp_path):
    out, settings = analysed
    videos = tmp_path / "storage"
    videos.mkdir()
    write_video(videos / "final.mp4")
    bundle.export(out, settings, META, "final.mp4", "job-1", videos / "analysis.zip")
    store = TennisStore(tmp_path / "data", [videos])
    web = client(store)
    asked = {"bundle": str(videos / "analysis.zip"), "video": str(videos / "final.mp4"), "name": IDENT}
    job = web.post("/api/tennis/import/local", json=asked).json()
    assert job["id"] == IDENT and job["status"] == "done"
    assert web.post("/api/tennis/import/local", json=asked).status_code == 409
    assert web.post("/api/tennis/import/local", json={**asked, "replace": True}).status_code == 201

    (videos / "final.mp4").unlink()  # the server no longer keeps it
    assert web.post(f"/api/tennis/jobs/{IDENT}/correct", json={"hands": {"B": "left"}}).status_code == 200
    for _ in range(200):
        if store.get(IDENT)["status"] == "done":
            break
        time.sleep(0.02)
    match = web.get(f"/api/tennis/jobs/{IDENT}/match.json").json()
    assert match["hands"]["B"]["hand"] == "left"
    assert match["video"]["offset_s"] == 1.0 and match["video"]["source"] == "final.mp4"

    again = web.get(f"/api/tennis/jobs/{IDENT}/bundle")
    assert again.status_code == 200
    (videos / "edited.zip").write_bytes(again.content)
    assert exchange.read(videos / "edited.zip", "tennis")["kind"] == "analysis"
    assert not list(store.root.glob("export-*"))
    assert web.delete(f"/api/tennis/jobs/{IDENT}").status_code == 200


def test_only_files_lent_to_the_app_are_imported(analysed, tmp_path):
    out, settings = analysed
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    write_video(outside / "final.mp4")
    bundle.export(out, settings, META, "final.mp4", "job-1", outside / "analysis.zip")
    web = client(TennisStore(tmp_path / "data", []))
    asked = {"bundle": str(outside / "analysis.zip"), "video": str(outside / "final.mp4"), "name": IDENT}
    assert web.post("/api/tennis/import/local", json=asked).status_code == 400
    assert web.post("/api/tennis/import/local", json={**asked, "name": "../up"}).status_code == 422


class Trap:
    def __reduce__(self):
        return (print, ("called",))


def test_a_points_file_can_only_hold_what_the_engine_writes(tmp_path, capsys):
    (tmp_path / cache.NAME).write_bytes(pickle.dumps({"key": {}, "points": Trap()}))
    assert cache.load(tmp_path) is None
    assert capsys.readouterr().out == ""


def test_the_corners_of_a_lent_video_are_for_the_service_only(tmp_path, monkeypatch):
    monkeypatch.delenv("NITOMATCH_SERVICE_TOKEN", raising=False)
    web = client(TennisStore(tmp_path / "data"))
    asked = {"url": "https://server.example/video.mp4", "corners": CORNERS, "t": 0}
    assert web.post("/api/tennis/court/snap/lent", json=asked).status_code == 404
    monkeypatch.setenv("NITOMATCH_SERVICE_TOKEN", "x")
    assert web.post("/api/tennis/court/snap/lent", json={**asked, "url": "file:///etc/hosts"}).status_code == 400


def test_a_worker_sends_the_video_the_results_and_the_bundle(analysed, tmp_path, monkeypatch):
    out, settings = analysed

    def run(video, folder, asked, progress):
        for name in bundle.FILES:
            (folder / name).write_bytes((out / name).read_bytes())
        (folder / "output.mp4").write_bytes(b"drawn")
        return {"names": ["Ana", "Bo"], "hands": {"A": {"hand": "left"}}, "stats": {}, "score": {"text": "15-0"}}

    monkeypatch.setattr(analyse, "run", run)
    job = {"id": "job-1", "video": {"url": "https://x", "name": "a.mov"}, "settings": {**settings, "name": "Final"}}
    folder = tmp_path / "work"
    folder.mkdir()
    sent, match = worker.analyse(job, folder, lambda url, path, size: write_video(path), lambda *a: None)
    assert [name for name, _, _ in sent] == ["output.mp4", "match.json", "analysis.zip"]
    assert exchange.read(sent[2][1], "tennis")["name"] == "Final"
    assert worker.summary(match)["players"][0] == {
        "name": "Ana", "hand": "left", "points_won": None, "aces": None, "winners": None
    }  # fmt: skip
    with pytest.raises(worker.JobError, match="corners"):
        worker.analyse({**job, "settings": {"corners": []}}, folder, None, lambda *a: None)
