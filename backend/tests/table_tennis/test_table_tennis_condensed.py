"""The condensed match: what it keeps of the match, its sound, and the job that makes it."""

import json
import shutil
import subprocess
import time

import cv2
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from table_tennis_rally import BEHIND

from nitobad.video import Capture, ffmpeg_bin
from nitomatch.sports.table_tennis import hud_sample, jobs, condensed
from nitomatch.sports.table_tennis.api import build_router
from nitomatch.sports.table_tennis.jobs import TableTennisStore
from nitomatch.sports.table_tennis.table import Table

FPS, SECONDS, RATE = 30, 20, 48000
NOTHING = {"scoreboard": False, "strip": False, "landings": False, "ending": False, "trail": False, "bounces": False,
           "shots": False}  # fmt: skip
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")


def rally(t0, t1):
    return {"t0": t0, "t1": t1}


def test_each_point_is_kept_with_a_moment_around_it():
    kept = condensed.spans([rally(5, 7), rally(20, 24)], 30, 3000)
    assert kept == [(120, 276), (570, 786)]


def test_close_points_are_not_shown_twice_and_the_video_ends_are_kept_to():
    assert condensed.spans([rally(0.5, 2), rally(4, 6)], 30, 200) == [(0, 200)]
    assert condensed.spans([rally(4, 9), rally(5, 6)], 30, 3000) == [(90, 336)]
    assert condensed.spans([], 30, 3000) == []


def write_match(path, sound=True):
    """A video whose grey says the second it is at, and whose sound is a tone from 10 to 12 s."""
    silent = path.with_name("silent.mp4")
    out = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 180))
    for f in range(SECONDS * FPS):
        out.write(np.full((180, 320, 3), 20 + 10 * (f // FPS), np.uint8))
    out.release()
    if not sound:
        silent.replace(path)
        return
    tone = "sine=frequency=1000:sample_rate=48000:duration=20,volume='between(t,10,12)':eval=frame"
    cmd = [
        ffmpeg_bin(),
        "-v",
        "error",
        "-y",
        "-i",
        str(silent),
        "-f",
        "lavfi",
        "-i",
        tone,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
    ]
    subprocess.run([*cmd, str(path)], check=True)


def made_match(*times):
    size = [320, 180]
    match = hud_sample._match(Table(np.array(BEHIND) / 4), size, ["Ana", "Bo"], 3, 11)
    point = match["points"][-1]
    match["points"] = [{**point, "id": i, "t0": a, "t1": b, "hits": []} for i, (a, b) in enumerate(times)]
    match["video"] = {"fps": FPS, "width": 320, "height": 180, "duration_s": SECONDS}
    match["settings"] = {"hud": NOTHING}
    return match


def tracks(folder):
    n = SECONDS * FPS
    np.savez(folder / "tracks.npz", ball_xy=np.zeros((n, 2)), ball_seen=np.zeros(n, bool), to_cur=np.zeros((0, 3, 3)),
             size=np.array([320, 180]))  # fmt: skip


def seconds_shown(path):
    cap, out = Capture(path), []
    while True:
        ok, frame = cap.read()
        if not ok:
            return np.array(out)
        out.append((frame[60:120, 100:200].mean() - 20) / 10)


def heard(path):
    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    x = np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.int16).astype(float)
    return np.sqrt((x[: len(x) // 480 * 480].reshape(-1, 480) ** 2).mean(1))  # every 10 ms


@needs_ffmpeg
def test_the_pictures_and_the_sound_of_the_points_stay_together(tmp_path):
    write_match(tmp_path / "match.mp4")
    tracks(tmp_path)
    match = made_match((3, 4), (11, 11.8))  # kept: 2 to 6.2 s, then 10 to 14 s
    said = condensed.render(tmp_path / "match.mp4", tmp_path, match, NOTHING)
    video = tmp_path / condensed.NAME
    shown = seconds_shown(video)
    assert len(shown) == round(8.2 * FPS) and said["duration_s"] == 8.2 and said["points"] == 2
    assert said["bytes"] == video.stat().st_size
    assert np.allclose(shown[[5, 65, 125, 130, 200]], [2, 4, 6, 10, 12], atol=0.4)
    loud = np.flatnonzero(heard(video) > 500) / 100
    assert abs(loud[0] - 4.2) < 0.06 and abs(loud[-1] - 6.2) < 0.06  # the tone starts with the second point
    assert not list(tmp_path.glob("*.wav")) and not list(tmp_path.glob("*.new.*"))


@needs_ffmpeg
def test_a_video_without_sound_is_no_error(tmp_path):
    write_match(tmp_path / "match.mp4", sound=False)
    tracks(tmp_path)
    condensed.render(tmp_path / "match.mp4", tmp_path, made_match((3, 4)), NOTHING)
    assert not condensed._has_sound(tmp_path / condensed.NAME)


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A match analysed, with the engine's part of a correction left out: only match.json counts here."""
    monkeypatch.delenv("NITOMATCH_SERVICE_TOKEN", raising=False)

    def run(self, video, out_dir, settings, progress, render=True):
        points = [(3, 4)] if settings["point_overrides"] else [(3, 4), (11, 11.8)]
        (out_dir / "match.json").write_text(json.dumps(made_match(*points)), encoding="utf-8")

    monkeypatch.setattr(jobs.TableTennisEngine, "run", run)
    write_match(tmp_path / "match.mp4", sound=False)
    store = TableTennisStore(tmp_path / "data")
    with open(tmp_path / "match.mp4", "rb") as video:
        ident = store.create("final.mp4", video)["id"]
    tracks(store.dir(ident))
    store.ident = ident
    return store


def ended(store):
    for _ in range(1000):
        job = store.get(store.ident)
        if job["status"] not in ("queued", "processing"):
            return job
        time.sleep(0.02)
    raise AssertionError("still running")


@needs_ffmpeg
def test_the_job_makes_it_and_says_when_a_correction_came_since(store):
    app = FastAPI()
    app.include_router(build_router(store))
    web, url = TestClient(app), f"/api/table-tennis/jobs/{store.ident}"
    assert web.post(f"{url}/condensed").status_code == 409  # not analysed yet
    said = {"corners": BEHIND, "point_overrides": {}, "hud": NOTHING}
    store.engine.run(None, store.dir(store.ident), said, None)
    before = store.update(store.ident, status="done", settings=said)
    assert web.get(f"{url}/condensed").status_code == 404

    assert web.post(f"{url}/condensed").json()["only_condensed"]
    job = ended(store)
    assert job["correct_error"] is None and job["condensed"]["points"] == 2 and not job["condensed"]["stale"]
    assert not job["has_output"] and job["settings"] == before["settings"]  # the rest of the job is as it was
    sent = web.get(f"{url}/condensed", params={"download": True})
    assert sent.status_code == 200 and "final-condensed.mp4" in sent.headers["content-disposition"]

    store.correct(store.ident, {"point_overrides": {"11": {"ignore": True}}})
    job = ended(store)
    assert job["condensed"]["stale"] and not job["only_condensed"]
    store.draw_condensed(store.ident)
    job = ended(store)
    assert job["condensed"]["points"] == 1 and not job["condensed"]["stale"]
