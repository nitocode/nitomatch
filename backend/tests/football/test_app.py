"""The football application and its routes, and the answers it writes: a tiny synthetic data folder, the routes
called through a test client (no network)."""

import json
import os
import shutil
import sys
import time
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import Calibration

cv2 = pytest.importorskip("cv2")


def project(root: Path) -> Path:
    """matches/m1 (one camera, calibrated) and runs/m1 with fused results, all synthetic."""
    match = root / "matches" / "m1"
    (match / "calib").mkdir(parents=True)
    (root / "videos").mkdir()
    video = root / "videos" / "a.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    for _ in range(30):
        writer.write(np.full((180, 320, 3), (40, 140, 40), np.uint8))
    writer.release()
    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    Calibration("cam1", 30, 20, CameraModel(320, 180, 0.62, -0.3, 0.02, rotation, translation)).save(
        match / "calib" / "cam1.json"
    )
    (match / "match.yaml").write_text(
        "match: {name: Essai}\ncameras:\n  - {id: cam1, file: ../../videos/a.avi, offset_s: 0}\n"
        "teams:\n  - {id: A, name: Blancs, colour: white}\n  - {id: B, name: Autres}\n",
        encoding="utf-8",
    )
    run = root / "runs" / "m1"
    (run / "cam1").mkdir(parents=True)
    (run / "cam1" / "tracks.csv").write_text(
        "frame,time,track_id,kind,conf,x1,y1,x2,y2\n"
        + "".join(f"{f},{f / 25:.2f},7,person,0.9,100,60,120,120\n" for f in range(30)),
        encoding="utf-8",
    )
    (run / "players.json").write_text(
        json.dumps(
            {
                "cameras": ["cam1"],
                "players": [
                    {"id": "A1", "name": None, "team": "A", "role": "player", "pieces": {"cam1": [[7, 0, 29]]}}
                ],
            }
        ),
        encoding="utf-8",
    )
    (run / "positions.csv").write_text(
        "time,player,name,team,x_m,y_m,cameras\n0.0,A1,,A,10,5,cam1\n0.1,A1,,A,10.2,5,cam1\n0.0,ball,,,12,6,cam1\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture(autouse=True)
def quick_machine(monkeypatch):
    """The time report names the computer; here without looking at the GPU (slow)."""
    import nitomatch.sports.football.app

    monkeypatch.setattr(nitomatch.sports.football.app, "machine", lambda: {"gpu": None, "profile": "test"})


def finished(job, timeout=30.0):
    end = time.time() + timeout
    while job.state in ("waiting", "running") and time.time() < end:
        time.sleep(0.05)
    return job


CLIENT = None  # the test client of the current test (see `server`)
APP = None  # ...and the application behind it


@pytest.fixture
def server(tmp_path):
    """The routes of a football application over a synthetic data folder: ("", folder). The first value is what
    the addresses of the tests start with (they were written for a real server)."""
    global CLIENT, APP
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nitomatch.sports.football.api import build_router
    from nitomatch.sports.football.app import App

    APP = App(project(tmp_path))
    web = FastAPI()
    web.include_router(build_router(APP))
    with TestClient(web) as CLIENT:
        yield "", tmp_path


def address(url: str) -> str:
    """Where the application answers: /api/football/..."""
    return url.replace("/api/", "/api/football/", 1) if "/api/football/" not in url else url


def get(url, headers=None):
    answer = CLIENT.get(address(url), headers=headers or {})
    if answer.status_code >= 400:
        raise urllib.error.HTTPError(url, answer.status_code, answer.text, answer.headers, None)
    return answer.status_code, answer.headers, answer.content


def send(url, method, body=b"", content_type="application/json"):
    answer = CLIENT.request(method, address(url), content=body or None, headers={"Content-Type": content_type})
    data = answer.json()
    if isinstance(data, dict) and "detail" in data:
        data["error"] = data["detail"]  # the reason of a refusal, as the tests read it
    return answer.status_code, data


def test_matches_positions_and_video(server):
    base, _ = server
    status, _, body = get(f"{base}/api/matches")
    matches = json.loads(body)
    assert status == 200 and matches[0]["id"] == "m1" and matches[0]["cameras"][0]["calibrated"]
    positions = json.loads(get(f"{base}/api/matches/m1/positions")[2])
    assert positions["players"]["A1"]["rows"][1] == [0.1, 10.2, 5.0] and positions["ball"] == [[0.0, 12.0, 6.0]]
    assert positions["colours"]["A"] == "#f5f5f5" and positions["pitch"]["length_m"] == 30
    status, headers, body = get(f"{base}/api/matches/m1/video/cam1", {"Range": "bytes=10-19"})
    assert status == 206 and len(body) == 10 and headers["Content-Range"].startswith("bytes 10-19/")


def test_create_match_and_upload(server):
    base, root = server
    status, answer = send(f"{base}/api/matches", "POST", json.dumps({"name": "Jeudi soir", "videos": []}).encode())
    assert status == 400 and "video" in answer["error"]
    status, answer = send(
        f"{base}/api/matches",
        "POST",
        json.dumps(
            {
                "name": "Jeudi soir",
                "videos": ["videos/a.avi", "videos/a.avi"],
                "teams": [
                    {"name": "Blancs", "colour": "white", "goalkeeper": "fixed"},
                    {"name": "Autres", "colour": ""},
                ],
                "players": [{"name": "Léo", "team": "A"}],
            }
        ).encode(),
    )
    assert status == 201 and answer["id"] == "jeudi-soir"
    from nitomatch.sports.football.config import load

    config = load(root / "matches" / "jeudi-soir" / "match.yaml")
    assert config.cameras[1].offset_s is None and config.team("B").colour is None and config.players[0].name == "Léo"
    status, answer = send(f"{base}/api/upload?name=new.mp4", "PUT", b"0123456789", "video/mp4")
    assert status == 201 and (root / "videos" / "new.mp4").read_bytes() == b"0123456789"
    assert send(f"{base}/api/upload?name=x.exe", "PUT", b"x", "application/octet-stream")[0] == 400


def test_nothing_outside_the_project(server):
    base, _ = server
    for url in (
        "/api/football/matches/..%2F..%2Fetc",
        "/api/football/matches/m1/files/..%2F..%2Fmatches%2Fm1%2Fmatch.yaml",
    ):
        with pytest.raises(urllib.error.HTTPError) as error:
            get(base + url)
        assert error.value.code == 404


def test_an_uncalibrated_camera_stops_the_analysis(server):
    from nitomatch.sports.football.app import App, Job, run_job

    _, root = server
    (root / "matches" / "m1" / "calib" / "cam1.json").unlink()
    steps = App(root).plan("m1")
    job = Job("x", "m1", "analyse", steps)
    run_job(job)
    assert job.state == "failed" and "calibr" in job.error


def test_detection_is_told_the_match(server):
    """The match file says the pitch, and on a full-size one the detector looks at each picture in tiles."""
    from nitomatch.sports.football.app import App

    _, root = server
    step = next(s for s in App(root).plan("m1", redo={"detect"}) if s.kind == "detect")
    assert step.run[step.run.index("--match") + 1] == str(root / "matches" / "m1" / "match.yaml")


def test_answers_become_lines_of_names_yaml(tmp_path):
    from nitomatch.sports.football.config import from_dict
    from nitomatch.sports.football.naming import load_names_file, read_names
    from nitomatch.sports.football.review import apply_answer, apply_names

    project(tmp_path)
    config = from_dict(
        {
            "cameras": [{"id": "cam1", "file": "a.avi"}],
            "teams": [{"id": "A", "name": "Blancs"}, {"id": "B", "name": "Autres"}],
        }
    )
    run = tmp_path / "runs" / "m1"
    apply_names(run, config, {"A1": "Léo"})
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["7"]}
    question = {"camera": "cam1", "track": 7, "first": 0, "last": 29, "name": "Léo"}
    apply_answer(run, config, question, "no")
    apply_answer(run, config, question, "Sam")
    names = read_names(run / "cam1" / "names.yaml")
    refused = read_names(run / "cam1" / "names.yaml", refused=True)
    assert names["Sam"] == [(7, 0.6)] and refused["Léo"] == [(7, 0.6)]


def test_a_job_stops_at_once_and_leaves_the_old_results(tmp_path):
    from nitomatch.sports.football.app import App, Step, read_timings

    app = App(project(tmp_path))
    run = tmp_path / "runs" / "m1"
    half = run / "cam1" / "tracks.csv.part"
    # a "detection" that writes half a file, then takes its time
    script = (
        "import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text('half'); "
        "print('  frame 25 (1 s)', flush=True); time.sleep(60)"
    )
    steps = [
        Step("Détecter (cam1)", [sys.executable, "-c", script, str(half)], "detect", "cam1", 300.0, total_frames=100),
        Step("Statistiques", [sys.executable, "-c", "pass"], "stats", None, 300.0),
    ]
    job = app.start("m1", steps, "analyse")
    end = time.time() + 20
    while not (half.exists() and steps[0].progress) and time.time() < end:
        time.sleep(0.05)
    assert steps[0].progress == 0.25
    asked = time.time()
    app.cancel(job.id)
    finished(job)
    assert job.state == "cancelled" and time.time() - asked < 10
    assert [s.state for s in steps] == ["cancelled", "waiting"]
    assert not half.exists() and (run / "cam1" / "tracks.csv").read_text(encoding="utf-8").startswith("frame,")
    record = read_timings(run)[-1]
    assert record["state"] == "cancelled" and record["steps"][0]["kind"] == "detect"
    assert record["steps"][0]["duration_s"] > 0 and record["steps"][1]["duration_s"] is None


def test_jobs_of_different_matches_run_together_when_allowed(tmp_path, monkeypatch):
    from nitomatch.sports.football.app import App, Step

    root = project(tmp_path)
    shutil.copytree(root / "matches" / "m1", root / "matches" / "m2")
    app = App(root)
    waiting = [sys.executable, "-c", "import time; time.sleep(60)"]

    def long_job(match: str):
        return app.start(match, [Step("Statistiques", list(waiting), "stats", None, 60.0)], "answers")

    monkeypatch.delenv("NITOMATCH_PARALLEL_JOBS", raising=False)
    first = long_job("m1")
    try:
        # one job at a time by default: a computer's graphics card is shared
        with pytest.raises(RuntimeError, match="already being computed"):
            long_job("m2")
        monkeypatch.setenv("NITOMATCH_PARALLEL_JOBS", "2")
        second = long_job("m2")
        # a match has one job at a time, whatever the setting
        with pytest.raises(RuntimeError, match="this match is already being computed"):
            long_job("m1")
        app.cancel(second.id)
        assert finished(second).state == "cancelled"
    finally:
        app.cancel(first.id)
        finished(first)


def test_time_report(server):
    from nitomatch.sports.football.app import Step, rates

    base, _ = server
    job = APP.start("m1", [Step("Statistiques", [sys.executable, "-c", "pass"], "stats", None, 120.0)], "answers")
    assert finished(job).state == "done"
    report = json.loads(get(f"{base}/api/matches/m1/timings")[2])
    assert report["cameras"] == 1 and report["match_s"] == 1.2  # 30 frames at 25 fps
    step = report["records"][0]["steps"][0]
    assert report["records"][0]["kind"] == "answers" and step["kind"] == "stats" and step["video_s"] == 120.0
    assert report["rates"]["stats"]["s_per_min"] == round(60 * step["duration_s"] / 120, 1)
    found = rates(
        [
            {"started": "1", "steps": [{"kind": "detect", "state": "done", "duration_s": 150, "video_s": 300}]},
            # a 15 s clip mostly measures the start-up: it does not replace a measure on 5 minutes
            {
                "started": "2",
                "steps": [
                    {"kind": "detect", "state": "done", "duration_s": 10, "video_s": 15},
                    {"kind": "minimap", "state": "done", "duration_s": 6, "video_s": 15},
                ],
            },
            {"started": "3", "steps": [{"kind": "identify", "state": "cancelled", "duration_s": 3, "video_s": 300}]},
        ]
    )
    assert found["detect"]["s_per_min"] == 30.0 and found["minimap"]["s_per_min"] == 24.0
    assert "identify" not in found


def test_questions_one_at_a_time(tmp_path):
    from nitomatch.sports.football.config import load
    from nitomatch.sports.football.naming import load_names_file
    from nitomatch.sports.football.review import (
        apply_answer,
        pending,
        questions,
        read_skipped,
        skip_question,
        undo_answer,
    )

    project(tmp_path)
    config = load(tmp_path / "matches" / "m1" / "match.yaml")
    run = tmp_path / "runs" / "m1"
    # Léo got track 7 because another camera saw him there: worth a question
    (run / "players.json").write_text(
        json.dumps(
            {
                "cameras": ["cam1"],
                "players": [{"id": "A1", "name": "Léo", "team": "A", "pieces": {"cam1": [[7, 0, 29]]}}],
                "moved": [["cam1", 7, 0, 29, "A2", "A1"]],
            }
        ),
        encoding="utf-8",
    )
    (run / "match.json").write_text("{}", encoding="utf-8")
    old = time.time() - 60
    os.utime(run / "match.json", (old, old))
    found = questions(run, config)
    assert [q["id"] for q in found] == ["cam1:7:0"] and not pending(run)
    # answered: saved at once, asked no more, waiting for a recompute
    apply_answer(run, config, found[0], "no")
    assert questions(run, config) == [] and pending(run)
    # taken back: asked again, and nothing waits any more once the results know the names
    undo_answer(run, config, found[0], "no")
    assert load_names_file(run / "cam1" / "names.yaml") == {} and len(questions(run, config)) == 1
    from nitomatch.sports.football.review import mark_computed, names_fingerprint

    mark_computed(run, names_fingerprint(run))
    apply_answer(run, config, found[0], "yes")
    assert pending(run)
    undo_answer(run, config, found[0], "yes")
    assert not pending(run)
    # passed: never asked again, unless taken back
    skip_question(run, "cam1:7:0")
    skip_question(run, "cam1:7:0")
    assert read_skipped(run) == ["cam1:7:0"] and questions(run, config) == []
    skip_question(run, "cam1:7:0", back=True)
    assert read_skipped(run) == [] and len(questions(run, config)) == 1


def test_cutting_a_video(tmp_path):
    """Keeping 15 s -> the end of cam1: the match file points at the cut video, the original stays as `source`, each
    moment keeps its match time, the old results of that camera are put aside (their frames are the old video's)."""
    import yaml
    from nitomatch.sports.football.config import load
    from nitomatch.sports.football.app import App, Job

    root = project(tmp_path)
    fiche = root / "matches" / "m1" / "match.yaml"
    data = yaml.safe_load(fiche.read_text(encoding="utf-8"))
    data["cameras"].append({"id": "cam2", "file": "../../videos/a.avi", "offset_s": 2.0})
    fiche.write_text(yaml.safe_dump(data), encoding="utf-8")
    app = App(root)
    with pytest.raises(ValueError):  # 30 frames at 25 fps: too short to keep 10 s
        app.cut("m1", "cam1", 0.5, None)
    clip = root / "clips" / "m1" / "cam1.mp4"
    app.apply_cut("m1", "cam1", 15.0, None, clip, Job("x", "m1", "cut", []))
    config = load(fiche)
    cam1, cam2 = config.cameras
    assert cam1.file == clip and cam1.source.name == "a.avi" and cam1.cut == (15.0, None)
    # cam1 now starts 15 s later: it stays the match's clock (offset 0), cam2 moves by 15 s
    assert cam1.offset_s == 0 and cam2.offset_s == -13.0
    run = root / "runs" / "m1" / "cam1"
    assert not (run / "tracks.csv").exists() and list(run.glob("before-cut-*/tracks.csv"))
    info = app.match_info("m1")["cameras"][0]
    assert info["cut"] == [15.0, None] and info["source"].endswith("a.avi")
    # cut again later, from the original: 20 s -> 1 min
    app.apply_cut("m1", "cam1", 20.0, 60.0, clip, Job("y", "m1", "cut", []))
    config = load(fiche)
    assert config.cameras[0].cut == (20.0, 60.0) and config.cameras[0].source.name == "a.avi"
    assert config.cameras[1].offset_s == -18.0


def test_the_teams_are_made_again_when_the_play_starts_at_another_time(tmp_path):
    """teams.csv leaves out what is filmed before the kick-off: when the match file moves the kick-off, the step
    is to do again; a teams.csv that does not say what it was made for is left alone."""
    from nitomatch.sports.football.app import App

    root = project(tmp_path)
    folder = root / "runs" / "m1" / "cam1"
    for name in ("drift.json", "teams.csv"):
        (folder / name).write_text("{}" if name.endswith("json") else "track_id\n", encoding="utf-8")
    app = App(root)
    state = lambda: {s["key"]: s["state"] for s in app.stages("m1")}["teams:cam1"]  # noqa: E731
    assert state() == "done"  # nothing says what it was made for
    (folder / "play.json").write_text('{"start": null, "end": null}', encoding="utf-8")
    assert state() == "done"  # made for the whole video, as the file says
    fiche = root / "matches" / "m1" / "match.yaml"
    fiche.write_text(fiche.read_text(encoding="utf-8") + 'known: {start: "00:10"}\n', encoding="utf-8")
    assert state() == "stale"  # the play now starts at 0:10


def test_the_analysis_takes_up_where_it_stopped(tmp_path):
    """cam1 detected, the rest not done: only what is missing runs; a step asked again brings what follows it."""
    from nitomatch.sports.football.app import App

    app = App(project(tmp_path))
    states = {s["key"]: s["state"] for s in app.stages("m1")}
    assert app.match_info("m1")["cameras"][0]["drift"] is None  # not measured yet
    assert states["sync"] == "done" and states["detect:cam1"] == "done"
    assert states["drift:cam1"] == states["teams:cam1"] == states["identify:cam1"] == "todo"
    assert states["fuse"] == "stale" and states["events"] == states["stats"] == "todo"
    assert states["scoreboard"] == "todo"  # the score shown on the video: read once, before the actions
    # no detection again; first whether the camera moved since its calibration, then the teams
    assert [s.label for s in app.plan("m1")][:2] == ["Camera movement (cam1)", "Teams (cam1)"]
    again = {s["key"]: s["state"] for s in app.stages("m1", {"detect"})}
    assert again["detect:cam1"] == "redo"
    assert "minimap:cam1" not in states and "minimap:cam1" in {s["key"] for s in app.stages("m1", minimap=True)}


def test_the_top_view_video_speaks_the_language_asked_for_it(tmp_path):
    """A video is often made for other people than who makes it: its texts follow the language asked for it, and
    the job's (who asked) when none is."""
    from nitomatch.sports.football.app import App
    from nitomatch.sports.football.i18n import video_lang

    app = App(project(tmp_path))

    def command(lang):
        step = next(s for s in app.plan("m1", minimap=True, video_lang=lang) if s.kind == "minimap")
        return step.run

    assert command("en")[-2:] == ["--lang", "en"]
    assert "--lang" not in command(None)
    assert [video_lang(v) for v in ("fr", "en", "de", None, 3)] == ["fr", "en", None, None, None]


def test_another_video_for_a_camera_or_a_new_camera(tmp_path):
    import cv2
    import yaml
    from nitomatch.sports.football.config import load
    from nitomatch.sports.football.app import App

    root = project(tmp_path)
    app = App(root)
    fiche = root / "matches" / "m1" / "match.yaml"
    calib = root / "matches" / "m1" / "calib" / "cam1.json"
    same = root / "videos" / "b.avi"  # same picture size: the calibration stays
    writer = cv2.VideoWriter(str(same), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    for _ in range(10):
        writer.write(np.zeros((180, 320, 3), np.uint8))
    writer.release()
    assert app.replace_video("m1", "cam1", "videos/b.avi") == "cam1"
    config = load(fiche)
    assert config.cameras[0].file.name == "b.avi" and config.cameras[0].offset_s == 0 and calib.exists()
    assert list((root / "runs" / "m1" / "cam1").glob("before-change-*/tracks.csv"))
    assert app.replace_video("m1", "", "videos/a.avi") == "cam2"
    config = load(fiche)
    assert [c.id for c in config.cameras] == ["cam1", "cam2"] and config.cameras[1].offset_s is None
    other = root / "videos" / "c.avi"  # another size: the calibration is put aside
    writer = cv2.VideoWriter(str(other), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 90))
    writer.write(np.zeros((90, 160, 3), np.uint8))
    writer.release()
    app.replace_video("m1", "cam1", "videos/c.avi")
    assert not calib.exists() and list(calib.parent.glob("cam1.before-*.json"))
    with pytest.raises(ValueError):  # only videos of the project
        app.replace_video("m1", "cam1", "../outside.mp4")
    assert yaml.safe_load(fiche.read_text(encoding="utf-8"))["cameras"][0]["offset_s"] == 0.0


def test_two_cameras_calibrated_at_the_same_place_are_flagged(tmp_path):
    import shutil
    from nitomatch.sports.football.app import App

    root = project(tmp_path)
    app = App(root)
    calib = root / "matches" / "m1" / "calib"
    shutil.copy(calib / "cam1.json", calib / "cam2.json")  # a mirror calibration: the same place
    fiche = root / "matches" / "m1" / "match.yaml"
    fiche.write_text(
        fiche.read_text(encoding="utf-8").replace(
            "offset_s: 0}\n", "offset_s: 0}\n  - {id: cam2, file: ../../videos/a.avi, offset_s: 0}\n"
        ),
        encoding="utf-8",
    )
    warnings = app.match_info("m1")["warnings"]
    assert len(warnings) == 1 and "cam1 and cam2" in warnings[0]


def test_a_refused_piece_never_joins_that_name():
    from nitomatch.sports.football.identify import cluster
    from test_identify import two_players

    pieces = two_players()
    # Sam's middle piece (track 3) is refused for Sam: it cannot join the group named Sam
    found = cluster(pieces, k=2, named={"Sam": [pieces[0]]}, refused={id(pieces[2]): {"Sam"}})
    sam = next(g for g in found if g.name == "Sam")
    assert 3 not in [p.track_id for p in sam.pieces]


def test_what_the_owner_knows_goes_in_the_match_file(server):
    """The final score, goal times and the start of play given in the interface: in match.yaml (`known`), the
    actions to redo."""
    from nitomatch.sports.football.config import load

    base, root = server
    fiche = root / "matches" / "m1" / "match.yaml"
    status, info = send(
        f"{base}/api/matches/m1/known",
        "POST",
        json.dumps(
            {
                "score": {"A": 2, "B": ""},
                "goals": [{"t": "12:05", "team": "A"}, {"t": "3:40"}, {"t": ""}],
                "start": "0:10",
                "end": "",
            }
        ).encode(),
    )
    assert status == 200 and info["known"]["score"] == {"A": 2, "B": 0}
    assert (info["known"]["start"], info["known"]["end"]) == (10.0, None)
    config = load(fiche)
    assert [(g.t, g.team) for g in config.known.goals] == [(220.0, None), (725.0, "A")]
    assert config.known.start == 10.0
    assert send(f"{base}/api/matches/m1/known", "POST", json.dumps({"start": "2:00", "end": "1:00"}).encode())[0] == 400
    assert send(f"{base}/api/matches/m1/known", "POST", json.dumps({"goals": [{"t": "soon"}]}).encode())[0] == 400
    status, info = send(f"{base}/api/matches/m1/known", "POST", json.dumps({}).encode())  # all forgotten
    assert status == 200 and info["known"] == {"score": None, "goals": [], "start": None, "end": None}
    assert "known" not in fiche.read_text("utf-8")


def test_report_templates_are_kept_for_every_match(server):
    """The owner's export models: saved by name (again = replaced), listed, deleted; in the data folder, never in a match."""
    base, root = server
    assert json.loads(get(f"{base}/api/templates")[2]) == []
    model = {
        "name": "Pour le groupe",
        "sections": ["header", "summary", "cards"],
        "format": "images",
        "metrics": [],
        "who": "all",
    }
    status, found = send(f"{base}/api/templates", "POST", json.dumps(model).encode())
    assert status == 200 and found == [model]
    send(f"{base}/api/templates", "POST", json.dumps({**model, "format": "html"}).encode())
    assert [t["format"] for t in json.loads(get(f"{base}/api/templates")[2])] == ["html"]
    assert (root / "export-templates.json").exists()
    assert send(f"{base}/api/templates", "POST", json.dumps({"name": "", "sections": ["x"]}).encode())[0] == 400
    assert send(f"{base}/api/templates", "POST", json.dumps({"name": "vide", "sections": []}).encode())[0] == 400
    status, found = send(f"{base}/api/templates/delete", "POST", json.dumps({"name": "Pour le groupe"}).encode())
    assert status == 200 and found == []


def test_a_video_is_checked_before_the_match_is_made(server):
    """The new-match assistant checks each video chosen: size, frame rate, sound, in French, with a verdict."""
    base, _ = server
    status, found = send(f"{base}/api/videos/check?path=videos/a.avi", "GET", None)
    assert status == 200 and found["width"] == 320 and found["height"] == 180 and found["verdict"] == "error"
    assert any("too small" in i["title"] for i in found["items"]) and found["fps"] == 25
    assert send(f"{base}/api/videos/check?path=../secret.avi", "GET", None)[0] == 400


def test_the_final_score_can_be_given_when_making_the_match(server):
    from nitomatch.sports.football.config import load

    base, root = server
    status, made = send(
        f"{base}/api/matches",
        "POST",
        json.dumps({"name": "Avec score", "videos": ["videos/a.avi"], "known": {"score": {"A": 3, "B": ""}}}).encode(),
    )
    assert status == 201 or status == 200
    config = load(root / "matches" / made["id"] / "match.yaml")
    assert config.known.score == {"A": 3, "B": 0}


def test_calibration_in_the_browser(tmp_path):
    """The page gets a frame and the marks, sends clicks: a quick fit to check (lines to lay over the picture,
    the camera's place), then the real calibration as a job, from the clicks written to points.yaml."""
    from nitomatch.sports.football.pitch import Calibration, landmarks
    from nitomatch.sports.football.app import App

    root = project(tmp_path)
    app = App(root)
    fiche = root / "matches" / "m1" / "match.yaml"
    fiche.write_text(
        fiche.read_text(encoding="utf-8") + "pitch: {length_m: 30, width_m: 20, goal_width_m: 3}\n", encoding="utf-8"
    )
    state = app.calibration_state("m1", "cam1")
    assert (state["width"], state["height"]) == (320, 180) and state["calibrated"] and len(state["marks"]) == 11
    assert state["size"]["known"] and any(m["label"] == "Centre spot" for m in state["marks"])
    assert app.frame("m1", "cam1", 0.5)[:2] == b"\xff\xd8"  # a JPEG
    truth = Calibration.load(root / "matches" / "m1" / "calib" / "cam1.json")
    marks = landmarks(30, 20, 3)
    names = [
        "top-left corner",
        "top-right corner",
        "bottom-left corner",
        "bottom-right corner",
        "centre spot",
        "halfway line, top end",
        "halfway line, bottom end",
    ]
    pixels = truth.to_image([marks[n] for n in names])
    seen = [(n, px) for n, px in zip(names, pixels) if np.isfinite(px).all()]
    clicks = {"at_s": 0.5, "points": [{"name": n, "px": [float(u), float(v)]} for n, (u, v) in seen], "lines": []}
    found = app.calibration_preview("m1", "cam1", clicks)
    assert found["rms_px"] < 1.0 and found["verdict"] == "good" and found["overlay"]["lines"]
    camera = truth.model.position()
    assert abs(found["camera"]["x"] - camera[0] / 30) < 0.05 and abs(found["camera"]["y"] - camera[1] / 20) < 0.05
    with pytest.raises(ValueError, match="At least 4 marks"):
        app.calibration_preview("m1", "cam1", {"points": clicks["points"][:3]})
    job = finished(app.save_calibration("m1", "cam1", clicks), timeout=120)
    assert job.state == "done", job.log
    points = (root / "matches" / "m1" / "calib" / "cam1.points.yaml").read_text(encoding="utf-8")
    assert "centre spot" in points and "at_s: 0.5" in points
    assert Calibration.load(root / "matches" / "m1" / "calib" / "cam1.json").rms_px < 1.0


def test_a_question_comes_with_the_moment_of_doubt(server):
    """Each question gives the camera's video, the seconds around the doubt, and the player's box over them."""
    base, root = server
    run = root / "runs" / "m1"
    (run / "players.json").write_text(
        json.dumps(
            {
                "cameras": ["cam1"],
                "players": [{"id": "A1", "name": "Léo", "team": "A", "pieces": {"cam1": [[7, 0, 29]]}}],
                "moved": [["cam1", 7, 0, 29, "A2", "A1"]],
            }
        ),
        encoding="utf-8",
    )
    found = json.loads(get(f"{base}/api/matches/m1/questions")[2])["questions"]
    q = found[0]
    assert q["video_url"] == "/api/football/matches/m1/video/cam1" and q["size"] == [320, 180]
    assert q["boxes"] and q["boxes"][0][1:] == [100.0, 60.0, 120.0, 120.0]  # the box of track 7 (tracks.csv)
    assert q["clip"][0] <= q["time"] <= q["clip"][1]


def test_videos_of_another_folder_are_used_where_they_are(tmp_path):
    """serve --videos <another disk>: its videos (sub-folders too) are offered and can make a match, never copied;
    a file outside the project and those folders stays refused."""
    from nitomatch.sports.football.app import App

    root = project(tmp_path / "project")
    other = tmp_path / "disk" / "Match 1"
    other.mkdir(parents=True)
    video = other / "complet.mp4"
    video.write_bytes((root / "videos" / "a.avi").read_bytes())
    (tmp_path / "secret.mp4").write_bytes(b"x")
    app = App(root, [tmp_path / "disk"])
    found = [v for v in app.videos() if v["name"] == "complet.mp4"]
    assert found and found[0]["folder"] == "disk/Match 1" and found[0]["path"] == video.as_posix()
    assert app.safe_video(found[0]["path"]) == video.resolve()
    assert app.safe_video("videos/a.avi").name == "a.avi"
    for bad in (str(tmp_path / "secret.mp4"), "../secret.mp4"):
        with pytest.raises(ValueError):
            app.safe_video(bad)
    from nitomatch.sports.football.config import load

    match = app.create_match({"name": "Sur un autre disque", "videos": [found[0]["path"]]})
    assert load(root / "matches" / match / "match.yaml").cameras[0].file.resolve() == video.resolve()
    # its results go next to the video, on that disk (the project's disk may be full)
    assert app.run_dir(load(root / "matches" / match / "match.yaml")) == other / "nitomatch" / "football" / match


def test_videos_of_a_read_only_folder_leave_their_results_in_the_data_folder(tmp_path):
    """NITOMATCH_VIDEOS_READONLY: another server's storage mounted read-only. Its videos are used where they are,
    and nothing is written next to them: the results of a match stay in the data folder."""
    from nitomatch.sports.football.app import App
    from nitomatch.sports.football.config import load

    root = project(tmp_path / "project")
    other = tmp_path / "bucket" / "analyses" / "a1"
    other.mkdir(parents=True)
    video = other / "source.mp4"
    video.write_bytes((root / "videos" / "a.avi").read_bytes())
    app = App(root, [tmp_path / "bucket"], videos_read_only=True)
    match = app.create_match({"name": "Prêté", "videos": [video.as_posix()]})
    config = load(root / "matches" / match / "match.yaml")
    assert config.cameras[0].file.resolve() == video.resolve()
    assert app.run_dir(config) == root / "runs" / match
    assert not (other / "nitomatch").exists()


def test_a_video_too_big_for_the_disk_is_refused_before_it_is_copied(server, monkeypatch):
    """The owner sent a 5 GB video with 1.5 GB free: the copy filled the disk and stopped halfway. Now it is refused
    at once, with what to do, and nothing is left behind."""
    import shutil
    from collections import namedtuple

    base, root = server
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: usage(10**12, 10**12, 1_000_000_010))
    status, answer = send(f"{base}/api/upload?name=gros.mp4", "PUT", b"0123456789" * 10, "video/mp4")
    assert status == 400 and "NITOMATCH_VIDEOS" in answer["error"]
    assert not list((root / "videos").glob("gros.mp4*"))


def test_the_owners_corrections_stay_when_the_interface_writes_what_is_known(server):
    """known.corrections is not on the form of the interface: saving the form keeps it."""
    import yaml

    from nitomatch.sports.football.config import load

    base, root = server
    fiche = root / "matches" / "m1" / "match.yaml"
    document = yaml.safe_load(fiche.read_text(encoding="utf-8"))
    document.setdefault("known", {})["corrections"] = [{"t": "01:00", "shot": True, "on_target": False}]
    fiche.write_text(yaml.safe_dump(document, allow_unicode=True, sort_keys=False), encoding="utf-8")
    status, _ = send(f"{base}/api/matches/m1/known", "POST", json.dumps({"score": {"A": 1, "B": 0}}).encode())
    config = load(fiche)
    assert status == 200 and config.known.score == {"A": 1, "B": 0}
    assert [(c.t, c.kind, c.on_target) for c in config.known.corrections] == [(60.0, "shot", False)]
    assert send(f"{base}/api/matches/m1/known", "POST", json.dumps({}).encode())[0] == 200  # the form emptied
    assert len(load(fiche).known.corrections) == 1


def played(root: Path):
    """The match analysed up to the fusion: every step before the actions has its result, and six seconds of
    positions (one player per team, the ball at A1's feet) are enough to compute actions from."""
    camera = root / "runs" / "m1" / "cam1"
    (camera / "drift.json").write_text("{}", encoding="utf-8")
    (camera / "teams.csv").write_text("track_id,team\n7,A\n", encoding="utf-8")
    (camera / "players.json").write_text("{}", encoding="utf-8")
    (root / "runs" / "m1" / "scoreboard.json").write_text(json.dumps({"found": False}), encoding="utf-8")
    rows = ["time,player,name,team,x_m,y_m,cameras"]
    for k in range(60):
        rows += [f"{k / 10:.1f},A1,,A,10,5,cam1", f"{k / 10:.1f},B1,,B,20,5,cam1", f"{k / 10:.1f},ball,,,10.3,5,cam1"]
    (root / "runs" / "m1" / "positions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "runs" / "m1" / "players.json").write_text(
        json.dumps(
            {
                "cameras": ["cam1"],
                "players": [
                    {"id": "A1", "name": None, "team": "A", "role": "player", "pieces": {"cam1": [[7, 0, 29]]}},
                    {"id": "B1", "name": None, "team": "B", "role": "player", "pieces": {"cam1": []}},
                ],
            }
        ),
        encoding="utf-8",
    )


def read(url):
    return json.loads(get(url)[2])


def test_the_owner_corrects_the_actions_in_the_interface(server):
    """Corrections saved from the Video tab go in the match file, which keeps its date: only the actions and the
    statistics are to compute again, and each correction then says what became of it."""
    from nitomatch.sports.football.config import load

    base, root = server
    played(root)
    fiche = root / "matches" / "m1" / "match.yaml"
    old = time.time() - 3600
    os.utime(fiche, (old, old))

    def states():
        return {s["key"]: s["state"] for s in read(f"{base}/api/matches/m1/stages")}

    before = states()
    answer = read(f"{base}/api/matches/m1/corrections")
    assert answer["corrections"] == [] and answer["pending"] == 0 and not answer["computed"] and answer["positions"]
    wanted = [{"t": 1.0, "kind": "goal", "team": "A", "new": True}, {"t": 0.4, "kind": "none", "what": "shot"}]
    status, answer = send(f"{base}/api/matches/m1/corrections", "PUT", json.dumps({"corrections": wanted}).encode())
    assert status == 200 and [c["state"] for c in answer["corrections"]] == ["pending", "pending"]
    saved = load(fiche).known.corrections
    assert [(c.t, c.kind) for c in saved] == [(0.4, "none"), (1.0, "goal")]  # in the order of the match
    assert abs(fiche.stat().st_mtime - old) < 2 and states()["fuse"] == before["fuse"]
    # wrong: refused, nothing written
    status, answer = send(
        f"{base}/api/matches/m1/corrections",
        "PUT",
        json.dumps({"corrections": [{"t": 1.0, "kind": "goal", "player": "Nobody"}]}).encode(),
    )
    assert status == 400 and "not in players" in answer["error"] and len(load(fiche).known.corrections) == 2
    # the actions and the statistics again, nothing else
    status, job = send(f"{base}/api/matches/m1/actions", "POST")
    assert status == 202 and [s["kind"] for s in job["steps"]] == ["events", "stats"]
    assert finished(APP.jobs[job["id"]]).state == "done", APP.jobs[job["id"]].log
    answer = read(f"{base}/api/matches/m1/corrections")
    assert answer["pending"] == 0 and answer["computed"]
    assert [(c["kind"], c["state"]) for c in answer["corrections"]] == [("none", "failed"), ("goal", "applied")]
    assert answer["corrections"][0]["why"] and answer["corrections"][1]["event"] == {"type": "goal", "t": 1.0}
    events = json.loads((root / "runs" / "m1" / "events.json").read_text(encoding="utf-8"))["events"]
    assert [(e["type"], e["team"], e.get("reviewed")) for e in events if e["type"] == "goal"] == [("goal", "A", True)]
    assert states()["events"] == "done"
    # one taken back: one change the actions do not have yet, and they are to compute again
    status, answer = send(f"{base}/api/matches/m1/corrections", "PUT", json.dumps({"corrections": wanted[:1]}).encode())
    assert status == 200 and answer["pending"] == 1 and answer["corrections"][0]["state"] == "applied"
    assert states()["events"] == "stale" and states()["fuse"] == before["fuse"]


def test_the_score_given_afterwards_only_asks_for_the_actions_again(server):
    """The final score or the goals given once the match is analysed: the match file keeps its date (nothing to
    fuse again), the actions are told by their marks. Another time of play changes the date, as before."""
    base, root = server
    played(root)
    fiche = root / "matches" / "m1" / "match.yaml"
    status, job = send(f"{base}/api/matches/m1/actions", "POST")
    assert status == 202 and finished(APP.jobs[job["id"]]).state == "done", APP.jobs[job["id"]].log
    old = time.time() - 3600
    os.utime(fiche, (old, old))
    assert send(f"{base}/api/matches/m1/known", "POST", json.dumps({"score": {"A": 2, "B": 1}}).encode())[0] == 200
    assert abs(fiche.stat().st_mtime - old) < 2
    assert read(f"{base}/api/matches/m1/corrections")["pending"] == 1
    states = {s["key"]: s["state"] for s in read(f"{base}/api/matches/m1/stages")}
    assert states["events"] == "stale"
    known = {"score": {"A": 2, "B": 1}, "start": "00:01"}
    assert send(f"{base}/api/matches/m1/known", "POST", json.dumps(known).encode())[0] == 200
    assert fiche.stat().st_mtime > old + 60


def test_a_camera_lined_up_by_hand_on_the_first_one(server):
    import yaml

    _, root = server
    fiche = root / "matches" / "m1" / "match.yaml"
    APP.replace_video("m1", "", "videos/a.avi")  # cam2, not lined up yet
    # the same moment at 0.4 s in cam2's video and at 1.0 s in cam1's: cam2 started 0.6 s later
    status, answer = send("/api/matches/m1/offset", "POST", b'{"camera": "cam2", "at_s": 0.4, "first_at_s": 1.0}')
    assert status == 200 and answer == {"camera": "cam2", "offset_s": 0.6}
    assert yaml.safe_load(fiche.read_text(encoding="utf-8"))["cameras"][1]["offset_s"] == 0.6
    # a moment out of a video, the first camera, a camera that does not exist: refused
    assert send("/api/matches/m1/offset", "POST", b'{"camera": "cam2", "at_s": 99, "first_at_s": 1}')[0] == 400
    assert send("/api/matches/m1/offset", "POST", b'{"camera": "cam2", "at_s": 1}')[0] == 400
    assert send("/api/matches/m1/offset", "POST", b'{"camera": "cam1", "at_s": 1, "first_at_s": 1}')[0] == 400
    assert send("/api/matches/m1/offset", "POST", b'{"camera": "cam9", "at_s": 1, "first_at_s": 1}')[0] == 404
    # forgotten: the sync step looks for it again
    assert send("/api/matches/m1/offset", "POST", b'{"camera": "cam2"}') == (200, {"camera": "cam2", "offset_s": None})
