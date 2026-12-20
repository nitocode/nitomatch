"""Calibrating a camera that follows play in the browser: the owner says the camera turns and zooms (or `drift`
saw it), its movement is measured, its marks are clicked on several frames, each with its second; the fit lays the
pitch over any frame, and the calibration is made from the clicks written to points.yaml. A fixed camera is
calibrated as before. Synthetic: a camera at one place, turned and zoomed by known amounts."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football import pitch as marks
from nitomatch.sports.football.drift import FILE, Drift, normalised
from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import Calibration

cv2 = pytest.importorskip("cv2")

LENGTH, WIDTH, GOAL = 105.0, 68.0, 7.32
PLACE = [50.0, 72.0, 5.0]  # on a stand at the halfway line, 4 m behind the near touchline
SIZE = (320, 180)


def looking(target, focal: float) -> CameraModel:
    """The camera of the stand looking at a place of the pitch, zoomed by `focal`."""
    rotation, translation = look_at(PLACE, [*target, 0.0])
    return CameraModel(*SIZE, focal, 0.0, 0.0, rotation, translation)


def lens(model: CameraModel) -> np.ndarray:
    return np.array(
        [
            [model.focal * model.scale, 0.0, model.width / 2],
            [0.0, model.focal * model.scale, model.height / 2],
            [0.0, 0.0, 1.0],
        ]
    )


def onto(model: CameraModel, first: CameraModel) -> np.ndarray:
    """The map that sends the picture of `model` onto the picture of `first`: two cameras at the same place."""
    return lens(first) @ first.rotation @ model.rotation.T @ np.linalg.inv(lens(model))


# what the camera shows at 0 s (the centre circle), 1 s (the right goal) and 2 s (the left goal, zoomed in)
VIEWS = [looking((52.0, 30.0), 2.0), looking((95.0, 38.0), 1.2), looking((12.0, 30.0), 2.4)]


def project(root: Path) -> Path:
    """matches/m1: one camera calibrated as a fixed one, on a full-size pitch (its goals tell), its players
    detected; a video of 3 seconds."""
    match = root / "matches" / "m1"
    (match / "calib").mkdir(parents=True)
    (root / "videos").mkdir()
    writer = cv2.VideoWriter(str(root / "videos" / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, SIZE)
    for _ in range(75):
        writer.write(np.full((SIZE[1], SIZE[0], 3), (40, 140, 40), np.uint8))
    writer.release()
    Calibration("cam1", LENGTH, WIDTH, VIEWS[0], goal_width_m=GOAL).save(match / "calib" / "cam1.json")
    (match / "match.yaml").write_text(
        "match: {name: Grand terrain}\ncameras:\n  - {id: cam1, file: ../../videos/a.avi, offset_s: 0}\n"
        "teams:\n  - {id: A, name: Bleus, colour: blue}\n  - {id: B, name: Violets, colour: purple}\n"
        "pitch: {goal_width_m: 7.32}\n",
        encoding="utf-8",
    )
    run = root / "runs" / "m1" / "cam1"
    run.mkdir(parents=True)
    (run / "tracks.csv").write_text(
        "frame,time,track_id,kind,conf,x1,y1,x2,y2\n0,0.00,7,person,0.9,100,60,120,120\n", encoding="utf-8"
    )
    return root


def measured(root: Path):
    """The movement of the camera as `drift` would have measured it: the map of each second onto the first frame."""
    maps = normalised([np.eye(3), onto(VIEWS[1], VIEWS[0]), onto(VIEWS[2], VIEWS[0])])
    Drift(
        np.array([0.0, 1.0, 2.0]), np.zeros((3, 3)), kept=[0, 0, 0], left_px=[0.0, 0.0, 0.0], maps=maps, size=SIZE
    ).save(root / "runs" / "m1" / "cam1" / FILE)


def clicked() -> dict:
    """What the page sends: each mark of a full-size pitch on the first frame that shows it, the halfway line on
    the first frame and the goal lines on the others."""
    places = marks.landmarks(LENGTH, WIDTH, GOAL, full=True)
    points, seen = [], set()
    for second, view in enumerate(VIEWS):
        for name, place in places.items():
            u, v = view.to_image(np.array([place]))[0]
            if name not in seen and 4 < u < SIZE[0] - 4 and 4 < v < SIZE[1] - 4:
                points.append({"name": name, "px": [float(u), float(v)], "at_s": second})
                seen.add(name)

    def along(view, line):
        return [[float(u), float(v)] for u, v in view.to_image(np.array(line))]

    lines = [
        {"name": "halfway line", "px": along(VIEWS[0], [[52.5, y] for y in (15.0, 30.0, 45.0)]), "at_s": 0},
        {"name": "right goal line", "px": along(VIEWS[1], [[105.0, y] for y in (20.0, 34.0, 48.0)]), "at_s": 1},
        {"name": "left goal line", "px": along(VIEWS[2], [[0.0, y] for y in (22.0, 30.0, 38.0)]), "at_s": 2},
    ]
    return {"view_s": 1, "points": points, "lines": lines}


@pytest.fixture(autouse=True)
def quick_machine(monkeypatch):
    """The time report names the computer; here without looking at the GPU (slow)."""
    import nitomatch.sports.football.app

    monkeypatch.setattr(nitomatch.sports.football.app, "machine", lambda: {"gpu": None, "profile": "test"})


@pytest.fixture
def served(tmp_path):
    """The routes of a football application over the synthetic data folder: (client, application, folder)."""
    pytest.importorskip("httpx")
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nitomatch.sports.football.api import build_router
    from nitomatch.sports.football.app import App

    app = App(project(tmp_path))
    web = fastapi.FastAPI()
    web.include_router(build_router(app))
    with TestClient(web) as client:
        yield client, app, tmp_path


BASE = "/api/football/matches/m1"
PAGE = f"{BASE}/calibration/cam1"


def finished(client, job: dict, timeout: float = 120.0) -> dict:
    end = time.time() + timeout
    while job["state"] in ("waiting", "running") and time.time() < end:
        time.sleep(0.05)
        job = client.get(f"/api/football/jobs/{job['id']}").json()
    return job


def test_the_owner_says_that_a_camera_follows_play(served):
    client, app, root = served
    fiche = root / "matches" / "m1" / "match.yaml"
    state = client.get(PAGE).json()  # a fixed camera: the page as it always was
    assert not state["follows"] and state["said"] is None and not state["motion"] and state["checks"] == []
    assert len(state["marks"]) == 11 and len(state["lines"]) == 5 and not state["size"]["full"]
    assert client.get(BASE).json()["cameras"][0]["calibrated"]

    state = client.post(f"{PAGE}/follows", json={"follows": True}).json()
    assert state["follows"] and state["said"] is True and not state["motion"]
    assert "follows: true" in fiche.read_text(encoding="utf-8")
    # a full-size pitch (its goals are 7.32 m wide): the marks of its areas, its penalty spots, its centre circle
    spot = next(m for m in state["marks"] if m["name"] == "left penalty spot")
    assert state["size"]["full"] and (spot["x"], spot["label"]) == (11.0, "Left penalty spot")
    assert {"centre circle, top", "right goal area, bottom corner"} <= {m["name"] for m in state["marks"]}
    front = next(ln for ln in state["lines"] if ln["name"] == "left penalty area line")
    assert (
        front["axis"] == "x" and front["value"] == 16.5 and front["span"][1] - front["span"][0] == pytest.approx(40.32)
    )
    assert "span" not in next(ln for ln in state["lines"] if ln["name"] == "halfway line")
    french = client.get(PAGE, headers={"Accept-Language": "fr"}).json()
    assert next(m for m in french["marks"] if m["name"] == "left penalty spot")["label"] == "Point de penalty gauche"

    # its calibration, made on one frame as for a fixed camera, does not count any more: the analysis finds its
    # marks itself once its movement is measured, unless they are clicked before
    camera = client.get(BASE).json()["cameras"][0]
    assert camera["follows"] and not camera["calibrated"] and camera["calibrates_itself"]
    assert [s.kind for s in app.plan("m1")][:2] == ["drift", "calibrate"]
    assert {s["key"]: s["state"] for s in app.stages("m1")}["drift:cam1"] == "todo"
    refused = client.post(f"{PAGE}/fit", json=clicked())  # no clicking before its movement is measured
    assert refused.status_code == 400 and "movement" in refused.json()["detail"]
    assert client.post(f"{PAGE}/follows", json={"follows": True}, headers={"Accept-Language": "fr"}).status_code == 200

    state = client.post(f"{PAGE}/follows", json={"follows": False}).json()  # no: it stands still
    assert not state["follows"] and state["said"] is False and len(state["marks"]) == 11
    assert client.get(BASE).json()["cameras"][0]["calibrated"]
    assert client.post(f"{PAGE}/motion").status_code == 400
    state = client.post(f"{PAGE}/follows", json={"follows": None}).json()  # the video will tell
    assert state["said"] is None and "follows" not in fiche.read_text(encoding="utf-8")
    assert client.post("/api/football/matches/m1/calibration/cam9/follows", json={"follows": True}).status_code == 404


def test_the_movement_is_measured_before_the_marks_are_clicked(served):
    """Detection is done for this camera: `drift` alone runs, told that the camera follows play."""
    client, app, root = served
    client.post(f"{PAGE}/follows", json={"follows": True})
    started = client.post(f"{PAGE}/motion")
    assert started.status_code == 202 and [s["kind"] for s in started.json()["steps"]] == ["drift"]
    job = finished(client, started.json())
    assert job["state"] == "done" and job["kind"] == "motion", job["log"]
    drift = json.loads((root / "runs" / "m1" / "cam1" / FILE).read_text(encoding="utf-8"))
    assert drift["follows"] and len(drift["rows"]) == 75  # a map for each frame
    assert client.get(PAGE).json()["motion"]
    again = client.post(f"{PAGE}/motion")
    assert again.status_code == 400 and "already measured" in again.json()["detail"]
    # said to stand still after all: its movement is to measure again, as a fixed camera's
    client.post(f"{PAGE}/follows", json={"follows": False})
    assert {s["key"]: s["state"] for s in app.stages("m1")}["drift:cam1"] == "stale"


def test_marks_clicked_on_several_frames_calibrate_the_camera(served):
    client, app, root = served
    client.post(f"{PAGE}/follows", json={"follows": True})
    measured(root)
    state = client.get(PAGE).json()
    assert state["motion"] and state["checks"] == []  # the picture of the fixed calibration is not shown

    clicks = clicked()
    assert {p["at_s"] for p in clicks["points"]} == {0, 1, 2} and len(clicks["points"]) >= 12
    found = client.post(f"{PAGE}/fit", json=clicks).json()
    assert found["rms_px"] < 1.0 and found["verdict"] == "good" and found["view_s"] == 1
    assert found["far_px"] >= 15  # a mark is only shown as misplaced far from the fit: the movement is not exact
    assert found["size"]["length_m"] == pytest.approx(LENGTH, abs=1.0)  # the pitch size is not in the match file:
    assert found["size"]["width_m"] == pytest.approx(WIDTH, abs=1.0)  # the marks of the laws of the game give it
    assert max(p["error_px"] for p in found["points"]) < 2.0
    assert abs(found["camera"]["x"] - PLACE[0] / LENGTH) < 0.02 and abs(found["camera"]["y"] - PLACE[1] / WIDTH) < 0.02

    def near(runs, pixel) -> float:
        """How far the lines drawn pass from a pixel."""
        return min(float(np.hypot(u - pixel[0], v - pixel[1])) for run in runs for u, v in run)

    # the pitch is laid over the frame the page shows: the right goal line at 1 s, the halfway line at 0 s
    post = VIEWS[1].to_image(np.array([[LENGTH, WIDTH / 2 - GOAL / 2]]))[0]
    assert near(found["overlay"]["lines"], post) < 2.0
    first = client.post(f"{PAGE}/fit", json={**clicks, "view_s": 0}).json()
    spot = VIEWS[0].to_image(np.array([[LENGTH / 2, 20.0]]))[0]
    assert first["view_s"] == 0 and near(first["overlay"]["lines"], spot) < 2.0
    assert first["overlay"]["lines"] != found["overlay"]["lines"]  # each frame has its own picture of the pitch
    few = client.post(f"{PAGE}/fit", json={**clicks, "points": clicks["points"][:3]})
    assert few.status_code == 400 and "At least 4 marks" in few.json()["detail"]

    started = client.post(PAGE, json=clicks)
    assert started.status_code == 202
    job = finished(client, started.json())
    assert job["state"] == "done", job["log"]
    calib = root / "matches" / "m1" / "calib"
    saved = Calibration.load(calib / "cam1.json")
    assert saved.reference is not None  # the calibration of a camera that follows play
    assert saved.length_m == pytest.approx(LENGTH, abs=1.0) and saved.width_m == pytest.approx(WIDTH, abs=1.0)
    points = (calib / "cam1.points.yaml").read_text(encoding="utf-8")
    assert "left penalty spot" in points and "at_s: 2}" in points  # each click with its second

    state = client.get(PAGE).json()
    assert state["calibrated"] and {p["at_s"] for p in state["clicks"]["points"]} == {0, 1, 2}
    assert sorted(ln["at_s"] for ln in state["clicks"]["lines"]) == [0, 1, 2]
    assert state["at_s"] == 0  # the page opens on the first frame that was clicked
    # the pictures the calibration drew: the pitch over each frame clicked, then all of them seen from above
    assert [(c["kind"], c["at_s"]) for c in state["checks"]] == [
        ("frame", 0),
        ("frame", 1),
        ("frame", 2),
        ("top", None),
    ]
    picture = client.get(state["checks"][1]["url"])
    assert picture.status_code == 200 and picture.content[:2] == b"\xff\xd8"  # a JPEG
    assert state["checks"][1]["name"] == "cam1.check-2.jpg"
    for name in ("cam1.json", "cam1.points.yaml", "cam1.check-9.jpg", "..%2Fmatch.yaml"):
        assert client.get(f"{PAGE}/picture/{name}").status_code == 404

    camera = client.get(BASE).json()["cameras"][0]
    assert camera["follows"] and camera["calibrated"] and camera["drift"]["follows"]
    states = {s["key"]: s["state"] for s in app.stages("m1")}
    # its movement does not depend on its calibration: it is not measured again after the clicks
    assert states["detect:cam1"] == states["drift:cam1"] == "done" and states["teams:cam1"] == "todo"
    assert "Calibration" not in [s.label for s in app.plan("m1")]


def test_clicks_that_do_not_hold_the_camera_yet_are_refused(monkeypatch):
    # a few marks of one part of the pitch can leave the camera and the pitch size floating: no fit to show or save
    from nitomatch.sports.football import calibrate
    from nitomatch.sports.football.lens import Fit

    monkeypatch.setattr(calibrate, "fit_sights", lambda *a, **k: Fit(None, float("nan"), [], [], {}))
    motion = type("Motion", (), {"map_at": lambda self, at: [np.eye(3)]})()
    clicks = calibrate.Clicks("cam1", 320, 180, None, 0.0, [], [])
    with pytest.raises(ValueError, match="do not hold the camera yet"):
        calibrate.fit_following(clicks, calibrate.PitchSize(None, None, 7.32), motion)
    said = str(calibrate.refusal(ValueError("these clicks do not hold the camera yet")))  # as the page says it
    assert "each goal" in said or "chaque but" in said


def test_a_fit_through_the_movement_of_the_camera_is_allowed_to_be_less_close():
    from nitomatch.sports.football.calibrate import verdict

    assert [verdict(px) for px in (2.0, 5.0, 7.0)] == ["good", "fair", "poor"]
    assert [verdict(px, follows=True) for px in (7.0, 12.0, 20.0)] == ["good", "fair", "poor"]


def test_a_camera_found_to_follow_play_stops_the_analysis(served):
    """Calibrated as a fixed camera, then `drift` sees that it follows play: what comes after would place
    everybody with a calibration that means nothing."""
    client, app, root = served
    app.check_follows("m1", "cam1")  # a fixed camera: nothing to say
    steps = app.plan("m1")
    assert steps[0].kind == "drift" and callable(steps[0].run)  # the check comes after the command
    measured(root)
    assert client.get(BASE).json()["cameras"][0]["follows"]
    with pytest.raises(RuntimeError, match="follows play"):
        app.check_follows("m1", "cam1")
    assert client.get(PAGE).json()["follows"]  # the page then asks for clicks on several frames
    client.post(f"{PAGE}/follows", json={"follows": False})  # unless the owner says it does not move
    app.check_follows("m1", "cam1")


def test_a_server_without_a_graphics_card_measures_the_movement_alone(served):
    """{detect: false}: the players are not detected first (they will be with the analysis, on a graphics card):
    `drift` alone, written where the camera's results go, which may not exist yet."""
    import shutil

    client, app, root = served
    shutil.rmtree(root / "runs" / "m1" / "cam1")
    client.post(f"{PAGE}/follows", json={"follows": True})
    started = client.post(f"{PAGE}/motion", json={"detect": False})
    assert started.status_code == 202 and [s["kind"] for s in started.json()["steps"]] == ["drift"]
    job = finished(client, started.json())
    assert job["state"] == "done", job["log"]
    assert json.loads((root / "runs" / "m1" / "cam1" / FILE).read_text(encoding="utf-8"))["follows"]
    assert client.get(PAGE).json()["motion"]
    states = {s["key"]: s["state"] for s in app.stages("m1")}
    assert states["detect:cam1"] == "todo" and states["drift:cam1"] == "done"


def test_the_preparation_carries_the_movement_its_calibration_was_made_through(served, tmp_path):
    """A setup bundle of a camera that follows play holds its drift.json: the computer that analyses the match
    (a graphics card elsewhere) places the players through the movement the marks were clicked through, and does
    not measure it again. Nothing else of the results goes with a preparation."""
    import zipfile

    from nitomatch.sports.football import exchange
    from nitomatch.sports.football.app import App

    client, app, root = served
    client.post(f"{PAGE}/follows", json={"follows": True})
    measured(root)
    # its marks not clicked yet, the analysis would find them through this same movement
    assert "run/cam1/drift.json" in zipfile.ZipFile(exchange.export_match(app, "m1", "setup")).namelist()
    client.post(f"{PAGE}/follows", json={"follows": None})  # nobody says: a one-frame calibration, no movement
    assert "run/cam1/drift.json" not in zipfile.ZipFile(exchange.export_match(app, "m1", "setup")).namelist()
    client.post(f"{PAGE}/follows", json={"follows": True})
    job = finished(client, client.post(PAGE, json=clicked()).json())
    assert job["state"] == "done", job["log"]
    bundle = exchange.export_match(app, "m1", "setup")
    names = zipfile.ZipFile(bundle).namelist()
    assert "run/cam1/drift.json" in names and not [n for n in names if n.startswith("run/") and "drift" not in n]

    there = tmp_path / "there"
    (there / "videos").mkdir(parents=True)
    copy = there / "videos" / "a.avi"
    copy.write_bytes((root / "videos" / "a.avi").read_bytes())  # the same video, newer than the movement
    other = App(there)
    exchange.import_match(other, bundle, videos={"cam1": copy})
    config = other.config("m1")
    camera = config.cameras[0]
    assert other.camera_follows(config, camera) and other.calibrated(config, camera)
    states = {s["key"]: s["state"] for s in other.stages("m1")}
    assert states["drift:cam1"] == "done" and states["detect:cam1"] == "todo"
    assert (there / "runs" / "m1" / "cam1" / FILE).read_bytes() == (root / "runs" / "m1" / "cam1" / FILE).read_bytes()


def test_a_preparation_brings_nothing_else_of_the_results(tmp_path):
    """A setup bundle from elsewhere is not trusted: of `run/`, only each camera's movement is taken."""
    import zipfile

    from nitomatch.sports.football import exchange
    from nitomatch.sports.football.app import App

    here = App(project(tmp_path / "here"))
    bundle = exchange.export_match(here, "m1", "setup")
    with zipfile.ZipFile(bundle, "a") as archive:
        archive.writestr("run/cam1/tracks.csv", "frame\n")
        archive.writestr("run/match.json", "{}")
    there = App(tmp_path / "there")
    exchange.import_match(there, bundle)
    assert not (tmp_path / "there" / "runs" / "m1").exists()


def test_a_movement_measured_on_another_machine_is_taken_as_the_cameras_own(tmp_path):
    """A server's worker measured it (a motion job) and left it in a folder this app reads: checked, then the
    camera's drift.json, as if measured here; its marks can be clicked."""
    pytest.importorskip("httpx")
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from nitomatch.sports.football.api import build_router
    from nitomatch.sports.football.app import App

    root = project(tmp_path / "data")
    bucket = tmp_path / "bucket"
    (bucket / "analyses").mkdir(parents=True)
    # as a worker measures it: a map for each of the 75 frames of the video
    maps = normalised([np.eye(3)] * 75)
    Drift(np.arange(75) / 25, np.zeros((75, 3)), kept=[0] * 75, left_px=[0.0] * 75, maps=maps, size=SIZE).save(
        bucket / "analyses" / "cam1.json"
    )
    found = root / "runs" / "m1" / "cam1" / FILE
    (root / "runs" / "m1" / "cam1" / "tracks.csv").unlink()
    app = App(root, video_folders=[bucket], videos_read_only=True)
    web = fastapi.FastAPI()
    web.include_router(build_router(app))
    with TestClient(web) as client:
        url = f"{PAGE}/motion/local"
        given = {"path": str(bucket / "analyses" / "cam1.json")}
        refused = client.post(url, json=given)  # a fixed camera has no such movement
        assert refused.status_code == 400 and "does not follow play" in refused.json()["detail"]
        client.post(f"{PAGE}/follows", json={"follows": True})
        for wrong in ("", str(tmp_path / "elsewhere.json"), str(bucket / "analyses" / "nothing.json"), "../../x.json"):
            assert client.post(url, json={"path": wrong}).status_code == 400
        (bucket / "analyses" / "broken.json").write_text("{not json", encoding="utf-8")
        assert client.post(url, json={"path": str(bucket / "analyses" / "broken.json")}).status_code == 400

        state = client.post(url, json=given).json()
        assert state["motion"] and found.exists()
        states = {s["key"]: s["state"] for s in app.stages("m1")}
        assert states["drift:cam1"] == "done" and states["detect:cam1"] == "todo"


def test_a_movement_of_another_video_is_refused(tmp_path):
    from nitomatch.sports.football.app import App

    root = project(tmp_path / "data")
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    maps = normalised([np.eye(3)] * 3)
    Drift(np.array([0.0, 1.0, 2.0]), np.zeros((3, 3)), kept=[0] * 3, left_px=[0.0] * 3, maps=maps, size=SIZE).save(
        bucket / "short.json"
    )
    app = App(root, video_folders=[bucket])
    app.set_follows("m1", "cam1", True)
    with pytest.raises(ValueError, match="not measured on the video of cam1|pas été mesuré sur la vidéo de cam1"):
        app.take_motion("m1", "cam1", str(bucket / "short.json"))  # 3 frames, the video holds 75


def test_a_camera_said_to_follow_play_finds_its_own_marks_during_the_analysis(served):
    """Said to follow play and not calibrated: the analysis does not stop for clicks. It measures the movement,
    then finds the marks on the video (`calibrate --auto`), then goes on; a camera nobody said anything about
    still waits for its calibration."""
    client, app, root = served
    (root / "matches" / "m1" / "calib" / "cam1.json").unlink()
    assert app.plan("m1")[0].label == "Calibration"  # nothing said: calibrate it first
    client.post(f"{PAGE}/follows", json={"follows": True})
    assert client.get(BASE).json()["cameras"][0]["calibrates_itself"] and client.get(PAGE).json()["calibrates_itself"]
    steps = app.plan("m1")
    kinds = [s.kind for s in steps]
    assert kinds.index("drift") + 1 == kinds.index("calibrate") < kinds.index("teams")
    drift, found = steps[kinds.index("drift")], steps[kinds.index("calibrate")]
    assert isinstance(drift.run, list)  # no check of the calibration after it: it comes next
    assert found.camera == "cam1" and callable(found.run) and found.total_frames == 100
    measured(root)
    states = {s["key"]: s["state"] for s in app.stages("m1")}
    assert states["drift:cam1"] == "done" and states["calibrate:cam1"] == "todo"
    assert states["teams:cam1"] == "todo"


def test_marks_not_found_stop_the_analysis_with_what_to_do(served, monkeypatch):
    """The lines of the pitch do not hold the camera: the analysis stops and says to click its marks, its
    movement being measured already."""
    from types import SimpleNamespace

    import nitomatch.sports.football.app as football_app

    client, app, root = served
    client.post(f"{PAGE}/follows", json={"follows": True})

    def failed(job, step, command=None):
        raise RuntimeError(f"{step.label}: failed (see the log)")

    monkeypatch.setattr(football_app, "run_command", failed)
    step = app.found_marks_step("m1", "cam1")
    with pytest.raises(RuntimeError, match="click its marks"):
        step.run(SimpleNamespace(cancelled=False))


def test_the_movement_measured_before_goes_with_the_preparation_and_comes_back_after_a_failure(served, tmp_path):
    """Measured before the launch (a motion job), the movement of a camera that finds its own marks goes with the
    preparation: the worker does not measure it again. When its marks are not found, it is what the stopped
    analysis sends back."""
    import zipfile

    from nitomatch.sports.football import exchange
    from nitomatch.sports.football.worker import kept_movements

    client, app, root = served
    (root / "matches" / "m1" / "calib" / "cam1.json").unlink()
    client.post(f"{PAGE}/follows", json={"follows": True})
    assert kept_movements(app, "m1") == []  # nothing measured yet
    measured(root)
    bundle = exchange.export_match(app, "m1", "setup", tmp_path / "setup.zip")
    assert "run/cam1/drift.json" in zipfile.ZipFile(bundle).namelist()
    ((name, path, kind),) = kept_movements(app, "m1")
    assert (name, kind) == ("drift-cam1.json", "application/json") and path == root / "runs" / "m1" / "cam1" / FILE
    client.post(f"{PAGE}/follows", json={"follows": False})  # a fixed camera: its movement is no preparation
    assert "run/cam1/drift.json" not in zipfile.ZipFile(exchange.export_match(app, "m1", "setup")).namelist()
