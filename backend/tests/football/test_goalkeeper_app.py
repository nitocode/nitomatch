"""The goalkeeper application and its routes: a session made on a tiny video, analysed from detections written by
hand (no detector here), then corrected, its goal marked, and read through a test client (no network)."""

import json

import goalkeeper_synthetic as synth
import numpy as np
import pytest

from nitomatch.sports.football.app import App as FootballApp
from nitomatch.sports.football.goalkeeper import detect
from nitomatch.sports.football.goalkeeper.api import build_router
from nitomatch.sports.football.goalkeeper.app import App
from nitomatch.sports.football.goalkeeper.goal import GOALS
from nitomatch.sports.football.lens import CameraModel, look_at

cv2 = pytest.importorskip("cv2")


def project(root):
    """A data folder with one small video in football's library, and the goalkeeper application on it."""
    (root / "football" / "videos").mkdir(parents=True)
    video = root / "football" / "videos" / "a.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 180))
    for _ in range(150):
        writer.write(np.full((180, 320, 3), (40, 140, 40), np.uint8))
    writer.release()
    return App(root / "goalkeeper", FootballApp(root / "football"))


def detected(app: App, session: str, ball: str = "held"):
    """What the scan and the detector would have left in the session's folder."""
    folder = app.folder(session)
    scan = {
        "fps": synth.FPS,
        "frames": 150,
        "width": synth.SIZE[0],
        "height": synth.SIZE[1],
        "duration_s": 5.0,
        "sequences": [synth.item()],
        "views": [{"id": 1, "sequences": [1], "seconds": 5.0, "frame": 75, "at_s": 2.5}],
    }
    (folder / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    detect.write(folder / "detections.npz", synth.detections(ball=ball), synth.META)


def clicks() -> dict:
    """The goal of a five-a-side pitch as a camera behind it shows it, the goalkeeper standing in front."""
    goal = GOALS["five"]
    rotation, translation = look_at([0.0, -3.0, 1.2], [0.0, 6.0, 1.0])
    model = CameraModel(synth.SIZE[0], synth.SIZE[1], 0.6, 0.0, 0.0, rotation, translation)
    marks = {
        name: model.to_image(np.array([xyz]))[0].tolist()
        for name, xyz in goal.marks().items()
        if name in ("left_foot", "right_foot", "left_top", "right_top")
    }
    return {"lens": "wide", "side": "behind", "marks": marks, "lines": {}}


def test_a_session_from_new_to_analysed(tmp_path):
    app = project(tmp_path)
    session = app.create({"name": "Séance du mardi", "video": "videos/a.avi", "goal": {"format": "five"}})
    assert session == "seance-du-mardi"
    assert app.create({"name": "Séance du mardi", "video": "videos/a.avi"}) == "seance-du-mardi-2"
    info = app.info(session)
    assert (info["status"], info["goal"], info["video"]["name"]) == ("new", {"format": "five"}, "a.avi")
    with pytest.raises(LookupError):
        app.results(session)
    with pytest.raises((LookupError, ValueError)):
        app.create({"name": "x", "video": "videos/none.mp4"})

    detected(app, session)
    assert app.info(session)["status"] == "detected"
    document = app.recompute(session)
    assert app.info(session)["status"] == "analysed"
    assert app.results(session)["events"] == document["events"]
    assert len(document["events"]) == 1
    listed = next(s for s in app.sessions() if s["id"] == session)
    assert (listed["status"], listed["summary"]["saves"]) == ("analysed", 1)
    assert app.file(session, "match.json").is_file()
    with pytest.raises(LookupError):
        app.file(session, "session.json")

    app.delete(session)
    with pytest.raises(LookupError):
        app.info(session)


def test_corrections_and_pins_change_the_results(tmp_path):
    app = project(tmp_path)
    session = app.create({"video": "videos/a.avi"})
    detected(app, session, ball="none")
    assert app.recompute(session)["events"][0]["outcome"] == "unknown"
    saved = app.save_review(
        session,
        {
            "corrections": [
                {"t": 2.0, "set": {"outcome": "goal"}},
                {"t": 4.3, "add": {"kind": "catch", "outcome": "save"}},
                {"no": "time"},
            ],
            "pins": [{"frame": 30, "x": 640, "y": 400}, {"frame": "x"}],
        },
    )
    told = saved["results"]["players"][0]["stats"]
    assert (told["goals"], told["saves"], told["unknown"]) == (1, 1, 0)
    assert len(saved["session"]["corrections"]) == 2
    assert saved["session"]["corrections"][1]["sequence"] == 1
    assert saved["session"]["pins"] == [{"frame": 30, "x": 640.0, "y": 400.0}]
    # the goalkeeper's height changes what is measured, not what was said
    before = saved["results"]["events"][0]["keeper"]["reach_m"]
    app.update(session, {"goalkeeper": {"name": "Sam", "height_m": 1.6}})
    after = app.results(session)
    assert after["players"][0]["name"] == "Sam"
    assert after["events"][0]["outcome"] == "goal"
    assert after["events"][0]["keeper"]["reach_m"] < before


def test_tracks_for_the_player(tmp_path):
    app = project(tmp_path)
    session = app.create({"video": "videos/a.avi"})
    detected(app, session)
    app.recompute(session)
    tracks = app.tracks(session, 1.0, 3.0)
    assert tracks["fps"] == synth.FPS
    assert len(tracks["frames"]) == len(tracks["boxes"]) == len(tracks["points"]) == len(tracks["down"]) == 60
    assert len(tracks["points"][0]) == 17
    assert tracks["down"][0] == 0 and max(tracks["down"]) == 1
    assert any(ball for ball in tracks["ball"])
    assert app.tracks(session, 40.0, 50.0)["frames"] == []
    json.dumps(tracks)


def test_marking_the_goal_places_the_goalkeeper(tmp_path):
    app = project(tmp_path)
    session = app.create({"video": "videos/a.avi", "goal": {"format": "five"}})
    detected(app, session)
    app.recompute(session)
    state = app.view_state(session, 1)
    assert (state["goal"]["id"], state["size"], state["clicks"]["marks"]) == ("five", [1280, 720], {})
    assert app.picture(session, 1)[:2] == b"\xff\xd8"  # a JPEG
    with pytest.raises(LookupError):
        app.view_state(session, 7)
    # too few clicks: told, not saved
    poor = app.preview_view(session, 1, {"marks": {"left_foot": [100, 600]}})
    assert poor["fit"] is None and poor["error"]
    with pytest.raises(ValueError):
        app.save_view(session, 1, {"marks": {"left_foot": [100, 600]}})
    good = app.preview_view(session, 1, clicks())
    assert good["error"] is None and good["fit"]["rms_px"] < 3.0 and good["outline"]
    assert not any(v["marked"] for v in app.info(session)["views"])

    app.save_view(session, 1, clicks())
    assert app.info(session)["views"][0]["marked"]
    dive = app.results(session)["events"][0]
    assert dive["keeper"]["scale"] == "goal"
    assert dive["zone"]["row"] == "low"
    assert dive["position"]["source"] in ("feet", "size")
    assert 0.0 <= dive["position"]["depth_m"] < 6.0

    # another goal: what was marked on the first one no longer holds
    app.update(session, {"goal": {"format": "eleven"}})
    assert not app.info(session)["views"][0]["marked"]
    assert app.results(session)["events"][0]["keeper"]["scale"] == "body"
    app.save_view(session, 1, clicks())
    app.clear_view(session, 1)
    assert not app.info(session)["views"][0]["marked"]


def test_routes(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = project(tmp_path)
    web = FastAPI()
    web.include_router(build_router(app))
    with TestClient(web) as client:
        assert client.get("/api/goalkeeper/sessions").json() == []
        assert {g["id"] for g in client.get("/api/goalkeeper/goals").json()} >= {"eleven", "futsal", "five"}
        assert client.get("/api/goalkeeper/state").json()["jobs"] == []
        made = client.post("/api/goalkeeper/sessions", json={"name": "Essai", "video": "videos/a.avi"})
        assert made.status_code == 201
        session = made.json()["id"]
        assert client.post("/api/goalkeeper/sessions", json={"video": "../secret.mp4"}).status_code in (400, 404)
        assert client.get("/api/goalkeeper/sessions/nobody").status_code == 404
        assert client.get(f"/api/goalkeeper/sessions/{session}/results").status_code == 404
        assert client.get(f"/api/goalkeeper/sessions/{session}/video").status_code == 200

        detected(app, session, ball="none")
        results = client.get(f"/api/goalkeeper/sessions/{session}/results").json()
        assert results["sport"] == "goalkeeper" and len(results["events"]) == 1
        reviewed = client.put(
            f"/api/goalkeeper/sessions/{session}/review", json={"corrections": [{"t": 2.0, "set": {"outcome": "save"}}]}
        ).json()
        assert reviewed["results"]["players"][0]["stats"]["saves"] == 1
        assert len(client.get(f"/api/goalkeeper/sessions/{session}/tracks?start=0&end=2").json()["frames"]) == 60
        assert client.get(f"/api/goalkeeper/sessions/{session}/files/match.json").status_code == 200
        assert client.get(f"/api/goalkeeper/sessions/{session}/files/session.json").status_code == 404
        picture = client.get(f"/api/goalkeeper/sessions/{session}/views/1/picture")
        assert picture.status_code == 200 and picture.headers["content-type"] == "image/jpeg"
        fitted = client.post(f"/api/goalkeeper/sessions/{session}/views/1/fit", json=clicks()).json()
        assert fitted["error"] is None
        assert client.put(f"/api/goalkeeper/sessions/{session}/views/1", json={"marks": {}}).status_code == 400
        assert client.put(f"/api/goalkeeper/sessions/{session}/views/1", json=clicks()).status_code == 200
        renamed = client.patch(f"/api/goalkeeper/sessions/{session}", json={"name": "Autre nom"}).json()
        assert renamed["name"] == "Autre nom"
        assert client.delete(f"/api/goalkeeper/sessions/{session}").status_code in (200, 204)
        assert client.get("/api/goalkeeper/sessions").json() == []


def test_results_from_the_command_line(tmp_path):
    from nitomatch.sports.football.goalkeeper import cli

    scan = {
        "fps": synth.FPS,
        "frames": 150,
        "width": synth.SIZE[0],
        "height": synth.SIZE[1],
        "duration_s": 5.0,
        "sequences": [synth.item()],
        "views": [{"id": 1, "sequences": [1], "seconds": 5.0, "frame": 75, "at_s": 2.5}],
    }
    (tmp_path / "scan.json").write_text(json.dumps(scan), encoding="utf-8")
    detect.write(tmp_path / "detections.npz", synth.detections(), synth.META)
    assert cli.main(["results", str(tmp_path), "--format", "futsal"]) == 0
    document = json.loads((tmp_path / "match.json").read_text(encoding="utf-8"))
    assert document["match"]["goal"]["id"] == "futsal"
    assert document["players"][0]["stats"]["saves"] == 1


def test_schema_declares_every_field_written(tmp_path):
    from pathlib import Path

    schema = json.loads(
        (Path(__file__).parents[3] / "schema" / "goalkeeper.match.schema.json").read_text(encoding="utf-8")
    )
    app = project(tmp_path)
    session = app.create({"video": "videos/a.avi", "goal": {"format": "five"}})
    detected(app, session)
    app.save_view(session, 1, clicks())
    document = app.save_review(
        session,
        {"corrections": [{"t": 2.0, "set": {"ignore": True}}, {"t": 4.3, "add": {"kind": "catch", "outcome": "save"}}]},
    )["results"]
    top = schema["properties"]
    assert set(document) <= set(top)
    assert document["sport"] == top["sport"]["const"]
    assert set(document["definitions"]) <= set(top["definitions"]["properties"])
    match = top["match"]["properties"]
    assert set(document["match"]) <= set(match)
    assert set(document["match"]["goal"]) <= set(match["goal"]["properties"])
    for name in ("sources", "sequences", "views"):
        assert {k for item in document["match"][name] for k in item} <= set(match[name]["items"]["properties"])
    player = top["players"]["items"]["properties"]
    assert set(document["players"][0]) <= set(player)
    stats = player["stats"]["properties"]
    told = document["players"][0]["stats"]
    assert set(told) <= set(stats)
    for name in ("dives", "set", "position", "distribution"):
        assert set(told[name]) <= set(stats[name]["properties"])
    assert set(told["dives"]["left"]) <= set(schema["$defs"]["diveSide"]["properties"])
    event = top["events"]["items"]["properties"]
    assert {k for e in document["events"] for k in e} <= set(event)
    for name in ("keeper", "position", "zone", "ball", "shot"):
        written = {k for e in document["events"] for k in (e.get(name) or {})}
        assert written <= set(event[name]["properties"]), name
    assert {k for a in document["advice"] for k in a} <= set(top["advice"]["items"]["properties"])


def test_a_session_carried_to_another_computer(tmp_path):
    from nitomatch import exchange
    from nitomatch.sports.football.goalkeeper.exchange import export_session, import_session

    app = project(tmp_path / "here")
    session = app.create({"name": "Mardi", "video": "videos/a.avi", "goal": {"format": "five"}})
    with pytest.raises(ValueError):
        export_session(app, session)  # nothing analysed yet
    detected(app, session, ball="none")
    app.save_view(session, 1, clicks())
    app.save_review(session, {"corrections": [{"t": 2.0, "set": {"outcome": "goal"}}]})
    app.picture(session, 1)
    bundle = export_session(app, session)
    info = exchange.read(bundle, "goalkeeper")
    assert (info["kind"], info["id"], info["videos"][0]["name"]) == ("analysis", session, "a.avi")
    with pytest.raises(exchange.BundleError):
        exchange.read(bundle, "football")
    held = set(exchange.members(bundle, "session"))
    assert {"session.json", "scan.json", "detections.npz", "match.json", "views/1.jpg"} <= held
    assert not any(name.endswith(".avi") for name in held)

    there = project(tmp_path / "there")
    copy = import_session(there, bundle)  # its video is found by its name
    assert copy == "mardi"
    info = there.info(copy)
    assert (info["status"], info["video"]["name"], info["views"][0]["marked"]) == ("analysed", "a.avi", True)
    assert there.results(copy)["events"][0]["outcome"] == "goal"
    assert len(there.tracks(copy, 1.0, 3.0)["frames"]) == 60
    # a server names its sessions itself, and says where the video is
    assert import_session(there, bundle, video="videos/a.avi", name="analysis-42") == "analysis-42"
    with pytest.raises(FileExistsError):
        import_session(there, bundle, name="analysis-42")
    there.save_review("analysis-42", {"corrections": []})
    assert there.results("analysis-42")["events"][0]["outcome"] == "unknown"
    assert import_session(there, bundle, name="analysis-42", replace=True) == "analysis-42"
    assert there.results("analysis-42")["events"][0]["outcome"] == "goal"
    # without its video, a session is not imported
    nowhere = project(tmp_path / "nowhere")
    (tmp_path / "nowhere" / "football" / "videos" / "a.avi").unlink()
    with pytest.raises(LookupError):
        import_session(nowhere, bundle)


def test_bundle_routes(tmp_path):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = project(tmp_path)
    session = app.create({"name": "Essai", "video": "videos/a.avi"})
    detected(app, session)
    web = FastAPI()
    web.include_router(build_router(app))
    with TestClient(web) as client:
        sent = client.get(f"/api/goalkeeper/sessions/{session}/bundle")
        assert sent.status_code == 200 and sent.headers["content-type"] == "application/zip"
        kept = tmp_path / "football" / "kept.zip"
        kept.write_bytes(sent.content)
        body = {"bundle": "kept.zip", "video": "videos/a.avi", "name": "copie"}
        made = client.post("/api/goalkeeper/import/local", json=body)
        assert (made.status_code, made.json()) == (201, {"id": "copie"})
        assert client.post("/api/goalkeeper/import/local", json=body).status_code == 409
        assert client.post("/api/goalkeeper/import/local", json={**body, "replace": True}).status_code == 201
        assert client.post("/api/goalkeeper/import/local", json={"bundle": "../../x.zip"}).status_code == 400
        assert client.get("/api/goalkeeper/sessions/copie/results").json()["sport"] == "goalkeeper"


def test_worker_job(tmp_path, monkeypatch):
    """The worker's side of a job, with the analysis itself replaced by detections written by hand."""
    from nitomatch import exchange
    from nitomatch.sports.football.goalkeeper import worker

    source = tmp_path / "source.avi"
    project(tmp_path / "library")
    (tmp_path / "library" / "football" / "videos" / "a.avi").replace(source)
    fetched, stages = [], []

    def fetch(url, target, size=None):
        fetched.append(url)
        target.write_bytes(source.read_bytes())

    class Done:
        state, duration_s, steps, log, error, id = "done", 1.0, [], [], None, "j1"

    def analysed(self, session, redo=False):
        detected(self, session)
        self.recompute(session)
        return Done()

    monkeypatch.setattr(App, "analyse", analysed)
    job = {
        "id": "abc",
        "sport": "goalkeeper",
        "settings": {"name": "Mardi", "goal": {"format": "futsal"}, "goalkeeper": {"name": "Sam", "height_m": 1.9}},
        "video": {"url": "https://storage/video", "name": "IMG 0042.AVI", "size": 10},
    }
    sent, match = worker.analyse(job, tmp_path / "job", fetch, lambda stage, share: stages.append(stage))
    assert fetched == ["https://storage/video"]
    assert stages[:2] == ["download", "download"]
    assert [(name, kind) for name, _, kind in sent] == [
        ("analysis.zip", "application/zip"),
        ("match.json", "application/json"),
    ]
    assert all(path.is_file() for _, path, _ in sent)
    # the name the server gave is not used, only its suffix
    assert exchange.read(sent[0][1], "goalkeeper")["videos"][0]["name"] == "video.avi"
    assert (match["match"]["goal"]["id"], match["players"][0]["name"]) == ("futsal", "Sam")
    told = worker.summary(match)
    assert (told["goalkeeper"], told["shots"], told["saves"], told["dives"]) == ("Sam", 1, 1, 1)
    json.dumps(told)
    with pytest.raises(worker.JobError):
        worker.analyse({"settings": {}, "video": {}}, tmp_path / "other", fetch, lambda *a: None)
    with pytest.raises(worker.JobError):
        bad = {**job, "settings": {"goal": {"format": "custom", "width_m": 90, "height_m": 2}}}
        worker.analyse(bad, tmp_path / "bad", fetch, lambda *a: None)
