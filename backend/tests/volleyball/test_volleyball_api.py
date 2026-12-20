"""The routes of the volleyball application, read through a test client (no network), a fake engine standing for
analyse.py: the journey of the interface, and what each refusal answers (404 what does not exist, 400 what
cannot be done as asked, 409 what cannot be done now)."""

import time

import pytest
import volleyball_fake as fake

from nitomatch.sports.volleyball.api import build_router

cv2 = pytest.importorskip("cv2")
API = "/api/volleyball"


def client_of(app):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    web = FastAPI()
    web.include_router(build_router(app))
    return TestClient(web)


def finished(client, job: dict) -> dict:
    until = time.time() + 30
    while job["state"] in ("waiting", "running") and time.time() < until:
        time.sleep(0.02)
        job = client.get(f"{API}/jobs/{job['id']}").json()
    return job


def test_the_journey_of_the_interface(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    with client_of(app) as client:
        assert client.get(f"{API}/state").json() == {"gpu": None, "ffmpeg": app.state()["ffmpeg"], "jobs": []}
        assert client.get(f"{API}/matches").json() == []
        assert [v["path"] for v in client.get(f"{API}/videos").json()] == ["videos/a.avi"]
        assert client.get(f"{API}/disk").json()["free_bytes"] >= 0

        # a video sent from the browser, then a match made on it
        sent = client.put(f"{API}/upload?name=sent.avi", content=(app.root / "videos" / "a.avi").read_bytes())
        assert (sent.status_code, sent.json()) == (201, {"path": "videos/sent.avi", "name": "sent.avi"})
        assert client.put(f"{API}/upload?name=notes.txt", content=b"x").status_code == 400
        assert not list((app.root / "videos").glob("*.part"))
        made = client.post(f"{API}/matches", json={"name": "Essai", "video": "videos/sent.avi", "level": "club"})
        assert (made.status_code, made.json()) == (201, {"id": "essai"})
        match = f"{API}/matches/essai"
        info = client.get(match).json()
        assert (info["status"], info["level"], info["video"]["url"]) == ("new", "club", f"{match}/video")
        assert client.get(f"{match}/video").status_code == 200
        part = client.get(f"{match}/video", headers={"Range": "bytes=0-9"})
        assert part.status_code == 206 and len(part.content) == 10  # the player seeks in it
        frame = client.get(f"{match}/frame?t=1.5")
        assert frame.status_code == 200 and frame.headers["content-type"] == "image/jpeg"

        # the analysis starts at once; the court is marked meanwhile, on the first picture
        job = client.post(f"{match}/analyse", json={})
        assert job.status_code == 202 and job.json()["kind"] == "analysis"
        state = client.get(f"{match}/views/0").json()
        assert state["id"] == 0 and state["fit"] is None and state["size"] == [320, 180]
        picture = client.get(state["picture"])
        assert picture.status_code == 200 and picture.headers["content-type"] == "image/jpeg"
        assert client.get(state["picture_enhanced"]).content == fake.JPEG + b"+"
        preview = client.post(f"{match}/views/0/fit", json=fake.clicks(points=2))
        assert preview.status_code == 200 and preview.json()["fit"] is None and preview.json()["error"]
        assert client.post(f"{match}/views/0/fit", json=fake.clicks()).json()["fit"]["quality"] == "good"
        assert client.put(f"{match}/views/0", json=fake.clicks(points=2)).status_code == 400
        job = finished(client, job.json())
        assert job["state"] == "done" and [s["kind"] for s in job["steps"]] == ["detect", "results"]
        assert client.get(match).json()["status"] == "detected"
        assert client.get(f"{match}/results").status_code == 404
        assert client.post(f"{match}/render", json={}).status_code == 409  # not analysed yet
        saved = client.put(f"{match}/views/0", json=fake.clicks())
        assert saved.status_code == 200 and saved.json()["fit"]["rms_px"] == 2.5 and saved.json()["outline"]

        # the results, corrected
        info = client.get(match).json()
        assert info["status"] == "analysed" and info["views"][0]["marked"] and len(info["views"]) == 2
        results = client.get(f"{match}/results").json()
        assert (results["sport"], results["version"]) == ("volleyball", "0.10")
        reviewed = client.put(f"{match}/review", json={"corrections": [{"t": 10.0, "set": {"ignored": True}}]}).json()
        assert reviewed["results"]["match"]["score"]["points"] == {"A": 2, "B": 0}
        assert reviewed["match"]["corrections"] == [{"t": 10.0, "set": {"ignored": True}}]
        assert client.put(f"{match}/review", json={"corrections": "none"}).status_code == 400
        card = client.get(f"{API}/matches").json()[0]
        assert card["summary"]["score"] == {"A": 2, "B": 0} and card["summary"]["rallies"] == 2
        renamed = client.patch(match, json={"name": "Autre nom", "teams": {"A": {"name": "Levallois"}}}).json()
        assert (renamed["id"], renamed["name"], renamed["teams"]["A"]["name"]) == ("essai", "Autre nom", "Levallois")
        assert client.patch(match, json={"level": "world"}).status_code == 400

        # what is drawn over the video, the 3D scene of a rally
        assert len(client.get(f"{match}/tracks?start=0&end=2").json()["frames"]) == 60
        assert len(client.get(f"{match}/tracks").json()["frames"]) == fake.FRAMES  # 30 s when nothing is said
        assert client.get(f"{match}/tracks?start=0&end=41").status_code == 400
        assert client.get(f"{match}/replay?rally=2").json()["rally"] == {"id": 2}
        assert client.get(f"{match}/replay?rally=9").status_code == 404
        assert client.get(f"{match}/replay").status_code == 422

        # a video made of it
        assert client.get(f"{match}/renders").json() == []
        job = client.post(f"{match}/render", json={"scope": "highlights", "arrows": True})
        assert job.status_code == 202 and job.json()["kind"] == "video"
        assert client.post(f"{match}/analyse", json={}).status_code == 409  # one thing at a time
        job = finished(client, job.json())
        assert job["state"] == "done" and job["steps"][0]["kind"] == "video"
        (video,) = client.get(f"{match}/renders").json()
        assert job["result"] == video["url"] and video["options"]["arrows"] is True and video["made"] > 1.7e9
        played = client.get(video["url"])
        assert played.content == b"a video" and "attachment" not in played.headers.get("content-disposition", "")
        assert "attachment" in client.get(video["url"] + "?download=1").headers["content-disposition"]
        assert client.post(f"{match}/render", json={"scope": "nothing"}).status_code == 400
        assert "essai-match.json" in client.get(f"{match}/files/match.json").headers["content-disposition"]
        assert client.get(f"{match}/files/info.json").status_code == 404
        assert client.delete(f"{match}/renders/{video['name']}").status_code == 204
        assert client.delete(f"{match}/renders/{video['name']}").status_code == 404
        assert client.get(f"{match}/renders").json() == []

        # the court unmarked: no results any more; the match removed
        assert client.delete(f"{match}/views/0").json()["clicks"] == {"points": {}, "lines": {}}
        assert client.get(match).json()["status"] == "detected"
        assert client.delete(match).status_code == 204
        assert client.get(match).status_code == 404
        assert client.get(f"{API}/matches").json() == []


def test_refusals_say_why_in_the_language_of_the_interface(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    with client_of(app) as client:
        french = {"Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8"}
        missing = client.get(f"{API}/matches/nobody", headers=french)
        assert (missing.status_code, missing.json()) == (404, {"detail": "match introuvable : nobody"})
        assert client.get(f"{API}/matches/nobody").json() == {"detail": "no such match: nobody"}
        assert client.get(f"{API}/matches/..%2Fsecret").status_code == 404
        refused = client.post(f"{API}/matches", json={"video": "../secret.mp4"}, headers=french)
        assert refused.status_code == 400 and "pas une vidéo" in refused.json()["detail"]
        assert client.post(f"{API}/matches", json={}).status_code == 400
        assert client.get(f"{API}/jobs/nobody").status_code == 404
        assert client.post(f"{API}/jobs/nobody/cancel").status_code == 404

        match = client.post(f"{API}/matches", json={"video": "videos/a.avi"}, headers=french).json()["id"]
        assert match == "a"
        info = client.get(f"{API}/matches/{match}", headers=french).json()
        assert info["teams"]["A"]["name"] == "Équipe A"  # named in the language of who made the match
        for path in ("views/3", "views/3/picture", "results", "renders/none.mp4", "files/none.mp4"):
            method = client.delete if path.startswith("renders") else client.get
            assert method(f"{API}/matches/{match}/{path}").status_code == 404, path
        assert client.post(f"{API}/matches/{match}/views/3/fit", json=fake.clicks()).status_code == 404
        assert client.get(f"{API}/matches/{match}/views/zero").status_code == 422

        # another sport is analysing: 409, and its reason
        app.busy = lambda: True
        busy = client.post(f"{API}/matches/{match}/analyse", json={}, headers=french)
        assert busy.status_code == 409 and "autre sport" in busy.json()["detail"]
        app.busy = None
        job = client.post(f"{API}/matches/{match}/analyse", json={"redo": True}, headers=french).json()
        assert job["steps"][0]["label"] == "Lecture des joueurs et du ballon"
        job = finished(client, job)
        assert job["state"] == "done" and any("pas encore repéré" in line for line in job["log"])
        assert client.post(f"{API}/jobs/{job['id']}/cancel").json()["state"] == "done"  # nothing to stop any more


def test_a_match_carried_through_the_routes(tmp_path, monkeypatch):
    app, engine = fake.project(tmp_path, monkeypatch)
    with client_of(app) as client:
        match = client.post(f"{API}/matches", json={"name": "Essai", "video": "videos/a.avi"}).json()["id"]
        client.put(f"{API}/matches/{match}/views/0", json=fake.clicks())
        assert finished(client, client.post(f"{API}/matches/{match}/analyse", json={}).json())["state"] == "done"
        sent = client.get(f"{API}/matches/{match}/bundle")
        assert sent.status_code == 200 and sent.headers["content-type"] == "application/zip"
        assert "nitomatch-volleyball-essai-" in sent.headers["content-disposition"]
        kept = app.root / "kept.zip"
        kept.write_bytes(sent.content)
        body = {"bundle": "kept.zip", "video": "videos/a.avi", "name": "copie"}
        made = client.post(f"{API}/import/local", json=body)
        assert (made.status_code, made.json()) == (201, {"id": "copie"})
        assert client.post(f"{API}/import/local", json=body).status_code == 409
        assert client.post(f"{API}/import/local", json={**body, "replace": True}).status_code == 201
        assert client.post(f"{API}/import/local", json={"bundle": "../../x.zip"}).status_code == 400
        assert client.post(f"{API}/import/local", json={"bundle": "videos/a.avi"}).status_code == 400
        (app.root / "wrong.zip").write_bytes(b"not a zip")
        assert client.post(f"{API}/import/local", json={"bundle": "wrong.zip"}).status_code == 400
        copy = client.get(f"{API}/matches/copie").json()
        assert (copy["id"], copy["name"], copy["status"]) == ("copie", "Essai", "analysed")
        assert client.get(f"{API}/matches/copie/results").json()["sport"] == "volleyball"
        assert {card["id"] for card in client.get(f"{API}/matches").json()} == {"essai", "copie"}
