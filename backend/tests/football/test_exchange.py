"""A match carried from one computer to another: bundles written, read and imported, on synthetic data."""

import json
import zipfile

import pytest

from nitomatch import exchange
from nitomatch.sports.football import exchange as football
from nitomatch.sports.football.app import App
from nitomatch.sports.football.config import load
from test_app import finished, project

pytest.importorskip("cv2")


def two_computers(tmp_path):
    """The computer that has the match, and another one with nothing but the same video in its folder."""
    here = App(project(tmp_path / "here"))
    (tmp_path / "there" / "videos").mkdir(parents=True)
    (tmp_path / "there" / "videos" / "a.avi").write_bytes((tmp_path / "here" / "videos" / "a.avi").read_bytes())
    return here, App(tmp_path / "there")


def test_the_preparation_goes_to_another_computer(tmp_path):
    here, there = two_computers(tmp_path)
    bundle = football.export_match(here, "m1", "setup")
    info = exchange.read(bundle, "football")
    assert info["kind"] == "setup" and info["id"] == "m1" and info["videos"][0]["name"] == "a.avi"
    names = zipfile.ZipFile(bundle).namelist()
    assert "match/match.yaml" in names and "match/calib/cam1.json" in names
    assert not [n for n in names if n.startswith("run/")]  # nothing of the analysis
    assert not [n for n in names if n.endswith(".avi")]  # never a video
    seen = football.inspect(there, bundle)
    assert seen == {
        "id": "m1",
        "name": "Essai",
        "kind": "setup",
        "made": info["made"],
        "exists": False,
        "videos": [
            {
                "camera": "cam1",
                "role": "file",
                "name": "a.avi",
                "size_bytes": seen["videos"][0]["size_bytes"],
                "found": True,
            }
        ],
    }
    done = football.import_match(there, bundle)
    assert done["id"] == "m1" and done["videos"] == [{"camera": "cam1", "name": "a.avi", "found": True}]
    config = load(tmp_path / "there" / "matches" / "m1" / "match.yaml")
    # the camera points at the video of THIS computer, and its calibration came along
    assert config.cameras[0].file.resolve() == (tmp_path / "there" / "videos" / "a.avi").resolve()
    assert there.match_info("m1")["cameras"][0]["calibrated"] and not there.match_info("m1")["results"]


def test_the_analysis_comes_back_and_takes_the_place_of_the_preparation(tmp_path):
    here, there = two_computers(tmp_path)
    football.import_match(there, football.export_match(here, "m1", "setup"))
    # ...analysed there (the synthetic project has its results), brought back here
    run = tmp_path / "here" / "runs" / "m1"
    (run / "match.json").write_text(json.dumps({"format": "nitomatch.match", "players": []}), encoding="utf-8")
    for kind, per_camera in (("results", False), ("analysis", True)):
        bundle = football.export_match(here, "m1", kind)
        names = zipfile.ZipFile(bundle).namelist()
        assert "run/match.json" in names and "run/positions.csv" in names
        assert ("run/cam1/tracks.csv" in names) is per_camera
    with pytest.raises(FileExistsError):  # the match is already there: the interface asks what to do
        football.import_match(there, bundle)
    done = football.import_match(there, bundle, "replace")
    assert done["id"] == "m1" and done["aside"]
    assert there.match_info("m1")["results"] and there.match_info("m1")["fused"]
    assert (tmp_path / "there" / "replaced" / done["aside"] / "match" / "match.yaml").exists()  # nothing deleted
    copy = football.import_match(there, bundle, "copy")
    assert copy["id"] == "m1-2" and there.match_info("m1-2")["results"]


def test_an_imported_match_has_nothing_to_redo(tmp_path):
    """A step is to do again when what it comes from is newer than its result: files unpacked on another computer
    keep the dates they had, the match file too (it is written again on the way)."""
    import os

    here, there = two_computers(tmp_path)
    run = tmp_path / "here" / "runs" / "m1"
    (run / "match.json").write_text("{}", encoding="utf-8")
    for age, path in enumerate(
        [run / "match.json", run / "positions.csv", tmp_path / "here" / "matches" / "m1" / "match.yaml"]
    ):
        os.utime(path, (1_700_000_000 - 100 * age, 1_700_000_000 - 100 * age))  # the match file is the oldest
    # the video was copied there after the analysis: newer than the results, and still the same video
    os.utime(tmp_path / "there" / "videos" / "a.avi", None)
    football.import_match(there, football.export_match(here, "m1", "analysis"))
    got = tmp_path / "there"
    assert abs((got / "runs" / "m1" / "positions.csv").stat().st_mtime - (1_700_000_000 - 100)) <= 2
    assert (got / "matches" / "m1" / "match.yaml").stat().st_mtime < (
        got / "runs" / "m1" / "positions.csv"
    ).stat().st_mtime
    # every step is in the state it was in on the computer the match comes from
    assert {s["key"]: s["state"] for s in there.stages_view("m1")} == {
        s["key"]: s["state"] for s in here.stages_view("m1")
    }


def test_a_match_without_results_only_exports_its_preparation(tmp_path):
    here, _ = two_computers(tmp_path)
    (tmp_path / "here" / "runs" / "m1" / "match.json").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="no results yet"):
        football.export_match(here, "m1", "results")


def test_a_video_that_is_not_here_is_located_later(tmp_path):
    here, there = two_computers(tmp_path)
    (tmp_path / "there" / "videos" / "a.avi").rename(tmp_path / "there" / "videos" / "renamed.avi")
    done = football.import_match(there, football.export_match(here, "m1", "setup"))
    assert done["videos"] == [{"camera": "cam1", "name": "a.avi", "found": False}]
    assert not there.match_info("m1")["cameras"][0]["video_found"]
    football.relink_video(there, "m1", "cam1", "videos/renamed.avi")
    assert there.match_info("m1")["cameras"][0]["video_found"]


def test_a_bundle_is_not_trusted(tmp_path):
    here, there = two_computers(tmp_path)
    good = football.export_match(here, "m1", "setup")
    not_one = tmp_path / "x.zip"
    not_one.write_bytes(b"not a zip")
    with pytest.raises(exchange.BundleError, match="not a NitoMatch bundle"):
        exchange.read(not_one)
    with pytest.raises(exchange.BundleError, match="football"):
        exchange.read(good, "badminton")
    # a file that would land outside the match folder
    info = exchange.read(good)
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("bundle.json", json.dumps(info))
        archive.writestr("match/match.yaml", zipfile.ZipFile(good).read("match/match.yaml"))
        archive.writestr("match/../../evil.txt", "x")
    with pytest.raises(exchange.BundleError, match="unsafe name"):
        football.import_match(there, bad)
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "there" / "evil.txt").exists()
    newer = tmp_path / "newer.zip"
    with zipfile.ZipFile(newer, "w") as archive:
        archive.writestr("bundle.json", json.dumps({**info, "version": exchange.VERSION + 1}))
    with pytest.raises(exchange.BundleError, match="newer NitoMatch"):
        exchange.read(newer)


def test_the_routes_export_and_import(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nitomatch.sports.football.api import build_router

    here, there = two_computers(tmp_path)
    one, other = FastAPI(), FastAPI()
    one.include_router(build_router(here))
    other.include_router(build_router(there))
    with TestClient(one) as sender, TestClient(other) as receiver:
        answer = sender.get("/api/football/matches/m1/bundle?kind=setup")
        assert answer.status_code == 200 and answer.headers["content-type"] == "application/zip"
        assert "nitomatch-football-m1-setup.zip" in answer.headers["content-disposition"]
        seen = receiver.put("/api/football/import?mode=inspect", content=answer.content)
        assert seen.status_code == 200 and seen.json()["exists"] is False
        assert receiver.put("/api/football/import", content=answer.content).json()["id"] == "m1"
        again = receiver.put("/api/football/import", content=answer.content, headers={"Accept-Language": "fr"})
        assert again.status_code == 409 and "existe déjà" in again.json()["detail"]
        assert receiver.put("/api/football/import?mode=replace", content=answer.content).status_code == 200
        assert receiver.put("/api/football/import", content=b"nothing").status_code == 400
    assert not list((tmp_path / "there" / "exports").glob("*"))  # what was received is not kept


def a_server_with_a_bucket(tmp_path):
    """A server whose storage is a folder of the app's videos (a bucket mounted read-only): the analysis bundle
    and the camera's video side by side, the video under a name no import could guess."""
    here = App(project(tmp_path / "here"))
    (tmp_path / "here" / "runs" / "m1" / "match.json").write_text("{}", encoding="utf-8")
    bucket = tmp_path / "bucket" / "analyses" / "x1"
    bucket.mkdir(parents=True)
    (bucket / "source.avi").write_bytes((tmp_path / "here" / "videos" / "a.avi").read_bytes())
    football.export_match(here, "m1", "analysis", target=bucket / "analysis.zip")
    server = App(tmp_path / "server", video_folders=[tmp_path / "bucket"], videos_read_only=True)
    return server, bucket


def test_an_analysis_bundle_on_this_computer_is_imported_as_a_job_with_its_videos_named(tmp_path):
    server, bucket = a_server_with_a_bucket(tmp_path)
    # the match as it was prepared there, before the analysis: the import takes its place
    football.import_match(server, football.export_match(App(tmp_path / "here"), "m1", "setup"))
    job = football.import_in_background(
        server, str(bucket / "analysis.zip"), "replace", {"cam1": str(bucket / "source.avi")}
    )
    assert job.kind == "import" and job.match == "m1"
    assert finished(job).state == "done", job.error
    config = load(tmp_path / "server" / "matches" / "m1" / "match.yaml")
    assert config.cameras[0].file.resolve() == (bucket / "source.avi").resolve()
    assert server.match_info("m1")["results"] and (tmp_path / "server" / "runs" / "m1" / "match.json").exists()
    # the results are not computed again: the video given is the one they were made from
    assert {s["key"]: s["state"] for s in server.stages_view("m1")} == {
        s["key"]: s["state"] for s in App(tmp_path / "here").stages_view("m1")
    }
    assert not list((tmp_path / "server" / "runs" / "m1").glob("timings*"))  # not a step of the analysis


def test_an_import_from_this_computer_takes_only_what_it_may(tmp_path):
    server, bucket = a_server_with_a_bucket(tmp_path)
    outside = tmp_path / "elsewhere.zip"
    outside.write_bytes((bucket / "analysis.zip").read_bytes())
    with pytest.raises(ValueError, match="not a bundle"):
        football.import_in_background(server, str(outside))
    with pytest.raises(ValueError, match="not a video"):
        football.import_in_background(server, str(bucket / "analysis.zip"), "new", {"cam1": str(tmp_path / "x.avi")})
    with pytest.raises(ValueError, match="unknown mode"):
        football.import_in_background(server, str(bucket / "analysis.zip"), "copy")
    assert finished(football.import_in_background(server, str(bucket / "analysis.zip"))).state == "done"
    with pytest.raises(FileExistsError):
        football.import_in_background(server, str(bucket / "analysis.zip"))
    # without videos named, the folders are searched by name: source.avi is not a.avi
    assert not load(tmp_path / "server" / "matches" / "m1" / "match.yaml").cameras[0].file.exists()


def test_the_api_imports_a_bundle_of_this_computer_in_the_background(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from nitomatch.sports.football.api import build_router

    server, bucket = a_server_with_a_bucket(tmp_path)
    web = FastAPI()
    web.include_router(build_router(server))
    with TestClient(web) as client:
        body = {"bundle": str(bucket / "analysis.zip"), "videos": {"cam1": str(bucket / "source.avi")}}
        answer = client.post("/api/football/import/local", json=body)
        assert answer.status_code == 202 and answer.json()["match"] == "m1", answer.text
        assert finished(server.job(answer.json()["id"])).state == "done"
        assert client.get("/api/football/matches/m1").json()["results"]
        again = client.post("/api/football/import/local", json=body, headers={"Accept-Language": "fr"})
        assert again.status_code == 409 and "existe déjà" in again.json()["detail"]
        assert client.post("/api/football/import/local", json={"bundle": "/etc/passwd"}).status_code == 400
        # the same bundle under the name the server gives it: another match, the first one untouched
        other = client.post("/api/football/import/local", json={**body, "match": "Analyse x1"})
        assert other.status_code == 202 and other.json()["match"] == "analyse-x1"
        assert finished(server.job(other.json()["id"])).state == "done"
        assert client.get("/api/football/matches/analyse-x1").json()["results"]
        assert client.get("/api/football/matches/m1").json()["results"]
