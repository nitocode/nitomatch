"""A volleyball job done for a server that hands out work: the app's own analysis, the bundle sent back."""

import sys
import zipfile

import pytest
import volleyball_fake as fake

from nitomatch.sports.volleyball import app as app_module
from nitomatch.sports.volleyball import library, worker


@pytest.fixture
def engine(monkeypatch):
    """The fake engine in the place of analyse.py, in the app the worker makes for itself."""
    engine = fake.Engine()
    monkeypatch.setattr(app_module, "analyse", engine)
    monkeypatch.setattr(library, "gpu", lambda: None)
    monkeypatch.setattr(
        app_module.App, "cli", lambda self, *args: [sys.executable, "-u", "-c", fake.STEPS, *map(str, args)]
    )
    return engine


def job(**settings) -> dict:
    video = {"url": "https://server.example/video", "name": "Final.AVI", "size": 10}
    return {"id": "job-1", "sport": "volleyball", "video": video, "settings": settings}


def fetch(url, path, size):
    fake.write_video(path)


def test_a_match_whose_court_was_marked_comes_back_with_its_results(engine, tmp_path):
    stages = []
    said = {"name": "Cup final", "court": {"kind": "indoor", "net": "women"}, "views": {"0": fake.clicks()}}
    sent, match = worker.analyse(job(**said, lang="fr"), tmp_path, fetch, lambda stage, p: stages.append(stage))
    assert [(name, kind) for name, _, kind in sent] == [
        ("analysis.zip", "application/zip"),
        ("match.json", "application/json"),
    ]
    assert stages[:2] == ["download", "download"] and "detect" in stages
    with zipfile.ZipFile(sent[0][1]) as archive:
        names = set(archive.namelist())
    # what the detector saw and the marks travel, the video does not
    assert {"bundle.json", "match/info.json", "match/detections.npz", "match/views/0.json"} <= names
    assert not any(name.endswith((".avi", ".mp4")) for name in names)
    summary = worker.summary(match)
    assert summary["marked"] is True and summary["rallies"] == len([e for e in match["events"] if e["type"] == "rally"])


def test_a_match_whose_court_is_not_marked_comes_back_to_be_marked(engine, tmp_path):
    sent, match = worker.analyse(job(name="Cup final"), tmp_path, fetch, lambda stage, p: None)
    assert [name for name, _, _ in sent] == ["analysis.zip"]
    assert match["sport"] == "volleyball" and match["match"]["views"][0]["marked"] is False
    assert worker.summary(match) == {
        "marked": False,
        "teams": None,
        "points": None,
        "sets": None,
        "rallies": 0,
        "longest_rally_s": None,
        "highlights": 0,
    }


def test_a_job_that_cannot_be_analysed_is_not_tried_again(engine, tmp_path):
    with pytest.raises(worker.JobError, match="video"):
        worker.analyse({"id": "job-1", "sport": "volleyball", "settings": {}}, tmp_path, fetch, lambda *a: None)
    with pytest.raises(worker.JobError):  # a net no court has
        worker.analyse(job(court={"kind": "indoor", "net": 9.0}), tmp_path / "b", fetch, lambda *a: None)
    with pytest.raises(worker.JobError):  # marks that place no camera
        bad = {"points": {"corner_a_left": [10, 10]}}
        worker.analyse(job(views={"0": bad}), tmp_path / "c", fetch, lambda *a: None)
