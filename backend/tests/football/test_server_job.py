"""A football job of a server (sports/football/worker.py), on the synthetic match of test_app: the bundle and
the videos fetched, the match imported and pointed at them, the analysis run as the app runs it, the results
and the analysis bundle sent back. The analysis steps are replaced by functions: no model, no graphics card."""

import json
import threading
import time
import zipfile

import pytest

from nitobad.cancel import Cancelled, CancelToken, cancellable
from nitomatch import exchange
from nitomatch.sports.football import exchange as bundles
from nitomatch.sports.football import worker
from nitomatch.sports.football.app import App, Step
from test_app import project

pytest.importorskip("cv2")

MATCH = {
    "teams": [
        {"id": "A", "name": "Blancs", "goals": 2, "passes": 31, "shots": 6},
        {"id": "B", "name": "Autres", "goals": 1, "passes": 24, "shots": 4},
    ],
    "players": [
        {"id": "A1", "name": "Max", "number": 7, "team": "A", "stats": {"distance_m": 1234.56, "top_speed_kmh": 24.44}},
        {"id": "B2", "name": None, "number": None, "team": "B", "stats": {}},
    ],
}


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    monkeypatch.setattr(worker, "log", lambda _text: None)
    monkeypatch.setattr(worker, "POLL_S", 0.01)
    import nitomatch.sports.football.app

    monkeypatch.setattr(nitomatch.sports.football.app, "machine", lambda: {"gpu": None, "profile": "test"})


def served(tmp_path, calibrated=True):
    """What the server offers: the setup bundle of the synthetic match and its video, by link."""
    here = App(project(tmp_path / "here"))
    if not calibrated:
        (tmp_path / "here" / "matches" / "m1" / "calib" / "cam1.json").unlink()
    files = {
        "/setup": bundles.export_match(here, "m1", "setup").read_bytes(),
        "/cam1": (tmp_path / "here" / "videos" / "a.avi").read_bytes(),
    }
    return files


def fetcher(files, seen=None):
    def fetch(url, target, size=None):
        if seen is not None:
            seen.append(url)
        target.write_bytes(files[url])
        assert size is None or target.stat().st_size == size

    return fetch


def job(files, **more):
    return {
        "id": "job-1",
        "sport": "football",
        "settings": {"lang": "fr"},
        "video": {"url": "/cam1", "name": "source.avi", "size": len(files["/cam1"])},
        "videos": [{"camera": "cam1", "url": "/cam1", "name": "source.avi", "size": len(files["/cam1"])}],
        "setup": {"url": "/setup", "size": len(files["/setup"])},
        **more,
    }


def analysed_by(monkeypatch, write=None, seen=None):
    """The app's plan replaced by one step that writes the results (or does `write`)."""

    def plan(self, match, redo=frozenset(), minimap=False, video_lang=None):
        def step(job):
            config = self.config(match)
            if seen is not None:
                seen.update(video=config.cameras[0].file, minimap=minimap, lang=job.lang, video_lang=video_lang)
            if write:
                return write(self, match, job)
            run = self.run_dir(config)
            (run / "cam1").mkdir(parents=True, exist_ok=True)
            (run / "cam1" / "tracks.csv").write_text("frame,time,track_id\n", encoding="utf-8")
            (run / "match.json").write_text(json.dumps(MATCH), encoding="utf-8")
            (run / "events.json").write_text("{}", encoding="utf-8")
            if minimap:
                (run / "cam1" / "minimap.mp4").write_bytes(b"top view")

        return [Step("Detect (cam1)", step, "detect", "cam1")]

    monkeypatch.setattr(App, "plan", plan)


def test_a_match_prepared_elsewhere_is_analysed_and_comes_back_whole(tmp_path, monkeypatch):
    files, fetched, seen = served(tmp_path), [], {}
    analysed_by(monkeypatch, seen=seen)
    reports = []
    sent, match = worker.analyse(
        job(files, settings={"lang": "fr", "minimap": True, "video_lang": "en"}),
        tmp_path / "job",
        fetcher(files, fetched),
        lambda stage, value: reports.append((stage, value)),
    )
    assert fetched == ["/setup", "/cam1"]
    # the camera of the match file points at the video downloaded for it, named after the camera
    assert seen["video"].resolve() == (tmp_path / "job" / "football" / "videos" / "cam1.avi").resolve()
    assert seen["minimap"] is True and seen["lang"] == "fr"
    assert seen["video_lang"] == "en"  # a French member, a video for English speakers
    assert ("download", 1.0) in reports
    assert [(name, kind) for name, _, kind in sent] == [
        ("analysis.zip", "application/zip"),
        ("match.json", "application/json"),
        ("events.json", "application/json"),
        ("minimap-cam1.mp4", "video/mp4"),
    ]
    assert match == MATCH
    # the analysis bundle: the match, its calibration and everything the analysis wrote, never a video
    bundle = sent[0][1]
    assert exchange.read(bundle, "football")["kind"] == "analysis"
    names = zipfile.ZipFile(bundle).namelist()
    assert {"match/match.yaml", "match/calib/cam1.json", "run/match.json", "run/cam1/tracks.csv"} <= set(names)
    assert not [n for n in names if n.endswith((".avi", ".mp4"))]
    # it is a match the server can import and keep working on
    there = App(tmp_path / "server")
    assert bundles.import_match(there, bundle)["id"] == "m1" and there.match_info("m1")["results"]


@pytest.mark.parametrize("roomy", [True, False])  # beside the analysis, or before it on a small card
def test_a_light_copy_of_each_video_comes_with_the_results_when_asked(tmp_path, monkeypatch, roomy):
    from nitomatch.sports.football import watch

    files = served(tmp_path)
    analysed_by(monkeypatch)
    monkeypatch.setattr(worker, "_roomy_card", lambda: roomy)

    def make(src, dst):
        assert src.name == "cam1.avi"
        dst.write_bytes(b"light")
        return dst

    def names(settings):
        sent, _ = worker.analyse(
            job(files, settings=settings), tmp_path / f"job{len(calls)}", fetcher(files), lambda *_: None
        )
        calls.append(settings)
        return [name for name, _, _ in sent]

    calls = []
    monkeypatch.setattr(watch, "make", make)
    results = ["analysis.zip", "match.json", "events.json"]
    assert names({"watch": True}) == [*results, "watch-cam1.mp4"]
    assert names({}) == results  # a server that does not ask gets what it knows
    monkeypatch.setattr(watch, "make", lambda src, dst: None)
    assert names({"watch": True}) == results  # light already

    def broken(src, dst):
        raise RuntimeError("no way to make it")

    monkeypatch.setattr(watch, "make", broken)
    assert names({"watch": True}) == results  # the analysis is not lost for it


def test_a_failed_analysis_stops_the_light_copy(tmp_path, monkeypatch):
    from nitobad.cancel import checkpoint
    from nitomatch.sports.football import watch

    stopped = threading.Event()

    def make(src, dst):
        try:
            while True:
                checkpoint()
                time.sleep(0.01)
        except Cancelled:
            stopped.set()
            raise

    def fail(app, match, _job):
        raise ValueError("the calibration is gone")

    monkeypatch.setattr(watch, "make", make)
    monkeypatch.setattr(worker, "_roomy_card", lambda: True)
    analysed_by(monkeypatch, write=fail)
    files = served(tmp_path)
    with pytest.raises(RuntimeError):
        worker.analyse(job(files, settings={"watch": True}), tmp_path / "job", fetcher(files), lambda *_: None)
    assert stopped.is_set()


def test_what_the_server_sent_wrong_is_said_and_not_tried_again(tmp_path, monkeypatch):
    analysed_by(monkeypatch)
    files = served(tmp_path)
    for broken, reason in (
        ({"setup": None}, "bundle of its match"),
        ({"videos": [{"camera": "cam2", "url": "/cam1"}]}, "no video was sent for cam1"),
        ({"videos": [{"camera": "../x", "url": "/cam1"}]}, "no camera"),
    ):
        with pytest.raises(worker.JobError, match=reason):
            worker.analyse(job(files, **broken), tmp_path / f"job-{reason[:5]}", fetcher(files), lambda *a: None)
    files["/setup"] = b"not a bundle"
    with pytest.raises(worker.JobError, match="cannot be used"):
        worker.analyse(job(files), tmp_path / "job-bad", fetcher(files), lambda *a: None)


def test_a_camera_not_calibrated_is_refused_before_any_analysis(tmp_path, monkeypatch):
    files = served(tmp_path, calibrated=False)
    analysed_by(monkeypatch, write=lambda *a: pytest.fail("analysed without a calibration"))
    with pytest.raises(worker.JobError, match="not calibrated: cam1"):
        worker.analyse(job(files), tmp_path / "job", fetcher(files), lambda *a: None)


def test_a_failed_step_says_why_with_the_end_of_its_log(tmp_path, monkeypatch):
    def fail(app, match, job):
        job.say("CUDA error: out of memory")
        raise RuntimeError("Detect (cam1): failed (see the log)")

    analysed_by(monkeypatch, write=fail)
    files = served(tmp_path)
    with pytest.raises(RuntimeError) as error:
        worker.analyse(job(files), tmp_path / "job", fetcher(files), lambda *a: None)
    # the worker tells the server it may try again, on another machine: the card was the problem
    assert "failed" in str(error.value) and "out of memory" in str(error.value)


def test_a_job_taken_back_stops_the_analysis(tmp_path, monkeypatch):
    token, stopped = CancelToken(), threading.Event()

    def long(app, match, job):
        threading.Timer(0.05, token.cancel).start()  # the server took the job back meanwhile
        deadline = time.time() + 5
        while not job.cancelled and time.time() < deadline:
            time.sleep(0.01)
        stopped.set()
        raise RuntimeError("stopped")

    analysed_by(monkeypatch, write=long)
    files = served(tmp_path)
    with cancellable(token), pytest.raises(Cancelled):
        worker.analyse(job(files), tmp_path / "job", fetcher(files), lambda *a: None)
    assert stopped.is_set()


def test_the_summary_holds_the_score_and_each_players_running():
    summary = worker.summary(MATCH)
    assert summary["score_end"] == [2, 1] and summary["passes_total"] == 55 and summary["shots_total"] == 10
    assert summary["teams"][0] == {"id": "A", "name": "Blancs", "goals": 2, "passes": 31, "shots": 6}
    assert summary["players"] == [
        {"name": "Max", "team": "A", "number": 7, "distance_m": 1234.6, "max_speed_kmh": 24.4},
        {"name": "B2", "team": "B", "number": None, "distance_m": 0, "max_speed_kmh": 0},
    ]
    assert worker.summary({}) == {
        "teams": [],
        "score_end": None,
        "passes_total": None,
        "shots_total": None,
        "players": [],
    }


def test_the_progress_sent_is_the_whole_analysis():
    """Each camera goes through the same steps: "detect" comes back for the second one, the gauge does not."""
    steps = [
        Step("Detect (cam1)", None, "detect", "cam1", state="done"),
        Step("Identities (cam1)", None, "identify", "cam1", state="running", progress=0.5),
        Step("Detect (cam2)", None, "detect", "cam2"),
        Step("Statistics", None, "stats"),
    ]
    assert worker.overall(steps) == pytest.approx((25 + 5) / (25 + 10 + 25 + 1))
    assert worker.overall([]) == 0.0


def test_a_motion_job_measures_the_movement_of_a_camera_that_follows_play(tmp_path):
    """The video fetched, its movement measured frame by frame, drift.json sent back as the app writes it: the
    app that prepares the match takes it as its own (App.take_motion)."""
    from test_following import panning_video

    from nitomatch.sports.football.drift import Drift

    panning_video(tmp_path / "pan.avi")
    files = {"/cam1": (tmp_path / "pan.avi").read_bytes()}
    reports = []
    (tmp_path / "job").mkdir()
    sent, found = worker.measure(
        {"camera": "cam1", "video": {"url": "/cam1", "name": "source.avi", "size": len(files["/cam1"])}},
        tmp_path / "job",
        fetcher(files),
        lambda stage, progress: reports.append((stage, progress)),
    )
    ((name, path, kind),) = sent
    assert name == "drift.json" and kind == "application/json"
    movement = Drift.load(path)
    assert (
        movement.follows
        and len(movement.times) == 24
        and found == {"camera": "cam1", "frames": 24, "keyframes": movement.keyframes}
    )
    assert reports[0] == ("download", 0.0) and ("drift", 0.0) in reports


def test_a_motion_job_the_server_sent_wrong_is_not_tried_again(tmp_path):
    for wrong in ({"camera": "../x", "video": {"url": "/cam1"}}, {"camera": "cam1"}):
        with pytest.raises(worker.JobError):
            worker.measure(wrong, tmp_path, fetcher({}), lambda *a: None)


def test_a_motion_job_taken_back_stops_measuring(tmp_path):
    from test_following import panning_video

    panning_video(tmp_path / "pan.avi", frames=300)
    files = {"/cam1": (tmp_path / "pan.avi").read_bytes()}
    token = CancelToken()
    token.cancel()
    with pytest.raises(Cancelled), cancellable(token):
        worker.measure(
            {"camera": "cam1", "video": {"url": "/cam1", "name": "a.avi"}}, tmp_path, fetcher(files), lambda *a: None
        )
