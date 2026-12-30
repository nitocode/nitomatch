"""The worker (nitobad/worker.py) against a small server that speaks its protocol. The
pipeline is replaced by a function that writes result files: no model, no graphics card."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nitobad import worker
from nitobad.cancel import checkpoint

TOKEN = "secret"
VIDEO = b"not really a video" * 50


class Fake:
    """What the server was told, and how it answers."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []  # every POST under api/worker/, in order
        self.files: dict[str, tuple[str, bytes]] = {}  # what was sent to the links it gave
        self.job: dict | None = None  # handed out at the next claim
        self.gone = False  # the job is not the worker's any more
        self.url = ""

    def named(self, end: str) -> list[dict]:
        return [body for path, body in self.calls if path.endswith(end)]

    def handler(fake):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def answer(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", str(len(VIDEO)))
                self.end_headers()
                self.wfile.write(VIDEO)

            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                fake.files[self.path.rsplit("/", 1)[-1]] = (self.headers["Content-Type"], body)
                self.answer(200, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                path = self.path.removeprefix("/api/worker/")
                fake.calls.append((path, body))
                if self.headers.get("Authorization") != f"Bearer {TOKEN}":
                    self.answer(401, {"code": "not_authenticated"})
                elif path == "claim/":
                    job, fake.job = fake.job, None
                    self.answer(200, {"job": job})
                elif fake.gone:
                    self.answer(409, {"code": "job_gone"})
                elif path.endswith("/outputs/"):
                    # a link relative to the server, as its own storage gives them
                    self.answer(
                        200,
                        {
                            "url": f"/storage/{body['name']}",
                            "method": "PUT",
                            "headers": {"Content-Type": body["content_type"]},
                        },
                    )
                else:
                    self.answer(200, {"ok": True})

        return Handler


@pytest.fixture
def fake(monkeypatch):
    # reports every 20 ms instead of every few seconds
    monkeypatch.setattr(worker, "REPORT_MIN_S", 0.02)
    monkeypatch.setattr(worker, "log", lambda _text: None)
    fake = Fake()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    fake.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield fake
    httpd.shutdown()
    httpd.server_close()


def job(**video):
    return {
        "id": "0a1b2c3d-job",
        "sport": "badminton",
        "attempt": 1,
        "silence_seconds": 0.2,
        "settings": {"corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "mode": "singles"},
        "video": {"url": "/storage/source.mp4", "name": "source.mp4", "size": len(VIDEO), "duration_s": 12, **video},
    }


STATS = {
    "players": [{"name": "Ana", "distance_m": 412.345, "max_speed_kmh": 21.26, "heatmap": [[0] * 50] * 50}],
    "events": {"rally_count": 7, "shots_total": 61, "score_start": [0, 0], "score_end": [4, 3], "rallies": [{}] * 7},
}


def analysis(seen: dict):
    """Stands for the pipeline: notes what it was given, reports, leaves two of the files."""

    def run(video, out, settings, progress):
        seen.update(video=video.read_bytes(), name=video.name, settings=settings)
        out.mkdir()
        (out / "output.mp4").write_bytes(b"the video with its display")
        (out / "stats.json").write_text(json.dumps(STATS))
        progress("detect", 0.5)
        return STATS

    return run


def server(fake):
    return worker.Server(fake.url, TOKEN, timeout=5)


def test_the_token_only_travels_to_a_real_address_and_never_in_clear():
    assert worker.Server("http://localhost:8010", "t").base == "http://localhost:8010/"
    assert worker.Server("https://app.example.org/", "t").base == "https://app.example.org/"
    refused = (("http://app.example.org", "https"), ("app.example.org", "not a server address"), ("", "not a server"))
    for address, reason in refused:
        with pytest.raises(worker.Stop, match=reason):
            worker.Server(address, "t")
    with pytest.raises(worker.Stop, match="NITOMATCH_WORKER_TOKEN"):
        worker.Server("https://app.example.org", "")


def test_a_job_goes_from_its_video_to_its_results(fake, tmp_path):
    seen = {}
    assert worker.work(server(fake), job(), tmp_path, "Test GPU", analysis(seen)) == "done"
    assert seen == {"video": VIDEO, "name": "source.mp4", "settings": job()["settings"]}
    # only what the run left is sent, each file with its type
    assert fake.files == {
        "output.mp4": ("video/mp4", b"the video with its display"),
        "stats.json": ("application/json", json.dumps(STATS).encode()),
    }
    # the server heard from the worker before the video was even downloaded
    assert fake.calls[0] == ("jobs/0a1b2c3d-job/progress/", {"stage": "", "progress": 0.0})
    done = fake.calls[-1]
    assert done[0] == "jobs/0a1b2c3d-job/done/"
    assert done[1]["outputs"] == [
        {"name": "output.mp4", "content_type": "video/mp4"},
        {"name": "stats.json", "content_type": "application/json"},
    ]
    summary = done[1]["summary"]
    assert summary["players"] == [{"name": "Ana", "distance_m": 412.3, "max_speed_kmh": 21.3}]
    assert (summary["rally_count"], summary["shots_total"], summary["score_end"]) == (7, 61, [4, 3])
    assert summary["device"] == "Test GPU" and summary["processing_s"] >= 0
    assert not fake.named("/failed/")
    # nothing of the member's video stays on the worker
    assert list(tmp_path.iterdir()) == []


def test_progress_is_reported_while_the_pipeline_works(fake, tmp_path):
    def slow(video, out, settings, progress):
        progress("shuttle", 0.25)
        deadline = time.time() + 5
        while {"stage": "shuttle", "progress": 0.25} not in fake.named("/progress/") and time.time() < deadline:
            time.sleep(0.01)
        return analysis({})(video, out, settings, progress)

    assert worker.work(server(fake), job(), tmp_path, run=slow) == "done"
    assert {"stage": "shuttle", "progress": 0.25} in fake.named("/progress/")


def test_a_job_the_server_took_back_is_dropped_without_a_word(fake, tmp_path):
    def run(video, out, settings, progress):
        fake.gone = True  # given to another worker, or deleted by the member
        deadline = time.time() + 5
        while time.time() < deadline:
            checkpoint()  # what every long loop of the pipeline does
            time.sleep(0.01)
        pytest.fail("the run was not cancelled")

    assert worker.work(server(fake), job(), tmp_path, run=run) == "dropped"
    assert not fake.named("/done/") and not fake.named("/failed/") and not fake.files
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "error, retry",
    [
        (ValueError("corners do not make a court"), False),  # the same video would fail again
        (RuntimeError("CUDA out of memory"), True),  # this machine was the problem
        (MemoryError(), True),
        (OSError("No space left on device"), True),
    ],
)
def test_a_failure_says_whether_another_attempt_is_worth_it(fake, tmp_path, error, retry):
    def run(video, out, settings, progress):
        raise error

    assert worker.work(server(fake), job(), tmp_path, run=run) == "failed"
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is retry and type(error).__name__ in failed["error"]
    assert not fake.named("/done/") and list(tmp_path.iterdir()) == []


def test_what_a_failed_analysis_kept_is_sent_before_the_failure(fake, tmp_path):
    """A football camera whose marks were not found: its measured movement goes back to the server, then the
    failure, which is not worth another attempt (the same video would stop the same way)."""
    movement = tmp_path / "kept.json"
    movement.write_text('{"follows": true}', encoding="utf-8")

    def run(video, out, settings, progress):
        error = RuntimeError("the marks of cam1 were not found on the video")
        error.kept = [("drift-cam1.json", movement, "application/json")]
        raise error

    assert worker.work(server(fake), job(), tmp_path, run=run) == "failed"
    assert fake.files["drift-cam1.json"] == ("application/json", b'{"follows": true}')
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is False and "marks of cam1" in failed["error"]
    assert [p for p, _ in fake.calls if p.endswith(("/outputs/", "/failed/"))][-1].endswith("/failed/")


def test_a_video_that_arrives_incomplete_is_not_analysed(fake, tmp_path):
    def run(*args):
        pytest.fail("an incomplete video must not be analysed")

    assert worker.work(server(fake), job(size=len(VIDEO) + 1), tmp_path, run=run) == "failed"
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is True and "announced" in failed["error"]


def test_a_worker_stopped_by_its_owner_gives_the_job_back(fake, tmp_path):
    def run(*args):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        worker.work(server(fake), job(), tmp_path, run=run)
    assert fake.named("/failed/") == [{"error": "the worker was stopped", "retry": True}]
    assert list(tmp_path.iterdir()) == []


def test_the_name_of_the_video_cannot_lead_out_of_its_folder(fake, tmp_path):
    seen = {}
    (tmp_path / "work").mkdir()
    for name in ("../../elsewhere.mp4", "..", ""):
        assert worker.work(server(fake), job(name=name), tmp_path / "work", run=analysis(seen)) == "done"
        assert seen["name"] in ("elsewhere.mp4", "video.mp4")
    assert [p.name for p in tmp_path.iterdir()] == ["work"]


def test_summary_of_a_run_without_events():
    summary = worker.summary({"players": [], "events": None}, 12.34, "CPU")
    assert summary == {
        "players": [],
        "rally_count": None,
        "shots_total": None,
        "score_start": None,
        "score_end": None,
        "processing_s": 12.3,
        "device": "CPU",
    }


def football_job():
    return {
        **job(),
        "sport": "football",
        "settings": {"lang": "fr"},
        "videos": [
            {"camera": "cam1", "url": "/storage/source.mp4", "name": "source.mp4", "size": len(VIDEO)},
            {"camera": "cam2", "url": "/storage/cam2.mp4", "name": "cam2.mp4", "size": len(VIDEO)},
        ],
        "setup": {"url": "/storage/setup.zip", "size": len(VIDEO)},
    }


MATCH = {
    "teams": [
        {"id": "A", "name": "Blancs", "goals": 2, "passes": 31, "shots": 6},
        {"id": "B", "name": "Autres", "goals": 1, "passes": 24, "shots": 4},
    ],
    "players": [
        {"id": "A1", "name": "Max", "team": "A", "number": 7, "stats": {"distance_m": 1234.56, "top_speed_kmh": 24.44}}
    ],
}


def test_a_football_job_sends_back_what_the_football_engine_made(fake, tmp_path):
    def run(job, folder, fetch, progress):
        # the football engine fetches what it needs (sports/football/worker.py): here, the bundle
        fetch(job["setup"]["url"], folder / "setup.zip", job["setup"]["size"])
        progress("detect", 0.5)
        (folder / "analysis.zip").write_bytes(b"the whole analysis")
        (folder / "match.json").write_text(json.dumps(MATCH))
        return [
            ("analysis.zip", folder / "analysis.zip", "application/zip"),
            ("match.json", folder / "match.json", "application/json"),
        ], MATCH

    assert worker.work(server(fake), football_job(), tmp_path, "Test GPU", run) == "done"
    assert fake.files == {
        "analysis.zip": ("application/zip", b"the whole analysis"),
        "match.json": ("application/json", json.dumps(MATCH).encode()),
    }
    (done,) = fake.named("/done/")
    assert done["outputs"] == [
        {"name": "analysis.zip", "content_type": "application/zip"},
        {"name": "match.json", "content_type": "application/json"},
    ]
    summary = done["summary"]
    assert summary["score_end"] == [2, 1] and summary["shots_total"] == 10 and summary["device"] == "Test GPU"
    assert summary["players"] == [
        {"name": "Max", "team": "A", "number": 7, "distance_m": 1234.6, "max_speed_kmh": 24.4}
    ]
    assert list(tmp_path.iterdir()) == []


def test_a_light_copy_that_does_not_get_through_is_left_out(fake, tmp_path, monkeypatch):
    def run(job, folder, fetch, progress):
        for name in ("match.json", "watch-cam1.mp4", "watch-cam2.mp4"):
            (folder / name).write_bytes(b"{}")
        return [
            ("match.json", folder / "match.json", "application/json"),
            ("watch-cam1.mp4", folder / "watch-cam1.mp4", "video/mp4"),
            ("watch-cam2.mp4", folder / "watch-cam2.mp4", "video/mp4"),
        ], MATCH

    upload = worker.Server.upload

    def cut(self, job_id, name, path, content_type):
        if name in broken:
            raise OSError("the connection was cut")
        upload(self, job_id, name, path, content_type)

    monkeypatch.setattr(worker.Server, "upload", cut)
    broken = {"watch-cam1.mp4"}
    assert worker.work(server(fake), football_job(), tmp_path, run=run) == "done"
    assert [o["name"] for o in fake.named("/done/")[0]["outputs"]] == ["match.json", "watch-cam2.mp4"]
    # a result itself is not spared: the job goes back to the server
    broken = {"match.json"}
    assert worker.work(server(fake), football_job(), tmp_path, run=run) == "failed"
    assert fake.named("/failed/")[0]["retry"] is True


def test_a_football_job_the_server_sent_wrong_is_not_tried_again(fake, tmp_path):
    from nitomatch.sports.football.worker import JobError

    def run(*args):
        raise JobError("not calibrated: cam2")

    assert worker.work(server(fake), football_job(), tmp_path, run=run) == "failed"
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is False and "not calibrated: cam2" in failed["error"]


KEEPER = {
    "players": [
        {
            "id": "goalkeeper",
            "name": "Sam",
            "stats": {
                "seconds": 646.4,
                "actions": 42,
                "shots": 34,
                "saves": 14,
                "goals": 1,
                "unknown": 19,
                "save_rate": 0.933,
                "dives": {"count": 11},
                "distribution": {"count": 8},
            },
        }
    ]
}


def test_a_goalkeeper_job_sends_back_the_session_and_its_results(fake, tmp_path):
    def run(job, folder, fetch, progress):
        # the goalkeeper engine fetches its video (sports/football/goalkeeper/worker.py)
        fetch(job["video"]["url"], folder / "video.mp4", job["video"]["size"])
        progress("detect", 0.5)
        (folder / "analysis.zip").write_bytes(b"the whole session")
        (folder / "match.json").write_text(json.dumps(KEEPER))
        return [
            ("analysis.zip", folder / "analysis.zip", "application/zip"),
            ("match.json", folder / "match.json", "application/json"),
        ], KEEPER

    asked = {**job(), "sport": "goalkeeper", "settings": {"goal": {"format": "futsal"}, "lang": "fr"}}
    assert worker.work(server(fake), asked, tmp_path, "Test GPU", run) == "done"
    assert set(fake.files) == {"analysis.zip", "match.json"}
    (done,) = fake.named("/done/")
    assert done["summary"] == {
        "goalkeeper": "Sam",
        "actions": 42,
        "shots": 34,
        "saves": 14,
        "goals": 1,
        "unknown": 19,
        "save_rate": 0.933,
        "seconds": 646.4,
        "dives": 11,
        "distributions": 8,
        "processing_s": done["summary"]["processing_s"],
        "device": "Test GPU",
    }
    assert list(tmp_path.iterdir()) == []


def test_a_goalkeeper_job_the_server_sent_wrong_is_not_tried_again(fake, tmp_path):
    from nitomatch.sports.football.goalkeeper.worker import JobError

    def run(*args):
        raise JobError("a goalkeeper job comes with its video (video.url)")

    asked = {**job(), "sport": "goalkeeper", "settings": {}}
    assert worker.work(server(fake), asked, tmp_path, run=run) == "failed"
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is False and "video.url" in failed["error"]


VOLLEY = {
    "match": {"score": {"points": {"A": 25, "B": 21}, "sets": [{"A": 25, "B": 21}], "sets_won": {"A": 1, "B": 0}}},
    "teams": [{"id": "A", "name": "Home"}, {"id": "B", "name": "Away"}],
    "events": [
        {"type": "rally", "id": 1, "duration_s": 6.5, "winner": "A"},
        {"type": "touch", "rally": 1, "kind": "serve"},
        {"type": "rally", "id": 2, "duration_s": 18.2, "winner": "B"},
        {"type": "rally", "id": 3, "duration_s": 40.0, "winner": "B", "ignored": True},
    ],
    "highlights": [{"id": "rally-2"}],
}


def test_a_volleyball_job_sends_back_the_match_and_its_results(fake, tmp_path):
    def run(job, folder, fetch, progress):
        # the volleyball engine fetches its video (sports/volleyball/worker.py)
        fetch(job["video"]["url"], folder / "video.mp4", job["video"]["size"])
        progress("detect", 0.5)
        (folder / "analysis.zip").write_bytes(b"the whole match")
        (folder / "match.json").write_text(json.dumps(VOLLEY))
        return [
            ("analysis.zip", folder / "analysis.zip", "application/zip"),
            ("match.json", folder / "match.json", "application/json"),
        ], VOLLEY

    asked = {**job(), "sport": "volleyball", "settings": {"court": {"kind": "indoor", "net": "women"}, "lang": "fr"}}
    assert worker.work(server(fake), asked, tmp_path, "Test GPU", run) == "done"
    assert set(fake.files) == {"analysis.zip", "match.json"}
    (done,) = fake.named("/done/")
    assert done["summary"] == {
        "marked": True,
        "teams": {"A": "Home", "B": "Away"},
        "points": {"A": 25, "B": 21},
        "sets": [{"A": 25, "B": 21}],
        "rallies": 2,
        "longest_rally_s": 18.2,
        "highlights": 1,
        "processing_s": done["summary"]["processing_s"],
        "device": "Test GPU",
    }
    assert list(tmp_path.iterdir()) == []


def test_a_volleyball_job_whose_court_is_not_marked_sends_what_was_read(fake, tmp_path):
    waiting = {"format": "nitomatch.match", "sport": "volleyball", "match": {"name": "Cup", "views": [{"id": 0}]}}

    def run(job, folder, fetch, progress):
        (folder / "analysis.zip").write_bytes(b"the video read, the court to mark")
        return [("analysis.zip", folder / "analysis.zip", "application/zip")], waiting

    asked = {**job(), "sport": "volleyball", "settings": {}}
    assert worker.work(server(fake), asked, tmp_path, "Test GPU", run) == "done"
    assert set(fake.files) == {"analysis.zip"}
    (done,) = fake.named("/done/")
    assert done["summary"]["marked"] is False and done["summary"]["rallies"] == 0


def main(fake, monkeypatch, tmp_path, *argv, token=TOKEN):
    monkeypatch.setattr(worker, "ready", lambda sports: "Test GPU")
    monkeypatch.setenv("NITOMATCH_WORKER_TOKEN", token)
    monkeypatch.delenv("NITOMATCH_WORKER_SPORTS", raising=False)
    return worker.main(["--server", fake.url, "--workdir", str(tmp_path / "work"), "--once", *argv])


def test_once_without_work_asks_and_stops(fake, monkeypatch, tmp_path):
    assert main(fake, monkeypatch, tmp_path) == 0
    assert fake.calls == [
        (
            "claim/",
            {
                "sports": ["badminton", "football", "goalkeeper", "padel", "table_tennis", "tennis", "volleyball"],
                "kinds": ["analysis", "motion"],
                "version": "nitomatch worker, Test GPU",
            },
        )
    ]


def test_a_worker_takes_only_the_sports_it_is_told(fake, monkeypatch, tmp_path, capsys):
    assert main(fake, monkeypatch, tmp_path, "--sports", "football") == 0
    assert fake.calls[-1][1]["sports"] == ["football"] and fake.calls[-1][1]["kinds"] == ["analysis", "motion"]
    # the movement of a camera that follows play is football's: a worker without it says so
    assert main(fake, monkeypatch, tmp_path, "--sports", "badminton") == 0
    assert fake.calls[-1][1]["kinds"] == ["analysis"]
    assert main(fake, monkeypatch, tmp_path, "--sports", "padel") == 0
    assert fake.calls[-1][1]["sports"] == ["padel"]
    assert main(fake, monkeypatch, tmp_path, "--sports", "squash") == 2
    assert "squash" in capsys.readouterr().err


def test_once_with_work_does_it(fake, monkeypatch, tmp_path):
    fake.job = job()
    monkeypatch.setattr(worker, "analyse", analysis({}))
    assert main(fake, monkeypatch, tmp_path) == 0
    assert len(fake.named("/done/")) == 1 and set(fake.files) == {"output.mp4", "stats.json"}


def test_a_refused_token_or_a_machine_that_cannot_analyse_stops_at_once(fake, monkeypatch, tmp_path, capsys):
    assert main(fake, monkeypatch, tmp_path, token="another") == 2
    assert "refuses this token" in capsys.readouterr().err

    def not_ready(sports):
        raise worker.Stop("shuttle weights not found")

    monkeypatch.setattr(worker, "ready", not_ready)
    assert worker.main(["--server", fake.url, "--token", TOKEN, "--once"]) == 2
    assert "shuttle weights" in capsys.readouterr().err


def motion_job():
    return {
        "id": "0a1b2c3d-motion",
        "sport": "football",
        "kind": "motion",
        "camera": "cam1",
        "attempt": 1,
        "silence_seconds": 0.2,
        "video": {"url": "/storage/source.mp4", "name": "source.mp4", "size": len(VIDEO), "duration_s": 12},
    }


def test_a_motion_job_sends_back_the_movement_of_the_camera(fake, tmp_path):
    """Not an analysis: the movement of one camera that follows play, measured before its marks are clicked."""

    def run(job, folder, fetch, progress):
        fetch(job["video"]["url"], folder / "cam1.mp4", job["video"]["size"])
        progress("drift", 0.5)
        (folder / "drift.json").write_text('{"rows": []}')
        return [("drift.json", folder / "drift.json", "application/json")], {"camera": "cam1", "frames": 300}

    assert worker.work(server(fake), motion_job(), tmp_path, "Test GPU", run) == "done"
    assert fake.files == {"drift.json": ("application/json", b'{"rows": []}')}
    (done,) = fake.named("/done/")
    assert done["outputs"] == [{"name": "drift.json", "content_type": "application/json"}]
    assert done["summary"]["frames"] == 300 and done["summary"]["device"] == "Test GPU"
    assert list(tmp_path.iterdir()) == []


def test_a_kind_of_job_this_worker_cannot_do_goes_back_to_the_server(fake, tmp_path):
    job = {**motion_job(), "sport": "badminton"}
    assert worker.work(server(fake), job, tmp_path, "Test GPU") == "failed"
    (failed,) = fake.named("/failed/")
    assert failed["retry"] is True and "no motion job for badminton" in failed["error"]
