"""The public match file of a badminton analysis, and the bundles that carry an analysis between computers:
synthetic statistics, the job store with a stand-in for the pipeline."""

import io
import json
import zipfile
from pathlib import Path

import pytest

from nitobad import exchange, steady
from nitobad.export import STAT_KEYS, match_document
from nitobad.jobs import JobStore
from nitomatch.exchange import BundleError

SCHEMA = Path(__file__).parents[2] / "schema" / "badminton.match.schema.json"


def stats(shuttle: bool = True) -> dict:
    """A doubles analysis as stats.json has it, cut down to two players and one rally."""
    players = [
        {
            "pid": 0,
            "name": "Alex",
            "team": "Reds",
            "side": 0,
            "distance_m": 300.0,
            "avg_speed_kmh": 3.5,
            "max_speed_kmh": 15.2,
            "time_moving_pct": 70.0,
            "sprints": 12,
            "energy_min": 50.0,
            "energy_end": 90.0,
            "detection_rate_pct": 95.0,
            "zones": {"front": 10.0, "mid": 60.0, "back": 30.0},
            "heatmap": {"x0": -1.0, "y0": -2.0, "cell": 0.5, "nx": 2, "ny": 2, "values": [[1.0, 0.0], [1.0, 2.0]]},
            "track": [[0.0, 3.0, 2.0, 0.5]],
        },
        {
            "pid": 1,
            "name": "",
            "team": "Blues",
            "side": 1,
            "distance_m": 280.0,
            "avg_speed_kmh": 3.1,
            "max_speed_kmh": 14.0,
            "time_moving_pct": 65.0,
            "sprints": 9,
            "energy_min": 55.0,
            "energy_end": 92.0,
            "detection_rate_pct": 93.0,
            "zones": {"front": 20.0, "mid": 50.0, "back": 30.0},
            "heatmap": {"x0": -1.0, "y0": -2.0, "cell": 0.5, "nx": 1, "ny": 1, "values": [[0.0]]},
            "track": [],
        },
    ]
    out = {
        "version": 1,
        "fps": 30.0,
        "n_frames": 900,
        "duration_s": 30.0,
        "width": 1920,
        "height": 1080,
        "mode": "singles",
        "players": players,
        "team_names": ["Reds", "Blues"],
        "teams": [
            {"side": 0, "name": "Reds", "players": [0], "distance_m": 300.0, "formations_pct": {}},
            {"side": 1, "name": "Blues", "players": [1], "distance_m": 280.0, "formations_pct": {}},
        ],
        "events": None,
    }
    if shuttle:
        hit = {
            "frame": 60,
            "pid": 1,
            "side": 1,
            "shot": "smash",
            "detail": "smash",
            "speed_kmh": 212.4,
            "contact": "forehand",
            "direction": "straight",
            "serve": False,
            "inferred": False,
            "contact_z": 2.61,
            "apex_m": -1.0,
            "net_clear_m": None,
            "t": 2.0,
        }
        serve = {
            **hit,
            "frame": 30,
            "pid": 0,
            "side": 0,
            "shot": "serve",
            "detail": "serve_short",
            "speed_kmh": 0.0,
            "contact": "",
            "direction": "",
            "serve": True,
            "inferred": True,
            "contact_z": -1.0,
            "t": 1.0,
        }
        out["events"] = {
            "score_start": [0, 0],
            "score_end": [0, 1],
            "points": [0, 1],
            "rally_count": 1,
            "shots_total": 2,
            "shuttle_visible_pct": 48.0,
            "rallies": [
                {
                    "index": 0,
                    "key": "30",
                    "start_t": 1.0,
                    "end_t": 2.5,
                    "duration_s": 1.5,
                    "shots": 2,
                    "winner_side": 1,
                    "reason": "winner",
                    "confident": True,
                    "landing": [3.0, 2.2],
                    "landing_in": True,
                    "landing_source": "3d",
                    "score_after": [0, 1],
                    "hits": [serve, hit],
                }
            ],
            "players": {
                "0": {"shots": 1, "by_type": {"serve_short": 1}, "points_won": 0, "errors": 0},
                "1": {
                    "shots": 1,
                    "by_type": {"smash": 1},
                    "smash_max_kmh": 212.4,
                    "points_won": 1,
                    "errors": 0,
                    "smash_avg_kmh": 212.4,
                },
            },
        }
    return out


def test_the_match_file_of_an_analysis():
    doc = match_document(stats(), "final.mp4", 1_800_000_000.0, "9.9")
    assert (doc["format"], doc["version"], doc["sport"]) == ("nitomatch.match", "0.8", "badminton")
    assert doc["generator"] == {"name": "nitomatch", "version": "9.9"}
    assert doc["match"]["mode"] == "singles" and doc["match"]["court"] == {"length_m": 13.4, "width_m": 6.1}
    assert (
        doc["match"]["score"] == {"start": [0, 0], "end": [0, 1]} and doc["match"]["sources"][0]["file"] == "final.mp4"
    )
    assert [(t["id"], t["name"], t["points"], t["players"]) for t in doc["teams"]] == [
        ("A", "Reds", 0, ["A1"]),
        ("B", "Blues", 1, ["B1"]),
    ]
    a, b = doc["players"]
    assert (a["id"], a["name"], a["team"]) == ("A1", "Alex", "A") and (b["id"], b["name"], b["team"]) == (
        "B1",
        None,
        "B",
    )
    assert set(a["stats"]) == set(STAT_KEYS)
    assert a["stats"]["top_speed_kmh"] == 15.2 and a["stats"]["smash_max_kmh"] is None  # never smashed: not zero
    assert b["stats"]["smash_max_kmh"] == 212.4 and b["shots_by_type"] == {"smash": 1}
    # the heat map as shares of the time, summing to one; none for a player never seen
    assert a["heatmap"]["share"] == [[0.25, 0.0], [0.25, 0.5]] and a["heatmap"]["cell_m"] == 0.5
    assert b["heatmap"] is None
    rally, serve, smash = doc["events"]
    assert (rally["type"], rally["team"], rally["reason"], rally["x_m"], rally["landing_in"]) == (
        "rally",
        "B",
        "winner",
        3.0,
        True,
    )
    assert (serve["type"], serve["player"], serve["shot"], serve["speed_kmh"], serve["inferred"]) == (
        "shot",
        "A1",
        "serve_short",
        None,
        True,
    )  # a speed the engine does not know is null, not 0
    assert smash["speed_kmh"] == 212.4 and smash["contact_height_m"] == 2.61 and smash["apex_m"] is None


def test_without_the_shuttle_the_shot_numbers_are_not_computed():
    doc = match_document(stats(shuttle=False))
    assert doc["events"] == [] and doc["match"]["score"] is None and doc["match"]["date"] is None
    player = doc["players"][0]
    assert player["stats"]["distance_m"] == 300.0 and player["stats"]["shots"] is None
    assert player["shots_by_type"] is None and doc["teams"][0]["points"] is None


def test_the_schema_declares_every_field_written():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    doc = match_document(stats(), "final.mp4", 1_800_000_000.0)
    assert (
        schema["properties"]["sport"] == {"const": "badminton"} or schema["properties"]["sport"]["const"] == "badminton"
    )
    assert set(doc) <= set(schema["properties"])
    assert set(doc["match"]) <= set(schema["properties"]["match"]["properties"])
    assert set(doc["teams"][0]) <= set(schema["properties"]["teams"]["items"]["properties"])
    player = schema["properties"]["players"]["items"]["properties"]
    assert set(doc["players"][0]) <= set(player) and set(STAT_KEYS) == set(player["stats"]["properties"])
    declared = set(schema["properties"]["events"]["items"]["properties"])
    assert {key for event in doc["events"] for key in event} <= declared


# ---- bundles -------------------------------------------------------------------------------------------------

SETTINGS = {"corners": [[0, 0], [1, 0], [1, 1], [0, 1]], "mode": "singles", "player_names": ["Alex", ""]}


class Engine:
    """The pipeline's stand-in: it accepts settings that have corners, and never runs."""

    def validate(self, settings: dict) -> None:
        if "corners" not in settings:
            raise ValueError("corners missing")

    def run(self, *args) -> None:  # pragma: no cover - nothing is analysed here
        raise AssertionError("not analysed in these tests")


def a_job(store: JobStore, monkeypatch, width: int = 1920) -> str:
    """A job as dropping a video makes it, without a real video."""
    monkeypatch.setattr(
        "nitobad.jobs.probe",
        lambda path: {"width": width, "height": 1080, "fps": 30.0, "duration_s": 30.0, "n_frames": 900},
    )
    import numpy as np

    monkeypatch.setattr("nitobad.jobs.read_frame", lambda path, t: np.zeros((108, 192, 3), np.uint8))
    return store.create("final.mp4", io.BytesIO(b"not a real video"))["id"]


def analysed(store: JobStore, job_id: str) -> None:
    folder = store.dir(job_id)
    (folder / "stats.json").write_text(json.dumps(stats()), encoding="utf-8")
    (folder / "output.mp4").write_bytes(b"the HUD video")
    (folder / "scene.npz").write_bytes(b"scene")
    (folder / "detections.pkl").write_bytes(b"cache")
    store.update(job_id, settings=SETTINGS, status="done", stage="done", progress=1.0, has_output=True)


def test_a_preparation_goes_to_the_same_video_on_another_computer(tmp_path, monkeypatch):
    here, there = JobStore(tmp_path / "here" / "jobs", Engine()), JobStore(tmp_path / "there" / "jobs", Engine())
    mine, theirs = a_job(here, monkeypatch), a_job(there, monkeypatch)
    with pytest.raises(ValueError, match="nothing is set"):
        exchange.export_job(here, mine, "setup")
    here.update(mine, settings=SETTINGS)
    with pytest.raises(ValueError, match="no results yet"):
        exchange.export_job(here, mine, "results")
    bundle = exchange.export_job(here, mine, "setup")
    assert zipfile.ZipFile(bundle).namelist() == ["bundle.json", "job/settings.json"]
    job = exchange.import_into(there, theirs, bundle)
    assert job["status"] == "uploaded" and job["settings"] == SETTINGS  # the set-up pages open with them
    # another video (another picture size) is refused
    other = a_job(there, monkeypatch, width=1280)
    with pytest.raises(BundleError, match="another video"):
        exchange.import_into(there, other, bundle)


def test_results_come_with_the_hud_video_and_an_analysis_with_its_caches(tmp_path, monkeypatch):
    here, there = JobStore(tmp_path / "here" / "jobs", Engine()), JobStore(tmp_path / "there" / "jobs", Engine())
    mine, theirs = a_job(here, monkeypatch), a_job(there, monkeypatch)
    analysed(here, mine)
    results = exchange.export_job(here, mine, "results")
    names = set(zipfile.ZipFile(results).namelist())
    assert {
        "bundle.json",
        "job/settings.json",
        "match.json",
        "run/stats.json",
        "run/output.mp4",
        "run/scene.npz",
    } == names
    assert json.loads(zipfile.ZipFile(results).read("match.json"))["sport"] == "badminton"
    full = exchange.export_job(here, mine, "analysis")
    assert "run/detections.pkl" in zipfile.ZipFile(full).namelist()
    assert not any(n.endswith("input.mp4") for n in zipfile.ZipFile(full).namelist())  # never the match video
    # the video of a moving camera put back on one view is the match video too: only how it was found travels
    (here.dir(mine) / "steady.json").write_text('{"moves": true}', encoding="utf-8")
    (here.dir(mine) / "steady.mp4").write_bytes(b"the match, on one view")
    full = exchange.export_job(here, mine, "analysis")
    names = zipfile.ZipFile(full).namelist()
    assert "run/steady.json" in names and "run/steady.mp4" not in names
    folder = there.dir(theirs)
    (folder / "steady.mp4").write_bytes(b"of an earlier analysis there")
    job = exchange.import_into(there, theirs, full)
    assert steady.lost(folder)  # to be made again from the video there
    assert job["status"] == "done" and job["has_output"] and job["settings"] == SETTINGS
    assert (folder / "output.mp4").read_bytes() == b"the HUD video" and (folder / "detections.pkl").exists()
    assert not list(folder.glob("import*"))  # nothing left of the unpacking
    # a preparation imported over results keeps them: it is what the set-up pages open with
    here.update(mine, settings={**SETTINGS, "mode": "doubles"}, status="uploaded")
    again = exchange.import_into(there, theirs, exchange.export_job(here, mine, "setup"))
    assert (
        again["status"] == "done" and again["settings"] == SETTINGS and again["cancelled_settings"]["mode"] == "doubles"
    )


def test_a_bundle_of_another_sport_or_a_running_analysis_is_refused(tmp_path, monkeypatch):
    store = JobStore(tmp_path / "jobs", Engine())
    job = a_job(store, monkeypatch)
    football = tmp_path / "football.zip"
    with zipfile.ZipFile(football, "w") as archive:
        archive.writestr(
            "bundle.json",
            json.dumps({"format": "nitomatch.bundle", "version": 1, "sport": "football", "kind": "setup", "id": "m1"}),
        )
    with pytest.raises(BundleError, match="football"):
        exchange.import_into(store, job, football)
    store.update(job, settings=SETTINGS)
    bundle = exchange.export_job(store, job, "setup")
    store.update(job, status="processing")
    with pytest.raises(RuntimeError, match="being analysed"):
        exchange.import_into(store, job, bundle)


def test_a_worker_made_analysis_lent_by_a_server_gives_its_bundle_and_goes_into_a_local_job(tmp_path, monkeypatch):
    """The app run as a service: the server lends the files a worker made; the bundle (without the HUD video,
    which the server has) opens in the app on another computer as any other."""
    lent = tmp_path / "lent" / "k1"
    lent.mkdir(parents=True)
    (lent / "stats.json").write_text(json.dumps(stats()), encoding="utf-8")
    (lent / "scene.npz").write_bytes(b"scene")
    video = {"name": "final.mp4", "width": 1920, "height": 1080, "duration_s": 30.0, "fps": 30.0}
    bundle = exchange.write_bundle(lent, SETTINGS, "results", "k1", video, None, "1.0", tmp_path / "out.zip")
    assert set(zipfile.ZipFile(bundle).namelist()) == {
        "bundle.json",
        "job/settings.json",
        "match.json",
        "run/stats.json",
        "run/scene.npz",
    }
    there = JobStore(tmp_path / "there" / "jobs", Engine())
    job = exchange.import_into(there, a_job(there, monkeypatch), bundle)
    assert job["status"] == "done" and not job["has_output"] and job["settings"] == SETTINGS
    with pytest.raises(ValueError, match="no results yet"):
        exchange.write_bundle(tmp_path, SETTINGS, "results", "k1", video, None, "1.0", tmp_path / "x.zip")
