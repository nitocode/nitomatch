import json
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.export import STAT_KEYS, match_document
from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import Calibration
from nitomatch.sports.football.stats import DEFINITIONS, compute, compute_players, draw_heatmaps, in_goal, track_stats

SCHEMA = Path(__file__).parents[3] / "schema" / "football.match.schema.json"


def calibration() -> Calibration:
    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    return Calibration("cam1", 30, 20, CameraModel(1280, 720, 0.62, -0.3, 0.02, rotation, translation))


def write_tracks(path: Path, calib: Calibration, tracks: dict[int, tuple[np.ndarray, np.ndarray]]):
    """tracks.csv as `detect` writes it, from paths on the pitch (metres) filmed by `calib`."""
    rows = ["frame,time,track_id,kind,conf,x1,y1,x2,y2"]
    for tid, (times, metres) in tracks.items():
        feet = calib.to_image(metres)
        rows += [
            f"{i},{t:.2f},{tid},person,0.9,{u - 10:.2f},{v - 60:.2f},{u + 10:.2f},{v:.2f}"
            for i, (t, (u, v)) in enumerate(zip(times, feet))
        ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def run(speeds_kmh: list[tuple[float, float]], dt: float = 0.04, y: float = 10.0):
    """A player running along y for (seconds, km/h) pieces, starting at x = 2."""
    times, xs, t, x = [], [], 0.0, 2.0
    for seconds, kmh in speeds_kmh:
        for _ in range(int(round(seconds / dt))):
            times.append(t)
            xs.append(x)
            t, x = t + dt, x + kmh / 3.6 * dt
    return np.array(times), np.c_[xs, np.full(len(xs), y)]


def test_tracks_go_through_the_calibration(tmp_path):
    # one player walks 10 m along the halfway line, filmed by a fisheye camera in a corner
    calib = calibration()
    times = np.arange(0, 10, 0.04)
    write_tracks(
        tmp_path / "tracks.csv", calib, {3: (times, np.c_[np.full(len(times), 15.0), np.linspace(5, 15, len(times))])}
    )
    stats, counts = compute(tmp_path / "tracks.csv", calib)
    assert abs(stats[3]["distance_m"] - 10) < 0.3 and counts["kept"] == 1


def test_people_off_the_pitch_are_left_out(tmp_path):
    calib = calibration()
    times = np.arange(0, 20, 0.08)
    beside = np.c_[np.linspace(3, 20, len(times)), np.full(len(times), -4.0)]  # 4 m beyond the touchline
    on = np.c_[np.linspace(3, 20, len(times)), np.full(len(times), 6.0)]
    write_tracks(tmp_path / "tracks.csv", calib, {1: (times, beside), 2: (times, on)})
    stats, counts = compute(tmp_path / "tracks.csv", calib)
    assert list(stats) == [2] and counts == {"kept": 1, "off_pitch": 1, "short": 0}


def test_distance_of_a_straight_run():
    # 20 m along the pitch in 4 s, 25 fps
    times = np.arange(0, 4, 0.04)
    metres = np.c_[np.linspace(5, 25, len(times)), np.full(len(times), 10.0)]
    stats = track_stats(times, metres, 30, 20)
    assert abs(stats["distance_m"] - 20) < 0.6
    assert 15 < stats["top_speed_kmh"] < 21  # 5 m/s = 18 km/h


@pytest.mark.parametrize("dt", [0.04, 0.08, 0.02])  # 25 fps, 1 frame out of 2, 50 fps
def test_speeds_do_not_depend_on_the_frame_rate(dt):
    stats = track_stats(*run([(3, 8), (2, 24), (3, 8)], dt=dt), 30, 20)
    assert 22 < stats["top_speed_kmh"] <= 24.5
    assert stats["sprints"] == 1


def test_sprints_need_one_second_above_18_kmh():
    stats = track_stats(*run([(2, 8), (0.6, 24), (2, 8), (1.5, 22), (2, 8), (1.5, 21), (2, 8)]), 60, 20)  # 42 m run
    assert stats["sprints"] == 2  # the 0.6 s burst is not a sprint


def test_high_intensity_distance():
    stats = track_stats(*run([(2, 8), (3, 20), (2, 8)]), 34, 20)
    assert abs(stats["high_intensity_distance_m"] - 3 * 20 / 3.6) < 2.0


def test_impossible_jump_is_ignored():
    times = np.arange(0, 2, 0.04)
    metres = np.c_[np.full(len(times), 10.0), np.full(len(times), 10.0)]
    metres[25:, 0] = 25.0  # teleport of 15 m in one frame: a tracking swap, not a sprint
    stats = track_stats(times, metres, 30, 20)
    assert stats["distance_m"] < 1 and stats["sprints"] == 0


def test_goalkeeper_periods_stay_out_of_the_heatmap():
    rng = np.random.default_rng(0)
    times = np.arange(0, 60, 0.08)
    metres = np.c_[np.full(len(times), 1.5), np.full(len(times), 10.0)] + rng.normal(0, 0.3, (len(times), 2))
    half = len(times) // 2
    metres[half:] = np.c_[np.full(len(times) - half, 20.5), np.full(len(times) - half, 5.5)]  # then out in the field
    stats = track_stats(times, metres, 30, 20)
    assert abs(stats["time_in_goal_s"] - 30) < 1.5
    grid = stats["heatmap"]
    assert grid.shape == (20, 30) and abs(grid.sum() - 1) < 1e-9
    assert grid[5, 20] > 0.9 and grid[:, :4].sum() < 0.05


def test_a_short_stay_near_the_goal_is_not_goalkeeping():
    times = np.arange(0, 15, 0.08)
    metres = np.c_[np.full(len(times), 2.0), np.full(len(times), 10.0)]
    assert not in_goal(times, metres, 30, 20).any()


def test_a_player_joined_from_pieces_is_not_seen_while_hidden(tmp_path):
    # one player in two tracks: walks 5 m, hidden 10 s (moves 2 m meanwhile), walks 5 m
    calib = calibration()
    t1, t2 = np.arange(0, 10, 0.04), np.arange(20, 30, 0.04)
    walk1 = np.c_[np.linspace(5, 10, len(t1)), np.full(len(t1), 10.0)]
    walk2 = np.c_[np.linspace(12, 17, len(t2)), np.full(len(t2), 10.0)]
    write_tracks(tmp_path / "tracks.csv", calib, {3: (t1, walk1), 8: (t2, walk2)})
    stats = compute_players(tmp_path / "tracks.csv", calib, [{"id": "A1", "pieces": [[3, 0, 249], [8, 0, 249]]}])
    assert abs(stats["A1"]["time_seen_s"] - 20) < 0.5  # not 30: the hidden 10 s are not seen
    assert abs(stats["A1"]["distance_m"] - 12) < 0.5  # the 2 m while hidden count (at least that)
    doc = match_document(
        {}, 30, 20, [], identified=[{"id": "A1", "name": "Léo", "team": "A", "track_ids": [3, 8], "stats": stats["A1"]}]
    )
    assert doc["players"][0]["name"] == "Léo" and doc["players"][0]["track_ids"] == [3, 8]


def test_match_document_marks_unknown_stats_as_null():
    doc = match_document({7: {"distance_m": 300.0, "top_speed_kmh": 20.0, "time_seen_s": 280.0}}, 30, 20, [])
    stats = doc["players"][0]["stats"]
    assert doc["format"] == "nitomatch.match" and doc["version"] == "0.11" and doc["sport"] == "football"
    assert doc["team_reading"] is None  # no actions: not read
    assert stats["distance_m"] == 300.0 and stats["goals"] is None and stats["sprints"] is None
    assert stats["passes_completed"] is None and doc["events"] == [] and doc["teams"] == []
    assert doc["players"][0]["heatmap"] is None


def test_match_document_carries_heatmap_and_definitions():
    stats = track_stats(*run([(2, 8), (2, 22), (2, 8)]), 30, 20)
    doc = match_document({4: stats}, 30, 20, [], definitions=DEFINITIONS, goal_width_m=3.0, size_estimated=True)
    player = doc["players"][0]
    assert player["stats"]["sprints"] == 1 and len(player["heatmap"]["share"]) == 20
    assert doc["definitions"]["sprint_kmh"] == 18.0 and doc["match"]["pitch"]["size_estimated"] is True
    json.dumps(doc)  # plain JSON, no numpy left
    image = draw_heatmaps(doc["players"], 30, 20)
    assert image is not None and image.shape[2] == 3


def test_schema_declares_every_field_written():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    player = schema["properties"]["players"]["items"]["properties"]
    assert set(STAT_KEYS) <= set(player["stats"]["properties"])
    assert "heatmap" in player and "definitions" in schema["properties"]
    from nitomatch.sports.football.export import TEAM_KEYS

    assert set(TEAM_KEYS) <= set(schema["properties"]["teams"]["items"]["properties"])
    from test_events import scripted
    from nitomatch.sports.football.events import find

    declared = set(schema["properties"]["events"]["items"]["properties"])
    assert {k for e in find(scripted())["events"] for k in e} <= declared
    assert {"goal_width_m", "size_estimated"} <= set(schema["properties"]["match"]["properties"]["pitch"]["properties"])
    reading = schema["properties"]["team_reading"]["properties"]
    assert {"definitions", "seen", "periods", "teams"} <= set(reading)
