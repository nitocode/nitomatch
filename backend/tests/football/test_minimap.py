"""The ball in the fusion and the top view in the corner of the video: synthetic data only."""
import json
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.config import from_dict
from nitomatch.sports.football.fuse import BALL, ball_path
from nitomatch.sports.football.minimap import TopView, render, short_labels, team_colours, track

cv2 = pytest.importorskip("cv2")
TIMES = np.round(np.arange(0, 10, 0.1), 3)


def test_the_ball_is_followed_and_false_balls_are_left_out():
    t = np.arange(0, 10, 0.04)
    real = np.c_[t, 5 + 2 * t, np.full(len(t), 8.0), np.full(len(t), 0.6)]          # rolls along x at 2 m/s
    seen = real[(t < 3) | (t > 3.6)]                                                    # unseen for 0.6 s
    fake = np.c_[t[::5], np.full(len(t[::5]), 30.0), np.full(len(t[::5]), 2.0), np.full(len(t[::5]), 0.9)]
    fake = fake[fake[:, 0] > 5]   # a ball of the next pitch appears later, far away (and more confident)
    path, cams = ball_path({"cam1": np.vstack([seen, fake])}, {"cam1": np.array([15.0, -3.0])}, TIMES)
    assert np.isnan(path[:, 0]).sum() == 0                     # the 0.6 s hole is filled
    assert np.allclose(path[:, 0], 5 + 2 * TIMES, atol=0.15)   # never jumps to the fake ball
    assert abs(path[33, 0] - (5 + 2 * 3.3)) < 0.2 and cams[0] == "cam1"


def test_two_cameras_seeing_the_ball_make_one_ball():
    t = np.arange(0, 10, 0.04)
    near = np.c_[t, np.full(len(t), 10.0), np.full(len(t), 2.0), np.full(len(t), 0.5)]
    far = near.copy()
    far[:, 2] += 1.0   # the far camera places it 1 m off
    path, cams = ball_path({"cam1": near, "cam2": far}, {"cam1": np.array([10.0, -3.0]),
                                                         "cam2": np.array([10.0, 30.0])}, TIMES)
    assert abs(np.median(path[:, 1]) - 2.0) < 0.2 and cams[5] == "cam1+cam2"


def test_the_top_view_is_turned_so_that_the_camera_is_at_the_bottom():
    below = TopView(30, 20, 400, camera_xy=(15, 23))
    above = TopView(30, 20, 400, camera_xy=(15, -3))
    assert below.px(0, 0) == (below.margin, below.margin)   # camera on the y = 20 side: y = 0 at the top
    assert above.px(0, 0) == below.px(30, 20) and above.px(30, 20) == below.px(0, 0)   # other side: turned 180°
    layer = below.draw([(10, 10, (255, 255, 255), "Leo", False), (2, 10, (200, 80, 30), "GA", True)], (12, 9),
                       [(11, 9), (12, 9)], [{"kind": "pass", "start": (10, 10), "end": (20, 5), "colour": (0, 0, 255),
                                             "age": 0.2}, {"kind": "goal", "colour": (0, 0, 255), "age": 0.1}])
    assert layer.shape == (below.size[1], below.size[0], 3)
    # see-through: the video still shows on the grass, not under a player; nothing outside the rounded panel
    video = np.full(layer.shape, 200, np.uint8)
    seen = layer.over(video)
    grass = below.px(25, 15)
    player = below.px(10, 10)
    assert 0.3 < layer.alpha[grass[1], grass[0]] < 0.7 and layer.alpha[player[1], player[0]] > 0.95
    assert layer.alpha[0, 0] == 0 and seen[0, 0].tolist() == [200, 200, 200]


def test_labels_and_colours():
    players = [{"id": "A1", "team": "A", "role": "player", "name": None},
               {"id": "A-goalkeeper1", "team": "A", "role": "goalkeeper", "name": None},
               {"id": "B1", "team": "B", "role": "player", "name": "Léo"},
               {"id": "B2", "team": "B", "role": "player", "name": None}]
    assert short_labels(players) == {"A1": "A1", "A-goalkeeper1": "GA", "B1": "Léo", "B2": "B1"}
    config = from_dict({"cameras": [{"id": "cam1", "file": "a.mp4"}],
                        "teams": [{"id": "A", "name": "Blancs", "colour": "white", "goalkeeper_colour": "blue"},
                                  {"id": "B", "name": "Autres"}]})
    colours = team_colours(config)
    assert colours["A"] == (245, 245, 245) and colours["A-goalkeeper"][0] > 150   # blue in BGR
    assert colours["B"] != colours["A"] and colours["B-goalkeeper"] == colours["B"]


def test_track_smooths_between_instants():
    rows = np.array([[0.0, 0, 0], [0.1, 1, 0], [5.0, 9, 9]])
    assert track(rows, 0.05) == pytest.approx((0.5, 0.0)) and track(rows, 2.0) is None


def test_render_a_short_video(tmp_path: Path):
    from nitomatch.sports.football.lens import CameraModel, look_at
    from nitomatch.sports.football.pitch import Calibration
    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    Calibration("cam1", 30, 20, CameraModel(320, 180, 0.62, -0.3, 0.02, rotation, translation)).save(
        tmp_path / "cam1.json")
    writer = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    for _ in range(50):
        writer.write(np.full((180, 320, 3), (40, 140, 40), np.uint8))
    writer.release()
    config = from_dict({"cameras": [{"id": "cam1", "file": "a.avi", "calibration": "cam1.json"}],
                        "teams": [{"id": "A", "name": "Blancs", "colour": "white"}, {"id": "B", "name": "Autres"}]},
                       base=tmp_path)
    config.path = tmp_path / "match.yaml"
    run = tmp_path / "run"
    run.mkdir()
    lines = ["time,player,name,team,x_m,y_m,cameras"]
    for t in np.round(np.arange(0, 2, 0.1), 3):
        lines += [f"{t},A1,Léo,A,{5 + t},10,cam1", f"{t},B1,,B,{20 - t},8,cam1", f"{t},{BALL},,,{10 + 3 * t},9,cam1"]
    (run / "positions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run / "players.json").write_text(json.dumps({"players": [{"id": "A1", "role": "player", "team": "A"},
                                                              {"id": "B1", "role": "player", "team": "B"}]}),
                                      encoding="utf-8")
    out = render(run, config, "cam1", tmp_path / "out.mp4", size=0.5)
    capture = cv2.VideoCapture(str(out))
    ok, frame = capture.read()
    assert ok and frame.shape == (180, 320, 3)
    assert frame[150, 240].tolist() != [40, 140, 40]   # the corner now shows the top view


def test_a_lost_player_does_not_blink():
    """Seen until 2 s, hidden 3 s, seen again 4 m further: drawn all along, on his way, marked lost meanwhile."""
    from nitomatch.sports.football.minimap import place
    rows = np.array([[t, 10.0, 5.0] for t in np.arange(0, 2.01, 0.1)] + [[t, 14.0, 5.0] for t in np.arange(5, 6, 0.1)])
    seen = place(rows, 1.0)
    assert seen == (10.0, 5.0, False)
    x, y, lost = place(rows, 3.5)
    assert lost and 10.0 < x < 14.0 and y == 5.0
    assert place(rows, 20.0) is None   # long gone
    far = np.array([[0.0, 0.0, 0.0], [2.0, 30.0, 0.0]])   # 30 m in 2 s: not him, held where last seen a while
    assert place(far, 1.0) == (0.0, 0.0, True)
