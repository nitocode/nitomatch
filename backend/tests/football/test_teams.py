"""Teams from shirt colours, on synthetic images and a tiny synthetic video (no match image, no GPU)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import Calibration
from nitomatch.sports.football.teams import (
    TrackColour,
    hidden_share,
    lab_of,
    main_team,
    on_sideline,
    palette,
    pieces_of,
    read,
    run,
    team_at,
    torso_lab,
)

cv2 = pytest.importorskip("cv2")
GRASS = (40, 140, 40)  # BGR
WHITE, BLACK, BLUE = (235, 235, 235), (30, 30, 30), (200, 80, 30)


def calibration() -> Calibration:
    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    return Calibration("cam1", 30, 20, CameraModel(1280, 720, 0.62, -0.3, 0.02, rotation, translation))


def lab_cloud(centre, n, noise, seed):
    return np.asarray(centre, float) + np.random.default_rng(seed).normal(0, noise, (n, 3))


def test_colour_names_in_english_french_or_hex():
    assert lab_of("white")[0] > 95 and np.allclose(lab_of("blanc"), lab_of("white"))
    assert lab_of("#000000")[0] < 1 and lab_of("Noir")[0] < 15
    assert lab_of("jaune")[2] > 50 and lab_of("bleu")[2] < -40  # b: yellow > 0, blue < 0
    assert lab_of("tartan") is None and lab_of(None) is None


def test_torso_colour_leaves_the_grass_out():
    image = np.full((200, 200, 3), GRASS, np.uint8)
    cv2.rectangle(image, (90, 60), (110, 100), WHITE, -1)  # a thin white shirt in a wide box
    pixels = torso_lab(image, (60, 40, 140, 200))  # torso = rows 64..120, columns 80..120
    assert len(pixels) > 0 and np.median(pixels[:, 0]) > 85  # only the shirt is left


def test_a_torso_hidden_by_someone_in_front_is_noticed():
    behind = (100, 100, 140, 220)
    in_front = (110, 110, 160, 260)  # feet lower in the image: closer to the camera
    assert hidden_share(behind, [in_front]) > 0.5
    assert hidden_share(in_front, [behind]) == 0  # the one behind does not hide the one in front


def test_palette_finds_the_teams_and_a_colour_of_its_own():
    samples = np.vstack(
        [lab_cloud((82, -3, 12), 1000, 4, 1), lab_cloud((32, -2, 2), 1000, 4, 2), lab_cloud((45, 1, -25), 60, 2, 3)]
    )  # 3 % of blue: a goalkeeper
    pal = palette(samples, [("A", lab_of("white")), ("B", lab_of("black"))])
    assert [n[2] for n in pal.names] == ["A", "B", "other-blue"]
    labels = pal.classify(samples)
    assert (labels[:1000] == 0).mean() > 0.99 and (labels[1000:2000] == 1).mean() > 0.99
    assert (labels[2000:] == 2).mean() > 0.9
    # the same blue, given in the match file as team B's goalkeeper colour
    pal = palette(
        samples, [("A", lab_of("white")), ("B", lab_of("black"))], [("B", "goalkeeper", "B-goalkeeper", lab_of("blue"))]
    )
    assert pal.names[2] == ("B", "goalkeeper", "B-goalkeeper") and len(pal.names) == 3
    assert (pal.classify(samples[2000:]) == 2).mean() > 0.9


def test_a_team_without_colour_wears_everything_else():
    # whites against odd shirts: mostly black, one player in yellow, a blue goalkeeper for the whites
    samples = np.vstack(
        [
            lab_cloud((80, -3, 12), 1000, 4, 1),
            lab_cloud((32, -2, 2), 800, 4, 2),
            lab_cloud((77, -9, 50), 150, 3, 3),
            lab_cloud((44, 1, -20), 80, 2, 4),
        ]
    )
    pal = palette(samples, [("A", lab_of("white")), ("B", None)], [("A", "goalkeeper", "A-goalkeeper", lab_of("blue"))])
    assert pal.mixed == "B" and pal.centres[1][0] < 40  # team B starts from its commonest colour (black)
    assert pal.names[3] == ("B", "player", "B-yellow")
    labels = pal.classify(samples)
    assert (labels[1800:1950] == 3).mean() > 0.9 and (labels[1950:] == 2).mean() > 0.9
    # a crop like no colour seen often is not white: it goes to the team without a colour
    odd = pieces_of(
        5, np.arange(0, 100), TrackColour(samples=[np.array([60.0, 40, 40])] * 6, frames=list(range(0, 60, 10))), pal
    )
    assert [(p.team, p.group) for p in odd] == [("B", "B")]


def test_unknown_team_colours_are_found_anyway():
    samples = np.vstack([lab_cloud((82, -3, 12), 500, 4, 1), lab_cloud((32, -2, 2), 500, 4, 2)])
    pal = palette(samples, [("A", None), ("B", None)])
    assert pal.centres[0][0] > 70 and pal.centres[1][0] < 40  # lightest first, darkest second


def test_a_track_that_jumps_to_a_player_of_the_other_team_is_cut():
    pal = palette(
        np.vstack([lab_cloud((82, -3, 12), 300, 3, 1), lab_cloud((32, -2, 2), 300, 3, 2)]),
        [("A", lab_of("white")), ("B", lab_of("black"))],
    )
    white, black = lab_cloud((82, -3, 12), 10, 2, 5), lab_cloud((32, -2, 2), 10, 2, 6)
    white[4] = black[0]  # one odd crop (a dark shadow): no cut there
    colour = TrackColour(samples=list(white) + list(black), frames=[i * 12 for i in range(20)])  # a crop every 12
    pieces = pieces_of(7, np.arange(0, 240), colour, pal)
    assert [(p.team, p.first_frame, p.last_frame) for p in pieces] == [("A", 0, 114), ("B", 115, 239)]
    assert pieces[0].samples == 10 and pieces[0].confidence == pytest.approx(0.9)


def test_someone_standing_on_the_touchline_is_not_a_player():
    times = np.arange(0, 60, 0.5)
    coach = np.c_[15 + 0.5 * np.sin(times / 5), np.full(len(times), 19.6)]  # on the far side, hardly moving
    player = np.c_[15 + 8 * np.sin(times / 5), np.full(len(times), 19.6)]  # along the boards, but running
    assert on_sideline(coach, times, 20.0) and not on_sideline(player, times, 20.0)


def test_main_team_and_team_at():
    pieces = [
        {"first_frame": 0, "last_frame": 99, "team": "A", "role": "player"},
        {"first_frame": 100, "last_frame": 149, "team": "B", "role": "player"},
        {"first_frame": 150, "last_frame": 999, "team": "other", "role": "unknown"},
    ]
    assert main_team(pieces) == "A" and team_at(pieces, 120) == "B" and team_at(pieces, 2000) is None


def write_scene(folder: Path, calib: Calibration, players: dict[int, tuple[tuple, tuple]], frames: int = 50):
    """A tiny video (green pitch, standing players as coloured boxes) and its tracks.csv.
    players = track id -> ((x, y) on the pitch in metres, BGR colour)."""
    video = folder / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (1280, 720))
    boxes = {}
    for tid, (xy, _) in players.items():
        u, v = calib.to_image(np.array([xy], float))[0]
        boxes[tid] = (u - 20, v - 110, u + 20, v)
    rows = []
    for f in range(frames):
        image = np.full((720, 1280, 3), GRASS, np.uint8)
        for tid, (_, colour) in players.items():
            x1, y1, x2, y2 = (int(round(c)) for c in boxes[tid])
            cv2.rectangle(image, (x1 + 4, y1), (x2 - 4, y2), colour, -1)
            rows.append([f, round(f / 25, 3), tid, "person", 0.9, *(round(c, 1) for c in boxes[tid])])
        writer.write(image)
    writer.release()
    with (folder / "tracks.csv").open("w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["frame", "time", "track_id", "kind", "conf", "x1", "y1", "x2", "y2"])
        out.writerows(rows)
    return video


def test_teams_from_a_synthetic_video(tmp_path):
    from nitomatch.sports.football.config import Team

    calib = calibration()
    video = write_scene(
        tmp_path, calib, {1: ((10, 8), WHITE), 2: ((14, 9), BLACK), 3: ((20, 6), WHITE), 4: ((24, 12), BLACK)}
    )
    done = run(tmp_path / "tracks.csv", video, calib, [Team("A", "Blancs", "white"), Team("B", "Noirs", "black")])
    teams = read(tmp_path / "teams.csv")
    assert {tid: pieces[0]["team"] for tid, pieces in teams.items()} == {1: "A", 2: "B", 3: "A", 4: "B"}
    assert (tmp_path / "teams.jpg").exists() and done["tracks"] == 4


def test_what_is_filmed_before_the_kick_off_is_in_no_team(tmp_path):
    """The video starts with the warm-up: a track seen only then is nobody, one going on starts at the kick-off."""
    from nitomatch.sports.football.config import Team
    from nitomatch.sports.football.teams import during

    calib = calibration()
    video = write_scene(tmp_path, calib, {1: ((10, 8), WHITE), 2: ((14, 9), BLACK)})
    run(
        tmp_path / "tracks.csv",
        video,
        calib,
        [Team("A", "Blancs", "white"), Team("B", "Noirs", "black")],
        play=(1.0, None),
    )
    teams = read(tmp_path / "teams.csv")
    assert set(teams) == {1, 2} and all(p["first_frame"] >= 25 for pieces in teams.values() for p in pieces)
    rows = {7: np.c_[np.arange(10), np.arange(10) / 10.0], 8: np.c_[np.arange(10), 5 + np.arange(10) / 10.0]}
    kept = during(rows, (2.0, 5.35))
    assert set(kept) == {8} and kept[8][-1, 1] == 5.3  # seen before only: gone; across the end: cut there
    assert during(rows, (None, None)) is rows
