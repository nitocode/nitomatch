"""Teams from shirt colours, on synthetic images and a tiny synthetic video (no match image, no GPU)."""

import csv
from pathlib import Path

import numpy as np
import pytest

from nitomatch.sports.football.lens import CameraModel, look_at
from nitomatch.sports.football.pitch import Calibration
from nitomatch.sports.football.teams import (
    HIST_SIZE,
    Palette,
    Piece,
    Shown,
    TrackColour,
    along_side,
    at_the_back,
    distance,
    hidden_share,
    in_front,
    keepers_alone,
    keepers_by_end,
    keepers_in_goal,
    lab_of,
    main_team,
    on_sideline,
    own_colours,
    palette,
    pieces_of,
    read,
    referees_at_once,
    run,
    stands_by,
    steady_speed,
    strayed,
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
    assert lab_of("turquoise")[1] < -5 > lab_of("turquoise")[2]  # greener and bluer than grey
    assert np.linalg.norm(lab_of("turquoise") - lab_of("sky blue")) > 20  # its own colour, not sky blue again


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


def test_a_colour_of_the_match_file_carried_through_grey_has_strayed():
    sky, blue, black = lab_of("sky blue"), lab_of("blue"), lab_of("black")
    # blue shirts with yellow sleeves: seen from the side, the median of a torso falls between the two colours, a
    # grey-brown on the other side of grey from the referee's sky blue. Seen far more often than the referee, it
    # carried the referee's colour there
    assert strayed(sky, np.array([54.0, 5.0, 6.0]))
    assert strayed(sky, np.array([60.0, 30.0, 30.0]))  # another hue altogether
    assert not strayed(sky, np.array([66.0, -14.0, -23.0]))  # sky blue as the camera sees it
    assert not strayed(blue, np.array([60.0, 1.0, -8.0]))  # a "blue" bib seen greyish blue: the same colour
    assert not strayed(black, np.array([54.0, 5.0, 6.0]))  # a colour without a hue goes where its crops are


def test_a_referee_put_back_takes_the_colour_found_with_his_hue():
    # as a camera sees them: blue shirts with yellow sleeves and their side views (a grey-brown, seen often),
    # orange shirts, and a referee in a sky blue paler than the name says. The side views carry the referee's
    # colour off; put back, it must end on the referee's own crops, not stay on the name where nobody is
    blue, orange, sky = lab_of("blue"), lab_of("orange"), lab_of("sky blue")
    seen_sky = [66.0, -14.0, -23.0]
    samples = np.vstack(
        [
            lab_cloud([38.0, 25, -55], 400, 3.0, 0),
            lab_cloud([55.0, 44, 35], 400, 3.0, 1),
            lab_cloud([56.0, 5, 8], 300, 3.0, 2),
            lab_cloud(seen_sky, 60, 2.5, 4),
        ]
    )
    pal = palette(samples, [("A", blue), ("B", orange)], [("other", "referee", "referee", sky)])
    label = pal.classify(samples)
    assert [role for _, role, _ in pal.names] == ["player", "player", "referee", "unknown"]
    assert (label[-60:] == 2).mean() > 0.95 and np.linalg.norm(pal.centres[2] - seen_sky) < 3  # his crops
    assert (label[:-60] == 2).mean() < 0.01  # and nobody else: the side views are a colour of no team
    assert (label[:400] == 0).mean() > 0.95 and (label[800:1100] == 3).mean() > 0.95


def navy_and_orange(officials) -> np.ndarray:
    """Crops as a wide camera sees them: 400 of orange shirts, 400 of navy ones (200 from the front, 200 from the
    side, greyer), 60 of the officials'."""
    return np.vstack(
        [
            lab_cloud([67.0, 30, 30], 400, 3.0, 0),
            lab_cloud([42.0, 1, -10], 200, 3.0, 1),
            lab_cloud([50.0, 0, 1], 200, 3.0, 2),
            lab_cloud(officials, 60, 2.0, 3),
        ]
    )


@pytest.mark.parametrize(
    ("name", "worn"), [("turquoise", [80, -12, -11]), ("black", [14, 0, 0]), ("white", [92, 0, 0])]
)
def test_the_referee_does_not_take_the_shirts_of_a_team_far_from_its_name(name, worn):
    # "blue" said of navy shirts: whatever the referee wears, its name is nearer to every one of them than the
    # name "blue" is. No crop started with the team, the referee's colour took them all, and the blue players
    # then went to the orange team
    samples, orange, blue = navy_and_orange(worn), lab_of("orange"), lab_of("blue")
    named = np.array([orange, blue, lab_of(name)])
    assert (np.argmin(distance(samples, named), axis=1) != 1).all()  # nobody is nearest to "blue"
    pal = palette(samples, [("A", orange), ("B", blue)], [("other", "referee", "referee", lab_of(name))])
    label = pal.classify(samples)
    assert (label[:400] == 0).mean() > 0.99 and (label[400:800] == 1).mean() > 0.95
    assert (label[800:] == 2).mean() > 0.95 and (label[:800] == 2).mean() < 0.05


def test_a_team_is_found_again_beside_a_colour_the_owner_showed_that_nobody_wears():
    # two colours given in the interface for the orange team, one of them worn by nobody: they stay where the owner
    # put them, and the navy team, only named, is still taken back from the referee's colour (by its few shirts in
    # full sun, bluer: nearer to the name than to the orange, not than to the referee's)
    samples = np.vstack([navy_and_orange([80, -12, -11]), lab_cloud([42.0, 6, -36], 20, 2.0, 4)])
    teams = [("A", lab_of("orange")), ("B", lab_of("blue"))]
    referee = [("other", "referee", "referee", lab_of("turquoise"))]
    shown = [np.array([67.0, 30, 30]), np.array([40.0, 60, 40])]
    pal = palette(samples, teams, referee, seen={"A": shown})
    label = pal.classify(samples)
    assert [t for t, *_ in pal.names[:4]] == ["A", "A", "B", "other"] and np.allclose(pal.centres[:2], shown)
    assert (label[400:800] == 2).mean() > 0.95 and (label[800:860] == 3).mean() > 0.95


def shaken(place: tuple[float, float], seconds: float, shake_m: float, rate: int = 60, seed: int = 0):
    """Someone standing still, as a camera that follows play places him: around `place`, frame by frame."""
    times = np.arange(int(seconds * rate)) / rate
    return np.asarray(place, float) + np.random.default_rng(seed).normal(0, shake_m, (len(times), 2)), times


def test_someone_standing_still_under_a_camera_that_shakes_hardly_moves():
    metres, times = shaken((50.0, 67.5), 20.0, 0.05)
    walked = np.linalg.norm(np.diff(metres, axis=0), axis=1).sum() / times[-1]
    assert walked > 3.0  # frame by frame he is a sprinter...
    assert steady_speed(metres, times) < 0.3  # ...he who did not move
    # a player who runs does: 5 m/s along the touchline, shaken the same
    runner = metres + np.c_[5.0 * times, np.zeros(len(times))]
    assert 4.5 < steady_speed(runner, times) < 5.6
    assert steady_speed(metres[:1], times[:1]) == 0.0


def test_who_stands_by_a_long_side_or_in_front_of_the_camera_is_told():
    coach, times = shaken((50.0, 67.6), 20.0, 0.05)
    assert stands_by(coach, times, 68.0)
    assert not stands_by(coach - [0.0, 5.0], times, 68.0)  # 5 m inside the pitch: a player waiting
    assert not stands_by(coach + np.c_[5.0 * times, np.zeros(len(times))], times, 68.0)  # a winger running by
    assert not stands_by(coach[:30], times[:30], 68.0)  # half a second: too short to tell
    cut = np.arange(len(times)) % 10 < 7  # the bottom of the picture cuts his box 7 times in 10
    bench, _ = shaken((50.0, 62.0), 20.0, 0.05, seed=1)  # his feet, not seen, land well inside the pitch
    assert in_front(cut, bench, times)
    assert not in_front(np.arange(len(times)) % 10 < 1, bench, times)  # seen whole nearly all along
    assert not in_front(cut, bench + np.c_[4.0 * times, np.zeros(len(times))], times)  # a player running past


def hist_of(shares: dict[int, float], n: int, seed: int) -> np.ndarray:
    """`n` colour histograms around the given shares per bin (see colour_hist), a little noisy."""
    base = np.zeros(HIST_SIZE)
    for k, share in shares.items():
        base[k] = share
    noisy = np.abs(base + np.random.default_rng(seed).normal(0, 0.02, (n, HIST_SIZE)) * (base > 0))
    return noisy / noisy.sum(axis=1, keepdims=True)


def test_two_colour_shirts_go_to_the_team_whose_hues_they_show():
    blue, orange, pink = lab_of("blue"), lab_of("orange"), lab_of("pink")
    between = np.array([54.0, 5.0, 6.0])  # what blue with yellow sleeves averages to, seen from the side
    black = np.array([12.0, 0.0, 0.0])  # the goalkeepers, said nowhere
    samples = np.vstack(
        [
            lab_cloud(blue, 200, 3.0, 0),
            lab_cloud(orange, 200, 3.0, 1),
            lab_cloud(between, 150, 3.0, 2),
            lab_cloud(pink, 40, 3.0, 3),  # the referee
            lab_cloud(black, 60, 2.0, 4),
        ]
    )
    # bins of colour_hist: 12 hues x (pale, vivid), then 4 greys from dark to light
    blue_bin, orange_bin, yellow_bin, pink_bin, skin_bin, dark = 15, 1, 3, 21, 0, 24
    hists = np.vstack(
        [
            hist_of({blue_bin: 0.75, yellow_bin: 0.15, dark: 0.1}, 200, 0),
            hist_of({orange_bin: 0.7, yellow_bin: 0.2, dark: 0.1}, 200, 1),
            hist_of({blue_bin: 0.45, yellow_bin: 0.45, dark: 0.1}, 150, 2),  # the side view: as much yellow as blue
            hist_of({pink_bin: 0.8, dark: 0.2}, 40, 3),
            hist_of({dark: 0.9, skin_bin: 0.1}, 60, 4),  # black, a little skin
        ]
    )
    pal = Palette(  # as the palette finds them: the teams, the referee, then two colours of no team
        [
            ("A", "player", "A"),
            ("B", "player", "B"),
            ("other", "referee", "referee"),
            ("other", "unknown", "other-grey"),
            ("other", "unknown", "other-black"),
        ],
        np.array([blue, orange, pink, between, black]),
        np.full(5, 3.0),
    )
    own = own_colours(samples, hists, pal)
    assert set(own) == {"A", "B"} and all(len(e["hist"]) >= 150 for e in own.values())
    shown = Shown(own, pal.mixed, tuple(own), unplaced=True)

    def team_of_crops(first, last):
        colour = TrackColour(
            samples=list(samples[first:last]), frames=list(range(last - first)), hists=list(hists[first:last])
        )
        return [(p.team, p.role) for p in pieces_of(1, np.arange(last - first), colour, pal, shown)]

    assert team_of_crops(410, 450) == [("A", "player")]  # by its hues, not by its median colour
    assert team_of_crops(555, 585) == [("other", "referee")]  # a colour of the match file stays what it is
    assert team_of_crops(595, 645) == [("other", "unknown")]  # black shows the hues of no team: left alone
    assert team_of_crops(0, 40) == [("A", "player")] and team_of_crops(200, 240) == [("B", "player")]
    # without the examples, the side view is in no team
    plain = Shown({}, pal.mixed)
    colour = TrackColour(samples=list(samples[410:450]), frames=list(range(40)), hists=list(hists[410:450]))
    assert [p.team for p in pieces_of(1, np.arange(40), colour, pal, plain)] == ["other"]
    # nothing to tell without a colour of no team, or with a team that wears anything
    two = palette(samples[:400], [("A", blue), ("B", orange)])
    assert own_colours(samples[:400], hists[:400], two) == {}
    assert own_colours(samples, hists, palette(samples, [("A", blue), ("B", None)])) == {}


def test_two_goalkeepers_in_the_same_colour_are_told_by_their_end():
    def piece(track, team, role, group):
        return Piece(track, 0, 100, team, role, 1.0, None, 10, group)

    pieces = [
        piece(1, "A", "goalkeeper", "A-goalkeeper"),  # the palette gives every black shirt to the first colour
        piece(2, "A", "goalkeeper", "A-goalkeeper"),
        piece(3, "A", "goalkeeper", "A-goalkeeper"),
        piece(4, "A", "player", "A"),
    ]
    where = {1: [3.0, 4.0, np.nan], 2: [101.0, 99.0, 100.0], 3: [np.nan, np.nan], 4: [90.0, 95.0]}
    assert keepers_by_end(pieces, lambda p: where[p.track_id], 105.0, "A", "B") == 1
    assert [(p.team, p.group) for p in pieces] == [
        ("A", "A-goalkeeper"),
        ("B", "B-goalkeeper"),  # at the other end: the other goalkeeper
        ("A", "A-goalkeeper"),  # placed nowhere: left as it was
        ("A", "A"),  # not a goalkeeper: untouched
    ]
    # no goalkeeper colour in the match file: a colour of no team that stays by a goal is that goal's keeper
    pieces = [
        piece(1, "other", "unknown", "other-black"),
        piece(2, "other", "unknown", "other-black"),
        piece(3, "other", "unknown", "other-white"),  # a coach who walked on, near the halfway line
        piece(4, "other", "referee", "referee"),
        piece(5, "unknown", "unknown", "unknown"),  # no crop could be measured: nobody knows
        piece(6, "B", "player", "B"),
        piece(7, "other", "unknown", "other"),  # a crop like nothing seen often
    ]
    where = {1: [3.0, 9.0, 14.0], 2: [99.0, 101.0], 3: [40.0, 45.0], 4: [5.0, 6.0], 5: [2.0, 2.0], 6: [3.0, 4.0]}
    where[7] = [4.0, 5.0]
    assert keepers_by_end(pieces, lambda p: where[p.track_id], 105.0, "A", "B", within=16.8) == 2
    assert [(p.team, p.role, p.group) for p in pieces] == [
        ("A", "goalkeeper", "A-goalkeeper"),
        ("B", "goalkeeper", "B-goalkeeper"),
        ("other", "unknown", "other-white"),
        ("other", "referee", "referee"),
        ("unknown", "unknown", "unknown"),
        ("B", "player", "B"),
        ("other", "unknown", "other"),
    ]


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


def test_more_referees_at_once_than_there_are_go_to_the_team_they_look_like():
    """One referee in black, the other team in navy: pieces in the referee's colour seen with him are navy shirts
    (16 Dec match, wide 4K: 8 "referees" at once on average). The one most like black stays the referee, the others
    go to the team, and a piece alone at another time keeps being the referee."""
    pal = Palette(
        [("A", "player", "A"), ("B", "player", "B"), ("other", "referee", "referee")],
        np.array([[60.0, 30.0, 30.0], [50.0, 0.0, -15.0], [35.0, 0.0, 0.0]]),
        np.ones(3),
    )
    black, navy = np.array([35.0, 0.0, 1.0]), np.array([42.0, 0.0, -9.0])
    pieces = [
        Piece(1, 0, 100, "other", "referee", 1.0, black, 10, "referee"),
        Piece(2, 10, 90, "other", "referee", 1.0, navy, 10, "referee"),
        Piece(3, 200, 300, "other", "referee", 1.0, navy, 10, "referee"),
    ]
    assert referees_at_once(pieces, pal, {"A", "B"}, at_most=1) == 1
    assert [(p.team, p.role, p.group) for p in pieces] == [
        ("other", "referee", "referee"),
        ("B", "player", "B"),
        ("other", "referee", "referee"),
    ]


TURQUOISE, SUNLIT = np.array([77.0, -13.0, -12.0]), np.array([90.0, -3.0, -5.0])  # the referee's shirt, and an
#                                   assistant's in the same one, burnt by the sun against a pale wall (28 Dec match)


def officials_palette() -> Palette:
    """The colours of the 28 Dec match: orange, blue, a referee in turquoise."""
    return Palette(
        [("A", "player", "A"), ("B", "player", "B"), ("other", "referee", "referee")],
        np.array([[67.0, 30.0, 30.0], [39.0, 1.0, -8.0], TURQUOISE]),
        np.ones(3),
    )


def in_referee_colour(tid: int, first: int, last: int, lab) -> Piece:
    return Piece(tid, first, last, "other", "referee", 1.0, np.asarray(lab, float), 10, "referee")


def test_an_assistant_along_a_line_is_no_player_and_does_not_take_the_referee_s_place():
    """Three officials in the same shirt (28 Dec match, wide 4K): one referee was kept at a time, so the assistant of
    the far line became a blue player for three minutes, and the referee himself for 25 s, the time the assistant of
    the near line was in the picture, in a shirt seen more like the colour given."""
    sides = {2: 0, 3: 1, 4: 0}
    pieces = [
        in_referee_colour(1, 0, 1000, TURQUOISE + 4.0),  # the referee
        in_referee_colour(2, 0, 1000, SUNLIT),  # the assistant of the far line
        in_referee_colour(3, 100, 900, TURQUOISE),  # the assistant of the near line
        in_referee_colour(4, 200, 800, SUNLIT + 3.0),  # a second one on the far line: there is one assistant a side
        in_referee_colour(5, 300, 600, [68.0, 0.0, -9.0]),  # a blue shirt in the sun, in the middle
    ]
    changed = referees_at_once(pieces, officials_palette(), {"A", "B"}, side_of=lambda p: sides.get(p.track_id))
    assert changed == 2
    assert [p.group for p in pieces] == ["referee", "referee", "referee", "B", "B"]
    # a pitch without assistants: one referee at a time, as before
    pieces = [in_referee_colour(1, 0, 1000, TURQUOISE), in_referee_colour(2, 0, 1000, SUNLIT)]
    assert referees_at_once(pieces, officials_palette(), {"A", "B"}) == 1
    assert [p.group for p in pieces] == ["referee", "B"]


def test_who_else_wears_the_referee_s_colour_beside_the_pitch_is_no_player():
    """In the same match: an assistant put 13 m inside the pitch by the calibration, his shirt clearly the referee's,
    and a coach in white standing on the near line while the assistant of that line was there."""
    pieces = [
        in_referee_colour(1, 0, 1000, TURQUOISE),
        in_referee_colour(2, 500, 700, [82.0, -7.0, -15.0]),  # the assistant, placed in the middle
        in_referee_colour(3, 0, 400, TURQUOISE),  # the assistant of the near line
        in_referee_colour(4, 0, 400, [96.0, 1.0, 1.0]),  # the coach
        in_referee_colour(5, 0, 400, [96.0, 1.0, 1.0]),  # somebody running in white: not told from a player
    ]
    sides = {3: 1, 4: 1, 5: 1}
    changed = referees_at_once(
        pieces,
        officials_palette(),
        {"A", "B"},
        side_of=lambda p: sides.get(p.track_id),
        still=lambda p: p.track_id == 4,
    )
    assert changed == 1
    assert [p.group for p in pieces] == ["referee", "referee", "referee", "sideline", "B"]
    assert (pieces[3].team, pieces[3].role) == ("other", "sideline")


def test_a_winger_of_a_team_in_the_referee_s_colour_is_no_assistant():
    """One team in navy, a referee in black (16 Dec match): navy shirts all over the pitch read as the referee's
    colour, so nobody along a line can be told an assistant, not even one standing still."""
    pal = Palette(
        [("A", "player", "A"), ("B", "player", "B"), ("other", "referee", "referee")],
        np.array([[60.0, 30.0, 30.0], [50.0, 0.0, -15.0], [35.0, 0.0, 0.0]]),
        np.ones(3),
    )
    black, navy = np.array([35.0, 0.0, 1.0]), np.array([42.0, 0.0, -9.0])
    pieces = [in_referee_colour(1, 0, 100, black)] + [in_referee_colour(k, 0, 100, navy) for k in (2, 3, 4, 5)]
    sides = {4: 0, 5: 1}
    changed = referees_at_once(
        pieces, pal, {"A", "B"}, side_of=lambda p: sides.get(p.track_id), still=lambda p: p.track_id == 5
    )
    assert changed == 4 and [p.group for p in pieces] == ["referee", "B", "B", "B", "B"]


def test_who_runs_along_a_long_side_is_told_with_the_far_line_a_little_off():
    run_by = np.linspace(1.5, 3.5, 100)  # the far line, seen from the other side: 2 to 4 m off
    assert along_side(run_by, 68.0, 5.0) == 0 and along_side(68.0 - run_by, 68.0, 5.0) == 1
    assert along_side(np.r_[run_by, np.full(50, 20.0)], 68.0, 5.0) is None  # a third of the time inside: a player
    assert along_side(np.full(10, np.nan), 68.0, 5.0) is None


def test_the_assistant_of_a_match_file_with_a_referee_s_colour_is_in_no_team(tmp_path):
    """The whole step, with what the beta tester's match file said: no team colours, a referee in turquoise."""
    from nitomatch.sports.football.config import Team

    calib = calibration()
    calib.goal_width_m = 7.32  # full-size goals: a pitch with assistants
    orange, navy, turquoise, sunlit = (109, 141, 227), (105, 60, 40), (211, 198, 148), (237, 229, 216)  # BGR
    scene = {1: ((10, 12), orange), 2: ((14, 9), navy), 3: ((18, 17), orange), 4: ((20, 7), navy)}
    scene |= {5: ((24, 12), turquoise), 6: ((16, 2.6), sunlit)}  # the referee, the assistant 2.6 m inside the line
    video = write_scene(tmp_path, calib, scene)
    run(tmp_path / "tracks.csv", video, calib, [Team("A", "Team A"), Team("B", "Team B")], referee_colour="turquoise")
    roles = {tid: pieces[0]["role"] for tid, pieces in read(tmp_path / "teams.csv").items()}
    assert roles == {1: "player", 2: "player", 3: "player", 4: "player", 5: "referee", 6: "referee"}


def test_a_goalkeeper_whose_shirt_reads_as_a_team_s_is_found_in_his_goal_area():
    """4K test match: both goalkeepers in black, one taken for navy, the other's orange shorts for orange. Who stays
    in a goal area is that end's goalkeeper; not the public put on the goal line, nor a defender there at a corner
    while the goalkeeper stands deeper."""

    def piece(track, team, role="player", first=0, last=100):
        return Piece(track, first, last, team, role, 1.0, None, 10, team if role == "player" else role)

    t = np.arange(0, 10, 0.5)

    def stand(x, y, until=10.0):
        n = int((t < until).sum())
        return np.c_[t[:n], np.full(n, x), np.full(n, y)]

    pieces = [
        piece(1, "B"),  # in front of the low x goal, read as B's: named by the end, fuse tells his team
        piece(2, "B"),  # in front of the other goal
        piece(3, "A"),  # the public on the wall behind that goal: put on the line itself
        piece(4, "B"),  # a defender in that goal area at a corner, at the same time as 2, less deep
        piece(5, "A"),  # an outfield player
        piece(6, "B", first=200, last=230),  # in a goal area for one second only
        piece(7, "other", "referee"),
    ]
    where = {
        **{1: stand(2.0, 34.0), 2: stand(103.0, 33.0), 3: stand(105.0, 36.0), 4: stand(99.0, 30.0)},
        **{5: stand(40.0, 20.0), 6: stand(4.0, 30.0, 1.5), 7: stand(3.0, 34.0)},
    }
    assert keepers_in_goal(pieces, lambda p: where[p.track_id], 105.0, 68.0, (5.5, 18.32), "A", "B") == 2
    assert [(p.team, p.role, p.group) for p in pieces] == [
        ("A", "goalkeeper", "A-goalkeeper"),
        ("B", "goalkeeper", "B-goalkeeper"),
        ("A", "player", "A"),
        ("B", "player", "B"),
        ("A", "player", "A"),
        ("B", "player", "B"),
        ("other", "referee", "referee"),
    ]


def standing(x: float, y: float, start: float = 0.0, end: float = 10.0) -> np.ndarray:
    """(time, x, y) of somebody staying around a place of the pitch."""
    t = np.arange(round(start * 25), round(end * 25)) / 25
    return np.c_[t, x + 0.2 * np.sin(t), np.full(len(t), y)]


def kit(bins: dict[int, float], seed: int, crops: int = 20) -> np.ndarray:
    """The colour histograms of the crops of somebody wearing these colours (bin -> share), never twice the same."""
    share = np.full(HIST_SIZE, 0.002)
    share[list(bins)] += list(bins.values())
    return np.random.default_rng(seed).dirichlet(150 * share, crops)


NAVY = {17: 0.7, 6: 0.3}  # blue shirts with yellow sleeves...
ORANGE_SHIRT = {1: 0.8, 3: 0.2}
DARK = {24: 0.6, 25: 0.25, 17: 0.15}  # ...and a goalkeeper in black, of a team that wears blue: "blue" too


def back_of_the_pitch(more: dict, kits: dict) -> tuple[dict, dict, list[Piece]]:
    """Ten outfield players around the middle of a 105 x 68 m pitch for 20 s, and `more` (track -> way) in `kits`."""
    where = {k: standing(42.0 + 2 * k, 10.0 + 5 * k, 0, 20) for k in range(1, 11)} | more
    crops = {k: kit(NAVY if k % 2 else ORANGE_SHIRT, k) for k in range(1, 11)}
    crops |= {k: kit(colours, k) for k, colours in kits.items()}
    pieces = [Piece(k, 0, 500, "B", "player", 1.0, None, 20, "B") for k in where]
    return where, crops, pieces


def found_alone(where: dict, crops: dict, pieces: list[Piece]) -> dict[int, str]:
    keepers_alone(
        pieces,
        lambda p: where[p.track_id],
        lambda p: crops[p.track_id],
        105.0,
        68.0,
        (16.5, 40.32),
        "A",
        "B",
    )
    return {p.track_id: p.group for p in pieces if p.role == "goalkeeper"}


def test_a_goalkeeper_in_black_out_of_his_goal_is_no_outfield_player():
    """28 Dec match, wide 4K: both goalkeepers in black, read as the blue team's, stood 7 to 40 m out: most of the
    time an outfield player of the blue team. Alone at the back, far behind the others and near his goal: the
    goalkeeper; further out or with a defender near him, he wears the same kit."""
    where, crops, pieces = back_of_the_pitch(
        {
            20: standing(16.0, 40.0, 0, 5),  # sure by the place: 16 m out, nobody within 25 m
            21: standing(25.0, 33.0, 6, 11),  # the same one at 25 m, a defender 4 m in front of him
            22: standing(29.0, 45.0, 6, 11),  # that defender
            30: standing(93.0, 37.0, 0, 5),  # the goalkeeper of the other end
            31: standing(65.0, 34.0, 12, 19),  # 40 m out, everybody else in the other half
        },
        {20: DARK, 21: DARK, 22: NAVY, 30: DARK, 31: DARK},
    )
    for k in range(1, 11):  # play goes to the low x half
        where[k] = np.vstack([where[k][where[k][:, 0] < 12], standing(33.0 + 2 * k, 10.0 + 5 * k, 12, 20)])
    assert found_alone(where, crops, pieces) == {
        20: "A-goalkeeper",  # named by the end, whatever team keeps that goal (fuse tells it)
        21: "A-goalkeeper",
        30: "B-goalkeeper",
        31: "B-goalkeeper",
    }
    assert {p.team for p in pieces if p.track_id == 30} == {"B"}
    # an assistant along the far line, deeper than the goalkeeper, changes nothing
    where, crops, pieces = back_of_the_pitch({20: standing(16.0, 40.0), 23: standing(9.0, 2.5)}, {20: DARK, 23: NAVY})
    assert found_alone(where, crops, pieces) == {20: "A-goalkeeper"}


def test_a_defender_alone_at_the_back_is_not_taken_for_the_goalkeeper():
    """A camera that follows play often leaves the goalkeeper out: the last defender is then alone at the back."""
    # in his team's shirt, where a goalkeeper stands
    where, crops, pieces = back_of_the_pitch({20: standing(16.0, 34.0)}, {20: NAVY})
    assert found_alone(where, crops, pieces) == {}
    # in an odd shirt, but too far out to be sure by the place, and nobody sure at that end wears it
    where, crops, pieces = back_of_the_pitch({20: standing(30.0, 34.0), 30: standing(95.0, 34.0)}, {20: DARK, 30: DARK})
    assert found_alone(where, crops, pieces) == {30: "B-goalkeeper"}
    # in the goalkeeper's colours, on the line of the last defenders; and out on the wing
    where, crops, pieces = back_of_the_pitch(
        {
            20: standing(16.0, 34.0, 0, 5),
            21: standing(24.0, 34.0, 6, 10),
            22: standing(25.0, 45.0, 6, 10),
            23: standing(20.0, 8.0, 11, 15),
        },
        {20: DARK, 21: DARK, 22: NAVY, 23: DARK},
    )
    assert found_alone(where, crops, pieces) == {20: "A-goalkeeper"}
    # seen for less than a second and a half
    where, crops, pieces = back_of_the_pitch({20: standing(16.0, 34.0, 0, 1.2)}, {20: DARK})
    assert found_alone(where, crops, pieces) == {}
    # without the crops of outfield players, nothing says his kit is another one
    where, crops, pieces = back_of_the_pitch({20: standing(16.0, 34.0)}, {20: DARK})
    assert found_alone(where, crops, [p for p in pieces if p.track_id in (1, 20)]) == {}


def test_who_is_the_deepest_and_by_how_much():
    places = [
        standing(10.0, 34.0),
        np.vstack([standing(30.0, 20.0, 0, 5), standing(6.0, 20.0, 5, 10)]),  # deeper than the first half of the time
        standing(100.0, 40.0),
        standing(4.0, 1.0),  # along the line: not counted
        np.array([[0.0, np.nan, np.nan], [0.04, np.nan, np.nan]]),  # never placed
    ]
    first, second, third, beside, nowhere = at_the_back(places, 105.0, 68.0)
    assert (first.end, third.end) == (0, 1) and beside is None and nowhere is None
    assert first.deepest == pytest.approx(0.5, abs=0.03) and first.ahead_m == pytest.approx(20.0, abs=0.5)
    assert second.deepest == pytest.approx(0.5, abs=0.03) and third.deepest == pytest.approx(1.0)
    assert third.deep_m == pytest.approx(5.0, abs=0.3) and third.side_m == pytest.approx(6.0)
    assert at_the_back([], 105.0, 68.0) == []


def test_a_goalkeeper_out_of_his_goal_area_with_the_whole_step(tmp_path):
    """The match file says no goalkeeper colour; the shirt of this one reads as the navy team's."""
    from nitomatch.sports.football.config import Team

    calib = calibration()
    calib.goal_width_m = 7.32  # full-size goals: goalkeepers who stay in goal
    orange, navy, dark = (30, 130, 245), (105, 50, 30), (62, 48, 42)  # BGR
    places = [(16.0, 5.5), (16.0, 8.0), (16.0, 10.5), (16.0, 13.5), (21.0, 5.5)]  # nobody hides another
    outfield = {k: (xy, navy if k % 2 else orange) for k, xy in enumerate(places)}
    video = write_scene(tmp_path, calib, {**outfield, 20: ((9.0, 10.0), dark)}, frames=150)
    done = run(tmp_path / "tracks.csv", video, calib, [Team("A", "Oranges", "orange"), Team("B", "Bleus", "navy")])
    roles = {tid: (pieces[0]["group"], pieces[0]["role"]) for tid, pieces in read(tmp_path / "teams.csv").items()}
    assert roles.pop(20) == ("A-goalkeeper", "goalkeeper") and done["keepers_by_end"] == 1
    assert set(roles.values()) == {("A", "player"), ("B", "player")}
