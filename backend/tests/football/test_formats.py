"""From five- to eleven-a-side, with or without a referee: what the match file says of the game, and what each step
takes from it (formats.py). A match file that says nothing is analysed as before."""

import json

import numpy as np
import pytest
import yaml

from nitomatch.sports.football import events as ev
from nitomatch.sports.football import formats, pitch
from nitomatch.sports.football import stats as st
from nitomatch.sports.football.calibrate import (
    LINE_LABELS,
    MARK_LABELS,
    Clicks,
    PitchSize,
    clicks_from,
    fit_clicks,
    line_spans,
    preview,
)
from nitomatch.sports.football.config import ConfigError, from_dict, summary
from nitomatch.sports.football.identify import numbered, pools, slots, squad
from nitomatch.sports.football.lens import CameraModel, KnownPoint, look_at
from test_numbers import piece

EVERY = (5, 6, 7, 8, 9, 10, 11)


def config(per_side=None, referee=None, referee_colour=None, teams=None, **extra):
    match = {
        k: v
        for k, v in (("players_per_side", per_side), ("referee", referee), ("referee_colour", referee_colour))
        if v is not None
    }
    return from_dict(
        {
            "match": match,
            "cameras": [{"id": "cam1", "file": "a.mp4"}],
            "teams": teams
            or [{"id": "A", "name": "Blancs", "colour": "white"}, {"id": "B", "name": "Noirs", "colour": "black"}],
            **extra,
        }
    )


# ------------------------------------------------------------------------------------------- the match file


@pytest.mark.parametrize("per_side", EVERY)
def test_any_game_from_five_to_eleven_a_side_can_be_said(per_side):
    game = formats.of(config(per_side))
    assert game.said and game.players == per_side
    assert game.pitch.name == {5: "small", 6: "small", 7: "reduced", 8: "reduced", 9: "reduced"}.get(per_side, "full")
    assert game.play is game.pitch  # the thresholds of the actions are those of its pitch


@pytest.mark.parametrize("wrong", [4, 12, 0, "7", 7.5, True])
def test_another_number_of_players_is_refused_with_why(wrong):
    with pytest.raises(ConfigError, match="from 5 to 11"):
        config(wrong)


def test_a_referee_is_said_or_told_by_their_colour():
    assert not config().has_referee and config(referee_colour="yellow").has_referee  # as before
    said = config(referee=True)  # a referee whose colour is not known: nobody is set aside
    assert said.has_referee and formats.of(said).referee and formats.of(said).referee_colour is None
    assert formats.of(config(referee=True, referee_colour="yellow")).referee_colour == "yellow"
    gone = config(referee=False, referee_colour="yellow")  # no referee: a colour left in the file is not used
    assert not gone.has_referee and formats.of(gone).referee_colour is None
    with pytest.raises(ConfigError, match="true or false"):
        config(referee="yellow")
    assert "7-a-side, reduced pitch, no referee" in summary(config(7, referee=False))
    assert "a-side" not in summary(config())


def test_a_six_and_a_seven_a_side_match_file(tmp_path):
    """As an owner writes them by hand: six-a-side indoors without a referee, seven-a-side with one."""
    from nitomatch.sports.football.config import load

    for text, players, kind, referee in (
        ("match: {name: Indoor, players_per_side: 6, referee: false}", 6, "small", None),
        ("match: {name: Dimanche, players_per_side: 7, referee: true, referee_colour: yellow}", 7, "reduced", "yellow"),
    ):
        path = tmp_path / f"{players}.yaml"
        path.write_text(
            text + "\ncameras:\n  - {id: cam1, file: a.mp4}\nteams:\n  - {id: A, name: Rouges, size: 9}\n"
            "  - {id: B, name: Bleus}\n",
            encoding="utf-8",
        )
        loaded = load(path)
        game = formats.of(loaded)
        assert (game.players, game.pitch.name, game.referee_colour) == (players, kind, referee)
        assert (squad(loaded, "A"), squad(loaded, "B")) == (9, players)  # substitutes included; else a full side


# --------------------------------------------------------------------------------- nothing said: as before


def test_a_match_file_that_says_nothing_is_five_a_side_as_before():
    game = formats.of(config())
    assert (game.players, game.said, game.pitch.name, game.referee) == (5, False, "small", False)
    assert game.event_definitions(ev.DEFINITIONS) is ev.DEFINITIONS  # not a copy: the same file is written
    assert game.stat_definitions(st.DEFINITIONS) is st.DEFINITIONS and game.public() is None
    # full-size goals make a full-size pitch (its marks, who stands around it), with the thresholds of before
    big = formats.of(config(pitch={"goal_width_m": 7.32}))
    assert big.pitch.name == "full" and big.play.name == "small" and not big.said
    assert big.event_definitions(ev.DEFINITIONS) is ev.DEFINITIONS
    assert formats.of(None, 7.32).pitch.name == "full" and formats.of(None, 6.0).pitch.name == "small"
    # five-a-side said on a small pitch: the same thresholds too
    assert formats.of(config(5)).event_definitions(ev.DEFINITIONS) is ev.DEFINITIONS


def test_the_squad_follows_the_match_file_then_the_game():
    listed = [{"name": f"P{i}", "team": "A"} for i in range(3)]
    assert (squad(config(players=listed), "A"), squad(config(players=listed), "B")) == (3, 5)  # as before
    seven = config(7, players=listed)
    assert (squad(seven, "A"), squad(seven, "B")) == (7, 7)  # three named of a side of seven
    short = config(7, teams=[{"id": "A", "name": "Rouges", "size": 6}, {"id": "B", "name": "Bleus", "size": 12}])
    assert (squad(short, "A"), squad(short, "B")) == (6, 12)  # the owner's number wins: a short side, substitutes


@pytest.mark.parametrize(
    "per_side, size, kept", [(None, None, 5), (6, None, 6), (7, 10, 10), (8, None, 8), (11, 16, 16), (11, None, 11)]
)
def test_as_many_shirt_numbers_as_the_squad_has_players(per_side, size, kept):
    """Substitutes included: a side of 11 with 16 players keeps 16 numbers, not 11."""
    teams = [
        {"id": "A", "name": "Bleus", "colour": "blue", **({"size": size} if size else {})},
        {"id": "B", "name": "Violets", "colour": "purple"},
    ]
    c = config(per_side, teams=teams)
    pieces = [piece(n, 0, 10, (20, 30), (30, 30), number) for n, number in enumerate(range(1, 21))]
    pieces += [piece(100 + n, 20, 30, (20, 30), (30, 30), number) for n, number in enumerate(range(1, 21))]
    assert len(numbered(pieces, c)) == kept
    found = pools([piece(1, 0, 10, (0, 0), (1, 0), 7), piece(2, 0, 10, (0, 0), (1, 0), 9, team="B")], c)
    assert slots(c, found) == {"A": kept, "B": per_side or 5}


# ------------------------------------------------------------------------------------- the marks of a pitch


def test_only_a_full_size_pitch_has_the_detector_look_at_tiles():
    """The players far away are small on a full-size pitch only (the reduced one was not seen on a video yet)."""
    assert [formats.of(config(n)).pitch.tiles for n in EVERY] == [None] * 5 + [(3, 2)] * 2
    assert formats.of(config()).pitch.tiles is None and formats.pitch_of(None, 7.32).tiles == (3, 2)


def test_each_kind_of_pitch_has_its_marks_and_its_usual_size():
    small, reduced, full = (PitchSize(kind=k) for k in ("small", "reduced", "full"))
    assert small.nominal().values() == (30.0, 18.0, 3.0) and not small.marked() and len(small.landmarks(True)) == 11
    assert reduced.nominal().values() == (60.0, 45.0, 6.0) and reduced.marked() and not reduced.full()
    marks = reduced.landmarks(True)
    # the "foot à 8" pitch: an area 13 m deep reaching 10 m past each post, the spot at 9 m, a circle of 6 m
    assert marks["left 13 m area, top corner"] == pytest.approx((13.0, 9.5))
    assert marks["right 13 m area, bottom end"] == pytest.approx((60.0, 35.5))
    assert marks["right 9 m spot"] == pytest.approx((51.0, 22.5))
    assert marks["centre circle (6 m), left"] == pytest.approx((24.0, 22.5))
    assert reduced.lines(True)["left 13 m area line"] == ("x", pytest.approx(13.0))
    assert line_spans(reduced)["left 13 m area line"] == pytest.approx((9.5, 35.5))
    assert "left penalty area, top corner" not in marks and "left 13 m area, top corner" not in full.landmarks(True)
    assert full.nominal().values() == (100.0, 64.0, 7.32) and full.full() and len(full.landmarks(True)) == 37
    # nothing said: the goals tell, as before
    assert PitchSize(None, None, 7.32).full() and not PitchSize(None, None, 6.0).marked()
    assert PitchSize.of_match(config(8)).kind == "reduced" and PitchSize.of_match(config()).kind is None
    # every mark and line has its French label, and a mark keeps its place whatever the match file says later
    own_marks, own_lines = zip(*pitch.OWN.values())
    assert all(name in MARK_LABELS for marks in own_marks for name in marks)
    assert all(name in LINE_LABELS for lines in own_lines for name in lines)
    assert pitch.mark_terms("left 13 m area, top corner") and pitch.line_terms("right penalty area line")
    assert small.landmarks("any")["left 9 m spot"] == pytest.approx((9.0, 9.0))


def test_a_reduced_pitch_is_calibrated_on_its_own_marks():
    """A camera at the halfway line of a seven-a-side pitch whose size is not known, its corners not clicked (too
    far, or hidden): the areas and the centre circle hold the fit and give the size."""
    truth = PitchSize(58.0, 42.0, 6.0, "reduced")
    rotation, translation = look_at([29.0, -14.0, 9.0], [29.0, 20.0, 0.0])
    camera = CameraModel(1920, 1080, 0.45, 0.0, 0.0, rotation, translation)
    asked = PitchSize(kind="reduced")
    marks = truth.landmarks(True)
    pixels = camera.to_image(list(marks.values()))
    seen = {
        name: px
        for name, px in zip(marks, pixels)
        if np.isfinite(px).all() and 0 <= px[0] < 1920 and 0 <= px[1] < 1080 and "corner" not in name.split(",")[0]
    }
    assert sum("13 m area" in name for name in seen) >= 6 and "top-left corner" not in seen
    data = {"points": [{"name": name, "px": [float(px[0]), float(px[1])]} for name, px in seen.items()]}
    clicks = clicks_from(data, "cam1", 1920, 1080, None, asked)
    assert len(clicks.points) == len(seen)  # the page's clicks on the marks of a reduced pitch are all taken
    result = fit_clicks(clicks, asked)
    assert result.rms_px < 1.0 and result.size == pytest.approx((58.0, 42.0, 6.0), abs=0.5)
    drawn = preview(clicks, asked)
    assert drawn["size"]["length_m"] == pytest.approx(58.0, abs=0.5) and drawn["overlay"]["lines"]
    # a small pitch offers none of these marks
    assert not clicks_from(data, "cam1", 1920, 1080, None, PitchSize(kind="small")).points == clicks.points
    # ...and a file of clicks is read back with them, whatever the match file says then
    assert Clicks("cam1", 1920, 1080, points=[KnownPoint("left 9 m spot", (9.0, 21.0), (5.0, 5.0))]).count() == 1


def test_the_calibration_keeps_the_kind_of_pitch(tmp_path):
    from nitomatch.sports.football.pitch import Calibration

    rotation, translation = look_at([-2.0, -3.0, 5.0], [16.0, 11.0, 0.0])
    model = CameraModel(320, 180, 0.62, 0.0, 0.0, rotation, translation)
    Calibration("cam1", 60, 45, model, goal_width_m=6.0, kind="reduced").save(tmp_path / "a.json")
    Calibration("cam1", 60, 45, model, goal_width_m=6.0).save(tmp_path / "b.json")
    assert PitchSize.of(Calibration.load(tmp_path / "a.json")).marked()
    assert "pitch" not in json.loads((tmp_path / "b.json").read_text(encoding="utf-8"))  # as before
    assert not PitchSize.of(Calibration.load(tmp_path / "b.json")).marked()


# -------------------------------------------------------------------------- the thresholds of the actions


def test_the_thresholds_follow_the_game():
    six, seven, eight, eleven = (formats.of(config(n)).event_definitions(ev.DEFINITIONS) for n in (6, 7, 8, 11))
    # six-a-side indoors: the pitch and the thresholds of five-a-side
    assert six["players_per_side"] == 6
    assert {k: v for k, v in six.items() if k != "players_per_side"} == ev.DEFINITIONS
    # the players to see at a kick-off: six up to eight a side, then four in ten
    assert [formats.kickoff_seen(n) for n in range(5, 12)] == [6, 6, 6, 6, 7, 8, 9]
    assert (seven["kickoff_seen"], eight["kickoff_seen"], eleven["kickoff_seen"]) == (6, 6, 9)
    assert seven["shot_max_m"] == eight["shot_max_m"] == 28.0 and eleven["shot_max_m"] == 35.0
    assert seven["goal_zone_m"] == [13.0, 26.0] and eleven["goal_zone_m"] == [16.5, 40.32]
    assert ev.DEFINITIONS["shot_max_m"] == 20.0 and "goal_zone_m" not in ev.DEFINITIONS  # the base is not touched
    assert set(ev.DEFINITIONS) <= set(eleven)
    # the ball "near a goal": the five-a-side distances unless the game gives its own
    assert ev.near_goal(ev.DEFINITIONS, "goal_side_m") == ev.GOAL_SIDE_M == 8.0
    assert ev.near_goal(eleven, "goal_side_m") == 16.5 and ev.near_goal(seven, "goal_away_m") == 20.0
    # a goalkeeper's place: the penalty area of the pitch played on
    assert ev.goal_zone(ev.DEFINITIONS) == (4.0, 8.0) and ev.goal_zone(eleven) == (16.5, 40.32)
    standing = np.array([[[10.0, 32.0]], [[30.0, 32.0]]])  # 10 m and 30 m from the goal line, in front of goal
    assert ev.in_goal_zone(standing, 100.0, 64.0, eleven).ravel().tolist() == [True, False]
    assert not ev.in_goal_zone(standing, 100.0, 64.0).any()
    # the stats' time in goal: the goal area of a bigger pitch, where only who keeps goal stays twenty seconds
    game = formats.of(config(11))
    stats, keeper = game.stat_definitions(st.DEFINITIONS), game.keeper_definitions(st.DEFINITIONS)
    assert stats["goal_zone_m"] == [5.5, 18.32] and st.DEFINITIONS["goal_zone_m"] == [4.0, 8.0]
    assert formats.of(config(7)).stat_definitions(st.DEFINITIONS)["goal_zone_m"] == [4.0, 12.0]
    assert formats.of(config(6)).stat_definitions(st.DEFINITIONS) is st.DEFINITIONS
    times = np.arange(0, 30, 0.1)
    defender, goalkeeper = np.tile([10.0, 32.0], (300, 1)), np.tile([4.5, 26.0], (300, 1))
    assert not st.in_goal(times, defender, 100.0, 64.0, stats).any()  # in his penalty area: not keeping goal
    assert st.in_goal(times, goalkeeper, 100.0, 64.0, stats).all()
    assert not st.in_goal(times, goalkeeper, 100.0, 64.0).any()  # too far from the middle for five-a-side
    # who the goalkeeper of a team is, over the match: the one most often in the penalty area
    assert keeper["goal_zone_m"] == [16.5, 40.32] and st.in_goal(times, defender, 100.0, 64.0, keeper).all()


def test_who_may_be_out_of_their_half_at_a_kick_off():
    assert [ev.strays(seen) for seen in (6, 7, 8, 10)] == [0, 0, 1, 1]  # five-a-side, as before
    eleven = formats.of(config(11)).event_definitions(ev.DEFINITIONS)
    assert [ev.strays(seen, eleven) for seen in (13, 15, 16, 22)] == [1, 1, 2, 2]
    seven = formats.of(config(7)).event_definitions(ev.DEFINITIONS)
    assert [ev.strays(seen, seven) for seen in (7, 8, 14)] == [0, 1, 1]


@pytest.mark.parametrize("per_side", (5, 6, 7, 8, 11))
def test_a_kick_off_is_read_with_any_number_of_players(per_side):
    """Both sides in their own half, the ball still on the centre spot, then played: a kick-off. With too few
    players in sight, or three players in the wrong half, it is not one."""
    game = formats.of(config(per_side, pitch={"goal_width_m": game_goal(per_side)}))
    length, width, goal = game.pitch.size
    d = game.event_definitions(ev.DEFINITIONS)
    times = np.round(np.arange(0, 20, 0.1), 2)

    def match(hidden=0, strays=0, one_half=False):
        spread = np.linspace(0.15, 0.85, per_side) * width
        players = np.array([(length * 0.3, y) for y in spread] + [(length * 0.7, y) for y in spread])
        players[0] = (length / 2 - 1.0, width / 2)  # who takes it
        for k in range(1, 1 + strays):
            players[k, 0] = length * 0.75
        players = players[:, None].repeat(len(times), axis=1)
        players[2 * per_side - hidden :] = np.nan
        if one_half:  # while the ball lies there the picture holds the taker and the other side, less one player
            players[1:per_side, times < 12.5] = np.nan
            players[per_side] = np.nan
        ball = np.tile([length / 2, width / 2], (len(times), 1))
        played = times >= 12.0
        ball[played] = np.c_[length / 2 - 3.0 * (times[played] - 12.0), np.full(played.sum(), width / 2)]
        ids = [f"A{k + 1}" for k in range(per_side)] + [f"B{k + 1}" for k in range(per_side)]
        return ev.Match(
            times,
            ball,
            players,
            ids,
            ["A"] * per_side + ["B"] * per_side,
            [None] * (2 * per_side),
            set(),
            length,
            width,
            goal,
        )

    def taken(m):
        return ev.kickoffs(m, ev.defended_goal(m, d), d)

    assert taken(match())
    assert not taken(match(hidden=2 * per_side - d["kickoff_seen"] + 1))
    assert not taken(match(strays=3))
    # a camera that follows play shows one half of a big pitch (eleven-a-side test match: 11 of the 22 players)
    assert bool(taken(match(one_half=True))) == (per_side > 5)


def game_goal(per_side: int) -> float:
    return formats.pitch_of(per_side).size[2]


# ------------------------------------------------------------------------------------------- around the pitch


def test_the_public_behind_a_goal_line_by_kind_of_pitch():
    from nitomatch.sports.football.teams import on_sideline

    times = np.arange(0, 20, 0.5)
    behind = np.tile([0.3, 10.0], (len(times), 1))  # behind the goal line of a 60 x 45 m pitch, 9.5 m past a post
    assert on_sideline(behind, times, 45.0, 60.0, 6.0, formats.PITCHES["reduced"].keeper_beside_m)
    assert not on_sideline(behind, times, 45.0)  # a small pitch has walls there
    near_post = np.tile([0.3, 17.0], (len(times), 1))  # 2.5 m past a post: the goalkeeper's place
    assert not on_sideline(near_post, times, 45.0, 60.0, 6.0, formats.PITCHES["reduced"].keeper_beside_m)
    assert formats.PITCHES["small"].keeper_reach is None and not formats.PITCHES["small"].open_ends
    assert formats.PITCHES["full"].keeper_beside_m == 5.5 and formats.PITCHES["full"].keeper_reach == 1 / 3
    assert [formats.PITCHES[kind].assistants_m for kind in ("small", "reduced", "full")] == [None, None, 5.0]


def test_a_referee_is_set_aside_only_when_there_is_one(tmp_path):
    """Whites against blacks and somebody in blue. The match file gives the referee's colour: set aside. It says
    there is no referee: the blue is not looked for (a colour of no team, as without the key)."""
    from nitomatch.sports.football.teams import read, run
    from test_teams import BLACK, BLUE, WHITE, calibration, write_scene

    calib = calibration()
    scene = {1: ((10, 8), WHITE), 2: ((14, 9), BLACK), 3: ((20, 6), WHITE), 4: ((24, 12), BLACK), 5: ((6, 14), BLUE)}
    video = write_scene(tmp_path, calib, scene)

    def role_of_the_blue(match_file):
        game = formats.of(match_file, calib.goal_width_m)
        run(tmp_path / "tracks.csv", video, calib, match_file.teams, referee_colour=game.referee_colour, game=game)
        return read(tmp_path / "teams.csv")[5][0]["role"]

    assert role_of_the_blue(config(6, referee=True, referee_colour="blue")) == "referee"
    assert role_of_the_blue(config(referee_colour="blue")) == "referee"  # as before
    assert role_of_the_blue(config(6, referee=False, referee_colour="blue")) != "referee"
    assert role_of_the_blue(config(6, referee=True)) != "referee"  # colour not known


# ------------------------------------------------------------------------------------------------ the app


def test_a_six_and_a_seven_a_side_match_in_the_app(tmp_path):
    from nitomatch.sports.football.app import App
    from nitomatch.sports.football.config import load
    from test_app import project

    root = project(tmp_path)
    app = App(root)
    assert formats.table()["pitches"]["6"]["kind"] == "small" and formats.table()["pitches"]["7"]["kind"] == "reduced"
    six = app.create_match(
        {
            "name": "Indoor",
            "videos": ["videos/a.avi"],
            "game": {"players_per_side": 6, "referee": False, "referee_colour": "yellow"},
        }
    )
    seven = app.create_match(
        {
            "name": "Dimanche",
            "videos": ["videos/a.avi"],
            "game": {"players_per_side": 7, "referee": True, "referee_colour": "yellow"},
        }
    )
    written = yaml.safe_load((root / "matches" / six / "match.yaml").read_text(encoding="utf-8"))["match"]
    assert written["players_per_side"] == 6 and written["referee"] is False and "referee_colour" not in written
    info = app.match_info(seven)
    assert info["game"] == {
        "players_per_side": 7,
        "players": 7,
        "min": 5,
        "max": 11,
        "pitch": "reduced",
        "referee": True,
        "has_referee": True,
        "referee_colour": "yellow",
    }
    assert [t["squad"] for t in info["teams"]] == [7, 7] and app.match_info(six)["teams"][0]["squad"] == 6
    with pytest.raises(ValueError, match="from 5 to 11"):
        app.create_match({"name": "Trop", "videos": ["videos/a.avi"], "game": {"players_per_side": 12}})
    # the calibration page of the seven-a-side match offers the marks of a reduced pitch, with their labels
    state = app.calibration_state(seven, "cam1")
    assert state["size"]["full"] and state["size"]["kind"] == "reduced" and state["size"]["circle_m"] == 6.0
    assert (state["size"]["length_m"], state["size"]["goal_width_m"]) == (60.0, 6.0)
    assert any(m["name"] == "left 13 m area, top corner" for m in state["marks"]) and len(state["marks"]) == 25
    assert next(ln for ln in state["lines"] if ln["name"] == "left 13 m area line")["span"] == [9.5, 35.5]
    small = app.calibration_state(six, "cam1")["size"]
    assert not small["full"] and small["circle_m"] == 3.0 and len(app.calibration_state(six, "cam1")["marks"]) == 11
    # the composition changes the game; what it leaves unsaid stays unsaid in the match file
    teams = [{"id": t["id"], "name": t["name"]} for t in info["teams"]]
    info = app.save_composition(seven, {"teams": teams, "game": {"players_per_side": 8, "referee": False}})
    assert info["game"]["players_per_side"] == 8 and not info["game"]["has_referee"]
    assert load(root / "matches" / seven / "match.yaml").referee_colour is None
    before = (root / "matches" / "m1" / "match.yaml").read_text(encoding="utf-8")
    info = app.save_composition(
        "m1",
        {
            "teams": [{"id": "A", "name": "Blancs", "colour": "white"}, {"id": "B", "name": "Autres"}],
            "game": {"players_per_side": None, "referee": None, "referee_colour": ""},
        },
    )
    after = yaml.safe_load((root / "matches" / "m1" / "match.yaml").read_text(encoding="utf-8"))
    assert after["match"] == yaml.safe_load(before)["match"] == {"name": "Essai"}
    assert info["game"]["players_per_side"] is None and info["game"]["players"] == 5 and info["game"]["referee"] is None


def test_the_game_said_afterwards_asks_for_the_teams_again(tmp_path):
    """A match already analysed keeps its results while the match file says nothing of the game; once the owner
    says it, the composition changed: the teams and identities are to do again."""
    from nitomatch.sports.football.app import App
    from test_app import project

    root = project(tmp_path)
    app = App(root)
    assert app.mark_composition(app.config("m1"))  # the first time: written
    kept = (root / "runs" / "m1" / "composition.json").read_text(encoding="utf-8")
    assert "game" not in kept and not app.mark_composition(app.config("m1"))
    teams = [{"id": "A", "name": "Blancs", "colour": "white"}, {"id": "B", "name": "Autres"}]
    app.save_composition("m1", {"teams": teams, "game": {"players_per_side": 6, "referee": False}})
    changed = json.loads((root / "runs" / "m1" / "composition.json").read_text(encoding="utf-8"))
    assert changed["game"] == {"players_per_side": 6, "referee": False, "referee_colour": None}


def test_the_results_say_the_game_when_the_match_file_does():
    from nitomatch.sports.football.export import match_document

    said = match_document({}, 60.0, 45.0, [], game=formats.of(config(7, referee=True)).public())
    assert said["match"]["players_per_side"] == 7 and said["match"]["referee"] is True
    assert "players_per_side" not in match_document({}, 30.0, 18.0, [], game=formats.of(config()).public())["match"]
