import pytest
import yaml

from nitomatch.sports.football.config import TEMPLATE, ConfigError, from_dict, load, new, parse_clock, summary


def minimal(**extra):
    data = {
        "cameras": [{"id": "cam1", "file": "a.mp4"}],
        "teams": [{"id": "A", "name": "Whites", "colour": "white"}, {"id": "B", "name": "Blacks"}],
    }
    data.update(extra)
    return data


def test_template_is_a_valid_match_file():
    config = load(TEMPLATE)
    assert len(config.cameras) == 2 and config.cameras[1].offset_s is None  # empty = to compute
    assert len(config.players_of("A")) == 5
    assert config.team("B").goalkeeper == "fixed"
    assert config.known.score == {"A": 2, "B": 1}
    assert config.known.goals[0].t == 220.0
    assert "team A 'Whites'" in summary(config)


def test_only_cameras_and_teams_are_required(tmp_path):
    config = from_dict(minimal(), base=tmp_path)
    assert config.cameras[0].file == tmp_path / "a.mp4"
    assert config.cameras[0].offset_s == 0.0
    assert config.pitch.length_m is None and config.players == []  # unknown pitch: calibrate estimates it


def test_pitch_size_can_be_partly_known(tmp_path):
    config = from_dict(minimal(pitch={"length_m": 32, "width_m": None}), base=tmp_path)
    assert (config.pitch.length_m, config.pitch.width_m, config.pitch.goal_width_m) == (32, None, None)
    assert "estimate" in summary(config)


def test_new_copies_the_template(tmp_path):
    target = new(tmp_path / "m" / "match.yaml")
    assert yaml.safe_load(target.read_text(encoding="utf-8"))["teams"][0]["id"] == "A"
    with pytest.raises(ConfigError):
        new(target)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"cameras": []}, "at least one camera"),
        ({"teams": [{"id": "A"}]}, "exactly 2 teams"),
        ({"players": [{"name": "Sam", "team": "C"}]}, "not a team id"),
        ({"players": [{"name": "Sam", "team": "A"}, {"name": "Sam", "team": "B"}]}, "same name"),
        (
            {"players": [{"name": "Sam", "team": "A", "number": 7}, {"name": "Léo", "team": "A", "number": 7}]},
            "same number",
        ),
        ({"players": [{"name": "Sam", "team": "A", "goalkeeper": True}]}, "use goalkeeper: fixed"),
        ({"pitch": {"length_m": -3}}, "greater than 0"),
        ({"known": {"score": {"A": 1}}}, "one number per team"),
        ({"known": {"score": {"A": 0, "B": 1}, "goals": [{"team": "A"}]}}, "score says 0"),
        ({"known": {"goals": [{"team": "A", "scorer": "Nobody"}]}}, "not in players"),
    ],
)
def test_mistakes_are_explained(change, message):
    with pytest.raises(ConfigError, match=message):
        from_dict(minimal(**change))


def test_fixed_goalkeeper_is_one_player_at_most():
    data = minimal(players=[{"name": "Sam", "team": "B"}])
    data["teams"][1]["goalkeeper"] = "fixed"
    from_dict(data)  # who it is can stay unsaid: the video finds them
    data["players"] = [
        {"name": "Sam", "team": "B", "goalkeeper": True},
        {"name": "Léo", "team": "B", "goalkeeper": True},
    ]
    with pytest.raises(ConfigError, match="one player only"):
        from_dict(data)


def test_a_fixed_goalkeeper_and_a_team_without_colour_need_no_players_list():
    data = minimal()
    data["teams"][1].update(goalkeeper="fixed")  # team B: no colour (odd shirts), always the same goalkeeper
    config = from_dict(data)
    assert config.team("B").colour is None and config.team("B").goalkeeper == "fixed"


def test_clock_parsing():
    assert parse_clock("02:51") == 171
    assert parse_clock("1:02:03") == 3723
    assert parse_clock(42) == 42.0 and parse_clock(None) is None
    with pytest.raises(ConfigError):
        parse_clock("2 min")


def test_goals_known_in_advance_need_only_a_time():
    """Optional facts before the analysis: a goal can be just its time (the analysis finds the team), or its team."""
    config = from_dict(minimal(known={"goals": ["12:30", {"t": 95, "team": "A"}, {"team": "B"}]}))
    assert [(g.t, g.team) for g in config.known.goals] == [(750.0, None), (95.0, "A"), (None, "B")]
    with pytest.raises(ConfigError, match="its time"):
        from_dict(minimal(known={"goals": [{"scorer": None}]}))


def test_the_play_can_start_after_the_video():
    """The ball kicked around before the kick-off: the play starts at 0:10, nothing before is counted."""
    config = from_dict(minimal(known={"start": "00:10"}))
    assert (config.known.start, config.known.end) == (10.0, None) and "play: from 10 s" in summary(config)
    assert from_dict(minimal()).known.start is None
    with pytest.raises(ConfigError, match="after its start"):
        from_dict(minimal(known={"start": "05:00", "end": "04:00"}))


def test_the_play_in_each_camera_s_own_time():
    """A camera started 3 minutes before the other: the kick-off is 3 minutes later in its video."""
    data = minimal(known={"start": "03:55", "end": "60:07"})
    data["cameras"] = [
        {"id": "cam1", "file": "a.mp4", "offset_s": 0.0},
        {"id": "cam2", "file": "b.mp4", "offset_s": -183.0},
    ]
    config = from_dict(data)
    assert config.play_of("cam1") == (235.0, 3607.0)
    assert config.play_of("cam2") == (418.0, 3790.0)
    assert from_dict(minimal()).play_of("cam1") == (None, None)


def test_the_owners_corrections_of_the_actions():
    """known.corrections: what the owner saw at one moment (a goal, a shot, a pass), by its time in the interface."""
    players = [{"name": "Sam", "team": "A"}, {"name": "Alex", "team": "A"}, {"name": "Tom", "team": "B"}]
    config = from_dict(
        minimal(
            players=players,
            known={
                "corrections": [
                    {"t": "10:11", "goal": "Sam", "assist": "Alex"},
                    {"t": "19:48", "shot": True, "on_target": True, "saved": True},
                    {"t": 65, "shot": "Sam", "saved_by": "Tom"},
                    {"t": "37:32", "pass": "Tom", "to": "Sam"},
                    {"t": "5:00", "goal": True, "assist": False},
                ]
            },
        )
    )
    c = config.known.corrections
    assert (c[0].t, c[0].kind, c[0].player, c[0].assist) == (611.0, "goal", "Sam", "Alex")
    assert (c[1].kind, c[1].player, c[1].on_target, c[1].saved) == ("shot", None, True, True)
    assert (c[2].t, c[2].on_target, c[2].saved_by) == (65.0, True, "Tom")
    assert (c[3].kind, c[3].player, c[3].to) == ("pass", "Tom", "Sam")
    assert c[4].player is None and c[4].no_assist and "corrections of the owner: 5" in summary(config)
    for wrong, message in [
        ({"goal": "Sam"}, "give its time"),
        ({"t": "1:00"}, "one of goal, shot, pass"),
        ({"t": "1:00", "goal": "Nobody"}, "not in players"),
        ({"t": "1:00", "pass": True}, "say who passed"),
        ({"t": "1:00", "shot": True, "on_target": False, "saved_by": "Tom"}, "not saved"),
    ]:
        with pytest.raises(ConfigError, match=message):
            from_dict(minimal(players=players, known={"corrections": [wrong]}))


def test_the_corrections_the_interface_writes_go_back_and_forth():
    """An action that did not happen, a goal to add, who intercepted or saved: read from the match file, and
    written back the same (`correction_entry`), with an action's own time kept to the tenth."""
    from nitomatch.sports.football.config import correction_entry, known_marks

    players = [{"name": "Sam", "team": "A"}, {"name": "Alex", "team": "A"}, {"name": "Tom", "team": "B"}]
    written = [
        {"t": "10:11", "goal": "Sam", "assist": "Alex"},
        {"t": "05:00", "goal": True, "assist": False},
        {"t": 612.3, "none": "shot"},
        {"t": "31:10", "goal": True, "team": "B", "new": True},
        {"t": 75.4, "interception": "Tom"},
        {"t": "01:16", "save": "Tom"},
        {"t": "19:48", "shot": True, "on_target": True, "saved": True},
        {"t": "20:02", "shot": "Sam", "on_target": True, "saved_by": "Tom"},
        {"t": "1:41:05", "pass": "Tom", "to": "Sam"},
    ]
    config = from_dict(minimal(players=players, known={"corrections": written}))
    c = config.known.corrections
    assert (c[2].t, c[2].kind, c[2].what) == (612.3, "none", "shot")
    assert (c[3].kind, c[3].player, c[3].team, c[3].new) == ("goal", None, "B", True)
    assert (c[4].kind, c[4].player, c[5].kind, c[5].t) == ("interception", "Tom", "save", 76.0)
    assert [correction_entry(x) for x in c] == written
    marks = known_marks(config.known)
    assert len(set(marks["corrections"])) == len(written)
    other = from_dict(minimal(players=players, known={"score": {"A": 1, "B": 0}, "corrections": written[:1]}))
    assert known_marks(other.known)["corrections"] == marks["corrections"][:1]
    assert known_marks(other.known)["facts"] != marks["facts"]
    for wrong, message in [
        ({"t": "1:00", "none": "corner"}, "one of goal, shot"),
        ({"t": "1:00", "goal": True, "new": True}, "needs who scored"),
        ({"t": "1:00", "goal": True, "team": "C", "new": True}, "not a team id"),
        ({"t": "1:00", "save": "Nobody"}, "not in players"),
    ]:
        with pytest.raises(ConfigError, match=message):
            from_dict(minimal(players=players, known={"corrections": [wrong]}))
