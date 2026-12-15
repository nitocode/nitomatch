"""The statistics of a volleyball match, counted as on an official sheet from the events of match.json."""

import copy

import volleyball_story as story

from nitomatch.sports.volleyball import score, stats


def counted(events, corrections=()):
    events = score.correct(events, list(corrections))
    score.count(events)
    score.results(events)
    return events


def test_the_eight_points_of_the_official_clip():
    a, b = stats.teams(counted(story.story()))
    keys = ("points", "points_serving", "points_receiving", "opponent_errors", "errors")
    assert [a[key] for key in keys] == [6, 3, 3, 1, 1]
    assert [b[key] for key in keys] == [2, 0, 2, 1, 1]
    assert a["side_out"] == {"total": 3, "won": 3, "rate": 1.0}
    assert a["break_point"] == {"total": 5, "won": 3, "rate": 0.6}
    assert b["side_out"] == {"total": 5, "won": 2, "rate": 0.4}
    assert b["break_point"] == {"total": 3, "won": 0, "rate": 0.0}
    assert a["serve"] == {
        "total": 5,
        "aces": 1,
        "errors": 1,
        "ace_rate": 0.2,
        "error_rate": 0.2,
        "speed_kmh": None,
        "top_speed_kmh": None,
    }
    # B received five serves, one of them missed: four to play, one ace against, three that gave an attack
    assert b["reception"] == {"total": 4, "errors": 1, "good": 3, "good_rate": 0.75}
    assert a["reception"] == {"total": 3, "errors": 0, "good": 3, "good_rate": 1.0}


def test_the_attack_as_fivb_counts_it():
    a, b = stats.teams(counted(story.story()))
    attack = a["attack"]
    assert (attack["total"], attack["kills"], attack["errors"], attack["blocked"]) == (4, 4, 0, 0)
    assert (attack["efficiency"], attack["kill_rate"]) == (1.0, 1.0)
    assert attack["first_ball"] == {"total": 3, "won": 3, "rate": 1.0}
    assert attack["transition"] == {"total": 1, "won": 1, "rate": 1.0}  # the kill after the dig
    assert attack["by_zone"]["left"] == {"total": 2, "kills": 2, "errors": 0, "blocked": 0, "efficiency": 1.0}
    assert attack["by_zone"]["back"] == {"total": 0, "kills": 0, "errors": 0, "blocked": 0, "efficiency": None}
    theirs = b["attack"]
    assert (theirs["total"], theirs["kills"], theirs["errors"], theirs["efficiency"]) == (3, 1, 1, 0.0)
    assert theirs["by_zone"]["right"]["efficiency"] == -1.0
    assert theirs["transition"] == {"total": 0, "won": 0, "rate": None}
    assert a["set"] == {"total": 4, "distribution": {"left": 2, "middle": 1, "right": 1, "back": 0}}
    assert b["block"] == {"total": 2, "points": 0, "touches": 2}
    assert (a["dig"], b["dig"]) == ({"total": 1}, {"total": 0})
    assert (a["runs"], b["runs"]) == ({"longest": 3}, {"longest": 1})
    assert a["touches_per_rally"] == 2.12  # 17 touches in 8 rallies


def test_blocked_attacks_and_kill_blocks():
    script = [("A1", "serve"), ("B2", "reception"), ("B3", "set", "left"), ("B4", "attack", "left"), ("A5", "block")]
    events = story.play(1, 10, "A", "A", "block", script) + story.play(2, 30, "A", "A", "block", [])
    a, b = stats.teams(counted(events))
    assert b["attack"]["blocked"] == 1 and b["attack"]["efficiency"] == -1.0
    assert a["block"] == {"total": 2, "points": 2, "touches": 1}  # one of the two was added by hand: no touch
    assert a["serve"]["total"] == 2 and a["break_point"]["won"] == 2


def test_short_medium_and_long_rallies():
    bands = stats.definitions()
    assert (bands["rally_short_s"], bands["rally_long_s"], bands["run_points"]) == (5, 10, 4)
    assert "kills" in bands["attack_efficiency"]
    a, b = stats.teams(counted(story.weak_against_strong()))
    lengths = a["rallies"]
    assert lengths["long"] == {"total": 6, "won": 0, "rate": 0.0}  # the six rallies of ten touches, 12 s each
    assert lengths["short"]["total"] + lengths["medium"]["total"] + lengths["long"]["total"] == 54
    assert b["rallies"]["long"]["rate"] == 1.0
    assert lengths["medium"]["total"] == 11  # five and six touches, one second apart: 5 s and 6 s


def test_free_balls_aces_and_transition():
    a, b = stats.teams(counted(story.weak_against_strong()))
    assert (a["free_balls"], b["free_balls"]) == (6, 0)
    assert a["reception"] == {"total": 28, "errors": 6, "good": 16, "good_rate": 0.571}
    assert (b["serve"]["aces"], b["serve"]["ace_rate"]) == (6, 0.214)
    assert (a["serve"]["errors"], a["serve"]["error_rate"]) == (8, 0.308)
    assert (a["attack"]["errors"], a["attack"]["blocked"], a["attack"]["efficiency"]) == (5, 5, -0.182)
    assert a["attack"]["transition"] == {"total": 6, "won": 0, "rate": 0.0}
    assert b["attack"]["transition"] == {"total": 12, "won": 12, "rate": 1.0}
    assert b["attack"]["first_ball"] == {"total": 18, "won": 12, "rate": 0.667}
    assert b["set"]["distribution"] == {"left": 18, "middle": 6, "right": 6, "back": 0}
    assert b["block"]["points"] == 5 and b["opponent_errors"] == 13


def test_a_set_takes_the_zone_of_its_attack():
    script = [("B1", "serve"), ("A2", "reception"), ("A3", "set"), ("A4", "attack", "back")]
    a, _ = stats.teams(counted(story.play(1, 10, "B", "A", "kill", script)))
    assert a["set"]["distribution"] == {"left": 0, "middle": 0, "right": 0, "back": 1}


def test_a_reception_that_goes_nowhere_is_an_error():
    events = story.play(1, 10, "A", "A", "out", [("A1", "serve"), ("B2", "reception")])
    events += story.play(2, 30, "A", "A", "ball_down", [("A1", "serve"), ("B2", "reception"), ("B3", "set")])
    _, b = stats.teams(counted(events))
    assert b["reception"] == {"total": 2, "errors": 1, "good": 0, "good_rate": 0.0}
    assert stats.players(counted(events), ["B2"])["B2"]["reception"] == {"total": 2, "errors": 1}


def test_speeds_of_serves_and_attacks():
    events = story.story()
    serves = [e for e in events if e["type"] == "touch" and e["kind"] == "serve" and e["team"] == "A"]
    for touch, speed in zip(serves, (60.0, 72.5, None, 80.0, 91.0)):
        touch["speed_kmh"] = speed
    a, b = stats.teams(counted(events))
    assert (a["serve"]["speed_kmh"], a["serve"]["top_speed_kmh"]) == (75.9, 91.0)
    assert (b["serve"]["speed_kmh"], a["attack"]["speed_kmh"], a["attack"]["top_speed_kmh"]) == (None, None, None)


def test_what_does_not_count():
    whole = stats.teams(counted(story.story()))
    events = story.story() + story.play(9, 140, "A", None, "unknown", [("A1", "serve"), ("B2", "reception")])
    events += story.play(10, 160, "B", "B", "kill", [("B1", "serve"), ("A2", "reception")], ignored=True)
    assert stats.teams(counted(events)) == whole
    # the owner sets the third point aside: its touches go with it
    a, b = stats.teams(counted(story.story(), [{"t": 45, "set": {"ignored": True}}]))
    assert (a["points"], a["attack"]["total"], b["block"]["touches"], b["serve"]["total"]) == (5, 3, 1, 2)
    # nothing to count: no rate is invented
    empty, _ = stats.teams([])
    assert empty["points"] == 0 and empty["side_out"] == {"total": 0, "won": 0, "rate": None}
    assert empty["attack"]["efficiency"] is None and empty["touches_per_rally"] is None


def test_the_statistics_leave_the_events_alone():
    events = story.story()
    before = copy.deepcopy(events)
    stats.teams(events)
    stats.players(events, ["A4"])
    assert events == before  # the results of the touches are worked out on a copy


def test_what_the_players_ran_and_jumped_is_summed_per_team():
    movement = {
        "A1": {"distance_m": 310.4, "jumps": 12},
        "A2": {"distance_m": 250.0, "jumps": None},
        "B1": {"distance_m": 99.96, "jumps": 3},
    }
    a, b = stats.teams(counted(story.story()), movement)
    assert (a["distance_m"], a["jumps"], b["distance_m"], b["jumps"]) == (560.4, 12, 100.0, 3)
    a, b = stats.teams(counted(story.story()))
    assert (a["distance_m"], a["jumps"]) == (None, None)


def test_what_each_player_did():
    players = stats.players(counted(story.story()), ["A1", "A4", "A6", "B2", "B4", "B6", "B8"])
    assert list(players) == ["A1", "A4", "A6", "B2", "B4", "B6", "B8"]
    hitter = players["A4"]
    assert hitter["touches"] == {"serve": 0, "reception": 0, "set": 0, "attack": 2, "block": 0, "dig": 0, "other": 0}
    assert (hitter["points"], hitter["kills"], hitter["aces"], hitter["blocks"], hitter["errors"]) == (2, 2, 0, 0, 0)
    assert hitter["attack"] == {"total": 2, "kills": 2, "errors": 0, "blocked": 0, "efficiency": 1.0}
    assert players["A1"]["serve"] == {"total": 4, "aces": 0, "errors": 1} and players["A1"]["errors"] == 1
    assert (players["A6"]["points"], players["A6"]["aces"], players["A6"]["kills"]) == (2, 1, 1)
    assert players["B2"]["reception"] == {"total": 4, "errors": 1}
    assert players["B4"]["attack"] == {"total": 2, "kills": 0, "errors": 1, "blocked": 0, "efficiency": -0.5}
    assert players["B6"]["touches"]["block"] == 2 and players["B6"]["blocks"] == 0
    assert players["B8"]["touches"] == dict.fromkeys(stats.PLAYER_KINDS, 0)
    assert players["B8"]["attack"]["efficiency"] is None


def test_a_free_ball_is_another_touch_for_its_player():
    players = stats.players(counted(story.weak_against_strong()), ["A5", "B6"])
    assert players["A5"]["touches"]["other"] == 6
    assert (players["B6"]["blocks"], players["B6"]["points"]) == (5, 5)
