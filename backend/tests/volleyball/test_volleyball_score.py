"""The owner's corrections and the running score of a volleyball match, on the events of match.json."""

import copy

import volleyball_story as story

from nitomatch.sports.volleyball import score


def rallies(events):
    return [e for e in events if e["type"] == "rally"]


def touches(events, number=None):
    return [e for e in events if e["type"] == "touch" and number in (None, e["rally"])]


def points(winners, **more):
    """Rallies with only a winner, one every 20 seconds."""
    events = []
    for number, winner in enumerate(winners, 1):
        events += story.play(number, 20.0 * number, None, winner, "unknown", [], **more)
    return events


def test_the_eight_points_of_the_official_clip_are_counted():
    events = score.correct(story.story(), [])
    counted = score.count(events)
    assert counted == {"points": {"A": 6, "B": 2}, "sets": [{"A": 6, "B": 2}], "sets_won": {"A": 0, "B": 0}}
    assert [r["winner"] for r in rallies(events)] == list("ABAAABAA")
    assert [r["score_after"] for r in rallies(events)][:3] == [{"A": 1, "B": 0}, {"A": 1, "B": 1}, {"A": 2, "B": 1}]
    assert rallies(events)[-1]["score_after"] == {"A": 6, "B": 2}
    assert {r["set"] for r in rallies(events)} == {1}


def test_the_owner_changes_who_won():
    found = story.story()
    before = copy.deepcopy(found)
    events = score.correct(found, [{"t": 10.4, "set": {"winner": "B"}}])
    assert found == before  # the events given are left as they are
    first = rallies(events)[0]
    assert (first["winner"], first["reason"], first["by"]) == ("B", "unknown", None)
    assert first["confident"] and first["reviewed"]
    assert score.count(events)["points"] == {"A": 5, "B": 3}
    # the same winner said again keeps what was found
    same = rallies(score.correct(found, [{"t": 10, "set": {"winner": "A"}}]))[0]
    assert (same["reason"], same["by"], same["reviewed"]) == ("kill", "A4", True)


def test_the_owner_says_why_and_who_served():
    events = score.correct(story.story(), [{"t": 110, "set": {"winner": "B", "reason": "block", "serving": "A"}}])
    seventh = rallies(events)[6]
    assert (seventh["winner"], seventh["reason"], seventh["serving"], seventh["by"]) == ("B", "block", "A", None)
    # a reason alone: the player is found again from the touches
    events = score.correct(story.story(), [{"t": 10, "set": {"reason": "blocked_out"}}])
    score.results(events)
    assert (rallies(events)[0]["reason"], rallies(events)[0]["by"]) == ("blocked_out", "A4")


def test_a_rally_set_aside_counts_for_nothing_but_stays():
    events = score.correct(story.story(), [{"t": 30, "set": {"ignored": True}}])
    assert len(rallies(events)) == 8
    assert rallies(events)[1]["ignored"] is True and rallies(events)[1]["id"] == 2
    assert score.count(events)["points"] == {"A": 6, "B": 1}
    assert rallies(events)[1]["score_after"] is None
    back = score.correct(events, [{"t": 30, "set": {"ignored": False}}])
    assert "ignored" not in rallies(back)[1]


def test_a_rally_the_owner_adds():
    events = score.correct(story.story(), [{"t": 20, "add": {"end": 26.5, "winner": "B", "reason": "kill"}}])
    found = rallies(events)
    assert [r["id"] for r in found] == list(range(1, 10))
    added = found[1]
    assert (added["t"], added["end_t"], added["duration_s"]) == (20, 26.5, 6.5)
    assert (added["source"], added["reviewed"], added["confident"], added["touches"]) == ("user", True, True, 0)
    assert (added["winner"], added["reason"], added["serving"]) == ("B", "kill", None)
    # the rallies after it are numbered again and their touches follow
    assert {t["rally"] for t in touches(events) if 30 <= t["t"] < 40} == {3}
    assert score.count(events)["points"] == {"A": 6, "B": 3}
    assert added["serving"] == "A"  # nobody saw the serve: the winner of the rally before serves
    # an added rally is corrected like any other, by its start
    again = score.correct(events, [{"t": 20, "set": {"winner": "A"}}])
    assert rallies(again)[1]["winner"] == "A"


def test_a_moved_start_or_end_moves_the_touches():
    # the fifth rally (75 to 83 s, eight touches one second apart) starts later and ends earlier
    events = score.correct(story.story(), [{"t": 75, "set": {"start": 77.5, "end": 80}}])
    fifth = rallies(events)[4]
    assert (fifth["t"], fifth["end_t"], fifth["duration_s"], fifth["found_t"]) == (77.5, 80, 2.5, 75)
    assert [t["t"] for t in touches(events, 5)] == [78, 79, 80]  # 80.5 would still be in, 81 is not
    score.results(events)
    assert fifth["touches"] == 3
    # the correction goes on naming the rally by the start it was found at, or by the new one
    again = score.correct(events, [{"t": 75, "set": {"winner": "B"}}, {"t": 77.5, "set": {"serving": "B"}}])
    assert (rallies(again)[4]["winner"], rallies(again)[4]["serving"]) == ("B", "B")
    both = score.correct(story.story(), [{"t": 75, "set": {"start": 70}}, {"t": 75, "set": {"winner": "B"}}])
    assert (rallies(both)[4]["t"], rallies(both)[4]["winner"]) == (70, "B")


def test_a_rally_stretched_over_the_next_one_takes_only_what_is_not_held():
    # the first rally (10 to 14 s) now ends at 31: the serve of the second (30 s) stays with the second
    events = score.correct(story.story(), [{"t": 10, "set": {"end": 31}}])
    assert [t["kind"] for t in touches(events, 2)] == ["serve"]
    assert len(touches(events, 1)) == 4


def test_the_owner_corrects_a_touch():
    corrections = [
        {"touch": 12.1, "set": {"kind": "other"}},  # the set of the first rally
        {"touch": 13, "set": {"player": "A7"}},
        {"touch": 49, "set": {"ignored": True}},  # the block of the third rally
        {"touch": 62, "set": {"player": "A9", "kind": "dig"}},  # B's set given to a player of A
        {"touch": 200, "set": {"kind": "attack"}},  # no touch there
    ]
    events = score.correct(story.story(), corrections)
    first = touches(events, 1)
    assert (first[2]["kind"], first[3]["player"], first[3]["team"]) == ("other", "A7", "A")
    assert [t["kind"] for t in touches(events, 3)] == ["serve", "reception", "set", "attack"]
    moved = touches(events, 4)[2]
    assert (moved["player"], moved["team"], moved["kind"]) == ("A9", "A", "dig")
    assert len(touches(events)) == len(touches(story.story())) - 1


def test_what_matches_nothing_is_skipped():
    found = story.story()
    corrections = [
        {"t": 500, "set": {"winner": "B"}},
        {"t": 12, "set": {"winner": "C", "reason": "magic", "serving": "nobody"}},
        {"t": 20, "add": {"end": 15, "winner": "A"}},
        {"set": {"winner": "B"}},
        {"t": "ten", "set": {"winner": "B"}},
        "nonsense",
        {},
    ]
    events = score.correct(found, corrections)
    assert [r["winner"] for r in rallies(events)] == list("ABAAABAA")
    assert rallies(events)[0]["reason"] == "kill"
    assert score.correct(found, None) == score.correct(found, [])


def test_a_set_ends_at_25_two_points_clear():
    events = points("A" * 24 + "B" * 24 + "AB" + "BB" + "A")
    counted = score.count(events)
    assert counted["sets"] == [{"A": 25, "B": 27}, {"A": 1, "B": 0}]
    assert counted["sets_won"] == {"A": 0, "B": 1}
    assert counted["points"] == {"A": 26, "B": 27}
    assert [r["set"] for r in rallies(events)][-2:] == [1, 2]
    assert rallies(events)[-1]["score_after"] == {"A": 1, "B": 0}


def test_the_last_set_and_the_beach():
    indoor = score.count(points(("A" * 25) * 2 + ("B" * 25) * 2 + "A" * 15 + "B"))
    assert indoor["sets"][-2:] == [{"A": 15, "B": 0}, {"A": 0, "B": 1}]
    assert indoor["sets_won"] == {"A": 3, "B": 2}
    beach = score.count(points("A" * 21 + "B" * 21 + "A" * 15), "beach")
    assert beach["sets"] == [{"A": 21, "B": 0}, {"A": 0, "B": 21}, {"A": 15, "B": 0}]
    assert beach["sets_won"] == {"A": 2, "B": 1}


def test_no_set_is_invented():
    assert score.count([]) == {"points": {"A": 0, "B": 0}, "sets": [], "sets_won": {"A": 0, "B": 0}}
    unknown = points("A", ignored=True) + story.play(2, 60, "A", None, "unknown", [])
    assert score.count(unknown)["sets"] == []
    assert [r["score_after"] for r in rallies(unknown)] == [None, None]


def test_who_serves_when_nobody_said():
    events = story.play(1, 10, None, "B", "kill", [("A1", "serve"), ("B2", "reception")])
    events += story.play(2, 30, None, "A", "unknown", [])
    events += story.play(3, 50, None, "A", "unknown", [])
    score.count(events)
    assert [r["serving"] for r in rallies(events)] == ["A", "B", "A"]


def test_each_touch_is_told_how_it_ended():
    events = score.correct(story.story(), [])
    score.results(events)
    ended = {(t["rally"], t["player"], t["kind"]): t["result"] for t in touches(events) if t["result"] != "continue"}
    assert ended == {
        (1, "A4", "attack"): "point",
        (2, "A1", "serve"): "error",
        (3, "A5", "attack"): "point",  # the block touched it: still a kill
        (4, "B4", "attack"): "error",
        (5, "A4", "attack"): "point",  # out off the block
        (6, "B5", "attack"): "point",
        (7, "A6", "attack"): "point",
        (8, "A6", "serve"): "point",
        (8, "B2", "reception"): "error",  # an ace the receiver touched
    }
    found = rallies(events)
    assert [r["touches"] for r in found] == [4, 1, 5, 4, 8, 4, 4, 2]
    assert [r["server"] for r in found] == ["B1", "A1", "B1", "A1", "A1", "A1", "B5", "A6"]
    assert found[7]["by"] == "A6"  # the story does not say who served the ace: the serve does


def test_a_block_that_scores_and_a_ball_sent_out():
    script = [("A1", "serve"), ("B2", "reception"), ("B3", "set"), ("B4", "attack"), ("A5", "block")]
    events = story.play(1, 10, "A", "A", "block", script)
    events += story.play(2, 30, "A", "A", "out", [("A1", "serve"), ("B2", "reception"), ("B3", "set")])
    events += story.play(3, 50, "A", "A", "ball_down", [("A1", "serve"), ("B2", "reception")])
    events += story.play(4, 70, "A", "A", "ball_down", [("A1", "serve"), ("B2", "reception"), ("B3", "set")])
    events += story.play(5, 90, "A", None, "unknown", [("A1", "serve"), ("B2", "reception")])
    score.results(events)
    assert [t["result"] for t in touches(events, 1)] == ["continue", "continue", "continue", "blocked", "point"]
    assert rallies(events)[0]["by"] == "A5"
    assert [t["result"] for t in touches(events, 2)] == ["continue", "continue", "error"]
    assert [t["result"] for t in touches(events, 3)] == ["continue", "error"]  # a reception that goes nowhere
    assert [t["result"] for t in touches(events, 4)] == ["continue", "continue", "continue"]
    assert [t["result"] for t in touches(events, 5)] == ["continue", None]  # nobody knows how it ended
