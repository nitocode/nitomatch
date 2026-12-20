"""The moments of a volleyball match worth showing again: long rallies and points that stand out."""

import pytest
import volleyball_story as story

from nitomatch.sports.volleyball import highlights, score, stats


def counted(events):
    events = score.correct(events, [])
    score.count(events)
    score.results(events)
    return events


def by_rally(moments):
    return {moment["rally"]: moment for moment in moments}


def test_the_moments_of_the_official_clip():
    moments = highlights.pick(counted(story.story()), "women", {"A6": "Léa"})
    found = by_rally(moments)
    assert [m["t"] for m in moments] == sorted(m["t"] for m in moments)
    assert set(moments[0]) == {"id", "kind", "rally", "t", "end_t", "score", "title", "why"}
    # a missed serve and an attack hit out are no moments
    assert 2 not in found and 4 not in found
    # the rally with a dig and three crossings of the net is the best one
    long = found[5]
    assert long["kind"] == "long_rally" and long["score"] == max(m["score"] for m in moments)
    assert (long["id"], long["t"], long["end_t"]) == ("rally-5", 73.0, 85.5)  # 2 s before the serve, 2.5 s after
    assert long["title"] == {"en": "Long rally", "fr": "Long échange"}
    assert long["why"]["en"] == (
        "8.0 s of play, 8 touches and 3 crossings of the net, won by Team A. Score after the point: 4-1."
    )
    assert long["why"]["fr"].startswith("8,0 s de jeu, 8 touches et 3 passages du filet, gagné par l'équipe A.")
    ace = found[8]
    assert (ace["kind"], ace["title"]) == ("ace", {"en": "Ace by Léa", "fr": "Ace de Léa"})
    assert ace["why"]["fr"].endswith("Score après le point : 6-2.")
    assert found[1]["title"]["en"] == "Kill by A4" and found[1]["why"]["fr"].startswith("L'équipe A marque")
    assert all(0 < m["score"] <= 1 for m in moments)


def test_a_moment_never_starts_before_the_video():
    events = counted(story.play(1, 0.8, "A", "A", "ace", [("A1", "serve")]))
    (moment,) = highlights.pick(events)
    assert (moment["t"], moment["end_t"]) == (0.0, 4.3)
    assert moment["title"]["en"] == "Ace by A1"  # nobody said who: the serve tells


def test_a_kill_after_a_dig_and_a_kill_block():
    dig = [("A1", "serve"), ("B2", "reception"), ("B4", "attack"), ("A2", "dig"), ("A3", "set"), ("A4", "attack")]
    stuffed = [("A1", "serve"), ("B2", "reception"), ("B3", "set"), ("B4", "attack"), ("A5", "block")]
    events = story.play(1, 10, "A", "A", "kill", dig) + story.play(2, 40, "A", "A", "block", stuffed)
    found = by_rally(highlights.pick(counted(events), names={"A": "Levallois", "A5": "Maya"}))
    assert found[1]["kind"] == "save"
    assert found[1]["title"]["fr"] == "Défense, puis attaque gagnante de A4"
    assert found[1]["why"]["en"].startswith("Levallois digs the attack and scores on the counter-attack.")
    assert found[2]["kind"] == "block" and found[2]["title"]["en"] == "Kill block by Maya"
    assert found[1]["score"] == 0.68  # 6 s, two crossings, a kill after a dig
    assert found[2]["score"] == 0.65  # 5 s, two crossings, a kill block


def test_a_fast_serve_counts_more_and_is_told():
    def aces(speed):
        events = story.play(1, 10, "A", "A", "ace", [("A1", "serve")])
        events[1]["speed_kmh"] = speed
        return counted(events)

    (slow,) = highlights.pick(aces(70.0), "women")
    (fast,) = highlights.pick(aces(92.4), "women")
    (men,) = highlights.pick(aces(92.4), "men")
    assert fast["score"] == pytest.approx(slow["score"] + 0.10, abs=0.011) and men["score"] == slow["score"]
    assert "Served at 92 km/h." in fast["why"]["en"] and "Servi à 92 km/h." in fast["why"]["fr"]
    # the net may be told by its height
    assert highlights.pick(aces(92.4), 2.24) == [fast]
    assert highlights.pick(aces(92.4), 2.43) == [men]
    (unknown,) = highlights.pick(aces(None))
    assert "km/h" not in unknown["why"]["en"]


def test_the_point_that_stops_a_run():
    kill = [("B1", "serve"), ("A2", "reception"), ("A3", "set"), ("A4", "attack")]
    events = story.match([(4, "A", "B", "serve_error", [("A1", "serve")], 1.0), (2, "B", "A", "kill", kill, 1.0)])
    found = by_rally(highlights.pick(counted(events)))
    assert set(found) == {5, 6}  # the missed serves are no moments
    assert found[5]["kind"] == "comeback"
    assert found[5]["why"]["en"].startswith("Team A stops a run of 4 points by the opponent.")
    assert found[5]["title"]["fr"] == "Série stoppée"
    assert found[6]["kind"] == "kill"


def test_the_last_points_of_a_close_set():
    kill = [("B1", "serve"), ("A2", "reception"), ("A3", "set"), ("A4", "attack")]
    each_in_turn = [
        (1, "A", "A", "serve_error", [("B1", "serve")], 1.0),
        (1, "A", "B", "serve_error", [("A1", "serve")], 1.0),
    ]
    events = story.match([(1, "B", "A", "kill", kill, 1.0), *each_in_turn * 21, (1, "B", "A", "kill", kill, 1.0)])
    found = by_rally(highlights.pick(counted(events)))
    last = max(found)
    assert found[last]["kind"] == "decisive"  # played at 22-21
    assert "Score after the point: 23-21." in found[last]["why"]["en"]
    assert found[1]["kind"] == "kill"  # the same point at 0-0


def test_only_the_best_are_kept():
    rules = stats.knowledge()["highlights"]
    events = story.match([(30, "A", "A", "ace", [("A1", "serve")], 1.0)])
    events += story.play(31, 1500, "B", "A", "block", [("B1", "serve"), ("A2", "reception"), ("A5", "block")])
    moments = highlights.pick(counted(events))
    assert len(moments) == rules["keep"] == 12
    assert moments[-1]["kind"] == "block"  # better than an ace: kept, and in its place in time
    assert all(moment["score"] >= rules["least"] for moment in moments)


def test_a_short_video_keeps_its_best_half():
    """Every rally of a clip of a few points is not a moment: half of them at most, three at least."""
    rules = stats.knowledge()["highlights"]
    assert (rules["keep_share"], rules["keep_least"]) == (0.5, 3)
    ace = [("A1", "serve")]
    assert len(highlights.pick(counted(story.match([(8, "A", "A", "ace", ace, 1.0)])))) == 4
    assert len(highlights.pick(counted(story.match([(4, "A", "A", "ace", ace, 1.0)])))) == 3
    assert len(highlights.pick(counted(story.match([(2, "A", "A", "ace", ace, 1.0)])))) == 2


def test_a_rally_added_by_hand_and_rallies_that_do_not_count():
    events = score.correct(
        story.story(), [{"t": 150, "add": {"end": 172, "winner": "B"}}, {"t": 75, "set": {"ignored": True}}]
    )
    score.count(events)
    found = by_rally(highlights.pick(events))
    assert 5 not in found  # set aside by the owner
    added = found[9]
    assert added["kind"] == "long_rally" and added["why"]["en"].startswith("22.0 s of play, won by Team B.")
    assert highlights.pick([]) == []
