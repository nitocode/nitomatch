"""The score: who serves, when a game is won, the changes of ends, and the score found again from uncertain rallies."""

import pytest

from nitomatch.sports.table_tennis.scoring import Clue, Format, decode, new, replay, started

BEST_OF_FIVE = Format(3, 11)


def scores(winners, start=None):
    """The score before each point, then the last one."""
    start = start or new(BEST_OF_FIVE)
    return [start, *replay(winners, BEST_OF_FIVE, start)]


def test_two_serves_each_then_one_each_from_ten_all():
    states = scores([0, 1] * 11)
    servers = [s.server for s in states]
    assert servers[:8] == [0, 0, 1, 1, 0, 0, 1, 1]
    at_ten_all = next(i for i, s in enumerate(states) if list(s.points) == [10, 10])
    tail = servers[at_ten_all:]
    assert all(a != b for a, b in zip(tail, tail[1:]))


def test_a_game_needs_two_points_more_and_the_players_change_ends():
    states = scores([0] * 11)
    assert list(states[-1].games) == [1, 0] and list(states[-1].points) == [0, 0]
    assert states[-1].server == 1  # the one who received first serves first
    # a game not begun is not in the score's text
    assert [states[i].text() for i in (0, 1, -1)] == ["0-0", "1-0", "11-0"]
    assert replay([0] * 11 + [1], BEST_OF_FIVE)[-1].text() == "11-0 0-1"
    assert states[-1].end_of(0) == 1 - states[0].end_of(0)
    deuce = replay([0, 1] * 10 + [0], BEST_OF_FIVE)[-1]
    assert list(deuce.games) == [0, 0]
    assert list(replay([0, 1] * 10 + [0, 0], BEST_OF_FIVE)[-1].games) == [1, 0]


def test_the_last_game_changes_ends_at_five():
    start = started(BEST_OF_FIVE, (2, 2), (0, 0), 0, 0)[0]
    states = scores([1] * 5, start)
    assert states[4].end_of(0) == 0 and states[5].end_of(0) == 1


def test_a_format_that_does_not_exist_is_refused():
    with pytest.raises(ValueError):
        Format(0, 11)


def clues(winners, start, sure=0.9, wrong=()):
    """What the video says of rallies won by these sides, the ends read right except for the `wrong` ones."""
    out = []
    states = scores(winners, start)
    for i, (w, s) in enumerate(zip(winners, states)):
        end0 = s.end_of(w) == 0
        p = sure if end0 else 1 - sure
        out.append(Clue(p_end0=1 - p if i in wrong else p, server_end=s.end_of(s.server), server_sure=0.95, point=0.97))
    return out, states


def test_the_winners_are_found_again_through_a_change_of_ends():
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    winners = [0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0]
    given, _ = clues(winners, start[0])
    got = decode(given, BEST_OF_FIVE, start)
    assert got.winners == winners and not any(got.missed)
    assert got.after[-1].games == replay(winners, BEST_OF_FIVE, start[0])[-1].games


def test_what_the_owner_says_wins_over_what_was_read():
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    given, _ = clues([0, 1, 0, 0], start[0])
    given[1].fixed = 0
    assert decode(given, BEST_OF_FIVE, start).winners[1] == 0


def test_the_start_of_the_video_may_be_the_middle_of_a_match():
    s = started(Format(4, 11), (3, 1), (11, 11), 1, 0)[0]
    assert (list(s.games), list(s.points), s.server, s.end_of(0)) == ([3, 1], [11, 11], 1, 0)


def test_the_final_score_given_by_the_owner_leads_the_way():
    """Two points of the first game are not on the video, and a third one is read wrong: the score cannot be right by
    itself. Known, it is, and the next game is read from there."""
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    winners = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0]
    assert replay(winners, BEST_OF_FIVE, start[0])[-1].history == ((11, 7),)
    seen, _ = clues([*winners, 1, 1, 0, 1], start[0], wrong=(12,))
    del seen[5:7]
    got = decode(seen, BEST_OF_FIVE, start, known=[(11, 7)])
    assert got.after[-1].history == ((11, 7),) and got.after[-1].points == (1, 3)
    assert sum(got.missed) == 2
    # a game given but not over on the video costs nothing more than its missing points
    assert decode(seen[:4], BEST_OF_FIVE, start, known=[(11, 7)]).winners == winners[:4]


def test_a_game_ends_two_points_ahead():
    assert all(BEST_OF_FIVE.ends_at(*s) for s in ((11, 0), (9, 11), (12, 14)))
    assert not any(BEST_OF_FIVE.ends_at(*s) for s in ((11, 10), (13, 10), (9, 7), (-1, 11)))


def timed(given, pauses, rally=3.0):
    """The same clues, `pauses` seconds after one another."""
    t = 0.0
    for c, pause in zip(given, [0.0, *pauses]):
        c.span = (t + pause, t + pause + rally)
        t = c.span[1]
    return given


def test_a_point_that_was_not_seen_is_put_back_where_there_was_time_for_it():
    """The serves only say that a point is missing around there; the long pause says where."""
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    seen, _ = clues([0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1], start[0])
    for gone in (4, 5):  # the first, then the second of the same two serves
        left = [Clue(**vars(c)) for i, c in enumerate(seen) if i != gone]
        pauses = [23.0 if i == gone else 10.0 for i in range(1, len(left))]
        got = decode(timed(left, pauses), BEST_OF_FIVE, start)
        assert [i for i, m in enumerate(got.missed) if m] == [gone]


def test_of_two_serves_in_a_hurry_the_short_rally_is_the_let():
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    winners = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    seen, _ = clues(winners, start[0])
    let = Clue(p_end0=0.2, server_end=seen[4].server_end, server_sure=0.95, point=0.85)
    pauses = [10.0] * 10
    pauses[4] = 2.5  # the same player serves again at once
    got = decode(timed([*seen[:4], let, *seen[4:]], pauses), BEST_OF_FIVE, start)
    assert got.winners == [*winners[:4], -1, *winners[4:]] and not any(got.missed)


def test_slower_play_leaves_no_point_out():
    """A rally left out must not be a way round an unusual pause."""
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    winners = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0]
    for slow in ([20.0, 90.0, 18.0], [25.0] * 4):
        for at in (2, 3, 4, 5):
            seen, _ = clues(winners, start[0])
            for c in seen:
                c.point = 0.85  # short rallies
            pauses = [10.0] * 11
            pauses[at : at + len(slow)] = slow
            got = decode(timed(seen, pauses), BEST_OF_FIVE, start)
            assert got.winners == winners and not any(got.missed)


def test_a_long_break_alone_puts_no_point_back():
    start = started(BEST_OF_FIVE, (0, 0), (0, 0), 0, 0)
    winners = [0, 1, 0, 0, 1, 0, 1, 0, 0, 1]
    seen, _ = clues(winners, start[0])
    got = decode(timed(seen, [10.0] * 5 + [70.0] + [10.0] * 3), BEST_OF_FIVE, start)
    assert got.winners == winners and not any(got.missed)
