"""The tennis score: games, deuce, no-ad, tie-breaks, who serves, changes of ends, and the decoder that reads the
winners of the points from uncertain clues."""

import pytest

from nitomatch.sports.tennis.scoring import Clue, Format, Score, decode, replay, settle, starts_for, win_point


def play(winners, fmt=None, start=None):
    fmt = fmt or Format()
    s = start or Score()
    for w in winners:
        s = win_point(s, w, fmt)
    return s


def test_a_game_to_love():
    s = play([0, 0, 0, 0])
    assert s.games == (1, 0) and s.points == (0, 0)
    assert s.server == 1  # the other side serves the next game


def test_deuce_and_advantage():
    s = play([0, 0, 0, 1, 1, 1])
    assert (s.label(0), s.label(1)) == ("40", "40")
    s = win_point(s, 1, Format())
    assert (s.label(0), s.label(1)) == ("40", "AD")
    s = win_point(s, 0, Format())  # back to deuce
    assert s.games == (0, 0)
    s = play([1, 1], start=s)
    assert s.games == (0, 1)


def test_no_ad_deciding_point():
    fmt = Format.fft(4)
    assert fmt.no_ad
    s = play([0, 0, 0, 1, 1, 1, 1], fmt)
    assert s.games == (0, 1)


def test_deuce_court_alternates():
    s = Score()
    assert s.deuce_court()
    s = win_point(s, 0, Format())
    assert not s.deuce_court()


def test_tiebreak_at_six_all_and_its_servers():
    fmt = Format()
    s = play([0, 0, 0, 0], fmt, Score(games=(5, 6), server=0))  # A holds to 6-6
    assert s.games == (6, 6) and s.tiebreak
    first = s.server
    s = win_point(s, 0, fmt)
    assert s.server == 1 - first  # first serves one point, then two each
    s = win_point(s, 0, fmt)
    assert s.server == 1 - first
    s = win_point(s, 0, fmt)
    assert s.server == first


def test_set_and_match():
    fmt = Format()
    s = play([0] * 4 * 12, fmt)
    assert s.sets == (2, 0) and s.done
    assert s.history == ((6, 0), (6, 0)) or [list(h) for h in s.history] == [[6, 0], [6, 0]]


def test_ends_change_after_odd_games():
    fmt = Format()
    s = play([0] * 4, fmt)
    assert s.flipped  # after game 1
    s = play([0] * 4, fmt, s)
    assert s.flipped  # not after game 2
    s = play([0] * 4, fmt, s)
    assert not s.flipped  # after game 3


def test_match_tiebreak_replaces_the_third_set():
    fmt = Format.fft(2)
    s = settle(Score(sets=(1, 1)), fmt)  # a score typed by hand at one set all
    assert s.tiebreak
    s = play([0] * 9, fmt, s)
    assert s.tiebreak and not s.done
    s = play([0], fmt, s)
    assert s.done and s.sets == (2, 1)


@pytest.mark.parametrize("n", range(1, 8))
def test_fft_formats_exist(n):
    f = Format.fft(n)
    assert f.sets_to_win == 2
    assert Format.from_json(f.to_json()) == f


def test_decoder_reads_perfect_clues():
    fmt = Format()
    winners = [0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    scores = [Score()] + replay(winners, fmt)[:-1]
    clues = [
        Clue(p_end0=0.9 if b.end_of(w) == 0 else 0.1, server_end=b.end_of(b.server), deuce=b.deuce_court())
        for w, b in zip(winners, scores)
    ]
    got = decode(clues, fmt, starts_for())
    assert got.winners == winners
    assert sum(got.missed) == 0


def test_decoder_obeys_the_owner():
    fmt = Format()
    clues = [Clue(p_end0=0.5) for _ in range(6)]
    clues[2].fixed = 1
    got = decode(clues, fmt, [Score()])
    assert got.winners[2] == 1


def test_a_typed_tiebreak_score_knows_its_first_server():
    fmt = Format()
    s = settle(Score(games=(6, 6), points=(1, 1), server=1), fmt)  # 2 played: the 3rd is not the first server's
    assert s.tiebreak and s.first_tb_server == 0
