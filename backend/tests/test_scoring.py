"""Score decoder (nitobad/scoring.py): pure Python, runs without the models or a GPU."""

import pytest

from nitobad.scoring import Candidate, check_sequence, decode, game_over, parse_scores


def test_parse_scores():
    assert parse_scores("1-0, 1-1; 2-1\n2:2") == [(1, 0), (1, 1), (2, 1), (2, 2)]
    with pytest.raises(ValueError):
        parse_scores("1-0 deux-1")


def test_game_over():
    assert game_over(21, 19)
    assert not game_over(21, 20)
    assert game_over(22, 20)
    assert game_over(30, 29)
    assert not game_over(20, 18)


def test_check_sequence():
    check_sequence([(1, 0), (1, 1), (2, 1)])
    with pytest.raises(ValueError):
        check_sequence([(1, 0), (3, 0)])


def _candidates(winners, strength=0.9):
    """Rallies where the shuttle evidence points to the true winner and the server holds the shuttle."""
    cands, server = [], 0
    for w in winners:
        p = (strength, 1 - strength) if w == 0 else (1 - strength, strength)
        cands.append(Candidate(real_p=0.99, win_p=p, holder=server))
        server = w  # the winner serves next
    return cands


WINNERS = [0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0]


def test_decode_clear_evidence():
    out = decode(_candidates(WINNERS), start_known=True, first_server=0)
    assert [w for w in out.winner if w >= 0] == WINNERS
    assert out.scores[-1] == (WINNERS.count(0), WINNERS.count(1))


def test_decode_fixes_one_wrong_clue_with_the_next_serve():
    cands = _candidates(WINNERS)
    # the 5th rally looks won by the wrong side, but the next serve (holder) says otherwise
    k = 4
    cands[k].win_p = (0.7, 0.3) if WINNERS[k] == 1 else (0.3, 0.7)
    out = decode(cands, start_known=True, first_server=0)
    assert [w for w in out.winner if w >= 0] == WINNERS


def test_the_score_starts_again_when_the_players_change_ends():
    cands = _candidates(WINNERS)
    cands[5].new_ends = True  # far from the end of a game: the video skipped points
    out = decode(cands, start_known=True, first_server=0)
    assert [w for w in out.winner if w >= 0] == WINNERS
    assert out.scores[4] == (3, 2) and out.scores[5] == (0, 1) and out.scores[-1] == (4, 3)
    assert out.fresh == [k == 5 for k in range(len(WINNERS))]


def test_a_final_score_that_the_clues_do_not_expect_is_reached():
    """Points nobody saw are added until the score typed by the user is there, however unlikely."""
    cands = [Candidate(real_p=0.97, win_p=(0.9, 0.1), missed_p=0.02) for _ in range(6)]
    out = decode(cands, final=(6, 6))
    assert out.scores[-1][0] + out.missed_after.count(0) == 6 and out.scores[-1][1] + out.missed_after.count(1) == 6


def test_the_stance_of_the_players_tells_the_server():
    cands = _candidates(WINNERS, strength=0.5)
    for c in cands:
        c.stance = ((0.48, 0.48), (0.02, 0.02)) if c.holder == 0 else ((0.02, 0.02), (0.48, 0.48))
        c.holder = None
    out = decode(cands, start_known=True)
    assert [w for w in out.winner if w >= 0][:-1] == WINNERS[:-1]  # nobody serves after the last point


def test_decode_with_final_score():
    final = (WINNERS.count(0), WINNERS.count(1))
    out = decode(_candidates(WINNERS, strength=0.7), start_known=True, first_server=0, final=final)
    assert out.scores[-1] == final
