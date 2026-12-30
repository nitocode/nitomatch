"""Serve setups of a singles game, seen from the two players alone, and what the point
decoding takes from them."""

import numpy as np

from nitobad.court import COURT_WIDTH, NET_Y
from nitobad.events import LONELY_SINGLES_SETUP_P, TAKE_POINT_P, EventAnalyzer, Hit, Rally
from nitobad.scoring import Candidate

FPS = 30.0
MID = COURT_WIDTH / 2


class _Player:
    def __init__(self, pid, side, n):
        self.pid, self.side = pid, side
        self.pos = np.zeros((n, 2))
        self.motion = np.zeros(n)


def scene(n=300, moves_at=150):
    """A singles game: side A 3 m from the net in its right service court, side B in the middle
    of its court (4.8 m from the net) in the diagonal one; they stand still, then A moves off."""
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.fps, ev.n, ev.x_right_a = FPS, n, True
    a, b = _Player(0, 0, n), _Player(1, 1, n)
    a.pos[:] = (MID + 0.7, NET_Y - 3.0)
    b.pos[:] = (MID - 0.8, NET_Y + 4.8)
    a.motion[moves_at:] = 3.0
    ev.a = type("A", (), {"players": [a, b], "mode": "singles", "height": 1080})()
    ev.vis = np.zeros(n, bool)
    ev.xy = np.full((n, 2), np.nan)
    ev.toward_b = np.array([0.0, -1.0])
    return ev, a, b


def test_a_singles_setup_ends_when_a_player_moves_off():
    ev, a, b = scene()
    assert ev._serve_setups() == [(0, 150)]
    assert ev._setup_still[150] == 149  # where the service courts are read
    # the rule of doubles wants the receiver near the short service line: it sees nothing here
    assert ev._doubles_setups() == []


def test_players_must_stand_in_diagonal_courts():
    ev, a, b = scene()
    b.pos[:, 0] = MID + 0.8  # both on the same side of the centre line
    assert ev._serve_setups() == []
    ev, a, b = scene()
    b.pos[:, 0] = MID + 0.1  # on the centre line: either court, still a setup
    assert ev._serve_setups() == [(0, 150)]


def test_a_short_stop_is_not_a_setup():
    ev, a, b = scene()
    b.motion[:135] = 2.5  # the receiver only settles half a second before
    assert ev._serve_setups() == []


def test_one_setup_per_stretch_even_when_somebody_shuffles():
    ev, a, b = scene()
    b.motion[60:75] = 1.2  # a step back, not a run
    assert ev._serve_setups() == [(0, 150)]


def test_somebody_far_from_his_service_court_is_not_set_up():
    ev, a, b = scene()
    b.pos[:, 1] = NET_Y + 6.2  # on the baseline, picking up the shuttle
    assert ev._serve_setups() == []


def test_a_rally_belongs_to_the_setup_it_starts_at():
    ev, a, b = scene()
    ev._serve_setups()
    assert ev._setup_before(150 + int(3.5 * FPS)) == (0, 150)
    assert ev._setup_before(150 - int(2.0 * FPS)) == (0, 150)  # the setup may end a little after the serve
    assert ev._setup_before(150 - int(3.0 * FPS)) is None
    assert ev._setup_before(150 + int(5.0 * FPS)) is None


def test_a_setup_with_no_shuttle_seen_is_a_likely_point_served_from_the_court_seen():
    ev, a, b = scene()
    ev._serve_setups()
    c = ev._candidate(Rally(index=0, start=150, end=150, hits=[]), None)
    assert c.real_p == LONELY_SINGLES_SETUP_P
    assert (c.court, c.court_p) == ("right", 0.95)


def test_a_first_hit_seen_long_after_the_serve_does_not_tell_the_server():
    ev, a, b = scene()
    ev._serve_setups()
    soon = Rally(index=0, start=160, end=200, hits=[Hit(frame=150 + int(0.5 * FPS), pid=0, side=0, score=1.0)])
    late = Rally(index=0, start=200, end=260, hits=[Hit(frame=150 + int(2.0 * FPS), pid=0, side=0, score=1.0)])
    assert ev._serve_clues(soon)[2] == 0.74
    assert ev._serve_clues(late)[2] == 0.5


def test_the_main_rally_between_two_cuts_is_a_point():
    """The pauses were cut out of the video: what is left between two cuts is play."""
    ev = EventAnalyzer.__new__(EventAnalyzer)

    def rally(start, shots):
        return Rally(
            index=0, start=start, end=start + 20 * shots, hits=[Hit(start + 20 * k, 0, 0, 1.0) for k in range(shots)]
        )

    rallies = [rally(100, 4), rally(1100, 2), rally(1300, 4), rally(1500, 1), rally(2100, 1), Rally(0, 3100, 3100, [])]
    seen = [0.97, 0.9, 0.97, 0.9, 0.35, 0.55]

    def decoded(takes):
        ev.takes = takes
        cands = [Candidate(real_p=p) for p in seen]
        ev._points_of_takes(rallies, cands)
        return [c.real_p for c in cands]

    assert decoded([]) == seen  # one take: nothing was cut out
    # the first take may start anywhere; in the second one the longest rally; a lone doubtful shot
    # and a take without any shot stay what they are
    assert decoded([1000, 2000, 3000]) == [0.97, 0.9, TAKE_POINT_P, 0.9, 0.35, 0.55]
