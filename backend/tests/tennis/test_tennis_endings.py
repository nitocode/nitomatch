"""How a point ends: the last shots told by the swing, the sound and the ball near the player; the film's cuts."""

import numpy as np
import pytest

from nitomatch.sports.tennis import events
from nitomatch.sports.tennis.camera import Camera
from nitomatch.sports.tennis.court import LENGTH, Court
from nitomatch.sports.tennis.events import Hit, Rally
from nitomatch.sports.tennis.players import Players, cuts
from nitomatch.sports.tennis.reading import BOUNCE, HIT, Chain, Event
from nitomatch.sports.tennis.swing import Swings, hand_speed
from nitomatch.sports.tennis.touch import Signs

SPS = 30.0
N = 600
CORNERS = [[219.9, 797.7], [1783.6, 797.7], [1215.0, 469.1], [780.0, 469.1]]


def _filmed(swings: list[tuple[float, int]], jumps: list[tuple[float, tuple[int, ...]]] = ()):
    """Two players who stand still but for a swing at each (seconds, end), the ball next to them just then, and who
    are suddenly 3 m farther at each jump (seconds, ends)."""
    court = Court(np.array(CORNERS))
    cam = Camera.from_focal(court, 1920, 1080, 1000.0)
    pos = np.full((2, N, 2), np.nan)
    pos[0], pos[1] = (5.5, -0.6), (4.0, LENGTH + 1.0)
    for t, ends in jumps:
        for e in ends:
            pos[e, int(t * SPS) :, 0] += 3.0
    bbox, kpts = np.full((2, N, 4), np.nan), np.full((2, N, 17, 3), np.nan, np.float32)
    cands = [np.zeros((0, 3)) for _ in range(N)]
    f = np.arange(N) / SPS
    for s in (0, 1):
        feet = cam.project(np.c_[pos[s], np.zeros(N)])
        head = cam.project(np.c_[pos[s], np.full(N, 1.8)])
        tall = feet[:, 1] - head[:, 1]
        bbox[s] = np.c_[feet[:, 0] - 0.25 * tall, head[:, 1], feet[:, 0] + 0.25 * tall, feet[:, 1]]
        kpts[s] = np.stack([feet[:, 0], feet[:, 1] - 0.55 * tall, np.full(N, 0.9)], axis=1)[:, None]
        kpts[s, :, 9:11, 0] += (0.05 * np.sin(6 * f) * tall)[:, None]  # hands are never quite still
        for t, end in swings:
            if end == s:
                kpts[s, :, 10, 0] += np.clip((f - t) / 0.2 + 0.5, 0, 1) * tall * 0.9  # across the body in 0.2 s
                for i in range(int((t - 0.2) * SPS), int((t + 0.2) * SPS)):
                    cands[i] = np.array([[feet[i, 0] + 0.3 * tall[i], feet[i, 1] - 0.5 * tall[i], 0.9]])
    seen = np.ones((2, N), bool)
    players = Players(pos, pos.copy(), bbox, kpts, seen, np.array([0, 1]), 0)
    return court, cam, players, cands


def _signs(cam, players, cands) -> Signs:
    return Signs(players, Swings(players, SPS), None, cands, cam, SPS, cuts(players, SPS))


def test_the_hands_are_fast_at_a_swing():
    _, _, players, _ = _filmed([(5.0, 1)])
    v = hand_speed(players.kpts[1], players.bbox[1], SPS)
    assert abs(np.nanargmax(v) / SPS - 5.0) < 0.12 and np.nanmax(v) > 3.0
    assert np.nanmedian(v) < 0.5
    sw = Swings(players, SPS)
    assert sw.says(1, 5.0 * SPS) > 1.0 > 0 > sw.says(1, 8.0 * SPS)


def test_the_touches_after_the_last_shot_seen_are_followed():
    _, cam, players, cands = _filmed([(3.0, 0), (4.2, 1), (5.5, 0), (12.0, 0)])
    got = _signs(cam, players, cands).follow(int(3.0 * SPS), 0, N)
    assert [t.end for t in got] == [1, 0]  # the ball picked up long after is not a shot
    assert [t.f / SPS for t in got] == pytest.approx([4.2, 5.5], abs=0.15)


def test_a_player_who_does_not_swing_did_not_touch_the_ball():
    _, cam, players, cands = _filmed([(3.0, 0)])
    assert _signs(cam, players, cands).follow(int(3.0 * SPS), 0, N) == []


def _rally(landed) -> Rally:
    h = Hit(int(3.0 * SPS), 0, 0, np.array([5.5, -0.6]), np.zeros(2), 2.0, p=np.array([5.5, -0.2, 1.0]), landed=landed)
    return Rally([h], h.f + 20)


def test_a_bounce_far_behind_the_line_was_the_opponents_racket():
    court, cam, players, cands = _filmed([(3.0, 0), (4.2, 1)])
    far_out = (4.1 * SPS, 4.5, LENGTH + 3.5)
    alone, played = _rally(far_out), _rally(far_out)
    events.judge(alone, court, cam)
    assert alone.outcome == "out" and alone.end_won == 1
    events.play_on([played], _signs(cam, players, cands))
    events.judge(played, court, cam)
    assert [h.end for h in played.hits] == [0, 1] and played.hits[-1].touch
    assert played.end_won == 0 and played.sure > 0.6


def test_a_cut_moves_both_players_at_once():
    _, _, both, _ = _filmed([], [(6.0, (0, 1))])
    assert cuts(both, SPS) == pytest.approx([6.0 * SPS], abs=2)
    _, _, one, _ = _filmed([], [(6.0, (0,))])  # a player badly followed for a moment
    assert len(cuts(one, SPS)) == 0


def test_no_rally_goes_over_a_cut():
    def hit(t, end, serve=0.0):
        feet = np.array([6.5, -0.4]) if end == 0 else np.array([4.5, LENGTH + 0.4])
        return Event(t * SPS, HIT, np.zeros(2), np.r_[feet, 1.0], 2.0, None, slot=end, end=end, feet=feet, serve=serve)

    def down(t, end):
        at = np.array([5.0, 17.0 if end else 6.0, 0.0])
        return Event(t * SPS, BOUNCE, np.zeros(2), at, 1.0, None, end=end)

    chain = Chain([hit(1, 0, 0.9), down(1.6, 1), hit(2, 1), down(2.6, 0), hit(3, 0)], score=5.0)
    assert events.split_at_cuts([chain], []) == [chain]
    a, b = events.split_at_cuts([chain], [2.3 * SPS])
    assert [e.kind for e in a.events] == [HIT, BOUNCE, HIT] and [e.kind for e in b.events] == [HIT]
    assert a.score == pytest.approx(3.0) and b.score == pytest.approx(1.0)


def test_a_first_serve_sent_back_and_served_again_is_a_fault():
    def serve(t: float, *more: Hit) -> Rally:
        h = Hit(int(t * SPS), 0, 0, np.array([5.0, -0.4]), np.zeros(2), 2.0, serve=True)
        return Rally([h, *more], h.f + 30, server_end=0, deuce=False, outcome="unknown", end_won=0)

    back = Hit(int(4.0 * SPS), 1, 1, np.array([4.0, LENGTH]), np.zeros(2), 2.0, touch=True)
    got = events.points_from([serve(3.0, back), serve(12.0)], SPS)
    assert len(got) == 1 and len(got[0].rallies) == 2 and got[0].rallies[0].fault
    # the film cut in between: another point may have been left out
    assert len(events.points_from([serve(3.0, back), serve(12.0)], SPS, cuts=[8.0 * SPS])) == 2


def _last_shot(pos=(5.5, -0.6), **more) -> Rally:
    first = Hit(int(2.0 * SPS), 1, 1, np.array([4.0, LENGTH]), np.zeros(2), 2.0, serve=True)
    h = Hit(int(3.0 * SPS), 0, 0, np.array(pos), np.zeros(2), 2.0, p=np.array([*pos, 1.0]))
    return Rally([first, h], h.f + 20, server_end=1, deuce=True, **more)


def _running(from_t: float, per_s: float):
    """The far player runs to the side from `from_t` on, `per_s` body heights a second."""
    court, cam, players, cands = _filmed([])
    f = np.maximum(np.arange(N) / SPS - from_t, 0.0)
    tall = (players.bbox[1, :, 3] - players.bbox[1, :, 1])[:, None]
    players.bbox[1, :, 0::2] += np.minimum(f, 1.5)[:, None] * per_s * tall
    return court, cam, _signs(cam, players, cands)


def test_nobody_runs_after_a_ball_that_is_out():
    court, cam, still = _running(3.0, 0.0)
    r = _last_shot(net=True)
    events.judge(r, court, cam, still)
    assert r.end_won == 1
    court, cam, chased = _running(3.0, 2.4)
    assert chased.ran(int(3.0 * SPS), 0) == pytest.approx(2.4, abs=0.2)
    r = _last_shot(net=True)
    events.judge(r, court, cam, chased)
    assert r.end_won == 0 and r.outcome == "in" and r.sure > 0.7


def test_a_shot_from_the_net_is_more_often_the_last():
    court, cam, signs = _running(3.0, 1.0)
    back, net = _last_shot(), _last_shot(pos=(5.5, 9.0))
    events.judge(back, court, cam, signs)
    events.judge(net, court, cam, signs)
    assert back.end_won == net.end_won == 1 and net.sure < back.sure


def test_a_ball_met_high_in_a_rally_is_not_a_serve():
    def chain(first, ends, serve):
        ev = []
        for k, end in enumerate(ends):
            feet = np.array([6.5, -0.4]) if end == 0 else np.array([4.5, LENGTH + 0.4])
            ev.append(Event((first + 1.2 * k) * SPS, HIT, np.zeros(2), np.r_[feet, 1.0], 2.0, None, slot=end, end=end,
                            feet=feet, serve=serve if k == 0 else 0.0))  # fmt: skip
        return Chain(ev, score=6.0)

    court = Court(np.array(CORNERS))
    rally, more = chain(1.0, (0, 1, 0, 1), 0.9), chain(5.7, (0, 1, 0), 0.9)
    assert [len(r.hits) for r in events.rallies_from([rally, more], court, N, SPS)] == [7]
    assert len(events.rallies_from([rally, chain(12.0, (0, 1, 0), 0.9)], court, N, SPS)) == 2
