"""A point goes on while its players do when one of them hides the ball: it is over once somebody stops, when a serve
comes next, or when nobody stood in front of the ball."""

import numpy as np
import pytest
from table_tennis_rally import FPS, STROKES, camera, film, read

from nitomatch.sports.table_tennis import events, going, ready
from nitomatch.sports.table_tennis.reading import BOUNCE, HIT, SERVE, Event
from nitomatch.sports.table_tennis.table import FLOOR_Z, LENGTH, WIDTH

LONG = [*STROKES, *STROKES[1:], *STROKES[1:]]  # thirteen strokes
HOLE_S = 2.05
SWING_M, SWINGS = 0.25, 1.5  # how far the arms and legs go, and how many times a second
# how high over the floor, and how far aside, each part of the body is (metres)
BODY = {ready.SHOULDERS: (1.3, 0.2), going.HIPS: (0.9, 0.15), (7, 8): (1.05, 0.35), (9, 10): (0.95, 0.5),
        (13, 14): (0.5, 0.2), ready.ANKLES: (0.0, 0.2)}  # fmt: skip


@pytest.fixture(scope="module")
def cam():
    return camera()


def move(players, cam, still=(), hidden=(), straight=(), front=()):
    """Gives the players a body whose arms and legs swing. `still`, `hidden`, `straight`, `front`: (end, from, to) in
    seconds, when a player stands still, is not seen, stands straighter and moves half as much, or is seen in front of
    the table."""
    n = players.pos.shape[1]
    t = np.arange(n) / FPS
    for end in (0, 1):
        during = {
            name: np.any([(t >= a) & (t <= b) for e, a, b in spans if e == end] or [np.zeros(n, bool)], axis=0)
            for name, spans in (("still", still), ("hidden", hidden), ("straight", straight), ("front", front))
        }
        size = SWING_M * np.where(during["still"], 0.0, np.where(during["straight"], 0.5, 1.0))
        swing = size * np.sin(2 * np.pi * SWINGS * t)
        tall = np.where(during["straight"], 1.2, 1.0)
        for (left, right), (high, aside) in BODY.items():
            for joint, way in ((left, -1), (right, 1)):
                limb = joint in going.LIMBS and joint not in ready.ANKLES
                at = np.stack([players.pos[end, :, 0] + way * aside, players.pos[end, :, 1], FLOOR_Z + high * tall], 1)
                at[:, 2] += swing * limb
                players.kpts[end, :, joint, :2] = cam.project(at)
                players.kpts[end, :, joint, 2] = np.where(during["hidden"], 0.0, 0.9)
        body = players.kpts[end, :, 5:, :2]
        aside = cam.project(np.array([[WIDTH / 2, LENGTH / 2, 0.0]]))[0] - body.mean(axis=1)
        body[during["front"]] += aside[during["front"], None]
    return players


def played(cam, first, front=((0, 0.1, 1.85),), **how):
    """The rallies read when nobody sees the ball for HOLE_S after the first strokes (`first`: how many), the player
    near the camera standing in front of it."""
    how = {"front": front, **how}
    cands, players, times = film(cam, LONG)
    a = [t for t, kind in times if kind == "hit"][first] + 0.1
    spans = {name: [(end, a + u, a + v) for end, u, v in x] for name, x in how.items()}
    for f in range(int(a * FPS), int((a + HOLE_S) * FPS)):
        cands[f] = np.zeros((0, 3), np.float32)
    return read(cam, cands, move(players, cam, **spans))


def test_a_ball_hidden_while_the_players_go_on_does_not_end_the_point(cam):
    got = played(cam, 5)
    assert len(got) == 1
    assert abs(len(got[0].strokes) - len(LONG)) <= 1
    kinds = [(e.kind, e.end) for e in got[0].events[2:]]
    assert all(a != b and (a[0] == HIT) != (b[0] == HIT) for a, b in zip(kinds, kinds[1:]))
    unseen = [e for e in got[0].events if e.hidden]
    assert unseen and all(e.played for e in unseen)


def test_the_player_who_hides_the_ball_hides_the_other_one_too(cam):
    assert len(played(cam, 5, hidden=[(1, 0.0, 1.2)])) == 1


@pytest.mark.parametrize(
    "how",
    [
        {"still": [(0, 0.5, 1.6)]},
        {"still": [(1, 0.5, 1.6)]},
        {"straight": [(0, 0.4, 1.7), (1, 0.4, 1.7)]},
        {"hidden": [(0, 0.2, 1.6), (1, 0.2, 1.6)]},
    ],
    ids=["one stops", "the other stops", "both straighten up", "nobody is seen"],
)
def test_the_point_is_over_when_somebody_stops_or_nobody_is_seen(cam, how):
    assert len(played(cam, 5, **how)) == 2


def test_nobody_in_front_of_the_table_hides_the_ball(cam):
    assert len(played(cam, 5, front=())) == 2
    assert len(played(cam, 5, front=[(0, 0.1, 0.4)])) == 2  # not for long enough
    assert len(played(cam, 5, front=[(1, 0.1, 1.85)])) == 2  # the other player is behind the table


def test_what_looks_much_more_like_a_serve_is_one(cam):
    assert len(played(cam, 6)) == 2


def test_a_serve_is_a_new_point_even_when_nobody_stopped(cam):
    cands, players, _ = film(cam)
    n = len(cands) + 40
    many = [np.zeros((0, 3), np.float32)] * (2 * n)
    many[: len(cands)] = many[n : n + len(cands)] = cands
    for name in ("pos", "bbox", "kpts", "seen"):
        x = getattr(players, name)
        setattr(players, name, np.concatenate([x, np.repeat(x[:, -1:], 40, axis=1)] * 2, axis=1))
    got = read(cam, many, move(players, cam))
    assert [len(r.strokes) for r in got] == [len(STROKES)] * 2
    assert (got[1].f0 - got[0].f1) / FPS < events.HIDDEN_S


def test_too_little_play_to_know_how_they_move_says_nothing(cam):
    _, players, _ = film(cam, LONG)
    move(players, cam)
    learnt = int(going.LEARNT_S * FPS)
    assert going.Going(players, cam, FPS, [(0, learnt + 10)]).through(200, 300)
    assert not going.Going(players, cam, FPS, [(0, learnt - 20)]).through(200, 300)
    assert not going.Going(players, cam, FPS, []).through(200, 300)


@pytest.mark.parametrize("seconds, strokes", [(0.5, 1), (1.6, 3), (2.7, 5)])
def test_a_hole_holds_as_many_strokes_as_the_pace_of_the_rally(cam, seconds, strokes):
    _, players, _ = film(cam, LONG)
    eye = events.Eye(cam)
    ev = [
        Event(f * FPS, kind, end, np.zeros(3), np.zeros(2))
        for f, kind, end in [(0.0, SERVE, 0), (0.55, HIT, 1), (1.1, HIT, 0), (1.35, BOUNCE, 1)]
    ]
    after = [Event((1.35 + seconds) * FPS, BOUNCE, 0, np.zeros(3), np.zeros(2))]
    got = events._hidden_play(ev, after, players, eye, FPS)
    assert sum(e.hidden and e.kind == HIT for e in got) == strokes
