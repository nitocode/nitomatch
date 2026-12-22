"""Who serves, from the way the players stand (nitobad/serving.py)."""

from types import SimpleNamespace

import numpy as np
import pytest

from nitobad.scoring import Candidate, decode
from nitobad.serving import KINDS, alike, apart, stance, who_serves, with_servers

FPS = 30.0
WINNERS = [0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0]


def setup(kind: int, rng, shake: float = 0.01) -> list:
    """How one player stands: `kind` moves the place and the hands, `shake` is what changes from one time to the
    next."""
    joints = np.zeros((17, 2))
    joints[5:] = np.stack([np.linspace(-0.2, 0.2, 12), np.linspace(-0.5, 0.5, 12)], axis=1)
    joints[9:11] += 0.25 * np.array([np.cos(kind * 1.6), np.sin(kind * 1.6)])
    place = np.array([1.5 + 1.2 * (kind % 2), 3.0 + 0.5 * (kind // 2)])
    return [(joints + rng.normal(0, shake, joints.shape), place + rng.normal(0, 0.05, 2))]


def match(winners, clue_right=0.75, seed=1, first=0):
    """Rallies whose serve is not seen: each side has one stance per server and service court, and one weak clue."""
    rng = np.random.default_rng(seed)
    server, score, cands, stances, servers = first, [0, 0], [], [], []
    for w in winners:
        kind = 2 * server + score[server] % 2
        stances.append([setup(kind, rng), setup(kind + 4, rng)])
        points_to = server if rng.random() < clue_right else 1 - server
        cands.append(Candidate(real_p=0.99, flight=points_to, missed_p=0.02))
        servers.append(server)
        score[w] += 1
        server = w
    return cands, stances, servers


def test_the_same_stance_is_told_from_another_one():
    rng = np.random.default_rng(0)
    assert apart(setup(0, rng), setup(0, rng)) < 0.1 < apart(setup(0, rng), setup(3, rng))
    kinds = [0, 1, 2, 0, 1, 2, 3, 0]
    groups = alike([setup(k, rng) for k in kinds])
    assert sorted(groups) == [[0, 3, 7], [1, 4], [2, 5]]  # the only one of its kind says nothing


def test_players_who_are_not_seen_are_like_nobody():
    rng = np.random.default_rng(0)
    assert apart([None], setup(0, rng)) == 2.0
    assert alike([[None], [], setup(0, rng)]) == []


def test_a_stance_is_read_from_the_joints_and_the_place():
    n = 12
    kpts = np.zeros((n, 17, 3))
    kpts[:, :, 2] = 0.9
    kpts[:, 9] = (30.0, -40.0, 0.9)  # a hand, from the hips at (0, 0)
    kpts[:, 10, 2] = 0.1  # the other one is not seen
    p = SimpleNamespace(
        pid=0, kpts=kpts, observed=np.ones(n, bool), pos=np.full((n, 2), 2.5), height_px=np.full(n, 200.0)
    )
    ((joints, place),) = stance([p], 0, n)
    assert joints[9] == pytest.approx([0.15, -0.2]) and np.isnan(joints[10]).all()
    assert place == pytest.approx([2.5, 2.5])
    p.observed[2:] = False
    assert stance([p], 0, n) == [None]


@pytest.mark.parametrize("seed", range(4))
def test_weak_clues_agree_on_the_servers_of_a_whole_match(seed):
    cands, stances, servers = match(WINNERS, seed=seed)
    who = who_serves(cands, stances)
    assert who.margin > 1.0
    told = who.clue.sum(axis=2).argmax(axis=1)
    known = who.known
    assert known.sum() >= 10
    assert [int(told[i]) for i in np.flatnonzero(known)] == [servers[i] for i in np.flatnonzero(known)]
    out = decode(with_servers(cands, who), start_known=True)
    assert out.winner[:-1] == WINNERS[:-1]  # the last point has no serve after it


def test_the_service_court_is_told_too():
    cands, stances, servers = match(WINNERS)
    who = who_serves(cands, stances)
    score = [0, 0]
    for i, w in enumerate(WINNERS):
        if who.known[i]:
            assert KINDS[int(who.clue[i].argmax())] == (servers[i], score[servers[i]] % 2)
        score[w] += 1


def test_without_a_clue_to_who_is_who_there_is_no_margin():
    cands, stances, _ = match(WINNERS)
    for c in cands:
        c.flight = None  # the rules say who serves in turn, not which side it is
    assert who_serves(cands, stances).margin < 0.5


def test_a_match_where_nobody_stands_twice_alike_is_left_as_it_was():
    cands, stances, _ = match(WINNERS[:3])
    assert who_serves(cands, [[[None], [None]] for _ in stances]) is None
