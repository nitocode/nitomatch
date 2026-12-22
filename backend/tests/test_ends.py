"""Players who change ends between two games (nitobad/ends.py), and the results that follow them."""

import numpy as np

from nitobad.analysis import Analysis, PlayerTrack
from nitobad.court import Court
from nitobad.ends import exchange, other_ends
from nitobad.events import EventAnalyzer, Hit, Rally
from nitobad.scoring import Candidate
from test_tracking import det, outfit

FPS = 10.0


def game(changes, seconds=120, outfits=(3, 90, 20, 60), blank=()):
    """Doubles filmed for `seconds`, the two sides changing ends at each time of `changes`; nobody is seen
    during `blank`. Slots: 0 and 1 hold the first half, 2 and 3 the other one."""
    n = int(seconds * FPS)
    all_dets, assign = [], np.full((4, n), -1, dtype=np.int32)
    places = [(1.5, 3.0), (4.5, 3.0), (1.5, 10.0), (4.5, 10.0)]
    for f in range(n):
        t = f / FPS
        if any(a <= t < b for a, b in blank):
            all_dets.append([])
            continue
        swapped = sum(t >= c for c in changes) % 2
        who = [2, 3, 0, 1] if swapped else [0, 1, 2, 3]
        all_dets.append([det(x, y, outfit(outfits[w]), px=300.0 * k) for k, ((x, y), w) in enumerate(zip(places, who))])
        assign[:, f] = range(4)
    return all_dets, assign


def test_the_change_of_ends_is_found_in_the_pause():
    dets, assign = game([60], blank=[(50, 70)])
    ends = other_ends(dets, assign, FPS, 50)
    assert not ends[: int(55 * FPS)].any() and ends[int(65 * FPS) :].all()
    # named after the change: it is the first game that is the other way round
    ends = other_ends(dets, assign, FPS, int(100 * FPS))
    assert ends[: int(55 * FPS)].all() and not ends[int(65 * FPS) :].any()


def test_ends_changed_twice():
    dets, assign = game([40, 80])
    ends = other_ends(dets, assign, FPS, 50)
    assert [round(int(f) / FPS) for f in np.flatnonzero(np.diff(ends.astype(int)))] == [40, 80]


def test_no_change_when_the_players_stay_or_dress_alike():
    assert not other_ends(*game([]), FPS, 50).any()
    assert other_ends(*game([60], outfits=(3, 3, 3, 3)), FPS, 50) is None  # cannot be told
    # players mistaken for one another for a few seconds are no change of ends
    dets, assign = game([60, 66])
    assert not other_ends(dets, assign, FPS, 50).any()


def test_slots_of_the_halves_and_slots_of_the_people():
    assign = np.arange(8).reshape(4, 2)
    ends = np.array([False, True])
    people = exchange(assign, ends)
    assert people[:, 0].tolist() == [0, 2, 4, 6] and people[:, 1].tolist() == [5, 7, 1, 3]
    assert (exchange(people, ends) == assign).all()
    assert (exchange(assign, None) == assign).all()


def analysis(n=40, change=20):
    """Singles: player 0 near, player 1 far; they change ends at frame `change`."""
    players = []
    for pid, y in ((0, 3.0), (1, 10.0)):
        pos = np.tile([2.0, y], (n, 1))
        players.append(
            PlayerTrack(
                pid=pid,
                side=pid,
                name="",
                team="",
                color=(0, 0, 0),
                pos=pos,
                observed=np.ones(n, bool),
                bbox=np.tile([100.0, 100.0, 140.0, 200.0], (n, 1)),
                kpts=np.full((n, 17, 3), float(pid), np.float32),
            )
        )
    ends = np.arange(n) >= change
    court = Court(np.array([[100.0, 900.0], [900.0, 900.0], [700.0, 300.0], [300.0, 300.0]]))
    a = Analysis(FPS, n, 1000, 1000, "singles", court, players, ["A", "B"], 0, ends=ends)
    for p in players:
        p.finalize(court, FPS)
    return a


def test_the_tracks_follow_the_people():
    a = analysis()
    a.follow_people()
    one, two = a.players
    assert one.pos[0, 1] == 3.0 and one.pos[-1, 1] == 10.0 and two.pos[-1, 1] == 3.0
    assert one.kpts[-1, 0, 0] == 1.0
    stats = a.stats()
    assert stats["ends_changed"] == [2.0]
    # the heatmap is drawn on the half the player began on
    heat = stats["players"][0]["heatmap"]
    rows = np.array(heat["values"]).sum(axis=0)
    assert rows[: heat["ny"] // 2].sum() > 0.99
    a.follow_people()
    assert one.pos[-1, 1] == 3.0  # and back


def test_a_rally_after_the_change_is_the_other_teams():
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.a = analysis()
    ev.ends = ev.a.ends
    seen = Candidate(real_p=0.9, first_side=0, win_p=(0.8, 0.2), pass_to=1, right_obs=(1, None), holder=0, flight=1)
    before, after = Rally(0, 5, 10), Rally(1, 25, 30)
    assert ev._by_teams(before, seen) is seen
    c = ev._by_teams(after, seen)
    assert (c.first_side, c.win_p, c.pass_to, c.right_obs, c.holder, c.flight) == (1, (0.2, 0.8), 0, (None, 1), 1, 0)
    for r in (before, after):
        r.hits, r.winner_side, r.server_side = [Hit(frame=r.start + 1, pid=0, side=0, score=1.0)], 0, 1
    after.auto_winner = 1
    ev._name_people([before, after])
    assert (before.winner_side, before.hits[0].pid, before.hits[0].side) == (0, 0, 0)
    assert (after.winner_side, after.auto_winner, after.server_side) == (1, 0, 0)
    assert (after.hits[0].pid, after.hits[0].side) == (1, 1)


def test_the_first_rally_of_the_new_game_is_shown_at_love_all():
    ev = EventAnalyzer.__new__(EventAnalyzer)
    ev.fps, ev.n, ev.score_start, ev.flights = FPS, 60, (0, 0), {}
    before, after = Rally(0, 5, 10, score_after=(1, 0)), Rally(1, 30, 40, score_after=(0, 1), new_game=True)
    score = ev.timeline([before, after])["score"]
    assert score[20].tolist() == [1, 0] and score[35].tolist() == [0, 0] and score[50].tolist() == [0, 1]
