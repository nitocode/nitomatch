"""Padel-specific geometry, glass, service, corrections and API isolation."""

from types import SimpleNamespace

import numpy as np
from nitomatch.sports.padel import anchors, corrections, court, events, glass, reading
from nitomatch.sports.tennis import court as tennis


def test_service_lines_and_independent_geometry():
    marks = np.array([[0, 169.5], [100, 169.5], [100, 30.5], [0, 30.5]])
    c = court.Court(anchors.outer(marks))
    np.testing.assert_allclose(c.to_court(marks), [[0, 3.05], [10, 3.05], [10, 16.95], [0, 16.95]], atol=1e-5)
    assert court.LENGTH == 20 and tennis.LENGTH == 23.77
    assert court.WIDTH == 10 and tennis.WIDTH == 10.97


def test_low_serve_and_label():
    e = SimpleNamespace(feet=[3, 2.8], end=0, p=[3, 3, 0.85])
    assert reading._looks_served(e, None, None, None, None, 25) > 0.8
    e.p[2] = 2.5
    assert reading._looks_served(e, None, None, None, None, 25) == 0
    hit = events.Hit(25, 1, 0, np.zeros(2), np.zeros(2), 1)
    corrections.relabel([hit], {"1.00": "vibora"}, 25)
    assert hit.kind == "smash" and hit.to_json(25)["variant"] == "vibora"


def test_glass_requires_support_on_both_sides():
    cam = SimpleNamespace(project=lambda points: points[:, :2])
    start, end = np.array([5.0, 2.0, 0.0]), np.array([5.0, 1.52, 1.0])
    ts = np.linspace(0.01, 0.49, 14)
    path, _ = reading.flight_between(start, np.array([5.0, -2.0, 1.0]), 0.5, ts)
    path[:, 1] = np.maximum(path[:, 1], -0.76 * path[:, 1])
    err, wall = glass.reflected(start, end, ts, 0.5, cam, path[:, :2], 0.1, 3.0)
    assert wall == "back" and err < 1e-6
    assert glass.reflected(start, end, ts, 0.5, cam, path[:, :2], 0.1, 0.2)[1] is None


def test_routes_and_cache(tmp_path):
    from nitomatch.sports.padel import api, cache
    from nitomatch.sports.tennis import cache as other

    assert api.build_router(None).prefix == "/api/padel"
    cache.save(tmp_path, {"key": {}, "court": court.Court(court.CORNERS)})
    assert cache.load(tmp_path)["court"].to_json() == court.Court(court.CORNERS).to_json()
    assert other.load(tmp_path) is None


def test_serve_depends_on_receiver_position_and_approach():
    from nitomatch.sports.padel.contacts import weigh

    players = SimpleNamespace(pos=np.zeros((4, 50, 2)), side=np.array([0, 0, 1, 1]))
    players.pos[0, :, 1] = np.linspace(2, 7, 50)
    players.pos[2:, :, 1] = 13
    swings = SimpleNamespace(fast=np.full((4, 50), np.log(4.0)))
    hit = SimpleNamespace(slot=0, end=0, f=5, serve=0.5, score=1.0)
    weigh([hit], players, swings, 30)
    assert hit.serve == 0
    players.pos[2, :, 1] = 19
    hit.serve = 0.5
    weigh([hit], players, swings, 30)
    assert hit.serve > 0.5
    assert reading._hit_event(None, 50.2, None, 1, players, None) is None
    assert reading._hit_event(None, -0.4, None, 1, players, None) is None


def test_a_stationary_pair_and_an_unseen_pair_are_different():
    from nitomatch.sports.padel.contacts import active

    r = SimpleNamespace(hits=[SimpleNamespace(f=i, slot=i) for i in range(3)])
    swings = SimpleNamespace(fast=np.zeros((4, 5)))
    assert not active(r, swings)
    swings.fast[1, 1] = np.log(4.0)
    assert active(r, swings)
    swings.fast[:] = np.nan
    assert active(r, swings)


def test_overhead_when_only_one_wrist_is_seen_and_no_bounce_information():
    from nitomatch.sports.padel.contacts import technique

    pl = SimpleNamespace(kpts=np.zeros((1, 24, 17, 3)), bbox=np.zeros((1, 24, 4)))
    pl.bbox[:, :, 3] = 100
    pl.kpts[:, :, 5:7] = [50, 40, 0.9]
    pl.kpts[0, 9, 10] = [35, 18, 0.9]
    hit = SimpleNamespace(f=11, slot=0, p=[3, 3, 2.4], pos=[3, 2], detail={}, bounced=None)
    assert technique(hit, None, pl, 30) == "smash"
    hit.detail["wall"] = "back"
    assert technique(hit, None, pl, 30) is None
    hit.detail.clear()
    pl.kpts[0, 9, 10, 2] = 0.05
    assert technique(hit, None, pl, 30) is None


def test_phantom_round_trip_requires_a_quiet_middle_player():
    from nitomatch.sports.padel.contacts import deduplicate

    hits = [
        SimpleNamespace(f=f, slot=k, end=k, serve=False, p=[5, 5, 2.5], bounced=False)
        for f, k in [(1, 0), (7, 1), (17, 0)]
    ]
    r = SimpleNamespace(hits=hits)
    swings = SimpleNamespace(fast=np.full((2, 20), np.log(3.0)))
    swings.fast[0, 17] = np.log(5.0)
    deduplicate(r, swings, 30)
    assert len(r.hits) == 3
    swings.fast[1, 7] = 0.0
    deduplicate(r, swings, 30)
    assert len(r.hits) == 1 and r.hits[0].f == 17


def _serve(frame, slot=0):
    hit = events.Hit(frame, slot, 0, np.array([7.0, 1.0]), np.zeros(2), 2.0, serve=True)
    return events.Rally([hit], frame + 10, server_end=0, deuce=True, trust=2.0)


def test_second_attempt_requires_same_server_and_service_side():
    first, second = _serve(0), _serve(150)
    assert len(events.points_from([first, second], 25, [70])) == 2
    assert len(events.points_from([first, _serve(150, 1)], 25)) == 2
    second.deuce = False
    assert len(events.points_from([first, second], 25)) == 2
    second.deuce = True
    assert len(events.points_from([first, second], 25)) == 1
    assert first.fault and not second.fault


def test_false_serve_during_rally_preserves_the_original_server():
    from nitomatch.sports.padel.contacts import reconnect

    first, second = _serve(0), _serve(30, 2)
    second.hits[0].end = 1
    second.server_end = 1
    pl = SimpleNamespace(side=np.array([0, 0, 1, 1]), pos=np.zeros((4, 100, 2)))
    assert len(reconnect([first, second], pl, None, [20], 25)) == 2
    merged = reconnect([first, second], pl, None, [], 25)
    assert len(merged) == 1 and merged[0].server_end == 0
    assert [h.serve for h in merged[0].hits] == [True, False]


def test_an_isolated_contact_needs_a_flight_or_a_fault():
    from nitomatch.sports.padel.contacts import credible

    r = _serve(0)
    r.f_end = 0
    assert not credible(r, None, None, 30)
    r.fault = True
    assert credible(r, None, None, 30)


def test_slow_ball_returned_between_points_needs_evidence_of_a_serve():
    from nitomatch.sports.padel.contacts import credible

    r = _serve(0)
    r.hits.append(
        events.Hit(22, 2, 1, np.array([5.0, 14.0]), np.zeros(2), 2.0, flight=SimpleNamespace(ok=True, speed_kmh=14))
    )
    r.f_end = 22
    swings = SimpleNamespace(fast=np.full((4, 40), np.nan))
    players = SimpleNamespace(pos=np.zeros((4, 40, 2)))
    assert not credible(r, players, swings, 25)
    players.pos[0, 24, 1] = 1.0
    assert credible(r, players, swings, 25)


def test_finish_does_not_cross_a_cut_or_another_point():
    from nitomatch.sports.padel.contacts import finish

    r = _serve(0)
    r.hits.append(events.Hit(22, 2, 1, np.array([5.0, 14.0]), np.zeros(2), 2.0, touch=True))
    r.f_end = 22
    signs = SimpleNamespace(cuts=[31], sps=25)
    finish(r, signs, 28)
    assert r.f_end == 28
    r.f_end = 22
    finish(r, signs, 60)
    assert r.f_end == 30
    r.f_end = 22
    r.net = True
    finish(r, signs, 60)
    assert r.f_end == 22


def test_recover_service_requires_receivers_and_a_recent_cut():
    from nitomatch.sports.padel.contacts import opener

    pl = SimpleNamespace(side=np.array([0, 0, 1, 1]), pos=np.zeros((4, 120, 2)))
    pl.pos[0, 50:, 1] = 1.7
    pl.pos[0, 60:, 1] = 4.7
    pl.pos[2:, :, 1] = 18
    sh = SimpleNamespace(fast=np.zeros((4, 120)))
    sh.fast[0, 50] = np.log(4.0)
    r = _serve(54)
    r.hits[0].serve = False
    r.hits.extend([_serve(70).hits[0], _serve(90).hits[0]])
    signs = SimpleNamespace(players=pl, swings=sh, sps=25, cuts=[])
    opener(r, signs)
    assert not r.hits[0].serve
    signs.cuts = [30]
    pl.pos[3, :, 1] = 12
    opener(r, signs)
    assert not r.hits[0].serve
    pl.pos[3, :, 1] = 18
    opener(r, signs)
    assert r.hits[0].serve


def test_score_cells_ignore_flashes_and_synchronised_changes():
    from nitomatch.sports.padel.broadcast import Panel, updates

    cells = np.zeros((2, 12, 12), bool)
    new = cells.copy()
    new[1, :3] = True
    a = Panel("cyan", 0, cells, cells)
    b = Panel("cyan", 0, cells, new)
    both = Panel("cyan", 0, cells, np.ones_like(cells))
    assert not list(updates(enumerate([a, b, a, both, both, both])))
    assert list(updates(enumerate([a, b, a, b, b, b, b]))) == [(3, 0, 1, False)]
    game = Panel("cyan", 1, new, cells)
    assert list(updates(enumerate([a, game, game, game]))) == [(1, 0, 1, True)]
    assert not list(updates([(0, a), (5, b), (6, b), (7, b)]))


def test_scoreboard_uses_server_end_and_consumes_each_update_once():
    from nitomatch.sports.padel.broadcast import continuous

    first, second = _serve(0), _serve(300)
    for r in (first, second):
        r.hits.append(events.Hit(r.f0 + 6, 3, 1, np.array([4.0, 18.0]), np.zeros(2), 2.0))
    second.server_end = 1
    continuous([first, second], [(16, 0, 0, False), (18, 1, 0, False)], 20)
    assert first.board_end == first.end_won == 0
    assert second.board_end == second.end_won == 0
    assert first.sure > 0.9


def test_glass_requires_convergence_and_separation():
    from nitomatch.sports.padel.glass import mirrored

    prev = SimpleNamespace(f=0, end=1)
    h = SimpleNamespace(f=22, end=0, detail={}, pos=[2.0, 2.0])
    cam = SimpleNamespace(width=1000, height=500)

    def candidates(gap):
        return np.array([[140 - gap / 2, 200, 0.8], [140 + gap / 2, 201, 0.7]])

    cands = [candidates(10 + 20 * abs(i - 10)) for i in range(24)]
    mirrored(h, prev, cands, cam, 20)
    assert h.detail["wall"] == "side" and abs(h.detail["wall_t"] - 0.5) < 0.05
    h.detail = {}
    mirrored(h, prev, [candidates(240 - 10 * i) for i in range(24)], cam, 20)
    assert not h.detail


def test_back_glass_requires_size_peak_and_motion():
    from nitomatch.sports.padel.glass import back_contacts

    frames = [[(60 + 12 * abs(i - 5), 180 + 4 * i, 5 - 0.4 * abs(i - 5))] for i in range(11)]
    assert any(f == 5 for f, _ in back_contacts(frames, 20))
    assert not list(back_contacts([[(60, 180, 5)]] * 12, 20))
    assert not list(back_contacts([[(x, y, 5)] for [(x, y, _)] in frames], 20))


def test_non_broadcast_frames_are_ignored():
    from nitomatch.sports.padel.broadcast import read_panel

    for layout in ("cyan", "magenta"):
        assert read_panel(np.zeros((90, 300, 3), np.uint8), layout) is None


def test_glass_outside_frame_has_no_invented_timestamp_or_pane():
    from nitomatch.sports.padel.rallies import edge_return

    signs = SimpleNamespace(sps=20, cam=SimpleNamespace(center=[5, -2, 5], width=100, height=100))
    cands = [np.empty((0, 3)) for _ in range(40)]
    for i, x, y in [(10, 78, 56), (11, 83, 60), (15, 98, 93), (21, 97, 68), (22, 95, 65)]:
        cands[i] = np.array([[x, y, 1.0]])
    h = SimpleNamespace(f=31, end=0, pos=[8, 2], detail={})
    r = SimpleNamespace(hits=[SimpleNamespace(f=0, end=1), h])
    edge_return(r, signs, cands)
    assert h.detail == {"wall": "unknown"} and h.bounced
    h.detail = {}
    cands[15] = np.empty((0, 3))
    edge_return(r, signs, cands)
    assert not h.detail


def test_cut_off_clip_does_not_confirm_a_winner():
    from nitomatch.sports.padel.broadcast import confirm

    r = _serve(5)
    r.board_cut = r.incomplete = True
    r.sure = 0.9
    r.end_won = 0
    confirm(r)
    assert r.sure == 0.5 and r.end_won is None and r.outcome == "unknown"


def test_double_bounce_needs_both_peaks():
    from nitomatch.sports.padel.rallies import terminal

    r = _serve(0)
    r.hits.append(events.Hit(10, 0, 0, np.array([4.0, 4.0]), np.zeros(2), 2.0))
    r.f_end = 39
    cam = SimpleNamespace(center=[5, -2, 5], height=400, width=720)
    view = SimpleNamespace(to_court=lambda pts: np.array([[5.0, 14.0]]))
    seq = [
        np.array([[300.0, y, 1.0]])
        for y in [90] * 21
        + [106, 116, 122, 115, 100, 95, 90, 90, 90, 90, 90, 90, 90, 90, 90, 95, 100, 107, 112, 107, 100, 96, 95]
    ]
    terminal(r, cam, view, seq, 20)
    assert r.end_won == 0 and r.twice
    r.end_won = None
    terminal(r, cam, view, seq[:39], 20)
    assert r.end_won is None


def test_double_glass_needs_three_visible_legs():
    cam = SimpleNamespace(project=lambda points: points[:, :2])
    ts = np.linspace(0.01, 0.59, 17)
    for x, y, expected in [(1.0, 3.0, "side_back"), (3.0, 1.0, "back_side"), (2.0, 2.0, None)]:
        start = np.array([x, y, 0.0])
        virtual = np.array([x - 4, y - 4, 1.0])
        path, _ = reading.flight_between(start, virtual, 0.6, ts)
        end = virtual.copy()
        end[:2] *= -0.76
        observed = np.maximum(path[:, :2], -0.76 * path[:, :2])
        assert glass.reflected(start, end, ts, 0.6, cam, observed, 0.08, 3.0)[1] == expected


def test_double_glass_relabel_removes_both_old_times():
    h = events.Hit(25, 1, 0, np.zeros(2), np.zeros(2), 1)
    h.detail.update(wall="side_back", wall_times=[0.3, 0.5], wall_t=0.3)
    corrections.relabel([h], {"1.00": "double_glass"}, 25)
    assert h.detail == {"variant": "double_glass", "relabelled": True}
    assert h.kind == "groundstroke"


def test_repeated_edits_ignore_normal_motion_and_isolated_changes():
    from nitomatch.sports.padel.broadcast import visual_windows

    frames = np.ones(600)
    frames[50] = 9
    assert not visual_windows(frames, 20)
    frames[[150, 350, 480]] = 8
    assert visual_windows(frames, 20) == [(i, False) for i in (50, 150, 350, 480)]


def test_cut_short_net_evidence_overrides_position():
    from nitomatch.sports.padel.highlights import verdict

    r = events.Rally([SimpleNamespace(f=78, end=0)], 97, visual_cut=100)
    frames = np.arange(87, 99)
    net = SimpleNamespace(f=frames, z=np.zeros_like(frames), x=np.linspace(4, 5, len(frames)))
    signs = SimpleNamespace(sps=20, cam=None, players=None, net=net)
    verdict(r, signs)
    assert r.end_won == 1 and r.outcome == "net"
    r.incomplete = True
    verdict(r, signs)
    assert r.end_won is None and r.sure == 0.5


def test_masked_net_return_requires_ball_in_incoming_lane():
    from nitomatch.sports.padel.rallies import net_return

    frames = np.array([18, 19, 20, 30, 32, 34, 36, 38])
    net = SimpleNamespace(f=frames, x=np.full(8, 3.0), z=np.array([2.0, 1.5, 1.1, 0.2, 0.2, 0.2, 0.2, 0.2]))
    signs = SimpleNamespace(
        sps=20, net=net, cam=SimpleNamespace(center=[5, -2, 6]), swings=SimpleNamespace(fast=np.zeros((1, 40)))
    )
    r = events.Rally([SimpleNamespace(), SimpleNamespace(f=5, end=1), SimpleNamespace(f=20, slot=0, end=0)], 21)
    net.x[3:] = 7
    net_return(r, signs)
    assert len(r.hits) == 3
    net.x[3:] = 3.4
    net_return(r, signs)
    assert len(r.hits) == 2 and r.end_won == 0 and r.stopped


def test_high_arc_requires_both_legs_and_no_service():
    from nitomatch.sports.padel.contacts import high_arc

    h = SimpleNamespace(f=0, end=0, serve=False, pos=[5, 2])
    nxt = SimpleNamespace(f=30)
    cam = SimpleNamespace(height=720, project=lambda p: np.array([[640.0, 120.0]]))
    signs = SimpleNamespace(sps=20, cam=cam, cands=[np.array([[640.0, 60 + (15 - i) ** 2]]) for i in range(30)])
    assert high_arc(h, nxt, signs)
    h.serve = True
    assert not high_arc(h, nxt, signs)
    h.serve = False
    signs.cands = signs.cands[:17]
    assert not high_arc(h, nxt, signs)


def test_an_arm_up_votes_for_the_hand_it_is():
    from nitomatch.sports.padel.shots import Gesture, hand_vote

    dt = np.linspace(-0.2, 0.2, 9)
    up, down = np.tile([0.0, 0.8], (9, 1)), np.tile([0.0, 0.1], (9, 1))
    assert hand_vote(Gesture(None, down, up, dt, np.ones(9)), overhead=True) > 0
    assert hand_vote(Gesture(None, up, down, dt, np.ones(9)), overhead=True) < 0
