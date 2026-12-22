"""Tracking helpers: who is who between partners, feet hidden behind somebody, zoomed detections."""

import numpy as np
import pytest

from nitobad.detect import L_ANK, L_HIP, L_KNEE, L_SHO, R_ANK, R_HIP, R_KNEE, R_SHO, Detection, foot_point
from nitobad.court import COURT_LENGTH, COURT_WIDTH, NET_Y
from nitobad.tracker import (
    MOVING_M,
    TrackerConfig,
    _drop_hidden_feet,
    _on_side,
    _Slot,
    chosen_players,
    find_init_frame,
    find_partial_start,
    fix_swaps,
    initial_players,
    merge_detections,
    player_motion,
    static_spots,
    track,
    tracked_side,
    unclear_pick,
)


def outfit(k: int) -> np.ndarray:
    """A colour histogram with all its weight in one bin: two different k, two different outfits."""
    h = np.full(144, 1e-4, dtype=np.float32)
    h[k] = 1.0
    return h / h.sum()


def det(x: float, y: float, app: np.ndarray | None, px: float | None = None) -> Detection:
    px = 100 * x if px is None else px
    d = Detection(
        bbox=np.array([px, 100.0, px + 40, 200.0]), conf=0.9, kpts=np.zeros((17, 3), dtype=np.float32), app=app
    )
    d.court = np.array([x, y])
    return d


def two_partners(n: int, swapped: range, same_outfit: bool = False):
    """Side A: two partners 3 m apart who come together around frame n // 2. `assign` has
    their names exchanged over `swapped`."""
    all_dets, assign = [], np.full((4, n), -1, dtype=np.int32)
    for f in range(n):
        gap = 3.0 if abs(f - n // 2) > 5 else 0.4  # they meet in the middle of the clip
        dets = [
            det(1.5, 3.0, outfit(3)),
            det(1.5 + gap, 3.0, outfit(3 if same_outfit else 90)),
            det(1.5, 10.0, outfit(20)),
            det(4.5, 10.0, outfit(60)),
        ]
        all_dets.append(dets)
        assign[:, f] = [1, 0, 2, 3] if f in swapped else [0, 1, 2, 3]
    return all_dets, assign


def test_partners_exchanged_after_crossing_get_their_names_back():
    n = 120
    all_dets, assign = two_partners(n, swapped=range(n // 2, n))
    fixed = fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0)
    assert abs(fixed - n // 2) <= 6  # from where they met on
    assert (assign[0, n // 2 + 6 :] == 0).all() and (assign[1, n // 2 + 6 :] == 1).all()
    assert (assign[0, : n // 2 - 6] == 0).all()  # what was right stays
    assert (assign[2] == 2).all() and (assign[3] == 3).all()  # the other side was never wrong


def test_partners_dressed_alike_are_left_alone():
    n = 120
    all_dets, assign = two_partners(n, swapped=range(n // 2, n), same_outfit=True)
    before = assign.copy()
    assert fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0) == 0
    assert (assign == before).all()


def test_partners_dressed_alike_are_told_apart_by_their_shoes():
    n = 120
    all_dets, assign = two_partners(n, swapped=range(n // 2, n), same_outfit=True)
    for dets in all_dets:
        dets[0].shoes, dets[1].shoes = outfit(4)[:72], outfit(50)[:72]
    fixed = fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0)
    assert abs(fixed - n // 2) <= 6
    assert (assign[0, n // 2 + 6 :] == 0).all() and (assign[1, n // 2 + 6 :] == 1).all()


def test_a_right_tracking_is_not_touched():
    all_dets, assign = two_partners(120, swapped=range(0))
    assert fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0) == 0


def test_the_names_are_put_back_only_when_the_sport_asks(monkeypatch):
    from nitobad import tracker

    calls = []
    monkeypatch.setattr(tracker, "fix_swaps", lambda *a, **k: calls.append(1) or 0)
    all_dets, _ = two_partners(60, swapped=range(0))
    tracker.track(all_dets, TrackerConfig(players_per_side=2), init_frame=0)
    assert calls == [1]  # on by default
    tracker.track(all_dets, TrackerConfig(players_per_side=2, fix_swaps=False), init_frame=0)
    assert calls == [1]  # partners in one kit: left as tracked


def body(ankles: bool, knees: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """A standing player whose box is cut where the legs are hidden."""
    k = np.zeros((17, 3), dtype=np.float32)
    for i, y in ((L_SHO, 130.0), (R_SHO, 130.0), (L_HIP, 180.0), (R_HIP, 180.0)):
        k[i] = [100.0, y, 0.9]
    if knees:
        k[L_KNEE], k[R_KNEE] = [100.0, 225.0, 0.9], [100.0, 225.0, 0.9]
    if ankles:
        k[L_ANK], k[R_ANK] = [100.0, 270.0, 0.9], [100.0, 270.0, 0.9]
    bottom = 280.0 if ankles else (230.0 if knees else 185.0)
    return np.array([80.0, 100.0, 120.0, bottom]), k


def test_feet_hidden_behind_somebody_are_placed_from_the_body_not_the_box():
    seen = foot_point(*body(ankles=True))[1]
    from_knees = foot_point(*body(ankles=False))[1]
    from_torso = foot_point(*body(ankles=False, knees=False))[1]
    assert abs(from_knees - seen) < 12 and abs(from_torso - seen) < 12
    # the bottom of the box alone would be the knees or the waist: metres away on the floor
    assert from_knees > 260 and from_torso > 260


def test_guessed_feet_are_ignored_between_two_sightings():
    n, fps = 90, 30.0
    foot = np.tile([100.0, 300.0], (n, 1))
    kpts = np.zeros((n, 17, 3), dtype=np.float32)
    kpts[:, [L_ANK, R_ANK], 2] = 0.9
    kpts[30:45, [L_ANK, R_ANK], 2] = 0.0  # legs hidden for half a second
    foot[30:45] = [100.0, 220.0]  # ... and a guess that is far off
    out = _drop_hidden_feet(foot, kpts, fps)
    assert np.isnan(out[30:45]).all() and np.isfinite(out[:30]).all() and np.isfinite(out[45:]).all()
    # hidden until the end: a guess is better than nothing
    kpts[45:, [L_ANK, R_ANK], 2] = 0.0
    assert np.isfinite(_drop_hidden_feet(foot, kpts, fps)).all()


def test_zoomed_detections_replace_the_same_player_and_add_the_missed_one():
    first = [[det(1.5, 3.0, None, px=100)]]
    better = det(1.5, 3.0, None, px=102)
    better.conf = 0.95
    missed = det(4.0, 3.0, None, px=400)
    merged = merge_detections(first, {0: [better, missed]})
    assert len(merged[0]) == 2 and merged[0][0] is better and merged[0][1] is missed
    assert len(first[0]) == 1  # the cached first pass is left as it was


# a beach volleyball court: 16 x 8 m, net at 8 m
BEACH = {"court_width": 8.0, "court_length": 16.0, "net_y": 8.0}


def test_the_default_court_is_badminton():
    cfg = TrackerConfig()
    assert (cfg.court_width, cfg.court_length, cfg.net_y) == (COURT_WIDTH, COURT_LENGTH, NET_Y)


def test_the_side_of_a_player_follows_the_net_of_the_court_given():
    near_the_net = det(4.0, 7.3, None)  # 0.7 m before a beach net, 0.6 m past a badminton one
    beach = TrackerConfig(**BEACH)
    assert _on_side(near_the_net, 0, beach) and not _on_side(near_the_net, 1, beach)
    assert not _on_side(near_the_net, 0, TrackerConfig()) and _on_side(near_the_net, 1, TrackerConfig())


def beach_players(f: int = 0) -> list[Detection]:
    """2 + 2 players on a beach court, the far pair deep in their half (y = 15, past the end
    of a badminton court); partners in different outfits; the near left player walks to the
    net and back over 40 frames."""
    walk = 2.0 + 5.5 * (1 - abs(f - 20) / 20)  # 2 m -> 7.5 m (at the net) -> 2 m
    return [
        det(2.0, walk, outfit(3), px=100),
        det(6.0, 3.0, outfit(30), px=600),
        det(2.0, 15.0, outfit(60), px=200),
        det(6.0, 14.5, outfit(90), px=500),
    ]


def test_players_are_found_on_a_beach_court_and_not_on_a_badminton_one():
    dets = beach_players()
    assert initial_players(dets, 2, **BEACH) == [(0, 0), (0, 1), (1, 2), (1, 3)]
    assert initial_players(dets, 2) is None  # the far pair is behind a badminton court's end
    assert find_init_frame([dets], 2, **BEACH) == 0
    assert find_init_frame([dets], 2) is None


def sure(d: Detection, conf: float) -> Detection:
    d.conf = conf
    return d


def test_the_player_in_the_lines_beats_a_surer_spectator_behind_the_baseline():
    # side B (far): the player in the lines, half turned away; a spectator stands 1 m
    # behind the baseline, fully seen
    dets = [
        det(3.0, 3.0, None, px=100),
        sure(det(3.0, 10.0, None, px=300), 0.55),
        sure(det(4.0, COURT_LENGTH + 1.0, None, px=500), 0.95),
    ]
    assert initial_players(dets, 1) == [(0, 0), (1, 1)]
    # past the lines both, the surer one (nothing else tells them apart)
    dets[1].court = np.array([3.0, COURT_LENGTH + 0.8])
    assert initial_players(dets, 1) == [(0, 0), (1, 2)]
    # ... unless one of them moves
    assert initial_players(dets, 1, motion=[0.0, 0.8, 0.05]) == [(0, 0), (1, 1)]


def test_motion_is_told_from_the_frames_around():
    still, runner = det(1.0, 14.0, None), det(3.0, 10.0, None)
    before = [det(1.02, 14.0, None), det(3.6, 10.5, None)]
    after = [det(1.0, 13.97, None), det(2.5, 9.4, None)]
    moved = player_motion([still, runner], [before, after])
    assert moved[0] < MOVING_M <= moved[1]
    assert player_motion([still], [[], []]) == [0.0]  # nobody seen around: nothing told
    # the lines settle it: no need to look around
    assert not unclear_pick([det(3.0, 3.0, None), det(3.0, 10.0, None), det(4.0, COURT_LENGTH + 1.0, None)], 1)
    assert unclear_pick(
        [det(3.0, 3.0, None), det(3.0, COURT_LENGTH + 0.8, None), det(4.0, COURT_LENGTH + 1.0, None)], 1
    )


def test_the_first_frame_is_one_with_the_players_in_the_lines():
    # frame 0: B's player stands behind the line, a spectator too; frame 3: back in the lines
    def frame(y_b: float) -> list[Detection]:
        return [det(3.0, 3.0, None, px=100), det(3.0, y_b, None, px=300), det(4.5, COURT_LENGTH + 1.0, None, px=500)]

    all_dets = [frame(COURT_LENGTH + 0.6)] * 3 + [frame(11.0)] * 3
    assert find_init_frame(all_dets, 1, preferred=0, gap=1) == 3


def test_the_players_chosen_at_setup_are_found_again():
    cfg = TrackerConfig(players_per_side=1)
    dets = [det(3.0, 3.0, None, px=100), det(3.0, 10.0, None, px=300), det(4.0, COURT_LENGTH + 1.0, None, px=500)]
    boxes = [[101, 99, 140, 201], [498, 100, 541, 200]]  # the near player, the spectator
    assert chosen_players(dets, boxes, 1, cfg) == [(0, 0), (1, 2)]
    assert chosen_players(dets, boxes[:1], 1, cfg) is None  # one box missing
    assert chosen_players(dets, [[101, 99, 140, 201], [900, 100, 940, 200]], 1, cfg) is None  # nobody there
    assert chosen_players(dets, [[498, 100, 541, 200], [101, 99, 140, 201]], 1, cfg) is None  # wrong halves
    far = det(4.0, COURT_LENGTH + 6.0, None, px=700)  # past the tracker's margins
    assert tracked_side(far, cfg) is None and tracked_side(dets[2], cfg) == 1 and tracked_side(dets[0], cfg) == 0


def test_the_boxes_chosen_at_setup_reach_the_analysis():
    import pydantic
    import pytest

    pytest.importorskip("torch")  # the API loads the shuttle model's code
    from nitobad.api import StartRequest
    from nitobad.pipeline import JobSettings

    corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
    boxes = [[101.0, 99.0, 140.0, 201.0], [498.0, 100.0, 541.0, 200.0]]
    sent = StartRequest(corners=corners, mode="singles", player_boxes=boxes).model_dump()
    assert JobSettings.from_dict(sent).player_boxes == boxes
    assert JobSettings.from_dict(StartRequest(corners=corners).model_dump()).player_boxes == []
    with pytest.raises(pydantic.ValidationError):
        StartRequest(corners=corners, player_boxes=[[1.0, 2.0, 3.0]])


def test_the_tracker_follows_four_players_on_a_beach_court():
    all_dets = [beach_players(f) for f in range(40)]
    assign = track(all_dets, TrackerConfig(players_per_side=2, **BEACH), init_frame=0)
    # everyone kept, on their own side, also when the near player stands at the net
    assert (assign == np.array([[0], [1], [2], [3]])).all()


def test_a_line_judge_standing_still_is_ignored_when_asked():
    """A line judge sits just outside side B's sideline all match; B's left player goes
    undetected for a while near him. With ignore_static_officials the slot waits for its
    player instead of taking the judge; without it (and without the guard of play_margin,
    which keeps the judge out too) the judge is taken."""
    n = 60
    judge = (-1.0, 9.0)
    all_dets = []
    for f in range(n):
        dets = [det(1.5, 2.0, outfit(5)), det(4.5, 2.0, outfit(7)), det(*judge, outfit(40)), det(4.5, 11.0, outfit(60))]
        if not 20 <= f < 35:
            dets.append(det(0.3, 9.6, outfit(20)))  # B's left player, near the judge
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=2, fps=25, play_margin=None)
    (spot,) = static_spots(all_dets, cfg)
    assert np.hypot(spot[0] - judge[0], spot[1] - judge[1]) < 0.15
    plain = track(all_dets, cfg, init_frame=0)
    assert (plain[2, 20:35] == 2).any()  # the judge taken for the player
    cfg.ignore_static_officials = True
    ruled = track(all_dets, cfg, init_frame=0)
    assert not (ruled == 2).any()  # never the judge
    assert (ruled[2, 35:] == 4).all()  # the player again once seen
    assert (ruled[[0, 1, 3]] == plain[[0, 1, 3]]).all()  # nobody else moves
    guarded = track(all_dets, TrackerConfig(players_per_side=2, fps=25), init_frame=0)
    assert not (guarded == 2).any() and (guarded[2, 35:] == 4).all()


def spectator_behind(n: int, hidden: range, spectator_y: float = 14.9):
    """Singles: A's player at the middle of their half, B's player near their baseline and a
    spectator standing still 1.5 m behind it (y = 13.4 is the baseline), surer of being a
    person than the player. B's player is not detected over `hidden`."""
    all_dets = []
    for f in range(n):
        spectator = det(3.0, spectator_y, outfit(40), px=600)
        spectator.conf = 0.95
        dets = [det(3.0, 3.0, outfit(5), px=100), spectator]
        if f not in hidden:
            dets.append(det(2.8, 12.9, outfit(20), px=300))
        all_dets.append(dets)
    return all_dets


def test_a_player_lost_near_a_spectator_is_not_replaced_by_them():
    all_dets = spectator_behind(150, range(30, 90))
    unguarded = track(all_dets, TrackerConfig(players_per_side=1, fps=30, play_margin=None), init_frame=0)
    assert (unguarded[1, 30:90] == 1).any()  # the spectator, before the guard
    assign = track(all_dets, TrackerConfig(players_per_side=1, fps=30), init_frame=0)
    assert not (assign[1] == 1).any()  # never the spectator
    assert (assign[1, 90:] == 2).all()  # the player again once seen
    assert (assign[1, 30:90] == -1).all()


def test_a_player_who_walks_out_of_the_lines_is_still_followed():
    """Between two rallies a player walks 3 m behind their baseline and back: followed all
    the way, the guard only stops a lost player from being taken back out there."""
    n = 120
    all_dets = []
    for f in range(n):
        y = 12.0 + 4.4 * min(f, n - f) / (n // 2)  # 12 m -> 16.4 m -> 12 m
        all_dets.append([det(3.0, 3.0, outfit(5), px=100), det(3.0, y, outfit(20), px=300)])
    assign = track(all_dets, TrackerConfig(players_per_side=1, fps=30), init_frame=0)
    assert (assign[1] == 1).all()


def left_on_a_spectator(n: int = 260, back: int = 100, spectator_app=40, intruder: bool = False):
    """Singles: B's player walks out behind their baseline to a spectator standing there, is hidden
    by them, then plays again from frame `back` while the spectator stays."""
    all_dets = []
    for f in range(n):
        y = 12.9 + 2.0 * min(f, 40) / 40  # out to 14.9 m, where the spectator stands
        spectator = det(3.0, 14.9, outfit(spectator_app), px=600)
        dets = [det(3.0, 3.0, outfit(5), px=100), spectator]
        if f < 38:
            dets.append(det(3.0, y, outfit(20), px=300))
        elif f >= back:
            dets.append(det(2.0, 10.0, outfit(20), px=300))
        if intruder and 45 <= f:
            dets.append(det(5.0, 9.0, outfit(77), px=900))  # somebody else walks on the court
        all_dets.append(dets)
    return all_dets


def test_a_player_back_on_the_court_is_taken_back_from_a_spectator():
    all_dets = left_on_a_spectator()
    cfg = TrackerConfig(players_per_side=1, fps=30, fix_swaps=False)
    assert (track(all_dets, cfg, init_frame=0)[1, 60:] == 1).all()  # on the spectator, for good
    cfg.take_back_s = 1.0
    assign = track(all_dets, cfg, init_frame=0)
    assert (assign[1, :15] == 2).all() and (assign[1, 115:] == 2).all()  # the player, soon after they are back
    assert not (assign[1, 40:] == 1).any()  # what the spectator did is not the player's
    assert (assign[0] == 0).all()


def test_somebody_else_on_the_court_does_not_take_the_place_of_a_player():
    """They do not wear what the player wears: the slot waits."""
    cfg = TrackerConfig(players_per_side=1, fps=30, take_back_s=1.0)
    all_dets = left_on_a_spectator(back=170, intruder=True)
    assign = track(all_dets, cfg, init_frame=0)
    apps = [int(np.argmax(all_dets[f][i].app)) for f, i in enumerate(assign[1]) if i >= 0]
    assert 77 not in apps
    assert (np.array([np.argmax(all_dets[f][assign[1, f]].app) for f in range(185, 260)]) == 20).all()


def test_a_player_out_of_the_lines_keeps_their_slot_while_the_court_is_empty():
    """Nobody in the lines to give the slot to: a player fetching the shuttle stays followed."""
    n = 150
    all_dets = [
        [det(3.0, 3.0, outfit(5), px=100), det(3.0, 12.0 + 4.0 * min(f, n - f) / (n // 2), outfit(20), px=300)]
        for f in range(n)
    ]
    assign = track(all_dets, TrackerConfig(players_per_side=1, fps=30, take_back_s=1.0), init_frame=0)
    assert (assign[1] == 1).all()


def test_after_a_cut_a_player_is_looked_for_in_the_lines_only():
    """The video skips a pause: B's player is suddenly 3 m away from where they were, in the lines,
    and somebody dressed about the same stands half a metre behind the baseline, closer to it."""
    n = 120
    all_dets = []
    for f in range(n):
        dets = [det(3.0, 3.0, outfit(5), px=100)]
        if f < 20:
            dets.append(det(3.0, 13.0, outfit(20), px=300))
        elif f >= 70:
            dets += [det(3.0, 13.9, outfit(20), px=600), det(2.0, 10.0, outfit(20), px=300)]
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=1, fps=30)
    assert (track(all_dets, cfg, init_frame=0)[1, 70:] == 1).all()  # the closest one
    cfg.only_players = True
    assert (track(all_dets, cfg, init_frame=0)[1, 70:] == 2).all()


def test_after_a_cut_a_player_is_found_again_at_the_other_end_of_his_half():
    """B's player left for the wall, the video is cut there; he serves from the other corner, farther
    than any move the tracker allows, and the light changed how his outfit looks."""
    n = 120
    all_dets = []
    for f in range(n):
        dets = [det(3.0, 3.0, outfit(5), px=100)]
        if f < 20:
            dets.append(det(0.5 - 0.06 * f, 13.0, outfit(20), px=300))
        elif f >= 70:
            dets.append(det(4.6, 8.8, outfit(40), px=600))
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=1, fps=30, only_players=True)
    assert (track(all_dets, cfg, init_frame=0)[1, 70:] == 1).all()


def test_a_player_who_jumps_does_not_leave_his_place_to_the_spectator_behind():
    """B's player jumps at the baseline and is not detected for some frames; somebody stands 2 m
    behind it, in another part of the picture."""
    n = 120
    all_dets = []
    for f in range(n):
        dets = [det(3.0, 3.0, outfit(5), px=100), det(3.0, 15.2, outfit(24), px=360)]
        y = min(12.0 + 0.15 * max(f - 30, 0), 14.3)
        if not 45 <= f < 60:
            dets.append(det(3.0, y if f < 60 else 12.5, outfit(20), px=300 + (y - 12) * 4 if f < 60 else 310))
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=1, fps=30)
    assert (track(all_dets, cfg, init_frame=0)[1, 45:60] == 1).any()
    cfg.only_players = True
    held = track(all_dets, cfg, init_frame=0)[1]
    assert not (held[45:60] == 1).any() and (held[:45] == 2).all() and (held[65:] == 2).all()


def test_a_player_jumping_at_the_net_stays_with_his_team_when_outfits_tell_the_sides():
    """Doubles in matching kits. A's front player walks up to the net and jumps: his feet are
    projected over the net, beyond the tolerance, while B's front player goes undetected.
    With one_outfit_per_side he stays in A's slot; by default B's slot takes him."""
    n = 100
    jump = range(56, 64)
    all_dets = []
    for f in range(n):
        y = NET_Y - 2.5 + 2.2 * min(max(f - 30, 0), 20) / 20  # up to 0.3 m from the net
        if f in jump:
            y = NET_Y + 0.8  # in the air: feet seen over the net
        dets = [det(1.5, 2.0, outfit(5)), det(3.2, y, outfit(5)), det(1.5, NET_Y + 4.0, outfit(60), px=600.0)]
        if f < 50 or f >= 70:
            dets.append(det(4.5, NET_Y + 1.5, outfit(60), px=700.0))  # B's front player, unseen 50-69
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=2, fps=25)
    plain = track(all_dets, cfg, init_frame=0)
    assert any(1 in plain[2:, f] for f in jump)  # B's slot holds A's player
    cfg.one_outfit_per_side = True
    ruled = track(all_dets, cfg, init_frame=0)
    for f in jump:
        assert ruled[1, f] == 1 and 1 not in ruled[2:, f]
    assert (ruled[:, :50] == plain[:, :50]).all()  # before the net play, as before


def test_one_player_is_never_held_by_both_sides_of_the_net():
    """Doubles, a front player of side A at the net, the facing player of side B unseen for a
    while: the A player's feet are within the net tolerance of both sides, and B's slot, which
    last saw its player just across the net, must not take him too."""
    n = 40
    all_dets = []
    for f in range(n):
        front_a = det(3.2, NET_Y - 1.0 + min(f, 10) * 0.08, outfit(3))  # walks up to 0.2 m from the net
        dets = [det(1.5, 2.0, outfit(5)), front_a, det(1.5, 11.0, outfit(20))]
        if f < 10:
            dets.append(det(3.0, NET_Y + 1.2 - f * 0.05, outfit(60)))  # B's front player, then unseen
        all_dets.append(dets)
    assign = track(all_dets, TrackerConfig(players_per_side=2), init_frame=0)
    for f in range(n):
        held = [i for i in assign[:, f] if i >= 0]
        assert len(held) == len(set(held)), f"frame {f}: one detection in two slots {assign[:, f]}"
    assert (assign[1, 12:] == 1).all()  # A keeps its player


def far_player_hidden(n: int, seen_from: int) -> list[list[Detection]]:
    """beach_players standing still, the far right player seen only from frame `seen_from` on."""
    return [[d for k, d in enumerate(beach_players(0)) if k != 3 or f >= seen_from] for f in range(n)]


def test_without_partial_start_every_player_must_be_seen_first():
    all_dets = far_player_hidden(30, seen_from=10)
    with pytest.raises(ValueError):
        track(all_dets, TrackerConfig(players_per_side=2, fps=10, **BEACH), init_frame=0)


def test_a_partial_start_takes_the_hidden_player_up_once_seen():
    all_dets = far_player_hidden(30, seen_from=10)
    cfg = TrackerConfig(players_per_side=2, fps=10, partial_start=True, **BEACH)
    assert find_partial_start(all_dets, cfg) == 0  # the first third shows 3 players at most: its first frame
    assign = track(all_dets, cfg, init_frame=0)
    assert (assign[:3] == np.array([[0], [1], [2]])).all()  # the players seen from the start
    assert (assign[3, :10] == -1).all()
    taken = 10 + round(0.5 * cfg.fps) - 1  # seen in the lines for half a second
    assert (assign[3, taken:] == 3).all() and (assign[3, :taken] == -1).all()


def test_the_partial_start_is_the_frame_showing_the_most_players():
    all_dets = far_player_hidden(30, seen_from=4)
    cfg = TrackerConfig(players_per_side=2, fps=10, partial_start=True, **BEACH)
    assert find_partial_start(all_dets, cfg) == 4


def test_a_smoothed_slot_stays_steady_on_a_shaking_floor_point():
    """A far player standing still whose floor point shakes by 0.8 m from one frame to the next."""
    shaking = [det(3.0 + (0.4 if f % 2 else -0.4), 14.0, None) for f in range(30)]
    raw, smooth = _Slot(0, 1, shaking[0]), _Slot(0, 1, shaking[0])
    cfg = TrackerConfig(fps=15, position_smoothing=(0.3, 0.05))
    for d in shaking[1:]:
        raw.update(d, update_app=False)
        smooth.update(d, update_app=False, cfg=cfg)
    assert abs(raw.pos[0] - 3.0) == pytest.approx(0.4)  # where the last detection was
    assert abs(smooth.pos[0] - 3.0) < 0.15


def test_a_smoothed_tracker_keeps_up_with_a_running_player():
    """The near left player runs across at 7 m/s (filmed at 30 fps): the smoothed slot lags
    behind the detections but never loses them."""
    n = 60
    all_dets = []
    for f in range(n):
        dets = beach_players(0)
        dets[0] = det(1.0 + 7.0 * f / 30 / 2, 3.0, outfit(3), px=100)  # 1 m -> 8 m in 2 s
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=2, fps=30, position_smoothing=(0.3, 0.05), **BEACH)
    assign = track(all_dets, cfg, init_frame=0)
    assert (assign == np.array([[0], [1], [2], [3]])).all()
