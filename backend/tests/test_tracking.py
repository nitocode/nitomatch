"""Tracking helpers: who is who between partners, feet hidden behind somebody, zoomed detections."""
import numpy as np

from nitobad.detect import L_ANK, L_HIP, L_KNEE, L_SHO, R_ANK, R_HIP, R_KNEE, R_SHO, Detection, foot_point
from nitobad.court import COURT_LENGTH, COURT_WIDTH, NET_Y
from nitobad.tracker import (
    TrackerConfig,
    _drop_hidden_feet,
    _on_side,
    find_init_frame,
    fix_swaps,
    initial_players,
    merge_detections,
    static_spots,
    track,
)


def outfit(k: int) -> np.ndarray:
    """A colour histogram with all its weight in one bin: two different k, two different outfits."""
    h = np.full(144, 1e-4, dtype=np.float32)
    h[k] = 1.0
    return h / h.sum()


def det(x: float, y: float, app: np.ndarray | None, px: float | None = None) -> Detection:
    px = 100 * x if px is None else px
    d = Detection(bbox=np.array([px, 100.0, px + 40, 200.0]), conf=0.9, kpts=np.zeros((17, 3), dtype=np.float32), app=app)
    d.court = np.array([x, y])
    return d


def two_partners(n: int, swapped: range, same_outfit: bool = False):
    """Side A: two partners 3 m apart who come together around frame n // 2. `assign` has
    their names exchanged over `swapped`."""
    all_dets, assign = [], np.full((4, n), -1, dtype=np.int32)
    for f in range(n):
        gap = 3.0 if abs(f - n // 2) > 5 else 0.4          # they meet in the middle of the clip
        dets = [det(1.5, 3.0, outfit(3)), det(1.5 + gap, 3.0, outfit(3 if same_outfit else 90)),
                det(1.5, 10.0, outfit(20)), det(4.5, 10.0, outfit(60))]
        all_dets.append(dets)
        assign[:, f] = [1, 0, 2, 3] if f in swapped else [0, 1, 2, 3]
    return all_dets, assign


def test_partners_exchanged_after_crossing_get_their_names_back():
    n = 120
    all_dets, assign = two_partners(n, swapped=range(n // 2, n))
    fixed = fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0)
    assert abs(fixed - n // 2) <= 6                                 # from where they met on
    assert (assign[0, n // 2 + 6:] == 0).all() and (assign[1, n // 2 + 6:] == 1).all()
    assert (assign[0, :n // 2 - 6] == 0).all()                      # what was right stays
    assert (assign[2] == 2).all() and (assign[3] == 3).all()        # the other side was never wrong


def test_partners_dressed_alike_are_left_alone():
    n = 120
    all_dets, assign = two_partners(n, swapped=range(n // 2, n), same_outfit=True)
    before = assign.copy()
    assert fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0) == 0
    assert (assign == before).all()


def test_a_right_tracking_is_not_touched():
    all_dets, assign = two_partners(120, swapped=range(0))
    assert fix_swaps(all_dets, assign, TrackerConfig(players_per_side=2), init_frame=0) == 0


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
    kpts[30:45, [L_ANK, R_ANK], 2] = 0.0          # legs hidden for half a second
    foot[30:45] = [100.0, 220.0]                  # ... and a guess that is far off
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
    assert len(first[0]) == 1                      # the cached first pass is left as it was


# a beach volleyball court: 16 x 8 m, net at 8 m
BEACH = {"court_width": 8.0, "court_length": 16.0, "net_y": 8.0}


def test_the_default_court_is_badminton():
    cfg = TrackerConfig()
    assert (cfg.court_width, cfg.court_length, cfg.net_y) == (COURT_WIDTH, COURT_LENGTH, NET_Y)


def test_the_side_of_a_player_follows_the_net_of_the_court_given():
    near_the_net = det(4.0, 7.3, None)     # 0.7 m before a beach net, 0.6 m past a badminton one
    beach = TrackerConfig(**BEACH)
    assert _on_side(near_the_net, 0, beach) and not _on_side(near_the_net, 1, beach)
    assert not _on_side(near_the_net, 0, TrackerConfig()) and _on_side(near_the_net, 1, TrackerConfig())


def beach_players(f: int = 0) -> list[Detection]:
    """2 + 2 players on a beach court, the far pair deep in their half (y = 15, past the end
    of a badminton court); partners in different outfits; the near left player walks to the
    net and back over 40 frames."""
    walk = 2.0 + 5.5 * (1 - abs(f - 20) / 20)          # 2 m -> 7.5 m (at the net) -> 2 m
    return [det(2.0, walk, outfit(3), px=100), det(6.0, 3.0, outfit(30), px=600),
            det(2.0, 15.0, outfit(60), px=200), det(6.0, 14.5, outfit(90), px=500)]


def test_players_are_found_on_a_beach_court_and_not_on_a_badminton_one():
    dets = beach_players()
    w, length, net = BEACH["court_width"], BEACH["court_length"], BEACH["net_y"]
    assert initial_players(dets, 2, width=w, length=length, net_y=net) == [(0, 0), (0, 1), (1, 2), (1, 3)]
    assert initial_players(dets, 2) is None        # the far pair is behind a badminton court's end
    assert find_init_frame([dets], 2, width=w, length=length, net_y=net) == 0
    assert find_init_frame([dets], 2) is None


def test_the_tracker_follows_four_players_on_a_beach_court():
    all_dets = [beach_players(f) for f in range(40)]
    assign = track(all_dets, TrackerConfig(players_per_side=2, **BEACH), init_frame=0)
    # everyone kept, on their own side, also when the near player stands at the net
    assert (assign == np.array([[0], [1], [2], [3]])).all()


def test_a_line_judge_standing_still_is_ignored_when_asked():
    """A line judge sits just outside side B's sideline all match; B's left player goes
    undetected for a while near him. With ignore_static_officials the slot waits for its
    player instead of taking the judge; by default nothing changes."""
    n = 60
    judge = (-1.0, 9.0)
    all_dets = []
    for f in range(n):
        dets = [det(1.5, 2.0, outfit(5)), det(4.5, 2.0, outfit(7)), det(*judge, outfit(40)),
                det(4.5, 11.0, outfit(60))]
        if not 20 <= f < 35:
            dets.append(det(0.3, 9.6, outfit(20)))           # B's left player, near the judge
        all_dets.append(dets)
    cfg = TrackerConfig(players_per_side=2, fps=25)
    (spot,) = static_spots(all_dets, cfg)
    assert np.hypot(spot[0] - judge[0], spot[1] - judge[1]) < 0.15
    plain = track(all_dets, cfg, init_frame=0)
    assert (plain[2, 20:35] == 2).any()                       # the judge taken for the player
    cfg.ignore_static_officials = True
    ruled = track(all_dets, cfg, init_frame=0)
    assert not (ruled == 2).any()                             # never the judge
    assert (ruled[2, 35:] == 4).all()                         # the player again once seen
    assert (ruled[[0, 1, 3]] == plain[[0, 1, 3]]).all()       # nobody else moves
