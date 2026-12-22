"""Fusing cameras: synthetic views in metres (no video, no GPU)."""

from pathlib import Path

import numpy as np

from nitomatch.sports.football.fuse import (
    View,
    ball_offset,
    ball_track,
    cross,
    crossing,
    depth_bias,
    merged,
    pair,
    positions,
    pushed,
    read_positions,
    repair,
    sample,
    settle,
    sight,
    split,
    write_positions,
)

RATE = 10
TIMES = np.round(np.arange(0, 30, 0.1), 3)


def walk(x0, y0, x1, y1, t0=0.0, t1=30.0, step=0.04):
    t = np.arange(t0, t1, step)
    return t, np.c_[np.linspace(x0, x1, len(t)), np.linspace(y0, y1, len(t))]


def view(camera, position, players, offset=(0.0, 0.0), noise=0.1, seed=0):
    """players = id -> list of (track, t, xy) pieces as this camera sees them (its own ids, its own errors)."""
    rng = np.random.default_rng(seed)
    tracks, entries = {}, {}
    for pid, pieces in players.items():
        entries[pid] = {"id": pid, "team": pid[0], "role": "player", "name": None, "pieces": []}
        for track, t, xy in pieces:
            frames = np.round(t * 25).astype(int)
            xy = xy + np.asarray(offset) + rng.normal(0, noise, xy.shape)
            tracks[track] = np.c_[frames, t, xy]
            entries[pid]["pieces"].append([track, int(frames[0]), int(frames[-1])])
    return View(camera, np.asarray(position, float), entries, tracks)


SAM = walk(5, 4, 25, 4)  # runs near camera 1's side (y = -3)
LEO = walk(25, 12, 5, 12)  # runs near camera 2's side (y = 19)


def two_cameras():
    """Camera 1 on the side y = 0, camera 2 on the other side: each sees Sam and Léo, under its own ids."""
    cam1 = view("cam1", (15, -3), {"A1": [(1, *SAM)], "A2": [(2, *LEO)]}, seed=1)
    cam2 = view("cam2", (15, 19), {"A7": [(5, *LEO)], "A9": [(6, *SAM)]}, offset=(0.4, 0.3), seed=2)
    return cam1, cam2


def test_sample_takes_the_nearest_row_within_half_a_step():
    path = np.array([[0.0, 1, 1], [0.04, 2, 2], [1.0, 9, 9]])
    xy = sample(path, np.array([0.0, 0.05, 0.5, 1.02]))
    assert xy[0].tolist() == [1, 1] and xy[1].tolist() == [2, 2] and np.isnan(xy[2, 0]) and xy[3].tolist() == [9, 9]


def test_nothing_is_placed_outside_the_play():
    """The match file says the play runs from 0:10 to 0:25: no position before or after (nothing counted)."""
    from nitomatch.sports.football.fuse import grid

    cams = two_cameras()
    assert grid(cams)[0] == 0.0 and grid(cams)[-1] >= 29.9
    times = grid(cams, (10.0, 25.0))
    assert times[0] == 10.0 and times[-1] == 25.0 and len(times) == 151
    assert len(grid(cams, (10.0, None))) == len(grid(cams)) - 100


def test_players_of_two_cameras_are_paired_by_where_they_are():
    cam1, cam2 = two_cameras()
    fused, alone = pair([cam1, cam2], TIMES)
    assert {f.id: f.views["cam2"] for f in fused} == {"A1": "A9", "A2": "A7"} and not alone


def test_a_name_the_owner_gave_in_two_cameras_is_one_player():
    """The owner named the players found (cards.json): camera 2's A7 is Sam for him, though it is seen where
    camera 1 sees Léo. His word pairs them; who he did not name is paired by where they are, with whom is left."""
    cam1, cam2 = two_cameras()
    cam1.players["A1"]["name"] = cam2.players["A7"]["name"] = "Sam"
    cam1.held = {1: [(0, 750, "Sam")]}
    cam2.held = {5: [(0, 750, "Sam")]}
    fused, alone = pair([cam1, cam2], TIMES)
    assert {f.id: f.views.get("cam2") for f in fused} == {"A1": "A7", "A2": None} and alone == [("cam2", "A9")]
    # a name read on a shirt in both cameras says less than where the players are
    cam1.held = cam2.held = {}
    fused, alone = pair([cam1, cam2], TIMES)
    assert {f.id: f.views["cam2"] for f in fused} == {"A1": "A9", "A2": "A7"} and not alone
    # two names of the owner's are two people, even seen at the same place
    cam1, cam2 = two_cameras()
    cam1.players["A1"]["name"], cam2.players["A9"]["name"] = "Sam", "Noah"
    cam1.held, cam2.held = {1: [(0, 750, "Sam")]}, {6: [(0, 750, "Noah")]}
    fused, alone = pair([cam1, cam2], TIMES)
    assert {f.id: f.views.get("cam2") for f in fused} == {"A1": None, "A2": "A7"} and alone == [("cam2", "A9")]


def test_the_nearer_camera_counts_more():
    cam1, cam2 = two_cameras()
    fused, _ = pair([cam1, cam2], TIMES)
    where, cams, counts = positions([cam1, cam2], fused, TIMES)
    sam = where["A1"]
    # Sam (y = 4) is near camera 1 (y = -3): the fused y is close to camera 1's 4.0, not camera 2's 4.3
    assert abs(np.nanmedian(sam[:, 1]) - 4.0) < 0.1
    assert counts["several cameras"] > 0.9 * counts["seen"] and cams["A1"][0] == "cam1+cam2"


def too_close(camera, position, bias, players, seed):
    """A view whose camera places everyone a + b·r² metres off along its line of sight (bias = (a, b))."""
    seen = {}
    for pid, pieces in players.items():
        seen[pid] = []
        for track, t, xy in pieces:
            far, way = sight(xy, np.asarray(position, float))
            seen[pid].append((track, t, xy + (bias[0] + bias[1] * far**2)[:, None] * way))
    return view(camera, position, seen, noise=0.05, seed=seed)


def three_lanes():
    return {"A1": [(1, *walk(4, 3, 26, 3))], "A2": [(2, *walk(26, 9, 4, 9))], "A3": [(3, *walk(8, 15, 24, 15))]}


def test_each_camera_is_put_right_by_the_other():
    """Two cameras at opposite corners, each placing people too close to itself, the further the more: what each
    one is off by is found from the gap between the two, and taken away."""
    lanes = three_lanes()
    cam1 = too_close("cam1", (0, 0), (-0.4, -0.0003), lanes, seed=1)
    cam2 = too_close("cam2", (30, 18), (-0.3, -0.0007), {f"B{k}": v for k, v in enumerate(lanes.values())}, seed=2)
    truth = sample(np.c_[lanes["A1"][0][1], lanes["A1"][0][2]], TIMES)
    before = np.nanmedian(
        np.linalg.norm(sample(cam1.path([(1, 0, 10**6)]), TIMES) - sample(cam2.path([(1, 0, 10**6)]), TIMES), axis=1)
    )
    bias = depth_bias([cam1, cam2], TIMES)
    for camera, (a, b) in (("cam1", (-0.4, -0.0003)), ("cam2", (-0.3, -0.0007))):
        for far in (8.0, 16.0, 26.0):
            assert abs(bias[camera][0] + bias[camera][1] * far**2 - (a + b * far**2)) < 0.1
    for cam in (cam1, cam2):
        rows = cam.tracks[1]
        rows[:, 2:4] = pushed(rows[:, 2:4], cam.position, bias[cam.camera])
        assert np.nanmedian(np.linalg.norm(sample(rows[:, 1:4], TIMES) - truth, axis=1)) < 0.12
    assert before > 0.6  # they disagreed by more than half a metre


def test_cameras_that_cannot_tell_who_is_wrong_are_left_as_they_are():
    lanes = three_lanes()
    side_by_side = [
        too_close("cam1", (14, -8), (-0.4, 0.0), lanes, seed=1),
        too_close("cam2", (16, -8), (-0.2, 0.0), lanes, seed=2),
    ]
    assert depth_bias(side_by_side, TIMES) == {}  # the same line of sight: only their difference shows
    assert depth_bias(side_by_side[:1], TIMES) == {}  # one camera: nobody to ask
    short = np.round(np.arange(0, 5, 0.1), 3)
    assert (
        depth_bias(
            [
                too_close("cam1", (0, 0), (-0.4, 0.0), lanes, seed=1),
                too_close("cam2", (30, 18), (-0.3, 0.0), lanes, seed=2),
            ],
            short,
        )
        == {}
    )  # too little seen


def test_two_lines_of_sight_that_cross_say_where_someone_is():
    """Each camera is a metre wrong on how far the player is, along its own line of sight: where the two lines
    cross is right, half way between the two positions is not."""
    truth, cameras = np.array([15.0, 9.0]), np.array([[0.0, 0.0], [30.0, 0.0]])
    seen = np.array([truth + 1.0 * sight(truth, c)[1][0] for c in cameras])
    found = merged(seen, cameras)
    assert np.linalg.norm(found - truth) < 0.5 * np.linalg.norm(seen.mean(axis=0) - truth)
    assert np.allclose(merged(seen[:1], cameras[:1]), seen[0])  # one camera: what it says


def test_a_player_hidden_from_one_camera_stays_seen():
    cam1, cam2 = two_cameras()
    t, xy = SAM
    hidden = (t > 10) & (t < 20)  # camera 1 loses Sam for 10 s
    cam1.tracks[1] = cam1.tracks[1][~hidden]
    fused, _ = pair([cam1, cam2], TIMES)
    where, cams, _ = positions([cam1, cam2], fused, TIMES)
    assert np.isnan(where["A1"][:, 0]).mean() < 0.02
    assert cams["A1"][150] == "cam2"  # at 15 s, only camera 2 sees him


def test_the_nearer_camera_fixes_a_swap_of_the_far_one():
    # camera 2 (far from Sam and Léo here: both near y = 2..4) swaps them from 15 s on
    sam, leo = walk(5, 3, 25, 3), walk(25, 5, 5, 5)
    first, second = sam[0] < 15, sam[0] >= 15
    cam1 = view("cam1", (15, -3), {"A1": [(1, *sam)], "A2": [(2, *leo)]}, seed=1)
    cam2 = view(
        "cam2",
        (15, 30),
        {
            "A7": [(5, leo[0][first], leo[1][first]), (7, sam[0][second], sam[1][second])],  # wrong after 15 s
            "A9": [(6, sam[0][first], sam[1][first]), (8, leo[0][second], leo[1][second])],
        },
        seed=2,
    )
    times = np.round(np.arange(0, 30, 0.1), 3)
    fused, _ = pair([cam1, cam2], times)
    before = positions([cam1, cam2], fused, times)[2].get("conflict", 0)
    moved = repair([cam1, cam2], fused, times, [])
    counts = positions([cam1, cam2], fused, times)[2]
    assert moved >= 1 and before > 50 and counts.get("conflict", 0) < 5
    sam_pieces = next(f for f in fused if f.id == "A1").pieces["cam2"]
    assert sorted(p[0] for p in sam_pieces) == [6, 7]


def test_a_track_that_leaves_with_another_player_is_cut_where_the_near_camera_says():
    """Sam and Léo cross far from camera 2 at 15 s: each of its two tracks goes on with the other player, without
    a break. Camera 1, next to them, sees who is who: the tracks are cut at the crossing and each half goes back
    to its player."""
    sam, leo = walk(5, 3, 25, 3), walk(25, 7, 5, 7)
    first = sam[0] < 15
    on_leo_then_sam = (sam[0], np.where(first[:, None], leo[1], sam[1]))
    on_sam_then_leo = (sam[0], np.where(first[:, None], sam[1], leo[1]))
    cam1 = view("cam1", (15, -3), {"A1": [(1, *sam)], "A2": [(2, *leo)]}, seed=1)
    cam2 = view("cam2", (15, 30), {"A7": [(5, *on_leo_then_sam)], "A9": [(6, *on_sam_then_leo)]}, seed=2)
    times = np.round(np.arange(0, 30, 0.1), 3)
    fused, alone = pair([cam1, cam2], times)
    before = positions([cam1, cam2], fused, times)[2].get("conflict", 0)
    assert split([cam1, cam2], fused, times, alone) == 2
    assert repair([cam1, cam2], fused, times, alone) >= 1
    assert before > 100 and positions([cam1, cam2], fused, times)[2].get("conflict", 0) < 8
    sam_pieces = sorted(next(f for f in fused if f.id == "A1").pieces["cam2"])
    assert [p[0] for p in sam_pieces] == [5, 6]  # half of each track
    (_, a0, a1), (_, b0, b1) = sam_pieces
    assert abs(b1 - 15 * 25) <= 8 and abs(a0 - 15 * 25) <= 8  # cut where they crossed (frames at 25 a second)
    # nothing to cut when both cameras see the same players all along
    cams = list(two_cameras())
    assert split(cams, pair(cams, TIMES)[0], TIMES, []) == 0


def test_the_camera_that_is_wrong_is_the_one_whose_story_does_not_join_up():
    """From 10 to 18 s camera 2 follows Léo under Sam's name, right in front of it (it is the nearer camera: being
    nearer does not make it right). Before and after, both cameras agree on where Sam is: camera 2's Sam would
    have jumped 5 m in a tenth of a second, camera 1's walked on. That stretch is taken from Sam and goes to Léo,
    whom camera 1 sees there."""
    sam, leo = walk(5, 14, 25, 14), walk(25, 9, 5, 9)  # both nearer to camera 2 (y = 19) than to camera 1 (y = -3)
    t = sam[0]
    start, wrong, end = t < 10, (t >= 10) & (t < 18), t >= 18
    cam1 = view("cam1", (15, -3), {"A1": [(1, *sam)], "A2": [(2, *leo)]}, seed=1)
    cam2 = view(
        "cam2",
        (15, 19),
        {
            "A9": [(6, t[start], sam[1][start]), (8, t[wrong], leo[1][wrong]), (9, t[end], sam[1][end])],
            "A7": [(5, t[start], leo[1][start]), (7, t[end], leo[1][end])],
        },
        seed=2,
    )
    times = np.round(np.arange(0, 30, 0.1), 3)
    fused, alone = pair([cam1, cam2], times)
    assert repair([cam1, cam2], fused, times, alone) == 0  # the further camera has no say
    assert positions([cam1, cam2], fused, times)[2].get("conflict", 0) > 60
    freed = settle([cam1, cam2], fused, times)
    assert [(camera, piece[0], team) for camera, piece, team in freed] == [("cam2", 8, "A")]
    assert repair([cam1, cam2], fused, times, [], loose=freed) == 1
    pieces = {f.id: sorted(p[0] for p in f.pieces["cam2"]) for f in fused}
    assert pieces == {"A1": [6, 9], "A2": [5, 7, 8]}
    assert positions([cam1, cam2], fused, times)[2].get("conflict", 0) < 5
    assert settle([cam1, cam2], fused, times) == []  # nothing left to settle


def test_a_shirt_mistaken_by_the_far_camera_is_put_right_by_the_near_one():
    """Camera 2, far away, takes Bob (team B, a pale bib) for a player of team A from 15 s on: its piece of him
    went to Sam. Camera 1, next to them, sees Bob there all along: the piece is Bob's, and Sam is not in two
    places at once."""
    sam, bob = walk(5, 3, 25, 3), walk(25, 8, 5, 8)
    first, second = sam[0] < 15, sam[0] >= 15
    cam1 = view("cam1", (15, -3), {"A1": [(1, *sam)], "B1": [(2, *bob)]}, seed=1)
    cam2 = view(
        "cam2",
        (15, 30),
        {
            "A7": [(5, sam[0][first], sam[1][first]), (7, bob[0][second], bob[1][second])],  # Bob, taken for an A
            "B9": [(6, bob[0][first], bob[1][first])],
        },
        seed=2,
    )
    times = np.round(np.arange(0, 30, 0.1), 3)
    fused, _ = pair([cam1, cam2], times)
    before = positions([cam1, cam2], fused, times)[2].get("conflict", 0)
    log = []
    assert repair([cam1, cam2], fused, times, [], log=log) == 1 and log[0][2:] == ("A1", "B1")
    pieces = {f.id: sorted(p[0] for p in f.pieces["cam2"]) for f in fused}
    assert pieces == {"A1": [5], "B1": [6, 7]}
    assert before > 100 and positions([cam1, cam2], fused, times)[2].get("conflict", 0) < 5
    # seen together for too short a time, a player of the other team does not take the piece
    short = sam[0] >= 27.5
    cam2 = view(
        "cam2",
        (15, 30),
        {
            "A7": [(5, sam[0][~short], sam[1][~short]), (7, bob[0][short], bob[1][short])],
            "B9": [(6, bob[0][~short], bob[1][~short])],
        },
        seed=2,
    )
    fused, _ = pair([cam1, cam2], times)
    assert repair([cam1, cam2], fused, times, []) == 0


def test_positions_file_round_trip(tmp_path: Path):
    cam1, cam2 = two_cameras()
    fused, _ = pair([cam1, cam2], TIMES)
    where, cams, _ = positions([cam1, cam2], fused, TIMES)
    write_positions(tmp_path / "positions.csv", TIMES, fused, where, cams)
    back = read_positions(tmp_path / "positions.csv")
    assert set(back) == {"A1", "A2"} and back["A1"]["team"] == "A" and back["A1"]["rows"].shape[1] == 3


def test_positions_are_made_steadier_without_delay():
    """A player walking at 1.5 m/s seen with 0.3 m of box jitter, three slips of 3 m (someone else's box for an
    instant) and a hole: steadier, no step faster than 10 m/s, the hole kept, no lag on the walk."""
    from nitomatch.sports.football.fuse import steady

    rng = np.random.default_rng(5)
    truth = np.c_[np.linspace(2, 47, len(TIMES) * 1), np.full(len(TIMES), 8.0)][: len(TIMES)]
    seen = truth + rng.normal(0, 0.3, truth.shape)
    seen[[50, 120, 200]] += (3.0, 0.0)
    seen[150:160] = np.nan
    out = steady(seen)
    assert np.isnan(out[150:160]).all() and not np.isnan(out[:150]).any()
    step = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert np.nanmax(step) < 1.0

    def error(p):
        return float(np.sqrt(np.nanmean(np.sum((p - truth) ** 2, axis=1))))

    assert error(out) < 0.5 * error(seen)
    assert abs(np.nanmean(out[20:140, 0] - truth[20:140, 0])) < 0.05  # centred: no delay


def test_a_goalkeeper_in_the_other_teams_colour_joins_the_team_of_his_goal():
    """A defends x = 30 (its outfield players stand on that side, and line up there at kick-offs); the man in that
    goal all match long wears no bib and was put in B by the colours: he is A's goalkeeper."""
    from nitomatch.sports.football.fuse import Fused, goalkeepers_by_goal

    rng = np.random.default_rng(6)
    T = 1200

    def stay(x, y, spread=2.0):
        return np.c_[x + rng.normal(0, spread, T), y + rng.normal(0, spread, T)]

    where = {
        "A1": stay(22, 5),
        "A2": stay(24, 11),
        "A3": stay(20, 8),
        "B1": stay(9, 5),
        "B2": stay(7, 11),
        "B3": stay(11, 8),
        "B4": stay(29, 8, 0.4),  # in A's goal, B by colour
        "B5": stay(1, 8, 0.4),
    }  # B's own goalkeeper
    fused = [Fused(pid, pid[0], "player", {"cam1": None}) for pid in where]
    ball = np.full((T, 2), np.nan)
    ball[::7] = (15.0, 8.0)  # on the centre spot now and then
    moved = goalkeepers_by_goal(fused, where, ball, 30.0, 16.0)
    assert moved == [("B4", "B", "A")]
    roles = {f.id: (f.team, f.role) for f in fused}
    assert roles["B4"] == ("A", "goalkeeper") and roles["B5"] == ("B", "goalkeeper") and roles["A1"] == ("A", "player")


def test_a_lasting_jump_stays_a_jump():
    """The identity goes to someone 6 m away and stays there: not smoothed into a fake 1-second sprint."""
    from nitomatch.sports.football.fuse import steady

    path = np.c_[np.full(100, 10.0), np.full(100, 5.0)]
    path[50:] = (16.0, 5.0)
    out = steady(path)
    step = np.linalg.norm(np.diff(out, axis=0), axis=1)
    assert step.max() > 5.5 and np.sort(step)[-2] < 0.01  # one jump, nothing spread around it
    assert steady(path[:5]).shape == (5, 2)  # shorter than the smoothing: fine


def test_a_player_unseen_for_a_moment_went_straight():
    from nitomatch.sports.football.fuse import bridge

    path = np.full((60, 2), np.nan)
    path[:20] = np.c_[np.linspace(0, 2, 20), np.zeros(20)]
    path[35:] = np.c_[np.linspace(5, 8, 25), np.zeros(25)]  # unseen 1.5 s, found 3 m further: he ran there
    out = bridge(path)
    assert not np.isnan(out[:, 0]).any() and abs(out[27, 0] - 3.5) < 0.3
    far = path.copy()
    far[35:, 0] += 30  # found 33 m further: not him, the hole stays
    assert np.isnan(bridge(far)[20:35, 0]).all()
    long = np.full((120, 2), np.nan)
    long[:20], long[100:] = (2.0, 0.0), (3.0, 0.0)  # unseen 8 s: where he was is not known
    assert np.isnan(bridge(long)[20:100, 0]).all()


def test_the_ball_hidden_at_a_players_feet_stays_with_him():
    from nitomatch.sports.football.fuse import carry

    t = np.arange(100)
    sam = np.c_[5 + 0.1 * t, np.full(100, 5.0)]  # walks 10 m in 10 s
    leo = np.c_[np.full(100, 20.0), np.full(100, 12.0)]
    ball = sam + (0.5, 0.0)
    ball[20:80] = np.nan  # hidden by his legs for 6 s
    out = carry(ball, {"A1": sam, "A2": leo})
    assert not np.isnan(out[:, 0]).any() and np.allclose(out[50], sam[50] + (0.5, 0.0))
    # lost at Sam's feet, found at Léo's 2 s later: it went straight; 8 s later: who knows where it was
    quick = sam + (0.5, 0.0)
    quick[20:40], quick[40:] = np.nan, leo[40:] + (0.3, 0.0)
    out = carry(quick, {"A1": sam, "A2": leo})
    assert np.allclose(out[30], quick[19] + (quick[40] - quick[19]) * 11 / 21)
    slow = sam + (0.5, 0.0)
    slow[20:95], slow[95:] = np.nan, leo[95:] + (0.3, 0.0)
    assert np.isnan(carry(slow, {"A1": sam, "A2": leo})[20:95, 0]).all()
    # lost in the open (nobody near): it stays unknown
    alone = np.c_[np.full(100, 12.0), np.full(100, 1.0)]
    alone[20:80] = np.nan
    assert np.isnan(carry(alone, {"A1": sam, "A2": leo})[20:80, 0]).all()


def test_the_ball_lost_goes_on_its_way_slowing_down_and_stops_at_the_boards():
    from nitomatch.sports.football.fuse import coast

    ball = np.full((60, 2), np.nan)
    ball[:10] = np.c_[np.linspace(20, 24.5, 10), np.full(10, 9.0)]  # 5 m/s, then lost
    out = coast(ball, {}, 30.0, 18.0)
    assert not np.isnan(out[10:20, 0]).any() and np.isnan(out[20:, 0]).all()  # for a second, no more
    steps = np.diff(out[9:20, 0])
    assert (steps > 0).all() and steps[-1] < steps[0]
    fast = ball.copy()
    fast[:10, 0] = np.linspace(11, 29, 10)  # 20 m/s towards the goal line
    assert coast(fast, {}, 30.0, 18.0)[10:20, 0].max() <= 30.8 + 1e-9
    still = np.full((60, 2), np.nan)
    still[:10] = (12.0, 7.0)
    assert np.allclose(coast(still, {}, 30.0, 18.0)[10:20], (12.0, 7.0))


def test_the_ball_lost_at_the_feet_of_the_player_it_goes_with_stays_with_him():
    from nitomatch.sports.football.fuse import coast

    sam = np.c_[np.linspace(5, 11, 60), np.full(60, 8.0)]
    ball = np.full((60, 2), np.nan)
    ball[:10] = sam[:10] + (0.4, 0.0)
    out = coast(ball, {"A1": sam}, 30.0, 18.0)
    assert np.allclose(out[10:25], sam[10:25] + (0.4, 0.0)) and np.isnan(out[25:, 0]).all()


def test_a_sighting_alone_far_from_the_ball_is_left_out_and_a_flight_is_calmed():
    from nitomatch.sports.football.fuse import calm, lone

    ball = np.full((80, 2), np.nan)
    ball[:20], ball[40:] = (10.0, 8.0), (11.0, 8.0)
    ball[30] = (25.0, 3.0)  # a shoe 15 m away, for an instant
    assert list(np.flatnonzero(lone(ball))) == [30]
    ball[30] = (12.0, 8.0)  # near where the ball is: it may be it
    assert not lone(ball).any()
    # in the air the ball is placed a metre off each way from one instant to the next: averaged; not on the ground
    flight = np.c_[np.linspace(5, 20, 80), np.full(80, 8.0)]
    height = np.where((np.arange(80) >= 20) & (np.arange(80) < 60), 1.5, 0.0)
    shaky = flight + np.where(height[:, None] > 0, np.random.default_rng(0).normal(0, 1.0, (80, 2)), 0.0)
    out = calm(shaky, height)
    air = height > 0
    assert np.abs(out[air] - flight[air]).mean() < 0.6 * np.abs(shaky[air] - flight[air]).mean()
    assert np.allclose(out[~air], shaky[~air])


CORNERS = {"cam1": np.array([0.0, 0.0, 2.5]), "cam2": np.array([30.0, 18.0, 2.5])}  # two opposite corners


def lob(t):
    """A ball kicked from (6, 14) at t = 1 s, landing at (18, 16) a second and a half later, 2.8 m high at most
    (well off the line from one camera to the other)."""
    s = np.clip((np.asarray(t, float) - 1.0) / 1.5, 0.0, 1.0)
    return np.c_[6 + 12 * s, 14 + 2 * s, 0.11 + 4 * 2.7 * s * (1 - s)]


def sightings(origin, fps, late=0.0, path=lob, until=3.5):
    """What one camera knows of the ball, as `load_balls` gives it: its line of sight at each of its frames, and
    the place where that line meets the ground (which is where the ball is only when it rolls). `late`: its clock
    shows that much less than the true time."""
    t = np.arange(0.0, until, 1.0 / fps)
    ball = path(t)
    way = (ball - origin) / np.linalg.norm(ball - origin, axis=1)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = origin[:2] + way[:, :2] * (origin[2] / -way[:, 2])[:, None]
    return np.c_[t - late, ground, np.full(len(t), 0.6), np.zeros(len(t)), way, np.ones(len(t))]


def test_the_ball_is_where_two_lines_of_sight_cross():
    """In the air, the place where one camera's line of sight meets the ground is metres past the ball, each
    camera its own way. Where the two lines cross is the ball, height included."""
    balls = {"cam1": sightings(CORNERS["cam1"], 25.0), "cam2": sightings(CORNERS["cam2"], 60.0)}
    found = crossing(balls["cam1"], balls["cam2"], CORNERS["cam1"], CORNERS["cam2"])
    truth = lob(balls["cam1"][found["row"], 0])
    assert len(found["row"]) > 80 and found["ahead"].all()
    assert np.abs(found["point"] - truth).max() < 0.05 and found["gap"].max() < 0.05
    top = np.argmax(truth[:, 2])
    assert np.linalg.norm(balls["cam1"][found["row"][top], 1:3] - truth[top, :2]) > 5.0  # one camera alone
    left, crossed = cross(balls, CORNERS, 30.0, 18.0)
    ((cameras, rows),) = crossed
    assert cameras == ("cam1", "cam2") and len(rows) == len(found["row"])  # at the slower camera's instants
    assert abs(rows[:, 4].max() - 2.81) < 0.05 and (rows[rows[:, 0] < 0.9, 4] == 0).all()  # rolling: on the ground
    assert len(left["cam1"]) == 0 and len(left["cam2"]) < 0.3 * len(balls["cam2"])  # not counted twice
    times = np.round(np.arange(0, 3.4, 0.1), 3)
    ball, cams, height = ball_track(left, {c: o[:2] for c, o in CORNERS.items()}, times, crossed)
    k = int(np.argmin(np.abs(times - 1.75)))
    assert cams[k] == "cam1+cam2" and np.linalg.norm(ball[k] - lob(1.75)[0, :2]) < 0.5 and height[k] > 2.5
    alone_only, _, _ = ball_track(balls, {c: o[:2] for c, o in CORNERS.items()}, times)
    assert np.isnan(alone_only[k, 0]) or np.linalg.norm(alone_only[k] - lob(1.75)[0, :2]) > 2.0  # without it


def test_two_cameras_on_one_line_of_sight_say_no_more_than_one():
    def along_the_diagonal(t):  # a ball flying from one camera to the other, at their height
        s = np.clip(np.asarray(t, float) / 3.5, 0, 1)
        return np.c_[5 + 20 * s, 3 + 12 * s, np.full(len(s), 2.5)]

    balls = {c: sightings(o, 25.0, path=along_the_diagonal) for c, o in CORNERS.items()}
    left, crossed = cross(balls, CORNERS, 30.0, 18.0)
    assert not crossed and len(left["cam1"]) == len(balls["cam1"])
    assert cross({"cam1": balls["cam1"][:, :5]}, CORNERS, 30.0, 18.0)[1] == []  # no line of sight known: nothing


def test_the_ball_lines_the_clocks_up():
    """Camera 2's clock is 0.03 s late: with its times as they are, the lines of sight to a ball in flight miss
    each other by half a metre; the shift at which they meet is the 0.03 s."""

    def kicks(t):  # a ball going back and forth across the pitch at 15 m/s, for 40 s
        phase = (np.asarray(t, float) * 15.0 / 16.0) % 2.0
        s = np.where(phase < 1, phase, 2 - phase)
        return np.c_[6 + 2 * np.sin(np.asarray(t) / 3), 1 + 16 * s, np.full(len(s), 0.11)]

    a = sightings(CORNERS["cam1"], 25.0, path=kicks, until=40.0)
    b = sightings(CORNERS["cam2"], 60.0, late=0.03, path=kicks, until=40.0)
    assert abs(ball_offset(a, b, CORNERS["cam1"], CORNERS["cam2"]) - 0.03) < 0.004
    assert abs(ball_offset(b, a, CORNERS["cam2"], CORNERS["cam1"]) + 0.03) < 0.004  # the other way round
    still = sightings(CORNERS["cam1"], 25.0, path=lambda t: np.tile([10.0, 9.0, 0.11], (len(t), 1)), until=40.0)
    still_b = sightings(
        CORNERS["cam2"], 60.0, late=0.03, path=lambda t: np.tile([10.0, 9.0, 0.11], (len(t), 1)), until=40.0
    )
    assert ball_offset(still, still_b, CORNERS["cam1"], CORNERS["cam2"]) == 0.0  # a ball at rest tells nothing
    assert ball_offset(a[:100], b[:240], CORNERS["cam1"], CORNERS["cam2"]) == 0.0  # seen together too little


def test_the_height_of_the_ball_is_kept_in_the_positions_file(tmp_path: Path):
    times = np.round(np.arange(0, 0.5, 0.1), 1)
    ball = np.c_[np.linspace(5, 9, 5), np.full(5, 8.0)]
    write_positions(
        tmp_path / "positions.csv",
        times,
        [],
        {},
        {},
        ball,
        ["cam1"] * 3 + ["", "cam1"],
        np.array([0.0, 1.2, 2.5, np.nan, 0.0]),
    )
    found = read_positions(tmp_path / "positions.csv", ball=True)["ball"]
    assert np.allclose(found["z"], [0.0, 1.2, 2.5, np.nan, 0.0], equal_nan=True)
    assert list(found["seen"]) == [True, True, True, False, True]


def test_a_stretch_a_player_cannot_have_been_at_is_taken_out():
    """A player walks along a line. For 1.5 s he is put 6 m away (a track born on him half hidden: the bottom of
    its box is his waist): that stretch goes, he is drawn straight through. A jump he does not come back from
    (the identity went to someone else) stays as it is."""
    from nitomatch.sports.football.fuse import bridge, mend

    times = np.arange(0, 20, 0.1)
    true = np.c_[5 + 0.5 * times, np.full(len(times), 8.0)]
    path = true.copy()
    odd = (times >= 8.0) & (times < 9.5)
    path[odd] += (0.0, 6.0)
    path[(times >= 3.0) & (times < 3.5)] = np.nan  # an ordinary hole: nothing to do with it
    mended = mend(path)
    assert np.isnan(mended[odd]).all() and np.allclose(
        mended[~odd & ~np.isnan(path[:, 0])], true[~odd & ~np.isnan(path[:, 0])]
    )
    assert np.allclose(bridge(mended), true, atol=0.05)
    swapped = true.copy()
    swapped[times >= 10.0] += (0.0, 9.0)  # gone for good
    assert np.array_equal(mend(swapped), swapped)
    # a track born on him after a hole, metres off for a second: the same
    late = true.copy()
    late[(times >= 8.0) & (times < 9.0)] = np.nan
    late[(times >= 9.0) & (times < 10.0)] += (0.0, -12.0)
    assert np.isnan(mend(late)[(times >= 9.0) & (times < 10.0)]).all() and not np.isnan(mend(late)[times >= 10.0]).any()


def swapped_by_the_near_camera(said=None, held=None):
    """Sam and Léo cross near camera 1, which swaps them from 20 s on; camera 2, far away, follows each of them
    all along. The whole fusion, as `run` does it: the tracks of Sam in each camera at the end."""
    sam, leo = walk(5, 3, 25, 3), walk(25, 5, 5, 5)
    first, second = sam[0] < 20, sam[0] >= 20
    cam1 = view(
        "cam1",
        (15, -3),
        {
            "A1": [(1, sam[0][first], sam[1][first]), (3, leo[0][second], leo[1][second])],  # wrong after 20 s
            "A2": [(2, leo[0][first], leo[1][first]), (4, sam[0][second], sam[1][second])],
        },
        seed=1,
    )
    cam2 = view("cam2", (15, 30), {"A7": [(5, *leo)], "A9": [(6, *sam)]}, seed=2)
    cam2.players["A9"]["name"] = "Sam"
    cam2.said = said or {}
    cam2.held = held or {}
    views = [cam1, cam2]
    fused, alone = pair(views, TIMES)
    split(views, fused, TIMES, alone)
    repair(views, fused, TIMES, alone)
    freed = []
    for _ in range(2):
        loose = settle(views, fused, TIMES)
        if not loose:
            break
        freed += loose
        repair(views, fused, TIMES, [], loose=freed)
        freed = [x for x in freed if not any(x[1] in f.pieces.get(x[0], []) for f in fused)]
    his = next(f for f in fused if "Sam" in f.names.values())
    return sorted({p[0] for p in his.pieces["cam1"]}), sorted({p[0] for p in his.pieces["cam2"]})


def test_the_piece_the_owner_named_wins_over_the_nearer_camera():
    # nobody said anything: the nearer camera is believed, Sam ends with Léo's track of the far camera
    assert swapped_by_the_near_camera() == ([1, 3], [5, 6])
    # the owner named Sam in the far camera after the swap ("track 6 at 25 s is Sam"): the near camera is put right
    assert swapped_by_the_near_camera({"Sam": [(6, 25.0)]}) == ([1, 4], [6])
    # ...and so does the player found he named whole (cards.json): track 6 was on Sam's card
    assert swapped_by_the_near_camera(held={6: [(0, 750, "Sam")]}) == ([1, 4], [6])
    # a card that holds little of the piece says nothing of it
    assert swapped_by_the_near_camera(held={6: [(0, 100, "Sam")]}) == ([1, 3], [5, 6])


def test_pieces_left_out_of_a_team_are_somebody_of_that_team(tmp_path):
    """identify's left_out pieces with a team: unknown_paths gives them as "?<team>.<n>" on the time grid, never a
    piece of no team, and not where a player of the team stands on it (the same person twice)."""
    import json
    from types import SimpleNamespace

    from nitomatch.sports.football.fuse import RATE, unknown_paths

    times = np.round(np.arange(0, 3.0, 1 / RATE), 2)
    rows = np.c_[np.arange(len(times)), times, np.full(len(times), 20.0), np.full(len(times), 30.0)]
    (tmp_path / "cam1").mkdir()
    (tmp_path / "cam1" / "players.json").write_text(
        json.dumps({"players": [], "left_out": [[7, 0, 29, "A"], [8, 0, 29, "other"]]}), encoding="utf-8"
    )
    view = View("cam1", np.zeros(2), {}, {7: rows.copy(), 8: rows.copy()})
    found = unknown_paths([view], tmp_path, times, {"A", "B"}, [], {})
    assert list(found) == ["?A.1"] and found["?A.1"][0] == "A"
    assert (~np.isnan(found["?A.1"][1][:, 0])).sum() == 30
    mate = np.full((len(times), 2), np.nan)
    mate[:10] = (20.5, 30.0)  # a player of A stands there for the first second
    found = unknown_paths([view], tmp_path, times, {"A", "B"}, [SimpleNamespace(id="A4", team="A")], {"A4": mate})
    assert (~np.isnan(found["?A.1"][1][:, 0])).sum() == 20


def test_a_goalkeeper_found_in_goal_gets_the_team_of_that_goal_soon():
    """Eleven-a-side, a camera that follows play: the goalkeeper teams.py found in the low x goal is filmed 5 s.
    B defends that goal: he is B's, whatever end named him. On a small pitch one needs a minute in goal."""
    from types import SimpleNamespace

    from nitomatch.sports.football import formats
    from nitomatch.sports.football.fuse import Fused, goalkeepers_by_goal

    rng = np.random.default_rng(7)
    T = 1200

    def stay(x, y, spread=3.0):
        return np.c_[x + rng.normal(0, spread, T), y + rng.normal(0, spread, T)]

    where = {f"A{k}": stay(70 + 4 * k, 10 + 8 * k) for k in range(1, 6)}
    where.update({f"B{k}": stay(20 + 4 * k, 10 + 8 * k) for k in range(1, 6)})
    keeper = np.full((T, 2), np.nan)
    keeper[300:350] = (2.0, 34.0)
    where["A-goalkeeper1"] = keeper

    def fused():
        out = [Fused(pid, pid[0], "player", {"cam1": None}) for pid in where if pid != "A-goalkeeper1"]
        return out + [Fused("A-goalkeeper1", "A", "goalkeeper", {"cam1": None})]

    ball = np.full((T, 2), np.nan)
    ball[::9] = (52.5, 34.0)
    eleven = formats.of(SimpleNamespace(players_per_side=11, pitch=None, has_referee=False))
    assert eleven.play.keeper_reach
    assert goalkeepers_by_goal(fused(), where, ball, 105.0, 68.0, game=eleven) == [("A-goalkeeper1", "A", "B")]
    assert goalkeepers_by_goal(fused(), where, ball, 105.0, 68.0) == []
