"""The players' steady tracks: what is drawn and counted shakes less than what was detected, and nothing is
made up across a cut of the video or a long loss."""

from types import SimpleNamespace

import numpy as np

from nitomatch.sports.volleyball import smooth

FPS = 30.0


def walker(rows, view=None, noise=0.15, seed=1, start=(2.0, 3.0), speed=(1.0, 0.0)):
    """One player (identity 0) walking across the floor, their place and box shaken like a detector's."""
    rows = np.asarray(rows)
    rng = np.random.default_rng(seed)
    t = rows / FPS
    path = np.c_[start[0] + speed[0] * t, start[1] + speed[1] * t] + rng.normal(0, noise, (len(rows), 2))
    x = 100 * path[:, 0] + rng.normal(0, 4, len(rows))
    feet = 900 - 20 * path[:, 1] + rng.normal(0, 4, len(rows))
    box = np.c_[x - 30, feet - 180, x + 30, feet]
    people = SimpleNamespace(
        row=rows,
        view=np.zeros(len(rows), int) if view is None else np.asarray(view),
        box=box,
        feet=np.c_[x, feet],
        path=path,
        jump=np.zeros(len(rows)),
        points=np.zeros((len(rows), 17, 3)),
        player=np.zeros(len(rows), int),
    )
    frames = int(rows.max()) + 1
    view_of_row = np.zeros(frames, int)
    if view is not None:
        view_of_row[rows] = view
    return people, view_of_row, np.tile(np.eye(3), (frames, 1, 1))


def shake(values):
    return float(np.abs(np.diff(values, 2, axis=0)).mean())


def test_the_track_shakes_less_and_has_no_holes():
    rows = np.r_[0:40, 52:100]  # lost 0.4 s behind another player
    people, view, warp = walker(rows)
    drawn = smooth.tracks(people, view, warp, FPS)
    assert drawn["row"].tolist() == list(range(100))  # one entry a frame, the hole filled
    assert drawn["est"].sum() == 12 and drawn["est"][40:52].all() and not drawn["est"][:40].any()
    assert shake(drawn["path"]) < shake(people.path) / 4
    assert shake(drawn["box"]) < shake(people.box) / 3
    # the place filled in is on the way, not made up
    middle = drawn["path"][46]
    assert np.allclose(middle, [2.0 + 46 / FPS, 3.0], atol=0.2)


def test_nothing_is_made_up_across_a_cut_or_a_long_loss():
    rows = np.r_[0:30, 30:60, 130:160]
    views = np.r_[np.zeros(30), np.ones(30), np.ones(30)].astype(int)  # a cut at 30, then lost 2.3 s
    people, view, warp = walker(rows, views)
    drawn = smooth.tracks(people, view, warp, FPS)
    assert drawn["row"].tolist() == rows.tolist() and not drawn["est"].any()


def test_another_person_taken_for_the_player_breaks_the_track():
    rows = np.arange(60)
    people, view, warp = walker(rows, noise=0.0)
    people.path[30:] += [0.0, 6.0]  # six metres away in one frame: someone else
    drawn = smooth.tracks(people, view, warp, FPS)
    # the smoothing does not slide the dot across the court between the two
    assert np.abs(np.diff(drawn["path"][:, 1])).max() > 5.0
    assert np.abs(np.diff(drawn["path"][:29, 1])).max() < 0.1


def test_one_detection_a_frame():
    rows = np.r_[np.arange(20), 10]
    people, view, warp = walker(rows, noise=0.0)
    people.feet[-1] += 400  # a second box of the same identity on frame 10, far away
    people.path[-1] += 4.0
    drawn = smooth.tracks(people, view, warp, FPS)
    assert drawn["row"].tolist() == list(range(20))
    assert np.abs(np.diff(drawn["path"][:, 0])).max() < 0.1


# ---- the ball as drawn


def flight(rows, start=(300.0, 600.0), speed=(600.0, -900.0), fall=900.0):
    """A ball on the picture: thrown from `start` (pixels) at `speed` (pixels a second), falling."""
    t = np.asarray(rows, float) / FPS
    return np.c_[start[0] + speed[0] * t, start[1] + speed[1] * t + fall * t**2]


def path_of(rows, xy, chain, total):
    out = np.full((total, 2), np.nan)
    out[rows] = xy
    chains = np.full(total, -1)
    chains[rows] = chain
    return out, chains


def draw(xy, chains, total):
    view = np.zeros(total, int)
    warp = np.tile(np.eye(3), (total, 1, 1))
    return smooth.ball(xy, chains, view, warp, (1920.0, 1080.0), FPS, {0: 3000.0})


def test_a_ball_lost_on_its_flight_is_drawn_on_through_the_gap():
    rows = np.r_[0:12, 30:45]  # out of sight for 0.6 s, at the top of the picture, then found again
    xy, chains = path_of(rows, flight(rows), np.r_[np.zeros(12), np.ones(15)], 50)
    drawn = draw(xy, chains, 50)
    gap = np.arange(12, 30)
    assert drawn["est"][gap].all() and not drawn["est"][rows].any()
    assert len(np.unique(drawn["piece"][:45])) == 1  # one piece: the trail goes on through the gap
    assert np.abs(drawn["ref"][gap] - flight(gap)).max() < 2.0  # on the flight itself, not a straight line


def test_two_things_far_apart_are_never_joined_by_a_line():
    first = np.arange(0, 15)
    second = np.arange(18, 35)
    slow = np.c_[200 + 2.0 * first, 500 + 1.0 * first]  # a ball held, nearly still, on the left
    far = np.c_[1700 - 2.0 * (second - 18), 300.0 + 0 * second]  # something else on the right
    xy, chains = path_of(np.r_[first, second], np.r_[slow, far], np.r_[np.zeros(15), np.ones(17)], 40)
    drawn = draw(xy, chains, 40)
    assert drawn["piece"][14] != drawn["piece"][18]
    joined = (drawn["piece"][1:] == drawn["piece"][:-1]) & (drawn["piece"][1:] >= 0)
    steps = np.linalg.norm(np.diff(drawn["ref"], axis=0), axis=1)
    assert steps[joined].max() < 50  # no line of the trail crosses the picture
    # the ball lost on the left is carried on a moment, never drawn where the other thing is
    assert np.nanmax(drawn["ref"][15:18, 0]) < 400


def test_a_point_off_the_path_for_one_frame_is_not_the_ball():
    rows = np.arange(0, 20)
    xy = flight(rows)
    xy[9] = [1500.0, 200.0]  # a head taken for the ball
    xy, chains = path_of(rows, xy, np.zeros(20), 20)
    drawn = draw(xy, chains, 20)
    assert drawn["est"][9] and np.linalg.norm(drawn["ref"][9] - flight([9])[0]) < 5.0


def test_a_ball_lost_for_good_is_carried_on_a_moment_then_left():
    rows = np.arange(0, 15)
    xy, chains = path_of(rows, flight(rows), np.zeros(15), 40)
    drawn = draw(xy, chains, 40)
    carried = np.flatnonzero(drawn["est"])
    assert len(carried) and carried.min() == 15 and len(carried) <= round(smooth.BALL_LOST_S * FPS)
    assert np.isnan(drawn["ref"][30:, 0]).all()


def test_one_person_is_never_drawn_twice():
    # identity 0 is lost at frame 10 and found again as identity 1 (same team, same place): while identity 0
    # would be filled in until it comes back at frame 40, it would stand on identity 1
    first = walker(np.r_[0:10, 40:50], noise=0.0)[0]
    second = walker(np.arange(10, 40), noise=0.0)[0]
    people = SimpleNamespace(
        **{key: np.concatenate([getattr(first, key), getattr(second, key)]) for key in vars(first)}
    )
    people.player = np.r_[np.zeros(20, int), np.ones(30, int)]
    view = np.zeros(50, int)
    warp = np.tile(np.eye(3), (50, 1, 1))
    drawn = smooth.thin(smooth.tracks(people, view, warp, FPS), np.array([0, 0]))
    for row in range(50):
        assert (drawn["row"] == row).sum() == 1, row  # one person, one place, every frame


def test_a_team_never_has_more_than_six_drawn():
    tracks = {
        "row": np.zeros(8, np.int32),
        "player": np.arange(8, dtype=np.int16),
        "path": np.c_[np.arange(8) * 1.0, np.zeros(8)],
        "est": np.r_[np.zeros(5, bool), np.ones(3, bool)],
    }
    drawn = smooth.thin(tracks, np.zeros(8, int))
    assert len(drawn["row"]) == 6 and drawn["est"].sum() == 1
