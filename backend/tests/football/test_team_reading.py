"""The team reading (team_reading.py) on small made-up matches: heat maps with and without the ball, the possession
by period and by zone, the control, what a camera showed."""

from types import SimpleNamespace

import numpy as np

from nitomatch.sports.football import events as ev
from nitomatch.sports.football import team_reading as tr

L, W = 30.0, 18.0


def standing(seconds: float = 60.0) -> ev.Match:
    """Two players a side standing still: A (defending x = 0) at x = 5 and 10, B (defending x = L) at x = 20 and
    25, all at y = 3 (the left lane of A, the right lane of B). A has the ball at A2's feet the first half of the
    time, B at B1's feet the second half."""
    times = np.round(np.arange(0, seconds, 0.1), 1)
    spots = [(5, 3), (10, 3), (20, 3), (25, 3)]
    players = np.stack([np.tile(xy, (len(times), 1)).astype(float) for xy in spots])
    ball = np.where((times < seconds / 2)[:, None], [10.3, 3.0], [19.7, 3.0])
    return ev.Match(times, ball, players, ["A1", "A2", "B1", "B2"], ["A", "A", "B", "B"], [None] * 4, set(), L, W, 3.0)


def halves(m: ev.Match) -> dict:
    """events.json's spells: A the first half of the match, B the second."""
    middle = float(m.times[len(m.times) // 2])
    return {"spells": [[0.0, middle, "A"], [middle, float(m.times[-1]) + 0.1, "B"]]}


def test_spells_make_the_possession_share():
    from test_events import scripted

    m = scripted()
    found = ev.find(m)
    held = {t: sum(b - a for a, b, team in found["spells"] if team == t) for t in ("A", "B")}
    total = sum(held.values())
    for t in ("A", "B"):
        assert abs(held[t] / total - found["teams"][t]["possession_share"]) < 2e-3
    assert all(a < b for a, b, _ in found["spells"])
    assert all(x[1] <= y[0] + 1e-9 for x, y in zip(found["spells"], found["spells"][1:]))  # one team at a time


def test_heat_maps_are_turned_so_each_team_attacks_towards_plus_x():
    m = standing()
    out = tr.reading(m, None, halves(m), ev.DEFINITIONS, players_per_side=2)
    cell = out["definitions"]["cell_m"]
    a = np.array(out["teams"]["A"]["heatmap"]["all"])
    b = np.array(out["teams"]["B"]["heatmap"]["all"])
    assert abs(a.sum() - 1) < 1e-3 and abs(b.sum() - 1) < 1e-3
    # A stands as it is: x = 5 and 10, y = 3; B is turned half a turn: x = 30 - 25 = 5 and 10, y = 18 - 3 = 15
    assert a[int(3 // cell), int(5 // cell)] > 0.4 and a[int(3 // cell), int(10 // cell)] > 0.4
    assert b[int(15 // cell), int(5 // cell)] > 0.4 and b[int(15 // cell), int(10 // cell)] > 0.4
    # with the ball and without it: each half of the time
    assert out["teams"]["A"]["heatmap"]["with_ball"] is not None
    assert abs(out["teams"]["A"]["held_s"] - 30) < 0.2 and abs(out["teams"]["B"]["held_s"] - 30) < 0.2


def test_possession_by_period_and_by_zone():
    m = standing()
    out = tr.reading(m, None, halves(m), ev.DEFINITIONS)
    assert [(p["start_s"], p["end_s"]) for p in out["periods"]] == [(0.0, 30.0), (30.0, 60.0)]
    assert abs(out["periods"][0]["held_s"]["A"] - 30) < 0.2 and out["periods"][0]["held_s"]["B"] == 0
    assert abs(out["periods"][1]["held_s"]["B"] - 30) < 0.2
    # A had the ball at x = 10.3 (the middle third of 30 m starts at 10), y = 3 (its left lane); B at x = 19.7,
    # turned to 10.3 (its middle third), y = 15 on its map (its right lane)
    za, zb = np.array(out["teams"]["A"]["possession_zones_s"]), np.array(out["teams"]["B"]["possession_zones_s"])
    assert abs(za[0, 1] - 30) < 0.2 and abs(za.sum() - 30) < 0.2
    assert abs(zb[2, 1] - 30) < 0.2
    assert out["seen"]["held_share"] > 0.99 and out["seen"]["pitch_share"] is None


def test_the_periods_follow_the_length_of_the_match():
    assert len(tr._periods(0, 40, tr.DEFINITIONS)) == 2  # 30 s each
    assert len(tr._periods(0, 247, tr.DEFINITIONS)) == 9
    assert len(tr._periods(0, 90 * 60, tr.DEFINITIONS)) == 9  # 10 minutes each
    assert tr._periods(0, 95 * 60, tr.DEFINITIONS)[-1] == (5400.0, 5700.0)


def test_control_is_the_nearest_player():
    m = standing()
    out = tr.reading(m, None, halves(m), ev.DEFINITIONS, d={**tr.DEFINITIONS, "control_min_players": 2})
    a, b = out["teams"]["A"]["control"], out["teams"]["B"]["control"]
    # the line halfway between A2 (x = 10) and B1 (x = 20) is x = 15: half the pitch each (the column of cells
    # on that line goes to the first of the two)
    assert abs(a["share"] - 0.5) < 0.05 and abs(a["share"] + b["share"] - 1) < 1e-3
    assert a["thirds"][0] == 1.0 and a["thirds"][2] == 0.0
    grid = np.array(a["map_with_ball"], float)
    assert np.nanmin(grid[:, :5]) == 1.0 and np.nanmax(grid[:, -5:]) == 0.0
    # not read when a team has fewer players seen than control_min_players
    out = tr.reading(m, None, halves(m), ev.DEFINITIONS)
    assert out["teams"]["A"]["control"]["share"] is None and out["teams"]["A"]["control"]["seen_s"] == 0


def test_what_the_camera_showed():
    """A camera showing the left half of the pitch only: the control is read there, and the maps say it."""

    def to_pitch(pixels, times=None):
        pixels = np.asarray(pixels, float)
        return np.c_[pixels[:, 0] / 99 * (L / 2), pixels[:, 1] / 49 * W]

    camera = SimpleNamespace(camera="cam1", drift=None, model=SimpleNamespace(width=100, height=50), to_pitch=to_pitch)
    m = standing()
    out = tr.reading(
        m, [("cam1", camera, 0.0)], halves(m), ev.DEFINITIONS, d={**tr.DEFINITIONS, "control_min_players": 2}
    )
    assert abs(out["seen"]["pitch_share"] - 0.5) < 0.05
    view = np.array(out["seen"]["view"], float)
    assert view[:, :6].min() == 1.0 and view[:, -6:].max() == 0.0
    # A's own half was shown (A controls all of it); B's map is turned: its shown half is on the right
    assert out["teams"]["A"]["control"]["share"] == 1.0 and out["teams"]["B"]["control"]["share"] == 0.0
    vb = np.array(out["teams"]["B"]["view"]["all"], float)
    assert vb[:, -6:].min() == 1.0 and vb[:, :6].max() == 0.0
    grid = np.array(out["teams"]["A"]["control"]["map_with_ball"], float)
    assert np.isnan(grid[:, -6:]).all()  # never shown: empty, not "nobody's"


def test_a_single_team_gives_no_reading():
    m = standing()
    m.teams = ["A", "A", "A", "A"]
    assert tr.reading(m, None, None, ev.DEFINITIONS) is None


def test_without_spells_the_possession_is_read_again():
    m = standing()
    out = tr.reading(m, None, {"events": []}, ev.DEFINITIONS)
    assert out["teams"]["A"]["held_s"] > 20 and out["teams"]["B"]["held_s"] > 20


def test_each_player_on_his_team_map():
    m = standing()
    moments = {"held": [[0.0, 12.0, "A2"], [15.0, 30.0, "A2"], [30.0, 60.0, "B1"]]}
    out = tr.reading(m, None, {**halves(m), **moments}, ev.DEFINITIONS)
    players = out["players"]
    assert set(players) == {"A1", "A2", "B1", "B2"}
    a2, b2 = players["A2"], players["B2"]
    assert a2["team"] == "A" and not a2["goalkeeper"] and a2["off_pitch_share"] == 0
    # A2 stands at (10, 3) as it is; B2 at (25, 3) turned half a turn: (5, 15) on B's map
    assert a2["place"]["all"] == [10.0, 3.0] and b2["place"]["with_ball"] == [5.0, 15.0]
    assert abs(a2["seen_s"]["with_ball"] - 30) < 0.6 and abs(a2["seen_s"]["without_ball"] - 30) < 0.6
    heat = np.array(b2["heatmap"]["all"])
    cell = out["definitions"]["player_cell_m"]
    assert heat.shape == (int(np.ceil(W / cell)), int(np.ceil(L / cell))) and heat[int(15 // cell), int(5 // cell)] == 1
    assert a2["ball"] == [[0.0, 12.0], [15.0, 30.0]] and players["A1"]["ball"] == []


def test_a_player_off_the_pitch_is_told():
    m = standing()
    m.players[0, : len(m.times) // 4] = [5.0, -3.0]  # A1 a quarter of the time beyond the touch line
    out = tr.reading(m, None, halves(m), ev.DEFINITIONS)
    a1 = out["players"]["A1"]
    assert abs(a1["off_pitch_share"] - 0.25) < 0.01
    assert a1["place"]["all"] == [5.0, 3.0]  # his places: on the pitch only


def test_moments_with_the_ball_are_read_again_without_events_json():
    m = standing()
    out = tr.reading(m, None, None, ev.DEFINITIONS)
    assert out["players"]["A2"]["ball"] and out["players"]["B1"]["ball"]
    assert not out["players"]["A1"]["ball"]
