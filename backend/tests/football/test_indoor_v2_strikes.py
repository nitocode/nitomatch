import csv
from types import SimpleNamespace as NS

import numpy as np

from nitomatch.sports.football.indoor_v2 import policy
from nitomatch.sports.football.indoor_v2.strikes import Scene, improve, strikes

# A pitch of 30 x 20 m seen by a camera whose pixels are tenths of a metre. Team A stands on the x = 0 side,
# so it attacks the goal at x = 30; A1 has the ball at (20, 10) during the first second.
CAL = NS(length_m=30.0, width_m=20.0, goal_width_m=3.0, to_pitch=lambda p: np.asarray(p) / 10)
CAMERAS = {c: dict(fps=25.0, offset=0.0, frames=100, width=400) for c in ("cam1", "cam2")}
PLAYERS = {"A1": (20.3, 10), "A2": (4, 5), "A3": (4, 15), "B1": (29, 10), "B2": (22, 4)}
FAILED = dict(type="pass", t=1.0, player="A1", team="A", x_m=20, y_m=10, success=False, x_to_m=28, y_to_m=10)
STOPPED = dict(type="interception", t=1.8, player="B1", team="B", x_m=28, y_m=10)


def run(tmp_path, sightings):
    """A run folder. `sightings`: (time, x, y, confidence) of the ball on cam1; cam2 sees nothing."""
    with (tmp_path / "positions.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["time", "player", "name", "team", "x_m", "y_m", "cameras", "z_m"])
        for k in range(30):
            for pid, (x, y) in PLAYERS.items():
                w.writerow([k / 10, pid, "", pid[0], x, y, "cam1", ""])
            if k <= 10:
                w.writerow([k / 10, "ball", "", "", 20, 10, "cam1", ""])
    for cam in CAMERAS:
        (tmp_path / cam).mkdir()
        with (tmp_path / cam / "detections.csv").open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(["frame", "time", "kind", "conf", "x1", "y1", "x2", "y2"])
            for t, x, y, conf in sightings if cam == "cam1" else []:
                w.writerow([round(t * 25), t, "ball", conf, x * 10 - 1, y * 10 - 2, x * 10 + 1, y * 10])
    return tmp_path


def scene(tmp_path, sightings, slow=False):
    cameras = dict(CAMERAS, cam2=dict(CAMERAS["cam2"], fps=2.0)) if slow else CAMERAS
    return Scene(run(tmp_path, sightings), {c: CAL for c in CAMERAS}, cameras)


def frames(a, b):
    return [k / 25 for k in range(round(a * 25), round(b * 25) + 1)]


AT_FEET = [(t, 20, 10, 0.9) for t in frames(0, 1)]
FLIGHT = [(t, 20 + 20 * (t - 1), 10, 0.35) for t in frames(1.04, 1.24)]  # 72 km/h, blurred


def test_fast_faint_run_is_a_shot(tmp_path):
    (shot,) = strikes(scene(tmp_path, AT_FEET + FLIGHT), [])
    assert (shot["kind"], shot["player"], shot["goal"], shot["seen"]) == ("B", "A1", 30.0, True)
    assert abs(shot["t"] - 1.0) < 0.05


def test_ball_still_at_the_feet_is_no_shot(tmp_path):
    held = [(t, 20, 10, 0.9) for t in frames(1.04, 1.24)]
    assert not strikes(scene(tmp_path, AT_FEET + FLIGHT + held), [])


def test_marks_too_faint_are_no_shot(tmp_path):
    assert not strikes(scene(tmp_path, AT_FEET + [(t, x, y, 0.15) for t, x, y, _ in FLIGHT]), [])


def test_ball_seen_sharp_all_the_way_rolled(tmp_path):
    assert not strikes(scene(tmp_path, AT_FEET + [(t, x, y, 0.9) for t, x, y, _ in FLIGHT]), [])


def test_run_away_from_the_goal_is_no_shot(tmp_path):
    back = [(t, 20 - 20 * (t - 1), 10, 0.35) for t in frames(1.04, 1.24)]
    assert not strikes(scene(tmp_path, AT_FEET + back), [])


def test_a_slow_camera_switches_the_fast_run_off(tmp_path):
    assert not strikes(scene(tmp_path, AT_FEET + FLIGHT, slow=True), [])


def test_failed_pass_stopped_in_front_of_goal_unseen_on_its_way(tmp_path):
    (shot,) = strikes(scene(tmp_path, AT_FEET), [FAILED, STOPPED])
    assert shot["kind"] == "A" and shot["pass"] is FAILED and not shot.get("seen")


def test_failed_pass_with_its_flight_seen_is_one_seen_shot(tmp_path):
    (shot,) = strikes(scene(tmp_path, AT_FEET + FLIGHT), [FAILED, STOPPED])
    assert shot["kind"] == "A" and shot["seen"]


def test_failed_pass_seen_sharp_on_its_way_is_a_pass(tmp_path):
    rolling = [(t, 20 + 10 * (t - 1), 10, 0.9) for t in frames(1.04, 1.8)]
    assert not strikes(scene(tmp_path, AT_FEET + rolling), [FAILED, STOPPED])


def test_ball_seen_again_where_it_was_struck_never_left(tmp_path):
    stayed = [(t, 20.4, 10, 0.55) for t in frames(1.4, 1.6)]
    assert not strikes(scene(tmp_path, AT_FEET + stayed), [FAILED, STOPPED])


def test_native_shot_is_not_counted_twice(tmp_path):
    assert not strikes(scene(tmp_path, AT_FEET + FLIGHT), [dict(type="shot", t=1.1, player="A1", team="A")])


# --- the profile's rows, improved ---


def improved(monkeypatch, tmp_path, sightings, events, rows, reasons=()):
    """`improve` on a match of two cameras: `rows` are the profile's (two windows of two seconds), `reasons`
    what its first steps wrote on the first window."""
    monkeypatch.setattr(policy.Calibration, "load", lambda _: CAL)
    cfg = NS(teams=[NS()] * 2, players_per_side=None, cameras=[NS(id=c, follows=False) for c in CAMERAS])
    folder = run(tmp_path, sightings)
    app = NS(
        config=lambda _: cfg, run_dir=lambda _: folder, calibration_path=lambda _, c: c.id, actions=lambda _: events
    )
    items = [dict(id=i, reasons=list(reasons) if i == 0 else []) for i in range(len(rows))]
    before = [dict(r) for r in rows]
    after = improve(app, dict(match="m", start=0.0, cameras=CAMERAS, items=items), rows)
    assert rows == before  # left as they were
    return after


def row(i, *actions, reasons=()):
    return dict(id=i, actions=sorted(actions), review=False, reasons=list(reasons))


def test_a_stopped_shot_replaces_the_pass_and_the_goalkeepers_interception(monkeypatch, tmp_path):
    first, second = improved(
        monkeypatch, tmp_path, AT_FEET, [FAILED, STOPPED], [row(0, "passe", "interception"), row(1)]
    )
    # stopped 2 m from the line, between the posts: a save, not an interception; no flight seen: to review
    assert (first["actions"], first["review"], second["actions"]) == (["tir"], True, [])
    assert first["reasons"][-1] == "tir déduit sans vol vu" and "frappe arrêtée" in first["reasons"][0]


def test_a_shot_blocked_away_from_the_line_is_an_interception_too(monkeypatch, tmp_path):
    failed = dict(FAILED, x_to_m=25)
    blocked = dict(STOPPED, player="B2", x_m=25)
    first, _ = improved(monkeypatch, tmp_path, AT_FEET + FLIGHT, [failed, blocked], [row(0, "passe"), row(1)])
    assert (first["actions"], first["review"]) == (["interception", "tir"], False)  # its flight was seen


def test_another_pass_of_the_window_stays(monkeypatch, tmp_path):
    other = dict(type="pass", t=0.2, player="A2", team="A", x_m=4, y_m=5, success=True, x_to_m=20, y_to_m=10)
    first, _ = improved(monkeypatch, tmp_path, AT_FEET, [other, FAILED, STOPPED], [row(0, "passe"), row(1)])
    assert first["actions"] == ["passe", "tir"]


def test_nothing_read_leaves_the_rows_as_they_are(monkeypatch, tmp_path):
    rows = [row(0, "passe", reasons=["1.00 passe native"]), row(1)]
    assert improved(monkeypatch, tmp_path, AT_FEET, [], rows) == rows


def test_a_close_range_strike_made_by_a_decoy_is_removed(monkeypatch, tmp_path):
    # the ball is held at (26, 10); a faint mark, "seen" at the same spot of the picture on every frame, sits
    # between it and the goal: the profile's close-range reading takes them for a strike
    held = [(t, 26, 10, 0.9) for t in frames(0, 3)]
    mark = [(t, 27.2, 10, 0.35) for t in frames(0, 3.9)]
    claim = f"1.00 {policy.CLOSE} cam1"
    rows = [row(0, "tir", reasons=[claim]), row(1)]
    first, _ = improved(monkeypatch, tmp_path, held + mark, [], rows, reasons=[claim])
    assert first["actions"] == [] and first["reasons"][-1] == "frappe rapprochée née d’un leurre fixe"


def test_a_close_range_strike_still_seen_without_decoys_stays(monkeypatch, tmp_path):
    # a real one: seen sharp, going at the goal for four frames after standing still
    ball = [(k / 25, x, 10, 0.8) for k, x in zip(range(24, 29), [26.2, 26, 26.6, 27.2, 27.8])]
    (t,) = policy.close_range([(round(t * 25), c, x * 10, y * 10) for t, x, y, c in ball], CAL, 25.0, 0.0)
    claim = f"{t:.2f} {policy.CLOSE} cam1"
    first, _ = improved(monkeypatch, tmp_path, ball, [], [row(0, "tir", reasons=[claim]), row(1)], reasons=[claim])
    assert first["actions"] == ["tir"]
