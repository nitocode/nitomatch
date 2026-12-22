"""Step `events` on a synthetic match: three players a side on a 30 x 16 m pitch, A defending x = 0."""

import json

import numpy as np

from nitomatch.sports.football import events as ev

L, W = 30.0, 16.0


def scripted():
    """26 s: A2 -> A3 (pass), A3 -> B2 (missed pass, interception), B2 -> B3, B3 shoots, A1 saves, A1 -> A2,
    A2 -> A3, A3 scores past B1, then the kick-off (everyone back in their half, B2 at the centre)."""
    times = np.round(np.arange(0, 26.0, 0.1), 1)
    ids = ["A1", "A2", "A3", "B1", "B2", "B3"]
    spots = {  # (from s, position)
        "A1": [(0, (1, 8))],
        "A2": [(0, (10, 8)), (5, (8, 4)), (21, (8, 4))],
        "A3": [(0, (16, 8)), (5, (20, 9)), (21, (12, 9))],
        "B1": [(0, (29, 8))],
        "B2": [(0, (22, 4)), (21, (15.5, 8))],
        "B3": [(0, (12, 12)), (8, (14, 12)), (21, (20, 12))],
    }
    players = np.zeros((len(ids), len(times), 2))
    for k, pid in enumerate(ids):
        for start, xy in spots[pid]:
            players[k, times >= start] = xy
    ball = np.full((len(times), 2), np.nan)

    def hold(a, b, xy):
        ball[(times >= a) & (times < b)] = np.add(xy, (0.3, 0.0))

    def fly(a, b, start, end):
        span = (times >= a) & (times < b)
        f = (times[span] - a) / (b - a)
        ball[span] = np.outer(1 - f, start) + np.outer(f, end)

    hold(0, 2, (10, 8))  # A2 -> A3
    fly(2, 3, (10.3, 8), (16, 8))
    hold(3, 5, (16, 8))
    fly(5, 6, (16.3, 8), (22, 4))  # A3 -> B2 (missed)
    hold(6, 8, (22, 4))
    fly(8, 9, (22.3, 4), (14, 12))  # B2 -> B3
    hold(9, 11, (14, 12))
    fly(11, 12, (14.3, 12), (1.5, 8.5))  # B3 shoots, A1 saves
    hold(12, 14, (1.2, 8))
    fly(14, 15, (1.5, 8), (8, 4))  # A1 -> A2
    hold(15, 17, (8, 4))
    fly(17, 18, (8.3, 4), (20, 9))  # A2 -> A3
    hold(18, 19, (20, 9))
    fly(19, 19.6, (20.3, 9), (30.5, 8))  # A3 scores
    ball[(times >= 19.6) & (times < 21)] = (30.5, 8)
    hold(23, 26, (15.2, 8))  # kick-off (ball unseen 21-23 s)
    return ev.Match(times, ball, players, ids, ["A", "A", "A", "B", "B", "B"], [None] * 6, {0, 3}, L, W, 3.0)


def kinds(found):
    return [(e["type"], e.get("player"), e.get("to")) for e in found["events"]]


def test_passes_interception_save_goal_assist():
    m = scripted()
    found = ev.find(m)
    assert kinds(found) == [
        ("pass", "A2", "A3"),
        ("pass", "A3", None),
        ("interception", "B2", None),
        ("pass", "B2", "B3"),
        ("shot", "B3", None),
        ("save", "A1", None),
        ("pass", "A1", "A2"),
        ("pass", "A2", "A3"),
        ("shot", "A3", None),
        ("goal", "A3", None),
    ]
    goal = found["events"][-1]
    assert goal["team"] == "A" and goal["assist"] == "A2" and goal["keeper"] == "B1" and 19 <= goal["t"] <= 21
    assert found["events"][4]["on_target"] and found["events"][8]["on_target"]
    assert found["check"]["kickoffs"] and 23 <= found["check"]["kickoffs"][0] <= 26  # when it is taken
    a3, a1, b1 = found["players"]["A3"], found["players"]["A1"], found["players"]["B1"]
    assert (a3["passes"], a3["passes_completed"], a3["shots"], a3["goals"]) == (1, 0, 1, 1)
    assert found["players"]["A2"]["assists"] == 1 and a1["saves"] == 1 and b1["goals_conceded"] == 1
    assert found["players"]["B2"]["interceptions"] == 1
    teams = found["teams"]
    assert (teams["A"]["goals"], teams["A"]["passes"], teams["A"]["passes_completed"]) == (1, 4, 3)
    assert (teams["B"]["goals"], teams["B"]["shots"], teams["B"]["shots_on_target"]) == (0, 1, 1)
    assert abs(teams["A"]["possession_share"] + teams["B"]["possession_share"] - 1) < 1e-3


def test_a_shot_turned_away_by_the_goalkeeper_is_a_save():
    """B3's shot is pushed away 3 m out by A1 (2 m from the ball: a dive); A2 picks up the rebound."""
    m = scripted()
    t = m.times
    span = (t >= 11) & (t < 17)
    m.ball[span] = np.nan
    shot = (t >= 11) & (t < 11.8)
    f = (t[shot] - 11) / 0.8
    m.ball[shot] = np.outer(1 - f, (14.3, 12)) + np.outer(f, (3.0, 8.8))
    away = (t >= 11.8) & (t < 12.4)
    f = (t[away] - 11.8) / 0.6
    m.ball[away] = np.outer(1 - f, (3.0, 8.8)) + np.outer(f, (7.5, 4.3))
    m.ball[(t >= 12.4) & (t < 17)] = (8.3, 4)
    found = kinds(ev.find(m))
    assert ("shot", "B3", None) in found and ("save", "A1", None) in found
    assert ("interception", "A2", None) not in found  # the rebound is no interception
    shot = next(e for e in ev.find(m)["events"] if e["type"] == "shot" and e["player"] == "B3")
    assert shot["on_target"]


def test_a_shot_over_the_bar_is_off_target_when_two_cameras_saw_how_high():
    """B3 shoots between the posts, 3 m up when the ball gets to the goal. Two cameras placed the ball together:
    over the bar, off target. One camera alone guesses the height from the width of the ball: it changes nothing."""

    def shoots(sure):
        m = scripted()
        t = m.times
        m.ball[(t >= 11) & (t < 17)] = np.nan
        shot = (t >= 11) & (t < 11.8)
        f = (t[shot] - 11) / 0.8
        m.ball[shot] = np.outer(1 - f, (14.3, 12)) + np.outer(f, (-0.6, 9.5))
        m.ball_z = np.zeros(len(t))
        m.ball_z[shot] = 3.2 * f
        m.ball_sure = np.full(len(t), sure)
        return next(e for e in ev.find(m)["events"] if e["type"] == "shot" and e["player"] == "B3")

    assert shoots(False)["on_target"] and not shoots(True)["on_target"]


def keep_playing(m):
    """After A3's shot nothing looks like a goal: the ball comes straight out, the players keep running (a small
    circle, 2 m/s, all match long) and A3 stays in the other half (no kick-off line-up)."""
    t = m.times
    m.ball[t >= 20.0] = np.nan
    m.ball[(t >= 19.6) & (t < 20.0)] = (30.5, 8)
    m.players[2, t >= 19] = (20, 9)
    phase = 2 * np.pi * t / 0.95
    m.players = m.players + 0.3 * np.stack([np.cos(phase), np.sin(phase)], axis=1)[None]
    return m


def test_no_goal_when_nothing_after_looks_like_one_unless_the_score_says_so():
    m = keep_playing(scripted())
    found = ev.find(m)
    assert "goal" not in [e["type"] for e in found["events"]] and found["check"]["goals_without_kickoff"]
    assert found["check"]["goals_from"] == "ball"
    known = ev.find(m, {"A": 1, "B": 0})
    assert [e["player"] for e in known["events"] if e["type"] == "goal"] == ["A3"]
    # a second goal of A the ball was never seen going in for: the score stays the match file's, said missing
    known = ev.find(m, {"A": 2, "B": 0})
    assert [e["player"] for e in known["events"] if e["type"] == "goal"] == ["A3"]
    assert known["teams"]["A"]["goals"] == 2 and known["check"]["goals_not_found"] == {"A": 1}
    assert "goal" not in [e["type"] for e in ev.find(scripted(), {"A": 0, "B": 0})["events"]]


def test_the_score_on_the_video_makes_the_goals():
    """The banner's score changes 6 s after A3's shot went in: a goal of A, though nothing after looks like one;
    a second change with no ball entry before it is a goal too (at the usual delay), with nobody to credit."""
    m = keep_playing(scripted())
    board = {"sides": [{"changes": [25.5]}, {"changes": []}]}
    found = ev.find(m, board=board)
    goals = [e for e in found["events"] if e["type"] == "goal"]
    assert [(g["team"], g.get("player")) for g in goals] == [("A", "A3")] and 19 <= goals[0]["t"] <= 20
    assert found["check"]["goals_from"] == "scoreboard" and found["check"]["scoreboard_sides"][0] == "A"
    board = {"sides": [{"changes": [12.5]}, {"changes": [25.5]}]}  # B's side changes with no ball entry before
    goals = [e for e in ev.find(m, board=board)["events"] if e["type"] == "goal"]
    assert sorted(g["team"] for g in goals) == ["A", "B"]
    b_goal = next(g for g in goals if g["team"] == "B")
    assert b_goal.get("player") is None and b_goal["x_m"] == 0.0


def test_goal_times_of_the_match_file_come_first():
    from nitomatch.sports.football.config import Goal

    m = keep_playing(scripted())
    # a time only (approximate): the ball entry 30 s around it, the team from the goal mouth
    goals = [e for e in ev.find(m, known_goals=[Goal(t=30.0)])["events"] if e["type"] == "goal"]
    assert [(g["team"], g["player"]) for g in goals] == [("A", "A3")] and 19 <= goals[0]["t"] <= 20
    # the scorer and the assist given: they win; the banner's change of the same goal is not counted twice
    m.names = list(m.ids)  # named like their ids, for the test
    found = ev.find(
        m,
        board={"sides": [{"changes": [25.5]}, {"changes": []}]},
        known_goals=[Goal(team="A", t=19.0, scorer="A2", assist="A1")],
    )
    goals = [e for e in found["events"] if e["type"] == "goal"]
    assert [(g["player"], g["assist"]) for g in goals] == [("A2", "A1")]
    assert found["check"]["goals_from"] == "match file + scoreboard"


def test_the_goalkeeper_clearing_from_his_goal_is_no_goal():
    m = scripted()
    # A1 clears from inside his goal mouth: the ball starts in it, it never gets into it
    assert all(g != 0.0 for i, g in ev.goal_entries(m) if 14 <= m.times[i] <= 15)


def test_events_then_stats(tmp_path):
    """events.json from positions.csv, then `stats` puts the counts and the actions in match.json, dated the day
    of the match (match file), not the day of the analysis."""
    from nitomatch.sports.football.cli import main
    from nitomatch.sports.football.lens import CameraModel, look_at
    from nitomatch.sports.football.pitch import Calibration

    m = scripted()
    run = tmp_path / "runs" / "m"
    run.mkdir(parents=True)
    rows = ["time,player,name,team,x_m,y_m,cameras"]
    for k, pid in enumerate(m.ids):
        rows += [f"{t},{pid},,{m.teams[k]},{x},{y},cam1" for t, (x, y) in zip(m.times, m.players[k])]
    rows += [f"{t},ball,,,{x},{y},cam1" for t, (x, y) in zip(m.times, m.ball) if not np.isnan(x)]
    (run / "positions.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (run / "players.json").write_text(
        json.dumps(
            {
                "cameras": ["cam1"],
                "players": [
                    {"id": pid, "name": None, "team": pid[0], "role": "goalkeeper" if pid in ("A1", "B1") else "player"}
                    for pid in m.ids
                ],
            }
        ),
        encoding="utf-8",
    )
    match = tmp_path / "matches" / "m"
    (match / "calib").mkdir(parents=True)
    rotation, translation = look_at([-2.0, -3.0, 5.0], [15.0, 8.0, 0.0])
    Calibration("cam1", L, W, CameraModel(320, 180, 0.62, -0.3, 0.02, rotation, translation), goal_width_m=3.0).save(
        match / "calib" / "cam1.json"
    )
    (match / "match.yaml").write_text(
        "match: {date: '2026-11-23'}\ncameras:\n  - {id: cam1, file: a.mp4}\n"
        "teams:\n  - {id: A, name: Blancs, colour: white}\n  - {id: B, name: Autres}\n",
        encoding="utf-8",
    )
    main(["events", str(run), "--match", str(match / "match.yaml")])
    found = json.loads((run / "events.json").read_text(encoding="utf-8"))
    assert [e["type"] for e in found["events"]].count("goal") == 1
    main(
        [
            "stats",
            str(run / "positions.csv"),
            "--calib",
            str(match / "calib" / "cam1.json"),
            "--match",
            str(match / "match.yaml"),
            "-o",
            str(run / "match.json"),
        ]
    )
    document = json.loads((run / "match.json").read_text(encoding="utf-8"))
    assert document["version"] == "0.11" and document["match"]["date"] == "2026-11-23"
    reading = document["team_reading"]  # each team as a whole, what the camera showed
    assert set(reading["teams"]) == {"A", "B"} and 0 < reading["seen"]["pitch_share"] <= 1
    assert reading["teams"]["A"]["heatmap"]["all"] is not None and reading["periods"]
    assert [t["name"] for t in document["teams"]] == ["Blancs", "Autres"]
    a3 = next(p for p in document["players"] if p["id"] == "A3")
    assert a3["stats"]["goals"] == 1 and a3["stats"]["passes"] == 1 and a3["stats"]["touches"] >= 2
    assert [e["type"] for e in document["events"]].count("pass") == 5
    assert {t["id"]: t["goals"] for t in document["teams"]} == {"A": 1, "B": 0}


def test_a_goalkeeper_almost_never_scores():
    """A's goalkeeper is (wrongly) placed by the ball just before it goes in: the goal stays A3's, the last
    outfield team-mate to touch it."""
    m = scripted()
    near_goal = (m.times >= 19.4) & (m.times < 19.6)
    m.players[0, near_goal] = (28.5, 8.2)  # A1, A's goalkeeper
    goal = next(e for e in ev.find(m)["events"] if e["type"] == "goal")
    assert goal["player"] == "A3" and goal["team"] == "A" and not goal.get("own_goal")


def test_an_own_goal_only_when_it_is_seen():
    """B2 sends the ball into his own goal from 10 m: an own goal. Not when the ball was lost on the way, nor when
    he had last had it long before (then nobody is credited), nor when he stands in his goal (the goalkeeper of the
    moment letting it in). A team-mate's shot he deflects in stays the shooter's goal."""
    times = np.round(np.arange(0, 10.0, 0.1), 1)
    ids = ["A1", "A2", "B1", "B2"]
    spots = [(1, 8), (8, 8), (29, 14), (20, 8)]

    def match(release=5.0, lost=None, b2=(20, 8), b1=spots[2]):
        players = np.array(spots, float)[:, None].repeat(len(times), axis=1)
        players[2], players[3] = b1, b2
        ball = np.full((len(times), 2), np.nan)
        ball[times < release] = np.add(b2, (0.3, 0.0))
        span = (times >= release) & (times < 6.0)  # then into B's goal (x = 30) at 6 s
        f = (times[span] - release) / (6.0 - release)
        ball[span] = np.outer(1 - f, np.add(b2, (0.3, 0.0))) + np.outer(f, (30.5, 8))
        ball[times >= 6.0] = (30.5, 8)
        if lost:
            ball[(times >= lost[0]) & (times < lost[1])] = np.nan
        return ev.Match(times, ball, players, ids, ["A", "A", "B", "B"], [None] * 4, set(), L, W, 3.0)

    def who(m, keeper=2):
        entry = next(i for i, x in ev.goal_entries(m) if x == L)
        return ev.scorer(m, entry, "A", keeper=keeper, own_goal_x=0.0)[:2]

    assert who(match()) == (3, True)
    assert who(match(lost=(5.3, 5.8))) == (None, False)  # lost on the way: who knows what happened
    assert who(match(release=3.0)) == (None, False)  # rolling 3 s alone: someone unseen sent it
    # B1, standing in his goal, touches it as it goes in: the goalkeeper of the moment, not an own goal
    assert who(match(release=3.0, b1=(29.2, 8.3)), keeper=None) == (None, False)
    m = match(b2=(25, 8.3))  # A2 shoots from 15 m, B2 touches it on the way
    m.players[1, times < 5.0] = (14.5, 8)
    m.ball[times < 4.5] = (14.8, 8)
    shot = (times >= 4.5) & (times < 6.0)
    f = (times[shot] - 4.5) / 1.5
    m.ball[shot] = np.outer(1 - f, (14.8, 8)) + np.outer(f, (30.5, 8))
    assert who(m) == (1, False)


def test_a_goal_nobody_saw_go_in_is_found_by_its_kick_off():
    """A3's shot is lost before it reaches the goal (a player hides the far goal): B kicking off from the centre
    spot, with everyone in their half, says A scored. Nobody is credited: the ball was not seen going in."""
    m = scripted()
    m.ball[(m.times >= 19.3) & (m.times < 23)] = np.nan
    found = ev.find(m)
    goals = [e for e in found["events"] if e["type"] == "goal"]
    assert [(g["team"], g.get("player")) for g in goals] == [("A", None)] and 19 <= goals[0]["t"] <= 19.4
    assert found["check"]["goals_from"] == "kick-offs" and found["teams"]["A"]["goals"] == 1
    assert ev.find(scripted())["check"]["goals_from"] == "kick-offs"  # seen going in: the same goal, by A3
    # the ball lying still at the centre with a player of each team at it, the others anywhere: no kick-off
    m = keep_playing(scripted())
    m.ball[(m.times >= 22) & (m.times < 25)] = (15.0, 8.0)
    assert not ev.kickoffs(m, ev.defended_goal(m))


def test_the_ball_going_past_an_opponent_is_not_his():
    """A2 passes to A3; the ball goes 60 cm from B2 on its way without slowing down: one completed pass, not a
    pass cut by B2 then lost by him."""
    times = np.round(np.arange(0, 6.0, 0.1), 1)
    players = np.array([(10, 8), (22, 8), (16, 8.6)], float)[:, None].repeat(len(times), axis=1)
    ball = np.full((len(times), 2), np.nan)
    ball[times < 2] = (10.3, 8)
    fly = (times >= 2) & (times < 3.5)
    f = (times[fly] - 2) / 1.5
    ball[fly] = np.outer(1 - f, (10.3, 8)) + np.outer(f, (21.7, 8))
    ball[times >= 3.5] = (21.7, 8)
    m = ev.Match(times, ball, players, ["A2", "A3", "B2"], ["A", "A", "B"], [None] * 3, set(), L, W, 3.0)
    assert kinds(ev.find(m)) == [("pass", "A2", "A3")]
    assert ev.went_past(m, 9 + 20, 11 + 20) and not ev.went_past(m, 0, 19)
    m.ball[times >= 2.9] = (16.2, 8.3)  # the ball stops at B2's feet: he cut the pass
    assert kinds(ev.find(m)) == [("pass", "A2", None), ("interception", "B2", None)]


def test_the_scorer_is_not_a_teammate_the_shot_went_past():
    m = scripted()
    passing = (m.times >= 19.0) & (m.times < 19.6)
    m.players[1, passing] = (25.4, 9.3)  # A2 stands 80 cm from the line of A3's shot
    goal = next(e for e in ev.find(m)["events"] if e["type"] == "goal")
    assert goal["player"] == "A3"


def stop_and_go(stopped: bool):
    """40 s, three a side jogging in small circles. A2 has the ball, passes to A3 (10 s). At 21 s the ball is rolled
    from A3 to A2, who shoots at 28 s: B1 keeps it. With `stopped`, a foul is whistled at 20 s: everybody stands
    still until 30 s (the ball rolled back to A2 for the free kick, put down, kicked at 28 s)."""
    times = np.round(np.arange(0, 40.0, 0.1), 1)
    ids = ["A1", "A2", "A3", "B1", "B2", "B3"]
    centres = [(1, 8), (16, 6), (14, 11), (28.5, 8), (22, 5), (21, 11)]
    radius = [0.25, 2, 2, 0.25, 2, 2]
    clock = np.where((times >= 20) & (times < 30), 20.0, np.where(times >= 30, times - 10, times)) if stopped else times
    players = np.stack(
        [
            np.c_[c[0] + r * np.cos(clock + k), c[1] + r * np.sin(clock + k)]
            for k, (c, r) in enumerate(zip(centres, radius))
        ]
    )
    ball = np.full((len(times), 2), np.nan)

    def held(a, b, k):
        span = (times >= a) & (times < b)
        ball[span] = players[k, span] + (0.3, 0.0)

    def fly(a, b, end):
        span = (times >= a) & (times < b)
        start = ball[np.flatnonzero(times >= a)[0] - 1]
        f = ((times[span] - a) / (b - a))[:, None]
        ball[span] = start * (1 - f) + np.asarray(end, float) * f

    held(0, 10, 1)
    fly(10, 11, players[2, times == 11][0])
    held(11, 21, 2)
    fly(21, 22, players[1, times == 22][0])
    held(22, 28, 1)
    fly(28, 28.9, (28.2, 8.2))
    held(28.9, 40, 3)
    return ev.Match(times, ball, players, ids, ["A", "A", "A", "B", "B", "B"], [None] * 6, {0, 3}, L, W, 3.0)


def test_a_free_kick_is_a_pass_and_nothing_counts_while_play_is_stopped():
    playing = kinds(ev.find(stop_and_go(False)))
    assert playing == [("pass", "A2", "A3"), ("pass", "A3", "A2"), ("shot", "A2", None), ("save", "B1", None)]
    m = stop_and_go(True)
    dead = ev.play_stopped(m)
    assert (
        dead[(m.times > 20.5) & (m.times < 27.5)].all()
        and not dead[m.times < 18].any()
        and not dead[m.times > 28.2].any()
    )
    # the ball rolled back for the free kick is no pass; the free kick is a pass (B1 takes it), not a shot he saves
    assert kinds(ev.find(m)) == [("pass", "A2", "A3"), ("pass", "A2", None), ("interception", "B1", None)]


def test_a_ball_found_in_the_net_is_a_goal_and_taken_out_of_it_is_not_another():
    """Nobody saw A3's shot go in (the ball is lost from 16.9 s), nothing after looks like a goal and there is no
    kick-off; the ball is found lying in B's net at 21 s, then kicked back to midfield and into the goal again
    (players fooling around). With the final score known (1-0): one goal for A when the ball is found in the net,
    nobody credited; the ball going in again is not a goal."""
    m = keep_playing(scripted())
    t = m.times
    m.ball[(t >= 16.9)] = np.nan
    m.ball[(t >= 21.0) & (t < 22.5)] = (31.2, 8.2)  # lying in the net
    back = (t >= 22.5) & (t < 23.5)
    f = ((t[back] - 22.5) / 1.0)[:, None]
    m.ball[back] = np.array([31.2, 8.2]) * (1 - f) + np.array([24.0, 9.0]) * f
    again = (t >= 23.5) & (t < 24.3)
    f = ((t[again] - 23.5) / 0.8)[:, None]
    m.ball[again] = np.array([24.0, 9.0]) * (1 - f) + np.array([30.6, 8.0]) * f
    assert ev.net_rests(m) == [(210, L)]
    assert not [e for e in ev.goal_entries(m) if e[0] >= 190]  # out of the net and in again: no entry
    found = ev.find(m, {"A": 1, "B": 0})
    goals = [e for e in found["events"] if e["type"] == "goal"]
    assert [(g["team"], g.get("player")) for g in goals] == [("A", None)] and 17 <= goals[0]["t"] <= 21
    assert "goal" not in [e["type"] for e in ev.find(m)["events"]]  # without the score, a net alone says nothing


def test_the_ball_taken_from_an_opponents_feet_is_an_interception():
    """B2 has the ball for a second; A3 takes it from his feet and keeps it: no pass was seen, an interception
    all the same (23 Nov match: the owner counted one, the analysis did not)."""
    m = scripted()
    t = m.times
    m.players[2, (t >= 6) & (t < 8)] = (23.5, 4.0)
    m.ball[(t >= 7) & (t < 8)] = (23.2, 4.0)
    assert ("interception", "A3", None) in kinds(ev.find(m))
    m.ball[(t >= 7.3) & (t < 8)] = (22.3, 4.0)  # for 0.3 s only, then B2 again: a duel, nothing
    assert ("interception", "A3", None) not in kinds(ev.find(m))


def rebound(aim_y: float):
    """B3 shoots at 11 s towards (1, aim_y); at 11.9 s the ball comes back out to B2, 9 m from the goal."""
    m = scripted()
    t = m.times
    m.players[4, t >= 9] = (9.0, 12.0)
    m.ball[(t >= 11) & (t < 17)] = np.nan
    shot = (t >= 11) & (t < 11.9)
    f = (t[shot] - 11) / 0.9
    m.ball[shot] = np.outer(1 - f, (14.3, 12)) + np.outer(f, (1.0, aim_y))
    back = (t >= 11.9) & (t < 13)
    f = (t[back] - 11.9) / 1.1
    m.ball[back] = np.outer(1 - f, (1.0, aim_y)) + np.outer(f, (9.3, 12))
    m.ball[(t >= 13) & (t < 17)] = (9.3, 12)
    return m


def test_a_shot_that_comes_back_to_a_team_mate_is_a_shot_not_a_pass():
    """Stopped by the goalkeeper, picked up by a team-mate of the shooter: a shot on target and a save (it was a
    completed pass to that team-mate). Coming back off the boards a metre and a half outside a post, the
    goalkeeper 3 m away: a shot off target, nobody saved it."""
    found = ev.find(rebound(8.3))
    assert ("shot", "B3", None) in kinds(found) and ("save", "A1", None) in kinds(found)
    assert ("pass", "B3", "B2") not in kinds(found)
    assert next(e for e in found["events"] if e["type"] == "shot" and e["player"] == "B3")["on_target"]
    found = ev.find(rebound(11.0))
    shot = next(e for e in found["events"] if e["type"] == "shot" and e["player"] == "B3")
    assert not shot["on_target"] and "save" not in [k for k, *_ in kinds(found)[4:6]]


def after_a_shot(then: str):
    """30 s: A3 shoots at 5 s; 13 s later the ball lies on the centre spot, everyone in their half, B2 at it.
    then = "in": the ball is seen in the goal. "lost": lost 3 m from the goal line (the net is out of sight).
    "played on": seen in the goal, then A2 has it in midfield for 2 s (it had come back out)."""
    times = np.round(np.arange(0, 30.0, 0.1), 1)
    ids = ["A1", "A2", "A3", "B1", "B2", "B3"]
    spots = [(1, 8), (8, 4), (20, 9), (29, 8), (22, 4), (20, 12)]
    players = np.zeros((6, len(times), 2))
    for k, xy in enumerate(spots):
        players[k] = xy
    players[2, times >= 12], players[4, times >= 12] = (12, 9), (15.5, 8)
    phase = 2 * np.pi * times / 0.95  # everyone keeps moving: nothing but the kick-off looks like a goal
    players = players + 0.3 * np.stack([np.cos(phase), np.sin(phase)], axis=1)[None]
    ball = np.full((len(times), 2), np.nan)
    ball[(times >= 3) & (times < 5)] = (20.3, 9)
    span = (times >= 5) & (times < 5.6)
    f = (times[span] - 5) / 0.6
    ball[span] = np.outer(1 - f, (20.3, 9)) + np.outer(f, (30.5, 8))
    ball[(times >= 5.6) & (times < 7)] = (30.5, 8)
    if then == "lost":
        ball[(times >= 5.45) & (times < 18)] = np.nan
    if then == "played on":
        ball[(times >= 9) & (times < 11)] = (8.3, 4)
    if then == "came back":  # in the side netting, 2 m beside a post; cleared to midfield, sent back, collected
        ball[span] = np.outer(1 - f, (20.3, 9)) + np.outer(f, (30.5, 11.5))  # by B's goalkeeper at his line
        ball[(times >= 5.6) & (times < 7)] = (30.5, 11.5)
        ball[(times >= 8) & (times < 9)] = (16, 14)
        span = (times >= 9) & (times < 13)  # rolled back to him, slower than any shot
        f = ((times[span] - 9) / 4)[:, None]
        ball[span] = (1 - f) * np.array([16.0, 14.0]) + f * np.array([28.7, 8.3])
        ball[(times >= 13) & (times < 15.5)] = (28.7, 8.3)
    if then == "lost far":  # lost 10 m from the goal line, found 6 m from it 7 s later, on its way to the centre
        ball[(times >= 5.05) & (times < 12)] = np.nan
        span = (times >= 12) & (times < 18)
        f = ((times[span] - 12) / 6)[:, None]
        ball[span] = (1 - f) * np.array([24.0, 9.0]) + f * np.array([15.2, 8.0])
    ball[(times >= 18) & (times < 22)] = (15.2, 8)
    return ev.Match(times, ball, players, ids, ["A"] * 3 + ["B"] * 3, [None] * 6, {0, 3}, L, W, 3.0)


def test_a_kick_off_follows_a_goal_only_if_the_ball_got_to_the_goal_and_play_stopped():
    """Seen going in: A3's goal. Lost 3 m from the line, on its way at 60 km/h: A3's goal too, his shot was seen
    (23 Nov match: such a goal went to nobody, 10 s later, and its shot was "off target"). Out of the goal and
    played on by A in midfield before the ball is put on the centre spot: no goal (that day, a ball in the side
    netting given back in the centre circle was one)."""
    for then in ("in", "lost"):
        found = ev.find(after_a_shot(then))
        goals = [e for e in found["events"] if e["type"] == "goal"]
        assert [(g["team"], g.get("player")) for g in goals] == [("A", "A3")] and 5 <= goals[0]["t"] <= 6
        assert found["check"]["goals_from"] == "kick-offs"
        assert [e["on_target"] for e in found["events"] if e["type"] == "shot"] == [True]
        assert "pass" not in [e["type"] for e in found["events"]]  # the kick that scored is no pass
    found = ev.find(after_a_shot("played on"))
    assert "goal" not in [e["type"] for e in found["events"]]
    assert [reason for _, reason in found["check"]["kickoffs_without_goal"]] == [
        "the team that would have scored played on in midfield"
    ]
    assert len(ev.centre_stills(after_a_shot("in"))) == 1
    # in the side netting, cleared to midfield, sent back and collected by the goalkeeper at his line: play went on
    found = ev.find(after_a_shot("came back"))
    assert "goal" not in [e["type"] for e in found["events"]]
    assert [reason for _, reason in found["check"]["kickoffs_without_goal"]] == ["play went on at that goal"]
    # lost on its way 10 m from the line (a far goal is a few pixels), found near that goal when it is fetched
    goals = [e for e in ev.find(after_a_shot("lost far"))["events"] if e["type"] == "goal"]
    assert [g["team"] for g in goals] == ["A"] and 4.5 <= goals[0]["t"] <= 6


def seen_by_two(m):
    """The same match filmed by a camera at each end: the ball is placed by both at once now and then."""
    m.ball_sure = np.zeros(len(m.times), bool)
    m.ball_sure[::7] = ~np.isnan(m.ball[::7, 0])
    m.ball_z = np.zeros(len(m.times))
    return m


def test_with_a_camera_at_each_end_the_ball_in_the_net_is_a_goal_for_players_who_never_kick_off():
    """30 Nov match: the scorer sometimes stopped the ball rolled back to the centre before giving it to the other
    team. And when no goal of a match is followed by a kick-off from the centre spot (players who start again from
    the goal), the ball seen in the net is all there is."""
    # in the goal, then the scoring team touches it in midfield before the kick-off: one camera 30 m away may have
    # seen a ball in the side netting; a camera next to that goal saw it on the line between the posts
    assert "goal" not in [e["type"] for e in ev.find(after_a_shot("played on"))["events"]]
    found = ev.find(seen_by_two(after_a_shot("played on")))
    assert [(e["team"], e.get("player")) for e in found["events"] if e["type"] == "goal"] == [("A", "A3")]
    # lying in the net for a second and a half, then B plays on from its half: no kick-off, a goal all the same
    m = after_a_shot("in")
    t = m.times
    m.ball[t >= 7] = np.nan
    m.ball[t >= 9] = m.players[5, t >= 9] + (0.4, 0.0)  # B3 keeps the ball, 5 m from the centre spot
    assert ev.netted(m) == []  # one camera: nothing said
    found = ev.find(seen_by_two(m))
    assert [(e["team"], e.get("player")) for e in found["events"] if e["type"] == "goal"] == [("A", "A3")]
    assert found["check"]["goals_from"] == "net" and not found["check"]["kickoffs"]
    # out of sight for 6 s in front of the goal, then seen on the line between the posts: taken out of the net
    m = after_a_shot("lost")
    m.ball[t >= 5.45] = np.nan
    m.ball[(t >= 11.5) & (t < 12)] = (29.7, 8.6)
    m.ball[t >= 12] = m.players[5, t >= 12] + (0.4, 0.0)
    ((when, goal_x, back),) = ev.netted(seen_by_two(m))
    assert goal_x == L and 5.0 <= t[when] <= 5.5 and t[back] == 11.5
    # what the camera at the other end takes for the ball meanwhile, 16 m from that goal for a second, changes
    # nothing (30 Nov match: the ball of the next pitch, through the fence); for 3 s, the ball was really there
    m.ball[(t >= 8) & (t < 9)] = (14.0, 3.0)
    assert ev.netted(seen_by_two(m)) == [(when, goal_x, back)]
    m.ball[(t >= 7) & (t < 10)] = (14.0, 3.0)
    assert ev.netted(seen_by_two(m)) == []
    # nor does what is seen for half a second 6 m from that goal, between two such absences (30 Nov match: a head
    # held in two hands, 6 s after the shot): the ball went in when it first went out of sight
    m = after_a_shot("lost")
    m.ball[t >= 5.45] = np.nan
    m.ball[(t >= 9.8) & (t < 10.3)] = (23.5, 12.5)
    m.ball[(t >= 14.5) & (t < 15)] = (29.7, 8.6)
    m.ball[t >= 15] = m.players[5, t >= 15] + (0.4, 0.0)
    ((when, goal_x, back),) = ev.netted(seen_by_two(m))
    assert goal_x == L and 5.0 <= t[when] <= 5.5 and t[back] == 14.5
    # a goalkeeper takes a back-pass on his line and keeps it at his feet for 3 s, the ball moving: no goal
    m = after_a_shot("in")
    m.ball[:] = np.nan
    span = (t >= 5) & (t < 8)
    m.ball[span] = np.c_[np.full(span.sum(), 29.8), 9.5 + 1.2 * np.sin(2 * np.pi * (t[span] - 5) / 3)]
    m.ball[t >= 8] = m.players[5, t >= 8] + (0.4, 0.0)
    assert ev.netted(seen_by_two(m)) == []


def longer(m, seconds: float):
    """The same match going on until `seconds`: everyone stays where he was, the ball is not seen."""
    times = np.round(np.arange(0, seconds, 0.1), 1)
    more = len(times) - len(m.times)
    players = np.concatenate([m.players, np.repeat(m.players[:, -1:], more, axis=1)], axis=1)
    ball = np.concatenate([m.ball, np.full((more, 2), np.nan)])
    return ev.Match(times, ball, players, m.ids, m.teams, m.names, m.keepers, m.length_m, m.width_m, m.goal_width_m)


def test_a_ball_in_the_net_with_no_kick_off_is_not_given_when_the_other_goals_have_one():
    """30 Nov match, 10-6 by the owner's count, 11-5 by the analysis: a ball in the net after which the other team
    played on from its goal, and one stuck for 15 s in the netting above a goal, had been counted. These players
    kick off after each goal: with no kick-off, they did not give it. Unless the match stops there."""

    def played(seconds):
        m = longer(after_a_shot("in"), seconds)  # A3 scores at 5 s, B2 kicks off at 22 s
        t = m.times
        m.ball[(t >= 40) & (t < 42)] = (30.5, 8)  # at 40 s the ball lies in B's net again...
        m.ball[t >= 44] = m.players[5, t >= 44] + (0.4, 0.0)  # ...and B3 plays on from his half
        return ev.find(seen_by_two(m))

    found = played(120)
    assert [(e["team"], e.get("player")) for e in found["events"] if e["type"] == "goal"] == [("A", "A3")]
    assert found["check"]["goals_from"] == "kick-offs" and found["check"]["nets_without_kickoff"] == [[40.0, "A"]]
    assert found["teams"]["A"]["goals"] == 1
    found = played(55)  # the match stops 15 s later: nothing could follow that goal
    assert [e["team"] for e in found["events"] if e["type"] == "goal"] == ["A", "A"]
    assert found["check"]["goals_from"] == "kick-offs + net" and not found["check"]["nets_without_kickoff"]


def rolled_back(taker: int):
    """A3 shoots at 5 s; the ball is seen on B's goal line for 0.6 s, then hidden by the goalkeeper who fetches it.
    He rolls it to the centre spot, where player `taker` stops it for 0.7 s and plays it to B3."""
    m = after_a_shot("in")
    t = m.times
    m.players[2, t >= 12], m.players[4, t >= 12] = (12, 9), (22, 4)
    m.players[taker, t >= 12] = (15.5, 8)
    m.ball[t >= 6.2] = np.nan
    span = (t >= 11) & (t < 14)
    f = ((t[span] - 11) / 3)[:, None]
    m.ball[span] = (1 - f) * np.array([28.5, 8.0]) + f * np.array([15.2, 8.0])
    m.ball[(t >= 14) & (t < 14.7)] = (15.2, 8)
    m.ball[t >= 14.7] = m.players[5, t >= 14.7] + (0.4, 0.0)
    return m


def test_a_kick_off_taken_at_once_follows_a_goal_when_the_camera_next_to_it_saw_the_ball_in_that_goal():
    """30 Nov match: the goalkeeper fetched the ball in his goal and rolled it to the centre spot, where a
    team-mate stopped it for 0.7 s and played. A goal, and no kick-off as known until then (the ball lying still
    for a second, which with one camera stays the rule: a player also stops the ball there in open play)."""
    found = ev.find(seen_by_two(rolled_back(4)))  # B2, of the team that let it in
    assert [(e["team"], e.get("player")) for e in found["events"] if e["type"] == "goal"] == [("A", "A3")]
    assert found["check"]["goals_from"] == "kick-offs" and found["check"]["kickoffs"] == [14.6]
    one_camera = rolled_back(4)
    assert not ev.kickoffs(one_camera, ev.defended_goal(one_camera))
    assert "goal" not in [e["type"] for e in ev.find(one_camera)["events"]]
    # stopped there by A3, who has just shot: he plays on, nobody kicked off
    found = ev.find(seen_by_two(rolled_back(2)))
    assert "goal" not in [e["type"] for e in found["events"]] and not found["check"]["kickoffs"]


def test_a_ball_over_their_heads_is_nobodys():
    m = scripted()
    assert ev.owners(m)[5] == 1  # A2 has it
    m.ball_z = np.full(len(m.times), 3.0)
    assert (ev.owners(m) == -1).all()
    m.ball_z[:] = 0.5
    assert ev.owners(m)[5] == 1


def struck(to, away):
    """The scripted match with B3's shot (11 s) going to `to` in 0.8 s, then away to `away` in 0.6 s and on to
    A2's feet, where it lies until A2 plays (17 s)."""
    m = scripted()
    t = m.times
    m.ball[(t >= 11) & (t < 17)] = np.nan
    shot = (t >= 11) & (t < 11.8)
    f = (t[shot] - 11) / 0.8
    m.ball[shot] = np.outer(1 - f, (14.3, 12)) + np.outer(f, to)
    back = (t >= 11.8) & (t < 12.4)
    f = (t[back] - 11.8) / 0.6
    m.ball[back] = np.outer(1 - f, to) + np.outer(f, away)
    m.ball[(t >= 12.4) & (t < 17)] = (8.3, 4)
    return m


def shot_of(m, player="B3"):
    """(on target, who saved it) for that player's shot."""
    found = ev.find(m)["events"]
    shot = next(e for e in found if e["type"] == "shot" and e["player"] == player)
    return shot["on_target"], [e["player"] for e in found if e["type"] == "save" and 0 <= e["t"] - shot["t"] <= 3]


def test_with_a_camera_at_each_end_a_shot_is_on_target_when_it_goes_in_or_the_goalkeeper_stops_it():
    """The line of a shot does not say which side of a post it goes; what happens to it does."""
    # turned away 3 m in front of his line by A1, a ball that was going in
    assert shot_of(seen_by_two(struck((3.0, 8.8), (7.5, 4.3)))) == (True, ["A1"])
    # it comes back from the goal line itself: the boards or a post behind the goalkeeper. One camera, which
    # cannot place a ball 30 m away to a metre, goes by its line: between the posts, the goalkeeper the nearest
    assert shot_of(struck((0.4, 8.6), (6.5, 4.6))) == (True, ["A1"])
    assert shot_of(seen_by_two(struck((0.4, 8.6), (6.5, 4.6)))) == (False, [])
    # stopped 3 m out, but going more than a metre wide of the post: no save, not on target
    assert shot_of(seen_by_two(struck((3.0, 6.4), (7.5, 4.3)))) == (False, [])
    # caught: he has the ball afterwards (the scripted match), even on his line
    assert shot_of(seen_by_two(scripted())) == (True, ["A1"])
    # and the shot that scores is on target
    assert shot_of(seen_by_two(scripted()), "A3") == (True, [])


def cut_short(m, seconds: float):
    """The same match on a video that stops at `seconds`."""
    n = int(np.searchsorted(m.times, seconds))
    pitch = (m.length_m, m.width_m, m.goal_width_m)
    return ev.Match(m.times[:n], m.ball[:n], m.players[:, :n], m.ids, m.teams, m.names, m.keepers, *pitch)


def test_a_shot_nobody_has_the_ball_after_is_still_a_shot():
    """The video stops as B3's shot comes back from the goal: his is the last possession, nobody has the ball
    after him. (A five-a-side cut that ended that way: the step failed, looking for who had the ball next.)"""
    # turned away 3 m in front of his line by A1: a save, as when A2 picks up the rebound
    assert shot_of(seen_by_two(cut_short(struck((3.0, 8.8), (7.5, 4.3)), 12.4))) == (True, ["A1"])
    # back from the goal line itself (the boards, a post): he is not seen holding the ball afterwards, no save
    assert shot_of(seen_by_two(cut_short(struck((0.4, 8.6), (6.5, 4.6)), 12.4))) == (False, [])
    # the same when the video goes on and the ball is never seen again
    m = struck((3.0, 8.8), (7.5, 4.3))
    m.ball[m.times >= 12.4] = np.nan
    assert shot_of(seen_by_two(m)) == (True, ["A1"])


def test_a_touch_needs_the_ball_seen_and_a_sighting_all_alone_is_not_enough():
    """0.6 s at A1's feet. Worked out by `fuse` all along (the line between two sightings far apart): nobody is
    known to have had it."""
    times = np.round(np.arange(0, 6.0, 0.1), 1)
    players = np.array([(10, 8), (22, 8)], float)[:, None].repeat(len(times), axis=1)
    ball = np.full((len(times), 2), np.nan)
    ball[np.isclose(times, 1.8)], ball[np.isclose(times, 1.9)] = (12.4, 8), (11.6, 8)  # on its way to him
    ball[(times >= 2) & (times < 2.6)] = (10.4, 8)

    def touches(*seen_at):
        seen = np.isin(np.round(times * 10).astype(int), [int(round(s * 10)) for s in seen_at])
        m = ev.Match(
            times, ball.copy(), players, ["A1", "B1"], ["A", "B"], [None] * 2, set(), L, W, 3.0, ball_seen=seen
        )
        return [(m.ids[p.player], p.start, p.end) for p in ev.possessions(m)]

    assert touches() == []
    assert touches(2.3) == []  # one sighting all alone: a white shoe, as likely
    assert touches(2.3, 2.5) == [("A1", 20, 25)]
    assert touches(1.8, 1.9) == [("A1", 20, 25)]  # seen getting to him, then hidden at his feet


def test_a_hard_ball_that_goes_past_an_opponent_just_after_it_was_hit_is_not_his_shot():
    """A3 passes to A2, who hits a back-pass to his goalkeeper A1 at once, at 20 m/s. A tenth of a second later
    the ball is a metre from B2, for two tenths: he did not touch it, and it is no shot of his at A's goal."""
    times = np.round(np.arange(0, 6.0, 0.1), 1)
    ids = ["A1", "A2", "A3", "B1", "B2", "B3"]
    spots = [(1, 8), (15.8, 1.4), (6.5, 2.6), (29, 8), (12.95, 3.0), (24, 10)]
    players = np.array(spots, float)[:, None].repeat(len(times), axis=1)
    ball = np.full((len(times), 2), np.nan)
    ball[times < 1.1] = (6.8, 2.6)
    way = (times >= 1.1) & (times < 2.0)
    f = (times[way] - 1.1) / 0.9
    ball[way] = np.outer(1 - f, (6.8, 2.6)) + np.outer(f, (15.5, 1.4))
    ball[(times >= 2.0) & (times < 2.2)] = (15.5, 1.4)
    back = (times >= 2.1) & (times < 2.9)
    f = (times[back] - 2.1) / 0.775
    ball[back] = np.outer(1 - f, (15.5, 1.4)) + np.outer(f, (1.5, 8.0))
    ball[times >= 2.9] = (1.5, 8.0)
    m = ev.Match(times, ball, players, ids, ["A", "A", "A", "B", "B", "B"], [None] * 6, {0, 3}, L, W, 3.0)
    near = np.flatnonzero(np.linalg.norm(m.ball - m.players[4], axis=1) <= 1.2)
    assert len(near) == 2  # close enough, long enough, to be taken for a touch
    assert not ev.went_past(m, int(near[0]), int(near[-1]))  # the 0.4 s before: another pass
    assert ev.went_past(m, int(near[0]), int(near[-1]), since=21)  # since A2 hit it: straight on
    assert kinds(ev.find(m)) == [("pass", "A3", "A2"), ("pass", "A2", "A1")]


def test_the_goal_is_his_who_plays_the_ball_in_front_of_the_goal_after_it_was_first_found_there():
    """A3 crosses: the ball is first found at the goal line beside the post (4.5 s), comes out to A2, 2.5 m in
    front of the goal, then goes out of sight for a second and is found lying in the net. The instant first taken
    for the goal was not the goal: A2 scored, not A3."""
    times = np.round(np.arange(0, 10.0, 0.1), 1)
    ids = ["A1", "A2", "A3", "B1", "B2"]
    spots = [(1, 8), (27.5, 6.5), (22, 14), (29.6, 8), (14, 4)]
    players = np.array(spots, float)[:, None].repeat(len(times), axis=1)
    ball = np.full((len(times), 2), np.nan)

    def fly(a, b, start, end):
        span = (times >= a) & (times < b)
        f = (times[span] - a) / (b - a)
        ball[span] = np.outer(1 - f, start) + np.outer(f, end)

    ball[times < 4.0] = (22.3, 14)
    fly(4.0, 4.5, (22.3, 14), (29.8, 11.0))
    fly(4.5, 5.0, (29.8, 11.0), (29.7, 9.8))
    fly(5.0, 5.4, (29.7, 9.8), (27.8, 6.6))
    ball[(times >= 5.4) & (times < 5.6)] = (27.8, 6.6)
    ball[(times >= 6.5) & (times < 8.0)] = (30.3, 8.0)
    m = ev.Match(times, ball, players, ids, ["A", "A", "A", "B", "B"], [None] * 5, {0, 3}, L, W, 3.0)
    until = ev.last_on_line(m, 45, L, len(times) - 1)
    assert until == 79
    assert ev.scorer(m, 45, "A", keeper=3, own_goal_x=0.0)[0] == 2  # as it was: the crosser
    who, own, kicked = ev.scorer(m, 45, "A", keeper=3, own_goal_x=0.0, until=until)
    assert (who, own) == (1, False) and 54 <= kicked <= 55
    # ...but not three seconds after: the ball has been in the net for a while by then
    assert ev.scorer(m, 25, "A", keeper=3, own_goal_x=0.0, until=until)[0] == 2
    # and the kick that scored is a touch, even when the ball was never seen that close to him
    far = m.players.copy()
    far[1] = (26.4, 6.6)
    apart = ev.Match(times, ball, far, ids, m.teams, m.names, {0, 3}, L, W, 3.0)
    assert [p.player for p in ev.possessions(apart)] == [2, 3]
    assert [p.player for p in ev.possessions(apart, kicks=[(1, 55)])] == [2, 1, 3]


def test_the_assist_is_the_team_mate_who_had_the_ball_before_the_scorer():
    """A2 rolls the ball 1.4 m to A3, who scores: too short to count as a pass, and still the assist."""
    m = scripted()
    t = m.times
    m.players[1, (t >= 14.5) & (t < 21)] = (21.7, 11)
    m.players[2, (t >= 14.5) & (t < 21)] = (23.1, 11)
    m.ball[(t >= 14) & (t < 19.6)] = np.nan

    def fly(a, b, start, end):
        span = (t >= a) & (t < b)
        f = (t[span] - a) / (b - a)
        m.ball[span] = np.outer(1 - f, start) + np.outer(f, end)

    fly(14, 15, (1.5, 8), (22.0, 11))
    m.ball[(t >= 15) & (t < 17)] = (22.0, 11)
    fly(17, 17.3, (22.0, 11), (23.4, 11))
    m.ball[(t >= 17.3) & (t < 19)] = (23.4, 11)
    fly(19, 19.6, (23.4, 11), (30.5, 8))
    found = ev.find(m)
    goal = next(e for e in found["events"] if e["type"] == "goal")
    assert (goal["player"], goal["assist"]) == ("A3", "A2")
    assert not [e for e in found["events"] if e["type"] == "pass" and e["player"] == "A2" and e["t"] > 15]
    assert found["players"]["A2"]["assists"] == 1


def reviewed(*corrections):
    from nitomatch.sports.football.config import Correction

    m = scripted()
    m.names = ["Ann", "Bob", "Cid", "Dan", "Eve", "Fay"]  # A1, A2, A3, B1, B2, B3
    return ev.find(m, corrections=[Correction(**c) for c in corrections])


def test_what_the_owner_saw_wins_over_the_analysis():
    def of(found, kind):
        return [e for e in found["events"] if e["type"] == kind]

    # the goal was Bob's (A2), from Cid's pass (A3): the shot found for Cid is Bob's
    found = reviewed({"t": 20, "kind": "goal", "player": "Bob", "assist": "Cid"})
    goal = of(found, "goal")[0]
    assert (goal["player"], goal["assist"], goal["reviewed"]) == ("A2", "A3", True)
    assert [(e["player"], e["on_target"]) for e in of(found, "shot")] == [("B3", True), ("A2", True)]
    assert (found["players"]["A2"]["goals"], found["players"]["A3"]["goals"]) == (1, 0)
    assert found["players"]["A3"]["assists"] == 1 and found["check"]["corrections_not_applied"] == []
    # Fay's shot (B3, 11 s) was off target: nobody saved it
    found = reviewed({"t": 11, "kind": "shot", "on_target": False})
    shot = of(found, "shot")[0]
    assert (shot["player"], shot["on_target"], shot["reviewed"]) == ("B3", False, True) and not of(found, "save")
    assert found["players"]["A1"]["saves"] == 0 and found["teams"]["B"]["shots_on_target"] == 0
    # it was Eve's shot (B2), stopped by Bob (A2)
    found = reviewed({"t": 12, "kind": "shot", "player": "Eve", "on_target": True, "saved_by": "Bob"})
    assert of(found, "shot")[0]["player"] == "B2" and [e["player"] for e in of(found, "save")] == ["A2"]
    assert found["players"]["B2"]["shots_on_target"] == 1 and found["players"]["B3"]["shots"] == 0
    # not a shot: Fay passed to Eve
    found = reviewed({"t": 11, "kind": "pass", "player": "Fay", "to": "Eve"})
    assert [e["player"] for e in of(found, "shot")] == ["A3"] and not of(found, "save")
    given = [e for e in of(found, "pass") if e.get("reviewed")]
    assert [(e["player"], e["to"], e["success"]) for e in given] == [("B3", "B2", True)]
    # ...or Bob, of the other team, took the ball there and gave it to Ann
    found = reviewed({"t": 11, "kind": "pass", "player": "Bob", "to": "Ann"})
    assert [e["player"] for e in of(found, "shot")] == ["A3"]
    assert [e["player"] for e in of(found, "interception") if e.get("reviewed")] == ["A2"]
    assert [(e["player"], e["to"]) for e in of(found, "pass") if e.get("reviewed")] == [("A2", "A1")]
    # a pass found as his already: to whom, then
    found = reviewed({"t": 8, "kind": "pass", "player": "Eve", "to": "Dan"})
    assert [(e["player"], e["to"]) for e in of(found, "pass") if e.get("reviewed")] == [("B2", "B1")]
    assert len(of(found, "pass")) == len(of(reviewed(), "pass"))
    # a goal the analysis did not find at all: said, and nothing changed
    found = reviewed({"t": 2, "kind": "goal", "player": "Bob"})
    assert found["check"]["corrections_not_applied"] == [[2, "no goal found around that time"]]
    assert kinds(found) == kinds(reviewed())


def test_the_goalkeeper_the_owner_saw_stop_a_shot_on_his_line_saved_it():
    """A shot sent back from the goal line itself is the boards or a post for the analysis (two cameras), and A2,
    who picks the ball up, intercepted it. The owner saw the goalkeeper stop it there: a shot on target, a save,
    and A2 intercepted nothing."""
    from nitomatch.sports.football.config import Correction

    def played(*corrections):
        m = seen_by_two(struck((0.4, 9.3), (6.5, 4.6)))
        m.names = ["Ann", "Bob", "Cid", "Dan", "Eve", "Fay"]
        found = ev.find(m, corrections=[Correction(**c) for c in corrections])
        return found, [(e["type"], e["player"]) for e in found["events"] if 10.9 <= e["t"] < 13]

    found, around = played()
    assert around == [("shot", "B3"), ("interception", "A2")] and not found["events"][4]["on_target"]
    found, around = played({"t": 11, "kind": "shot", "on_target": True, "saved_by": "Ann"})
    assert around == [("shot", "B3"), ("save", "A1")]
    shot = next(e for e in found["events"] if e["type"] == "shot" and e["player"] == "B3")
    assert shot["on_target"] and shot["reviewed"]
    assert (found["players"]["A1"]["saves"], found["players"]["A2"]["interceptions"]) == (1, 0)


def test_the_corrections_the_interface_writes():
    """An action that did not happen, a goal the analysis missed, who intercepted or saved: and for each
    correction, what it landed on."""

    def of(found, kind):
        return [e for e in found["events"] if e["type"] == kind]

    plain = reviewed()
    # Fay's shot (B3, 11 s) was no shot at all: it goes, and its save with it
    found = reviewed({"t": 11, "kind": "none", "what": "shot"})
    assert [e["player"] for e in of(found, "shot")] == ["A3"] and not of(found, "save")
    assert found["check"]["corrections_report"] == [{"applied": True, "type": None, "t": None, "why": None}]
    # nothing of that kind there: said
    found = reviewed({"t": 2, "kind": "none", "what": "goal"})
    assert found["check"]["corrections_not_applied"] == [[2, "no goal found around that time"]]
    assert found["check"]["corrections_report"][0]["applied"] is False and kinds(found) == kinds(plain)
    # a goal the analysis did not find: Eve (B2) scored at 2 s, from Dan's pass, and her shot comes with it
    found = reviewed({"t": 2, "kind": "goal", "player": "Eve", "assist": "Dan", "new": True})
    goal = next(e for e in of(found, "goal") if e["t"] == 2)
    assert (goal["player"], goal["team"], goal["assist"], goal["reviewed"]) == ("B2", "B", "B1", True)
    assert [(e["player"], e["on_target"]) for e in of(found, "shot") if e["t"] < 3] == [("B2", True)]
    assert found["teams"]["B"]["goals"] == plain["teams"]["B"]["goals"] + 1 and found["players"]["B2"]["goals"] == 1
    assert found["check"]["corrections_report"] == [{"applied": True, "type": "goal", "t": 2.0, "why": None}]
    # ...or nobody is named: a goal for team A
    found = reviewed({"t": 2, "kind": "goal", "team": "A", "new": True})
    assert [(e.get("player"), e["team"]) for e in of(found, "goal") if e["t"] == 2] == [(None, "A")]
    # the save was Bob's (A2), not the goalkeeper's
    save = of(plain, "save")[0]
    found = reviewed({"t": save["t"], "kind": "save", "player": "Bob"})
    assert [(e["player"], e.get("reviewed")) for e in of(found, "save")] == [("A2", True)]
    assert found["players"]["A2"]["saves"] == 1 and found["players"][save["player"]]["saves"] == 0
    # the interception found around 6 s was Dan's (B1)
    found = reviewed({"t": 6, "kind": "interception", "player": "Dan"})
    assert [(e["player"], e["t"]) for e in of(found, "interception") if e.get("reviewed")] == [("B1", 5.9)]
    assert len(of(found, "interception")) == len(of(plain, "interception"))
    # ...and one nobody had found, added for Cid (A3)
    found = reviewed({"t": 24, "kind": "interception", "player": "Cid"})
    assert [(e["player"], e["t"]) for e in of(found, "interception") if e.get("reviewed")] == [("A3", 24.0)]
    assert len(of(found, "interception")) == len(of(plain, "interception")) + 1


def test_a_correction_is_for_the_action_found_at_its_very_time():
    """The interface gives the time of the action it corrects: that one is changed, even when the player named
    has another action of that kind a little later."""
    plain = reviewed()
    passes = [e for e in plain["events"] if e["type"] == "pass"]
    first = passes[0]
    later = next(e for e in passes if e["player"] != first["player"] and 0 < e["t"] - first["t"])
    name = dict(zip(["A1", "A2", "A3", "B1", "B2", "B3"], ["Ann", "Bob", "Cid", "Dan", "Eve", "Fay"]))
    found = reviewed({"t": first["t"], "kind": "pass", "player": name[later["player"]]})
    now = [e for e in found["events"] if e["type"] == "pass"]
    assert (now[0]["t"], now[0]["player"], now[0]["reviewed"]) == (first["t"], later["player"], True)
    assert len(now) == len(passes)


def test_somebody_of_a_team_nobody_knows_has_the_ball_for_it():
    """A3 is a piece of track `identify` gave to nobody (fuse.unknown_paths): his team passes, shoots and scores
    through him, no player gets it, and he is no player of the counts (16 Dec match, wide 4K: the ball carrier left
    out, no pass found for a minute)."""
    m = scripted()
    m.ids[2] = "?A.1"
    found = ev.find(m)
    assert ("pass", "A2", None) in kinds(found)  # to somebody of A: completed, to nobody named
    to_him = next(e for e in found["events"] if e["type"] == "pass" and e.get("player") == "A2" and e["t"] < 5)
    assert to_him["success"] is True
    his = [e for e in found["events"] if e.get("unknown_player")]
    assert his and all(e["team"] == "A" and "player" not in e for e in his)
    assert "?A.1" not in found["players"] and found["teams"]["A"]["passes"] >= 3
    assert not any(str(e.get(k, "")).startswith("?") for e in found["events"] for k in ("player", "to", "assist"))
