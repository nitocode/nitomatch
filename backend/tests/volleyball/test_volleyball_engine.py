"""The volleyball engine on made-up matches: no video, no detector. What the rules of the game say of the
touches read, who is a player, and what analyse.py tells the application from what was found."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from nitomatch.sports.volleyball import analyse, ball, calibration, hud, players, rallies
from nitomatch.sports.volleyball.court import INDOOR
from nitomatch.sports.volleyball.lens import CameraModel, look_at

W, H = 1920, 1080
FPS = 30.0


def camera(position=(4.5, -12.0, 7.0)) -> CameraModel:
    rotation, translation = look_at(position, (4.5, 9.0, 0.0))
    return CameraModel(W, H, 0.9, 0.0, 0.0, rotation, translation)


def clicks(model: CameraModel) -> dict:
    """The court's floor marks as this camera sees them, as the interface keeps them."""
    marks = {name: place for name, place in INDOOR.marks().items() if place[2] == 0}
    pixels = model.to_image(np.array(list(marks.values()), float))
    return {"points": {name: [float(x), float(y)] for name, (x, y) in zip(marks, pixels)}, "lines": {}}


def touch(t, team, y, change=10.0, kind="", player=-1, x=4.5, z=1.0):
    place = np.array([x, y, z])
    return rallies.Contact(
        t,
        int(t * FPS),
        np.zeros(2),
        0,
        "touch",
        change,
        player=player,
        team=team,
        place=place,
        stood=place[:2],
        kind=kind,
    )


def rally_of(*contacts, **said) -> rallies.Rally:
    out = rallies.Rally(contacts[0].t, contacts[-1].t, 0, **said)
    out.contacts, out.flights = list(contacts), [None] * len(contacts)
    return out


# ---------------------------------------------------------------------------------------------------- the ball


def test_a_flight_between_two_touches_leaves_one_and_reaches_the_other():
    start, end = np.array([2.0, 3.0, 1.0]), np.array([6.0, 14.0, 2.5])
    flight = ball.between(start, end, 10.0, 11.2)
    assert np.allclose(flight.at([10.0])[0], start, atol=1e-6)
    assert np.allclose(flight.at([11.2])[0], end, atol=0.05)
    assert flight.at([10.6])[0][2] > 2.5  # it rises between them: gravity takes it down again
    when, where = flight.to_floor(3.0)
    assert when > 11.2 and where[1] > 14.0 and abs(where[2]) < 0.2


def seen_moving(*stretches) -> SimpleNamespace:
    """What vA reads of a ball that goes at each (speed m/s, seconds) in turn, with a camera at 50 pixels a metre;
    a speed of None: the ball found jumps between two spots a metre and a half apart every frame."""
    metre, xy, x = 50.0, [], 100.0
    for speed, seconds in stretches:
        for k in range(int(seconds * FPS)):
            x = x + speed * metre / FPS if speed is not None else 100.0 + 75.0 * (k % 2)
            xy.append([x, 300.0])
    n = len(xy)
    track = SimpleNamespace(xy=np.array(xy), view=np.zeros(n, int), chain=np.zeros(n, int))
    return SimpleNamespace(track=track, fps=FPS, fit_px={0: rallies.FIT_M * metre})


def test_a_ball_carried_or_jumping_is_not_in_play():
    moving = rallies.in_play(seen_moving((12.0, 1.0), (4.0, 1.0), (None, 1.0), (20.0, 1.0)))
    second = [moving[int(k * FPS) + 5 : int((k + 1) * FPS) - 5].mean() for k in range(4)]
    assert second[0] == 1.0 and second[3] == 1.0  # flying
    assert second[1] == 0.0  # carried, rolled or lobbed back to the server after the point
    assert second[2] == 0.0  # what was found jumped from one spot to another


def test_a_jump_of_the_ball_found_is_not_a_touch():
    assert rallies._played(touch(1.0, 0, 3.0, change=12.0), linked=False)
    assert rallies._played(touch(1.0, 0, 3.0, change=60.0), linked=True)
    assert not rallies._played(touch(1.0, 0, 3.0, change=5.0), linked=False)
    assert not rallies._played(touch(1.0, 0, 3.0, change=150.0), linked=True)


def standing(t: float, *halves) -> SimpleNamespace:
    """The people seen on the court 1.2, 2 and 3 s before a touch at t, the same each time: per half (A's then
    B's), how many stand inside it and the team they are told to be."""
    row, floor, team = [], [], []
    for back in rallies.SERVING_LOOK_S:
        for side, (count, of) in enumerate(halves):
            for k in range(count):
                row.append(int(round((t - back) * FPS)))
                floor.append([1.0 + k, 3.0 if side == rallies.A else INDOOR.length - 3.0])
                team.append(of)
        row.append(int(round((t - back) * FPS)))  # the server, behind an end line, is not counted
        floor.append([4.0, -2.0])
        team.append(-1)
    people = SimpleNamespace(row=np.array(row), floor=np.array(floor), team=np.array(team))
    return SimpleNamespace(people=people, calibration=SimpleNamespace(court=INDOOR), fps=FPS)


def test_the_team_with_a_player_fewer_on_its_half_serves():
    serving = rallies._serving_from_players
    assert serving(standing(20.0, (6, 0), (5, 1)), 20.0, otherwise=0) == rallies.B
    assert serving(standing(20.0, (5, 0), (6, 1)), 20.0, otherwise=1) == rallies.A
    # the teams changed ends: the half tells who serves through the team of the people on it
    assert serving(standing(20.0, (5, 1), (6, 0)), 20.0, otherwise=0) == rallies.B
    # nobody told apart yet: the half itself
    assert serving(standing(20.0, (6, -1), (5, -1)), 20.0, otherwise=0) == rallies.B
    # as many on each half, or nobody seen: what the first touch tells
    assert serving(standing(20.0, (6, 0), (6, 1)), 20.0, otherwise=0) == rallies.A
    assert serving(standing(20.0, (0, 0), (0, 1)), 20.0, otherwise=1) == rallies.B


def seen_going(model: CameraModel, *places, calibrated=True) -> tuple[SimpleNamespace, rallies.Rally]:
    """A rally whose ball is seen by this camera going through these places of the court (x, y, height), a second
    from each to the next."""
    xyz = np.concatenate([np.linspace(a, b, int(FPS), endpoint=False) for a, b in zip(places, places[1:])])
    xy = model.to_image(xyz)
    n = len(xy)
    track = SimpleNamespace(xy=xy, view=np.zeros(n, int), chain=np.zeros(n, int))
    seen = SimpleNamespace(
        court=INDOOR, has=lambda view: calibrated, image=lambda view, points: model.to_image(np.asarray(points, float))
    )
    return SimpleNamespace(calibration=seen, track=track, fps=FPS), rallies.Rally(0.0, (n - 1) / FPS, 0)


def test_a_rally_ball_goes_over_the_net_and_a_dead_ball_stays_low():
    behind = camera()
    net = INDOOR.net_y
    assert rallies.over_net(*seen_going(behind, (3.0, 4.0, 1.0), (4.0, net, 4.0), (5.0, 14.0, 1.0)))
    # passed back under the net after the point, or bounced by the server: never above the tape
    assert not rallies.over_net(*seen_going(behind, (3.0, 4.0, 0.2), (4.0, net, 1.0), (5.0, 14.0, 0.2)))
    assert not rallies.over_net(*seen_going(behind, (2.0, -1.0, 0.0), (2.0, -1.0, 1.5), (2.0, -1.0, 0.0)))
    # from the side, along the net: the ball goes from one half to the other, whatever its height on the picture
    side = camera((-14.0, net, 4.0))
    assert rallies.over_net(*seen_going(side, (3.0, 4.0, 1.0), (4.0, net, 4.0), (5.0, 14.0, 1.0)))
    assert not rallies.over_net(*seen_going(side, (3.0, 2.0, 1.0), (5.0, 6.0, 5.0), (3.0, 3.0, 1.0)))
    # a view nobody clicked: nothing to tell, the rally stays
    assert rallies.over_net(*seen_going(behind, (3.0, 4.0, 0.2), (5.0, 5.0, 0.2), calibrated=False))


# ------------------------------------------------------------------------------------------- the rules of play


def test_a_team_never_touches_twice_in_a_third_of_a_second():
    rally = rally_of(touch(1.0, 0, 3.0, 12.0), touch(1.15, 0, 3.2, 30.0), touch(2.0, 0, 5.0), touch(3.0, 1, 12.0))
    rallies.thin(rally, INDOOR)
    assert [c.t for c in rally.contacts] == [1.15, 2.0, 3.0]  # of the two, the clearest one stays
    assert len(rally.flights) == 3


def test_a_team_keeps_three_touches_and_a_block():
    strong = [5.0, 40.0, 30.0, 6.0, 20.0, 25.0]
    rally = rally_of(*(touch(1.0 + k, 0, 4.0, change) for k, change in enumerate(strong)), touch(8.0, 1, 12.0))
    rallies.thin(rally, INDOOR)
    assert [c.change for c in rally.contacts] == [40.0, 30.0, 20.0, 25.0, 10.0]


def test_the_touches_are_named_from_the_order_of_play():
    rally = rally_of(
        touch(1.0, 0, 0.2),
        touch(2.2, 1, 14.0),
        touch(3.2, 1, 11.0),
        touch(4.2, 1, 10.0),
        touch(5.0, 0, 5.0),
        served=True,
        serve_seen=True,
    )
    rallies.name_touches(rally, INDOOR)
    assert [c.kind for c in rally.contacts] == ["serve", "reception", "set", "attack", "dig"]
    assert rally.crossings == 2


@pytest.mark.parametrize(
    "last, winner, reason, by",
    [
        (touch(4.0, 1, 10.0, kind="attack", player=7), 1, "kill", 7),  # the winner hit last
        (touch(4.0, 1, 10.0, kind="attack", player=7), 0, "attack_error", 7),  # they hit last and lost
        (touch(4.0, 0, 5.0, kind="dig", player=2), 1, "kill", 7),  # they could not keep the attack up
        (touch(4.0, 0, 5.0, kind="set", player=2), 1, "ball_down", -1),
    ],
)
def test_why_a_point_was_won_when_the_next_serve_tells_who_won_it(last, winner, reason, by):
    before = touch(3.0, 1, 10.0, kind="attack", player=7)
    contacts = [touch(1.0, 0, 0.2, kind="serve", player=1), touch(2.0, 1, 14.0, kind="reception", player=6)]
    contacts += [last] if last.team == 1 else [before, last]
    rally = rally_of(*contacts, winner=winner)
    rallies.explain(rally, INDOOR)
    assert (rally.reason, rally.by) == (reason, by)


# ------------------------------------------------------------------------------------------------- the players


def people_of(tracks: dict) -> players.People:
    """Tracks {number: (first row, last row, x, y)} standing still, one detection per row."""
    row, track, path = [], [], []
    for number, (first, last, x, y) in tracks.items():
        for r in range(first, last + 1):
            row.append(r)
            track.append(number)
            path.append((x, y))
    n = len(row)
    empty = np.zeros((n, 2))
    return players.People(
        row=np.array(row),
        view=np.zeros(n, int),
        box=np.zeros((n, 4)),
        points=np.zeros((n, 17, 3)),
        feet=empty,
        head=empty,
        height=np.ones(n),
        floor=np.array(path, float),
        shirt=np.tile([200.0, 60.0, 40.0], (n, 1)),
        track=np.array(track),
        path=np.array(path, float),
        jump=np.zeros(n),
    )


def test_a_seventh_person_on_a_half_is_not_a_player():
    tracks = {k: (0, 299, 1.0 + k, 4.0) for k in range(6)}
    tracks[6] = (50, 120, 8.5, 8.0)  # a coach who steps in while the six play
    people = people_of(tracks)
    roster = players.name(people, dict.fromkeys(tracks, 0), FPS)
    assert sorted(roster.ids) == ["A1", "A2", "A3", "A4", "A5", "A6"]
    assert (people.player[people.track == 6] == -1).all()


def test_a_team_never_has_more_identities_than_a_roster_holds():
    # twenty short tracks one after the other, each far from where the last one ended
    tracks = {k: (k * 40, k * 40 + 30, (k * 4.3) % 9, (k * 2.9) % 9) for k in range(20)}
    people = people_of(tracks)
    roster = players.name(people, dict.fromkeys(tracks, 0), FPS)
    assert len(roster.ids) <= players.IDS
    assert (people.player >= 0).all()


# ---------------------------------------------------------------------------------- what the application asks


def test_the_marks_of_a_court_and_the_camera_they_give():
    said = analyse.marks({"kind": "indoor", "net": "women"})
    assert said["court"] == {"length": 18.0, "width": 9.0, "net_height": 2.24, "attack_line": 3.0}
    assert {"corner_a_left", "net_left", "attack_b_right"} <= {mark["name"] for mark in said["marks"]}
    model = camera()
    found = analyse.fit({"kind": "indoor", "net": "men"}, clicks(model), (W, H))
    assert found["fit"]["quality"] == "good" and found["fit"]["rms_px"] < 1
    place = found["fit"]["camera"]
    assert np.allclose(place["position"], [4.5, -12.0, 7.0], atol=0.3)
    assert np.allclose(place["target"][:2], [4.5, 9.0], atol=0.5)  # what the middle of the picture shows
    assert {line["name"] for line in found["outline"]} >= {"sideline_left", "end_line_a", "net_tape"}


def test_marks_that_give_no_camera_are_told_to_the_user():
    with pytest.raises(ValueError, match="at least four"):
        analyse.fit({"kind": "indoor", "net": "men"}, {"points": {"corner_a_left": [100, 900]}}, (W, H))
    same = {name: [500.0, 500.0] for name in ("corner_a_left", "corner_a_right", "corner_b_left", "corner_b_right")}
    with pytest.raises(ValueError):
        analyse.fit({"kind": "indoor", "net": "men"}, {"points": same}, (W, H))


def engine_folder(tmp_path):
    """A match folder as `build` leaves it: two players, one rally of three touches, 3 s at 30 pictures a second."""
    model = camera()
    court = calibration.court_of({"kind": "indoor", "net": "men"})
    held = calibration.Calibration(court, {0: model}, {0: {}})
    rows = 90
    ids = ["A1", "B1"]
    stand = {0: (4.5, 4.0), 1: (4.5, 13.0)}
    p_row, p_player, p_path, p_box, p_points = [], [], [], [], []
    for row in range(rows):
        for index, (x, y) in stand.items():
            feet, head = model.to_image(np.array([[x, y, 0.0], [x, y, 1.8]]))
            joints = np.zeros((17, 3))
            joints[:, :2] = np.linspace(head, feet, 17)
            joints[:, 2] = 0.9
            p_row.append(row)
            p_player.append(index)
            p_path.append((x, y))
            p_box.append((feet[0] - 20, head[1], feet[0] + 20, feet[1]))
            p_points.append(joints)
    flight = ball.between(np.array([4.5, 4.0, 2.0]), np.array([4.5, 13.0, 1.0]), 1.0, 2.0)
    ball_court = np.full((rows, 3), np.nan, np.float32)
    ball_court[30:61] = flight.at(np.arange(30, 61) / FPS)
    ball_px = np.full((rows, 2), np.nan, np.float32)
    ball_px[30:61] = model.to_image(ball_court[30:61].astype(float))
    np.savez_compressed(
        tmp_path / analyse.FRAMES,
        frame=np.arange(rows, dtype=np.int32),
        view=np.zeros(rows, np.int32),
        ball_px=ball_px,
        ball_ref=ball_px,
        ball_court=ball_court,
        p_row=np.array(p_row, np.int32),
        p_box=np.array(p_box, np.float32),
        p_player=np.array(p_player, np.int16),
        p_path=np.array(p_path, np.float32),
        p_jump=np.zeros(len(p_row), np.float32),
        p_points=np.array(p_points, np.float32),
    )
    moved = {
        "seen_s": 3.0,
        "distance_m": 12.0,
        "top_speed_kmh": 14.0,
        "sprints": 0,
        "jumps": 2,
        "jump_height_m": 0.4,
        "heatmap": None,
    }
    rally = {
        "type": "rally", "id": 1, "t": 1.0, "end_t": 2.5, "duration_s": 1.5, "set": 1, "view": 0, "serving": "A",
        "server": None, "winner": "A", "reason": "ace", "by": "A1", "score_after": None, "touches": 2,
        "crossings": 1, "landing": {"x": 4.5, "y": 13.0, "in": True, "side": "B"}, "confident": True,
        "reviewed": False, "source": "auto",
    }  # fmt: skip
    serve = {
        "type": "touch", "t": 1.0, "rally": 1, "player": "A1", "team": "A", "kind": "serve", "x": 4.5, "y": 4.0,
        "z": 2.0, "to": {"x": 4.5, "y": 13.0}, "speed_kmh": 62, "jump_height_m": None, "zone": None, "result": None,
    }  # fmt: skip
    reception = {
        **serve,
        "t": 2.0,
        "player": "B1",
        "team": "B",
        "kind": "reception",
        "y": 13.0,
        "z": 1.0,
        "to": None,
        "speed_kmh": None,
    }
    engine = {
        "version": analyse.VERSION,
        "court": {"kind": "indoor", **calibration.court_dict(court)},
        "source": {"fps": FPS, "analysed_fps": FPS, "duration_s": 3.0, "analysed_s": 3.0, "width": W, "height": H},
        "views": [
            {
                "id": 0,
                "seconds": 3.0,
                "marked": True,
                "camera": {"position": [4.5, -12.0, 7.0], "fov_deg": 60.0, "target": [4.5, 9.0, 0.0]},
            }
        ],
        "calibration": held.to_dict(),
        "ball": {"tracked": 0.34},
        "players": [{"id": name, "team": name[0], "role": None, "color": "#c83c28", **moved} for name in ids],
        "events": [rally, serve, reception],
    }
    (tmp_path / analyse.ENGINE).write_text(json.dumps(engine), encoding="utf-8")
    info = {
        "name": "Cup final", "level": "club", "court": {"kind": "indoor", "net": "men"}, "video": "C:/videos/final.mp4",
        "teams": {"A": {"name": "Home", "color": "#f2b705"}, "B": {"name": "Away", "color": "#1f6feb"}},
        "players": {"A1": {"name": "Léa", "number": 7}},
    }  # fmt: skip
    (tmp_path / "info.json").write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def test_the_results_follow_what_the_owner_says(tmp_path):
    folder = engine_folder(tmp_path)
    document = analyse.rescore(folder)
    assert (document["format"], document["version"], document["sport"]) == ("nitomatch.match", "0.10", "volleyball")
    assert document["match"]["name"] == "Cup final" and document["match"]["sources"][0]["name"] == "final.mp4"
    assert document["match"]["score"]["points"] == {"A": 1, "B": 0}
    assert [team["name"] for team in document["teams"]] == ["Home", "Away"]
    lea = document["players"][0]
    assert (lea["name"], lea["number"], lea["stats"]["jumps"], lea["stats"]["serve"]["aces"]) == ("Léa", 7, 2, 1)
    assert document["teams"][0]["stats"]["serve"]["aces"] == 1
    assert json.loads((folder / "match.json").read_text(encoding="utf-8")) == document
    # the owner says the other team won: the score, the statistics and the reason follow
    review = {"corrections": [{"t": 1.0, "set": {"winner": "B", "reason": "serve_error"}}]}
    (folder / "review.json").write_text(json.dumps(review), encoding="utf-8")
    document = analyse.rescore(folder)
    assert document["match"]["score"]["points"] == {"A": 0, "B": 1}
    assert document["teams"][0]["stats"]["serve"]["errors"] == 1
    assert document["players"][0]["stats"]["serve"]["aces"] == 0


def test_the_schema_declares_every_field_written(tmp_path):
    from pathlib import Path

    from nitomatch.sports.volleyball import score

    schema = json.loads(
        (Path(__file__).parents[3] / "schema" / "volleyball.match.schema.json").read_text(encoding="utf-8")
    )
    document = analyse.rescore(engine_folder(tmp_path))
    top, defs = schema["properties"], schema["$defs"]
    assert top["sport"] == {"const": "volleyball"} and set(schema["required"]) <= set(document) <= set(top)
    assert set(document["definitions"]) <= set(top["definitions"]["properties"])
    match = top["match"]["properties"]
    assert set(document["match"]) <= set(match)
    assert set(document["match"]["court"]) <= set(match["court"]["properties"])
    assert set(document["match"]["sources"][0]) <= set(match["sources"]["items"]["properties"])
    assert set(document["match"]["views"][0]) <= set(match["views"]["items"]["properties"])
    assert set(document["match"]["score"]) <= set(match["score"]["properties"])
    team, player = top["teams"]["items"]["properties"], top["players"]["items"]["properties"]
    assert set(document["teams"][0]) <= set(team)
    assert set(document["teams"][0]["stats"]) <= set(team["stats"]["properties"])
    assert set(document["players"][0]) <= set(player)
    assert set(document["players"][0]["stats"]) <= set(player["stats"]["properties"])
    for event in document["events"]:
        assert set(event) <= set(defs[event["type"]]["properties"])
    assert set(defs["rally"]["properties"]["reason"]["enum"]) == set(score.REASONS)
    assert set(defs["touch"]["properties"]["kind"]["enum"]) == set(score.KINDS)
    for told, declared in ((document["advice"], top["advice"]), (document["highlights"], top["highlights"])):
        assert all(set(one) <= set(declared["items"]["properties"]) for one in told)


def test_what_is_drawn_over_the_video(tmp_path):
    folder = engine_folder(tmp_path)
    analyse.rescore(folder)
    tracks = analyse.tracks(folder, 1.0, 2.0)
    assert tracks["fps"] == FPS and tracks["frames"][0] == 30 and len(tracks["t"]) == 31
    first = tracks["players"][0]
    assert [(p["id"], p["team"], p["court"]) for p in first] == [("A1", "A", [4.5, 4.0]), ("B1", "B", [4.5, 13.0])]
    assert len(first[0]["box"]) == 4 and tracks["ball"][0] is not None
    assert tracks["ball_court"][0] == pytest.approx([4.5, 4.0, 2.0], abs=0.01)
    assert analyse.tracks(folder, 2.5, 2.9)["ball"] == [None] * 13  # the ball is known in the rally only


def test_a_rally_in_3d(tmp_path):
    folder = engine_folder(tmp_path)
    analyse.rescore(folder)
    scene = analyse.scene(folder, 1)
    assert scene["court"]["net_height"] == 2.43 and scene["fps"] == FPS
    assert len(scene["t"]) == len(scene["ball"]) and scene["t"][0] == pytest.approx(
        1.0 - analyse.REPLAY_BEFORE_S, abs=0.04
    )
    assert [p["id"] for p in scene["players"]] == ["A1", "B1"] and scene["players"][0]["name"] == "Léa"
    joints = np.array(scene["players"][0]["joints"][0])
    assert joints.shape == (17, 3)
    # the posture stands where the player does, head up: one camera, yet metres
    assert joints[0] == pytest.approx([4.5, 4.0, 1.8], abs=0.1) and joints[-1] == pytest.approx(
        [4.5, 4.0, 0.0], abs=0.1
    )
    serve, reception = scene["touches"]
    assert (serve["kind"], serve["speed_kmh"], scene["t"][serve["i"]]) == ("serve", 62, pytest.approx(1.0, abs=0.02))
    assert reception["player"] == "B1"
    assert scene["score_before"] == {"A": 0, "B": 0} and scene["rally"]["score_after"] == {"A": 1, "B": 0}
    with pytest.raises(LookupError):
        analyse.scene(folder, 9)


# -------------------------------------------------------------------------------------------- the video made


DOCUMENT = {
    "events": [
        {"type": "rally", "id": 1, "t": 10.0, "end_t": 20.0},
        {"type": "rally", "id": 2, "t": 21.0, "end_t": 25.0},
        {"type": "rally", "id": 3, "t": 60.0, "end_t": 64.0, "ignored": True},
        {"type": "rally", "id": 4, "t": 80.0, "end_t": 95.0},
    ],
    "highlights": [
        {"id": "rally-1", "t": 8.0, "end_t": 22.5, "score": 0.9},
        {"id": "rally-4", "t": 78.0, "end_t": 97.5, "score": 0.5},
    ],
}


def test_the_pieces_of_video_each_scope_keeps():
    assert hud.spans(DOCUMENT, {"scope": "match"}, 30.0, 3000) == [(0, 3000, None)]
    kept = hud.spans(DOCUMENT, {"scope": "rallies"}, 30.0, 3000)
    # two rallies a second apart are one piece, the ignored one is left out, the video's end is not passed
    assert [(a, b) for a, b, _ in kept] == [(270, 796), (2370, 2896)]
    best = hud.spans(DOCUMENT, {"scope": "highlights", "highlights_max": 1}, 30.0, 3000)
    assert [(a, b, shown["id"]) for a, b, shown in best] == [(240, 676, "rally-1")]
    assert len(hud.spans(DOCUMENT, {"scope": "highlights"}, 30.0, 3000)) == 2
    assert hud.spans({"events": [], "highlights": []}, {"scope": "rallies"}, 30.0, 3000) == []


def test_the_plan_of_the_court_reads_like_the_picture():
    court = {"length": 18.0, "width": 9.0, "attack_line": 3.0}
    behind = hud.Plan(court, {"position": [4.5, -12.0, 7.0]}, W, H)  # filmed from behind end A
    near, far, right = behind.at([[4.5, 0.0], [4.5, 18.0], [9.0, 9.0]])
    assert near[1] > far[1] and right[0] > near[0]  # end A at the bottom, the right sideline on the right
    side = hud.Plan(court, {"position": [20.0, 9.0, 8.0]}, W, H)  # filmed from the side x = 9
    a, b, close = side.at([[4.5, 0.0], [4.5, 18.0], [9.0, 9.0]])
    assert a[0] < b[0] and close[1] > a[1]  # end A on the left, the camera's sideline at the bottom
    assert side.w > side.h and behind.h > behind.w


def filmed(tmp_path):
    """An analysed match and its video (grey, 3 s), with what the detector kept of the camera."""
    import cv2

    folder = engine_folder(tmp_path)
    analyse.rescore(folder)
    held = calibration.Calibration.from_dict(
        json.loads((folder / analyse.ENGINE).read_text(encoding="utf-8"))["calibration"]
    )
    assert held.has(0)
    source = tmp_path / "final.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (320, 180))
    for _ in range(90):
        writer.write(np.full((180, 320, 3), 90, np.uint8))
    writer.release()
    # what the detector kept of the camera: one view, never moved
    np.savez(
        folder / analyse.DETECTIONS,
        meta=json.dumps({"fps": FPS, "stride": 1, "width": 320, "height": 180}),
        frame=np.arange(90),
        m_key=np.zeros(90, int),
        m_warp=np.tile(np.eye(3), (90, 1, 1)),
        m_change=np.zeros(90),
        k_frame=np.array([0]),
        k_parent=np.array([-1]),
        k_warp=np.eye(3)[None],
    )
    return folder, source


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is needed to write a video")
def test_a_video_of_the_rallies_is_written(tmp_path):
    import cv2

    folder, source = filmed(tmp_path)
    said = []
    out = tmp_path / "rallies.mp4"
    hud.render(folder, source, {"scope": "rallies", "lang": "fr", "arrows": True}, out, said.append)
    assert out.stat().st_size > 1000 and any(line.strip().startswith("frame 0 (") for line in said)
    made = cv2.VideoCapture(str(out))
    assert int(made.get(cv2.CAP_PROP_FRAME_COUNT)) == 90  # the rally, a second before, a second and a half after
    made.release()


def test_the_hud_is_drawn_in_each_style_with_the_club(tmp_path, monkeypatch):
    import cv2
    from PIL import Image

    from nitobad import config

    folder, source = filmed(tmp_path)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    (tmp_path / "assets").mkdir()
    Image.new("RGBA", (40, 20), (255, 0, 0, 255)).save(tmp_path / "assets" / "abc123.png")

    def picture(options):
        return cv2.imdecode(np.frombuffer(hud.preview(folder, source, options, 1.0), np.uint8), cv2.IMREAD_COLOR)

    plain = picture({"lang": "fr"})
    looks = {theme: picture({"lang": "fr", "theme": theme, "accent": "#00ff00"}) for theme in hud.THEMES}
    assert all(look.shape == plain.shape for look in looks.values())
    assert not np.array_equal(looks["esport"], looks["broadcast"])
    assert not np.array_equal(looks["broadcast"], looks["minimal"])
    # the club's logo and name, in their corner: red where nothing was drawn before
    club = picture({"lang": "fr", "logo": "abc123", "club_name": "VB Club", "logo_pos": "TR", "plan_pos": "BR"})
    corner = (slice(0, 60), slice(200, 320))
    red = (club[corner][..., 2] > 200) & (club[corner][..., 1] < 60)
    assert red.sum() > 50 and not ((plain[corner][..., 2] > 200) & (plain[corner][..., 1] < 60)).any()
    # a logo that does not exist, colours that are not colours: the defaults, nothing breaks
    assert picture({"logo": "ffff", "accent": "red", "team_colors": ["#123456"]}).shape == plain.shape
    # a detail turned off draws less
    assert not np.array_equal(picture({"sets": False, "serving": False}), plain)


def test_the_hud_options_are_bounded():
    out = hud.layout({"theme": "neon", "accent": "#12345", "team_colors": "x", "logo_pos": "middle", "scale": 9})
    assert (out["theme"], out["accent"], out["team_colors"], out["logo_pos"], out["scale"]) == (
        "esport",
        hud.OPTIONS["accent"],
        ["", ""],
        "TR",
        1.6,
    )
    assert hud.layout({"team_colors": ["#AABBCC", "nope", "#000000"]})["team_colors"] == ["#AABBCC", ""]
