"""The composition of a match and what the owner says to guide the analysis: the number of players of each team,
the colours a camera sees, who a box is on the video. Synthetic project only (no video of a match, no GPU)."""

import json

import numpy as np
import pytest

from nitomatch.sports.football.config import ConfigError, from_dict, load
from nitomatch.sports.football.naming import load_names_file, read_names, read_tags
from test_app import get, project, send, server  # noqa: F401  (the fixture)


def sheet(**extra):
    data = {
        "cameras": [{"id": "cam1", "file": "a.mp4"}],
        "teams": [{"id": "A", "name": "Rouges"}, {"id": "B", "name": "Bleus", "colour": "fluo yellow"}],
    }
    data.update(extra)
    return data


def test_a_team_size_and_the_colours_a_camera_sees():
    config = from_dict(
        sheet(
            teams=[{"id": "A", "name": "Rouges", "size": 6}, {"id": "B", "name": "Bleus"}],
            players=[{"name": "Léo", "team": "B"}, {"name": "Sam", "team": "B"}],
        )
    )
    assert config.team_size("A") == 6 and config.team_size("B") == 2 and config.team_of("Léo") == "B"
    assert config.team_of("Nobody") is None
    assert from_dict(sheet()).team_size("A") is None  # nothing said: 5 per team in identify
    cameras = [{"id": "cam1", "file": "a.mp4", "colours": {"A": ["#A03A30"], "other": "#202a40"}}]
    assert from_dict(sheet(cameras=cameras)).cameras[0].colours == {"A": ["#a03a30"], "other": ["#202a40"]}
    for wrong, message in [({"C": ["#a03a30"]}, "not a team"), ({"A": ["red"]}, "not a colour")]:
        with pytest.raises(ConfigError, match=message):
            from_dict(sheet(cameras=[{"id": "cam1", "file": "a.mp4", "colours": wrong}]))
    for size in (0, 40):
        with pytest.raises(ConfigError, match="size"):
            from_dict(sheet(teams=[{"id": "A", "name": "Rouges", "size": size}, {"id": "B", "name": "Bleus"}]))


def test_the_composition_is_written_from_the_interface(server):  # noqa: F811
    base, root = server
    fiche = root / "matches" / "m1" / "match.yaml"
    run = root / "runs" / "m1"
    (run / "cam1" / "names.yaml").write_text('Leo: ["7@0.5"]\n', encoding="utf-8")
    body = {
        "teams": [
            {"id": "A", "name": "Rouges", "colour": "red", "goalkeeper": "rotating", "size": 6},
            {"id": "B", "name": "Bleus", "colour": "", "goalkeeper": "fixed", "size": None},
        ],
        "players": [
            {"name": "Léo", "was": "Leo", "team": "A", "number": 7},
            {"name": "Sam", "team": "B", "goalkeeper": True},
            {"name": " "},
        ],
    }
    status, info = send(f"{base}/api/matches/m1/composition", "POST", json.dumps(body).encode())
    assert status == 200, info
    config = load(fiche)
    assert [(t.name, t.colour, t.size) for t in config.teams] == [("Rouges", "red", 6), ("Bleus", None, None)]
    assert [(p.name, p.team, p.number, p.goalkeeper) for p in config.players] == [
        ("Léo", "A", 7, False),
        ("Sam", "B", None, True),
    ]
    assert info["teams"][0]["players"] == 6 and info["teams"][1]["players"] == 1
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["7@0.5"]}  # the rename follows
    assert (run / "composition.json").exists()
    stages = {s["key"]: s["state"] for s in send_get(f"{base}/api/matches/m1/stages")}
    assert stages["identify:cam1"] in ("todo", "stale")
    # a mistake is refused, nothing written
    bad = {"teams": body["teams"], "players": [{"name": "Léo", "team": "A"}, {"name": "Léo", "team": "B"}]}
    assert send(f"{base}/api/matches/m1/composition", "POST", json.dumps(bad).encode())[0] == 400
    assert len(load(fiche).players) == 2


def send_get(url):
    return json.loads(get(url)[2])


def two_pieces(run):
    """Track 7 cut by teams in two pieces (frames 0-14, 15-29), and a players.json saying it is A1."""
    (run / "cam1" / "teams.csv").write_text(
        "track_id,first_frame,last_frame,team,role,group,confidence,colour,L,a,b,samples\n"
        "7,0,14,A,player,A,1.0,#ffffff,90,0,0,3\n7,15,29,B,player,B,1.0,#202020,20,0,0,3\n",
        encoding="utf-8",
    )


def test_naming_a_box_on_the_video(server):  # noqa: F811
    """The boxes of a moment and who they are; a tap says who a box is: one line of names.yaml, which replaces
    what was said of the same piece, and is kept for the next calculation."""
    base, root = server
    run = root / "runs" / "m1"
    two_pieces(run)
    found = send_get(f"{base}/api/matches/m1/people/cam1?from=0&to=0.5")
    assert found["size"] == [320, 180] and found["players"][0]["id"] == "A1"
    t, track, *box, who, piece, _ = found["rows"][0]
    assert (t, track, box, who, piece) == (0.0, 7, [100.0, 60.0, 120.0, 120.0], 0, 0)
    assert len(found["rows"]) == 14  # 0 to 0.52 s (a frame of margin), one frame every 0.04 s

    def tag(at, who):
        body = json.dumps({"camera": "cam1", "track": 7, "at": at, "who": who}).encode()
        return send(f"{base}/api/matches/m1/tag", "POST", body)

    status, said = tag(0.2, "Léo")
    assert status == 200 and said["tags"] == [{"who": "Léo", "track": 7, "at": 0.2, "refused": False, "piece": 0}]
    tag(0.3, "@B")  # the same piece: it replaces Léo
    tag(0.9, "@none")  # the other piece of the track: not a player
    names = run / "cam1" / "names.yaml"
    assert read_names(names) == {} and read_tags(names) == {"B": [(7, 0.3)], "none": [(7, 0.9)]}
    assert tag(0.3, "@C")[0] == 400  # not a team
    tag(0.3, "")  # forgotten
    assert read_tags(names) == {"none": [(7, 0.9)]}
    rows = send_get(f"{base}/api/matches/m1/people/cam1?from=0.8&to=1")["rows"]
    assert {r[7] for r in rows} == {15}  # the second piece


def test_each_picture_of_a_player_found_can_be_named(server):  # noqa: F811
    """A player found can be several people: each of their pictures says which piece of track it comes from and
    what the owner said of it; naming one picture names that piece only."""
    from nitomatch.sports.football.app import App

    _, root = server
    run = root / "runs" / "m1"
    two_pieces(run)
    app = App(root)
    views = app.players("m1")[0]["views"]
    assert {v["piece"] for v in views} == {0, 15} and all(v["said"] is None for v in views)
    first = next(v for v in views if v["piece"] == 0)
    assert first["picture"].startswith("/api/football/matches/m1/crop?camera=cam1&track=7&frame=")
    app.tag("m1", "cam1", 7, first["time"], "Léo")
    said = {v["piece"]: v["said"] for v in app.players("m1")[0]["views"]}
    assert said == {0: "Léo", 15: None}
    # the picture: the player bright, the room around them (where someone else may stand) dimmed
    import cv2

    picture = cv2.imdecode(np.frombuffer(app.crop("m1", "cam1", 7, 5), np.uint8), cv2.IMREAD_COLOR)
    middle, corner = picture[picture.shape[0] // 2, picture.shape[1] // 2], picture[2, 2]
    assert int(middle[1]) > 120 and int(corner[1]) < 80


def test_a_picture_asked_again_is_not_cut_again(server, monkeypatch):  # noqa: F811
    """The naming page shows the same pictures again (opened again, the list that corrects a card): the video is
    read once per picture, until the tracks are made again."""
    import os

    import cv2

    from nitomatch.sports.football.app import App

    _, root = server
    run = root / "runs" / "m1"
    two_pieces(run)
    app = App(root)
    first = app.crop("m1", "cam1", 7, 5)
    opened, real = [], cv2.VideoCapture
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: opened.append(a) or real(*a, **k))
    assert app.crop("m1", "cam1", 7, 5) == first and not opened
    assert app.crop("m1", "cam1", 7, 5, height=120) != first and len(opened) == 1  # another size: another picture
    tracks = run / "cam1" / "tracks.csv"
    os.utime(tracks, (tracks.stat().st_atime, tracks.stat().st_mtime + 5))  # made again: the boxes may have moved
    assert app.crop("m1", "cam1", 7, 5) == first and len(opened) == 2


def test_saying_which_team_a_colour_is(server):  # noqa: F811
    from nitomatch.sports.football.app import App

    _, root = server
    run = root / "runs" / "m1"
    two_pieces(run)
    app = App(root)
    groups = app.colour_groups("m1")[0]
    assert [g["group"] for g in groups["groups"]] == ["A", "B"] and groups["groups"][0]["hex"].startswith("#")
    assert groups["groups"][0]["pictures"][0].startswith("/api/football/matches/m1/crop?camera=cam1&track=7")
    app.save_colours("m1", "cam1", {"A": "B", "B": "other"})
    config = load(root / "matches" / "m1" / "match.yaml")
    assert set(config.cameras[0].colours) == {"B", "other"}
    with pytest.raises(ValueError):
        app.save_colours("m1", "cam1", {"Z": "A"})
    # recomputing after that: the teams again (with the colours given), the identities, the rest
    assert [s.kind for s in app.recompute("m1")] == ["teams", "identify", "fuse", "events", "stats"]


def test_a_named_goalkeeper_keeps_his_team():
    """The goal rule moves a man in goal to the team defending it; not when the owner named him after a player of
    the other team: he knows better (a bib player who went in goal for the other side for a while...)."""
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
        "B4": stay(29, 8, 0.4),
    }
    fused = [Fused(pid, pid[0], "player", {"cam1": "Robin" if pid == "B4" else None}) for pid in where]
    ball = np.full((T, 2), np.nan)
    ball[::7] = (15.0, 8.0)
    assert goalkeepers_by_goal(fused, where, ball, 30.0, 16.0, {"Robin": "B"}.get) == []
    assert next(f for f in fused if f.id == "B4").team == "B"
    assert goalkeepers_by_goal(fused, where, ball, 30.0, 16.0) == [("B4", "B", "A")]  # unnamed: moved
