"""Joining pieces of tracks into players, and naming them: synthetic pieces only (no video, no GPU)."""

import numpy as np
import pytest

from nitomatch.sports.football.config import from_dict
from nitomatch.sports.football.identify import (
    Group,
    Joiner,
    Piece,
    anchored,
    appearance_cost,
    cluster,
    identify,
    load_looks,
    merge_cost,
    motion_cost,
    overlap,
    pools,
    prototype,
    save_looks,
    settle,
    slots,
)
from nitomatch.sports.football.naming import labeller, parse_anchor, read_names, read_tags, template

RNG = np.random.default_rng(0)


def looks(legs, height, noise=1.0):
    """An appearance: same shirt for everybody of a team, the legs (socks, shoes) and the height differ."""
    hist = np.full(128, 1 / 128)
    return {
        "head": np.array([40.0, 5, 10]) + RNG.normal(0, noise, 3),
        "torso": np.array([82.0, -3, 12]) + RNG.normal(0, noise, 3),
        "shorts": np.array([80.0, -2, 8]) + RNG.normal(0, noise, 3),
        "legs": np.asarray(legs, float) + RNG.normal(0, noise, 3),
        "hist": hist,
        "height": height + RNG.normal(0, 0.01),
        "n": 10,
        "n_height": 10,
    }


def piece(track, t0, t1, xy0, xy1, look, group="A"):
    return Piece(
        track,
        int(t0 * 25),
        int(t1 * 25),
        group,
        group,
        t0,
        t1,
        np.array(xy0, float),
        np.array(xy1, float),
        t1 - t0,
        look,
    )


def two_players():
    """Two teammates, each broken in 3 pieces, crossing each other: Sam (white socks, 1.75 m) runs left to right,
    Léo (black socks, 1.85 m) right to left."""
    sam, leo = ([85.0, 0, 5], 1.75), ([25.0, 0, 0], 1.85)
    return [
        piece(1, 0, 10, (2, 5), (12, 5), looks(*sam)),
        piece(2, 0, 9, (30, 10), (21, 10), looks(*leo)),
        piece(3, 11, 20, (13, 6), (20, 9), looks(*sam)),
        piece(4, 10, 19, (20, 9), (12, 6), looks(*leo)),
        piece(5, 21, 30, (20, 9), (30, 9), looks(*sam)),
        piece(6, 20, 30, (12, 6), (3, 6), looks(*leo)),
    ]


def config(**extra):
    return from_dict(
        {
            "cameras": [{"id": "cam1", "file": "a.mp4"}],
            "teams": [
                {"id": "A", "name": "Blancs", "colour": "white"},
                {"id": "B", "name": "Noirs", "colour": "black"},
            ],
            **extra,
        }
    )


def test_nobody_teleports_or_is_in_two_places():
    a = piece(1, 0, 10, (0, 0), (10, 0), {})
    assert motion_cost(a, piece(2, 11, 15, (12, 0), (14, 0), {})) is not None  # 2 m in 1 s: fine
    assert motion_cost(a, piece(3, 10.5, 15, (25, 0), (26, 0), {})) is None  # 15 m in 0.5 s: impossible
    assert (
        overlap(a, piece(4, 5, 15, (0, 0), (1, 0), {})) and motion_cost(a, piece(4, 5, 15, (0, 0), (1, 0), {})) is None
    )


def test_appearance_tells_teammates_apart():
    same = appearance_cost(looks([85, 0, 5], 1.75), looks([85, 0, 5], 1.75))
    other = appearance_cost(looks([85, 0, 5], 1.75), looks([25, 0, 0], 1.85))
    assert same < 0.5 and other > 1.5  # only the legs and the height differ here: the mean of the 6 clues
    assert appearance_cost({}, looks([85, 0, 5], 1.75)) == 1.0  # nothing to compare: neutral


def test_pieces_are_joined_into_the_right_players():
    found = cluster(two_players(), k=2)
    assert sorted(sorted(p.track_id for p in g.pieces) for g in found) == [[1, 3, 5], [2, 4, 6]]
    p = prototype(found[0].pieces)
    assert p["height"] == pytest.approx(1.75, abs=0.02) or p["height"] == pytest.approx(1.85, abs=0.02)


def test_more_room_than_players_still_joins_the_obvious():
    found = cluster(two_players(), k=5)  # the match file says 5, this camera saw 2
    assert len(found) == 2


def test_a_name_keeps_pieces_together_and_two_names_never_join():
    pieces = two_players()
    # the owner says track 4 is Sam (a correction against the looks) and names Léo on track 2
    found = cluster(pieces, k=2, named={"Sam": [pieces[0], pieces[3]], "Léo": [pieces[1]]})
    by_name = {g.name: sorted(p.track_id for p in g.pieces) for g in found}
    assert 4 in by_name["Sam"] and 1 in by_name["Sam"] and 4 not in by_name["Léo"] and 2 in by_name["Léo"]


def test_slots_follow_the_match_file():
    players = [{"name": f"P{i}", "team": "A"} for i in range(5)] + [{"name": f"Q{i}", "team": "B"} for i in range(4)]
    c = config(players=players)

    def some(group, team, n=1):  # n pieces of a colour group seen at the same time
        out = [piece(i, 0, 10, (0, 0), (1, 0), {}, group) for i in range(n)]
        for p in out:
            p.team = team
        return out

    seen = some("A", "A") + some("B", "B")
    assert slots(c, pools(seen, c)) == {"A": 5, "B": 4}
    # a goalkeeper colour of the match file: one slot; another colour of a team is the same pool as the team (a
    # shirt seen in the light and in the shade is not an extra player); a colour of no team: as many as seen at once
    keeper, yellow, blue = some("A-goalkeeper", "A"), some("B-yellow", "B"), some("other-blue", "other", 2)
    found = pools(seen + keeper + yellow + blue, config())
    assert sorted(found) == ["A", "A-goalkeeper", "B", "other-blue"] and len(found["B"]) == 2
    assert slots(config(), found) == {"A-goalkeeper": 1, "A": 4, "B": 5, "other-blue": 2}  # 5 when none listed
    # the composition is known: a colour of no team makes up no player
    assert slots(c, pools(seen + blue, c))["other-blue"] == 0
    sized = config(
        teams=[{"id": "A", "name": "Rouges", "size": 6}, {"id": "B", "name": "Bleus", "size": 7}],
        players=[{"name": "Léo", "team": "A"}],
    )
    assert slots(sized, pools(seen, sized)) == {"A": 6, "B": 7}


def team_of_two_colours():
    """Team A, 2 players, one shirt the camera splits in two colours (light and shade): Sam's pieces are 'A' then
    'A-red', Léo's 'A-red' then 'A'. One pool: still 2 players, not 2 per colour."""
    pieces = two_players()
    for p, group in zip(pieces, ["A", "A-red", "A-red", "A", "A", "A-red"]):
        p.group = group
    return pieces


def test_the_colours_of_a_team_make_one_pool_and_never_more_players_than_said():
    c = config(players=[{"name": "Sam", "team": "A"}, {"name": "Léo", "team": "A"}, {"name": "Noah", "team": "B"}])
    players, left = identify(team_of_two_colours(), c)
    assert len(players) == 2 and {p.team for p in players} == {"A"} and not left
    assert sorted(sorted(q.track_id for q in p.pieces) for p in players) == [[1, 3, 5], [2, 4, 6]]


def test_a_name_gives_its_team_whatever_the_colour():
    """Léo is of team B in the match file: his pieces seen in team A's colour still make a B player."""
    c = config(players=[{"name": "Sam", "team": "A"}, {"name": "Léo", "team": "B"}])
    pieces = team_of_two_colours()
    players, _ = identify(pieces, c, {"Léo": [(2, 5.0), (4, 15.0)], "Sam": [(1, None)]})
    leo = next(p for p in players if p.name == "Léo")
    assert leo.team == "B" and {2, 4} <= {q.track_id for q in leo.pieces}
    assert next(p for p in players if p.name == "Sam").team == "A"


def test_someone_said_not_to_be_a_player_is_left_out_and_a_team_tag_moves_a_piece():
    c = config(players=[{"name": "Sam", "team": "A"}, {"name": "Léo", "team": "A"}])
    pieces = two_players()
    players, left = identify(pieces, c, {}, {}, {"none": [(6, None)], "B": [(5, None)]})
    assert [p.track_id for p in left] == [6]
    b = [p for p in players if p.team == "B"]
    assert len(b) == 1 and [q.track_id for q in b[0].pieces] == [5]


def other_shirt(legs, height):
    """Someone in another shirt and other shorts (a teammate of the team that wears anything)."""
    found = looks(legs, height)
    found["torso"], found["shorts"] = np.array([45.0, 50, 30]), np.array([30.0, 0, 0])
    return found


def test_one_player_held_apart_by_a_stray_piece_is_joined_again():
    """The join stops when every pair left is seen at the same time somewhere: two groups of Sam, kept apart by one
    piece of someone else put in the second one, are joined and that piece left for later; Sam and a teammate seen
    at the same time all along, or looking otherwise, are not."""
    sam = ([85.0, 0, 5], 1.75)
    first = Group([piece(1, 0, 10, (2, 5), (12, 5), looks(*sam)), piece(2, 11, 20, (13, 5), (20, 8), looks(*sam))])
    stray = piece(9, 4, 6, (25, 15), (26, 15), looks(*sam))  # seen while Sam is elsewhere: another player
    second = Group(
        [
            piece(3, 21, 30, (20, 8), (28, 8), looks(*sam)),
            piece(4, 31, 40, (28, 8), (20, 6), looks(*sam)),
            piece(5, 41, 50, (20, 6), (12, 6), looks(*sam)),
            stray,
        ]
    )
    joined = settle([first, second], k=1)
    assert len(joined) == 1 and sorted(p.track_id for p in joined[0].pieces) == [1, 2, 3, 4, 5]
    assert len(settle([first, second], k=1, fixed={id(stray)})) == 2  # a named piece is never left
    leo = Group(
        [
            piece(6, 0, 10, (30, 10), (21, 10), other_shirt([25.0, 0, 0], 1.85)),
            piece(7, 22, 40, (21, 10), (25, 12), other_shirt([25.0, 0, 0], 1.85)),
        ]
    )
    assert len(settle([first, leo], k=1)) == 2


def test_a_piece_like_none_of_the_players_is_left_out():
    """After the join, a piece seen clearly goes to the player it looks like, not to the least unlike: Léo, in
    another shirt, is not made a part of Sam because Sam is the only player found (k = 1)."""
    sam, leo = ([85.0, 0, 5], 1.75), ([25.0, 0, 0], 1.85)
    pieces = [
        piece(1, 0, 10, (2, 5), (12, 5), looks(*sam)),
        piece(2, 11, 25, (13, 5), (20, 8), looks(*sam)),
        piece(3, 0, 10, (30, 10), (21, 10), other_shirt(*leo)),
        piece(4, 26, 34, (20, 8), (25, 8), other_shirt(*leo)),
    ]
    found = cluster(pieces, k=1)
    assert [sorted(p.track_id for p in g.pieces) for g in found] == [[1, 2]]


def test_the_quick_join_costs_what_merge_cost_says():
    """The join compares one group with all the others at once: the same costs as merge_cost, pair by pair."""
    pieces = two_players() + [
        piece(7, 31, 40, (3, 6), (8, 6), looks([25.0, 0, 0], 1.85)),
        piece(8, 31, 38, (29, 9), (25, 9), looks([85.0, 0, 5], 1.75)),
    ]
    groups = [Group([p]) for p in pieces[:4]] + [Group(pieces[4:6], "Léo"), Group(pieces[6:], None, {"Léo"})]
    joiner = Joiner(groups)
    for g in range(len(groups)):
        row = joiner.row(g)
        for h in range(len(groups)):
            want = merge_cost(groups[g], groups[h]) if g != h else None
            assert (row[h] == np.inf) == (want is None), (g, h)
            if want is not None:
                assert row[h] == pytest.approx(want)


def test_looks_read_once_are_kept(tmp_path):
    tracks = tmp_path / "tracks.csv"
    tracks.write_text("frame,time\n", encoding="utf-8")
    found = {
        (7, 10): {
            "head": np.array([40.0, 1, 2]),
            "torso": None,
            "shorts": np.array([20.0, 0, 0]),
            "legs": np.array([50.0, 3, 3]),
            "hist": np.full(128, 1 / 128),
        },
        (7, 22): {"head": None, "torso": None, "shorts": None, "legs": None, "hist": None},
    }
    save_looks(tmp_path / "looks.npz", found)
    back = load_looks(tmp_path / "looks.npz", tracks)
    assert set(back) == set(found) and back[(7, 22)]["hist"] is None and back[(7, 10)]["torso"] is None
    assert np.allclose(back[(7, 10)]["legs"], [50, 3, 3]) and back[(7, 10)]["hist"].sum() == pytest.approx(1, abs=1e-3)
    import os

    os.utime(tracks, (os.path.getmtime(tmp_path / "looks.npz") + 10,) * 2)  # new tracks: read again
    assert load_looks(tmp_path / "looks.npz", tracks) == {}


def test_identify_names_players_and_leaves_nothing_behind():
    pieces = two_players()
    names = {"Sam": [(1, None)], "Léo": [(2, 4.0)]}
    players, left = identify(pieces, config(), names)
    assert {p.name for p in players} == {"Sam", "Léo"} and not left
    assert anchored(pieces, {"Ghost": [(99, None)]})[1] == [("Ghost", 99, None)]


def test_names_file_reading(tmp_path):
    path = tmp_path / "names.yaml"
    path.write_text(
        'Léo: [304, 1083@84]\nA2: [5]\nB1: 7\nSam: 12\nother-blue1: [3]\n"@B": [9@3]\n"@none": [77@12.5, "!78"]\n',
        encoding="utf-8",
    )
    assert read_names(path, ["A", "B"]) == {"Léo": [(304, None), (1083, 84.0)], "Sam": [(12, None)]}
    assert read_tags(path) == {"B": [(9, 3.0)], "none": [(77, 12.5)]}  # someone of B; not a player
    assert parse_anchor("1083@84.5") == (1083, 84.5) and read_names(tmp_path / "none.yaml") == {}


def test_names_template_and_labels():
    players = [
        {"id": "A1", "team": "A", "seen_s": 120.0, "height_m": 1.8, "pieces": [[304, 0, 2000], [9, 2100, 2200]]},
        {"id": "B1", "team": "B", "seen_s": 90.0, "height_m": None, "pieces": [[9, 3000, 3500]]},
    ]
    text = template(players, "cam1", ["Léo", "Sam"])
    assert "A1: [304, 9@86]" in text and "B1: [9@130]" in text and "Léo, Sam" in text  # track 9 has 2 pieces
    label = labeller([{**players[0], "name": "Léo"}, players[1]])
    assert label(304, 10) == "Léo 304" and label(9, 3100) == "B1 9" and label(77, 1) == "? 77"


def test_a_track_is_cut_where_its_look_changes():
    """The tracker jumped from Sam to Léo: the looks before and after are two people."""
    from nitomatch.sports.football.identify import changes
    from test_lineup import LEO, SAM, outfit

    sam, leo = [outfit(**SAM) for _ in range(20)], [outfit(**LEO) for _ in range(20)]
    tall = [1.8] * 40
    assert changes(sam[:10] + leo[:10], tall[:20]) == [10]
    assert changes(sam, tall[:20]) == []
    assert changes(sam[:10] + leo[:10] + sam[10:], tall[:30]) == [10, 20]
    assert changes(sam[:10] + leo[:1], tall[:11]) == []  # one odd look: not enough to say it is someone else
    assert changes(sam + leo + sam + leo + sam, tall * 3)[:2] == [20, 40]  # a long piece: searched coarsely first


def test_the_jump_is_where_the_box_crosses_another_one():
    from nitomatch.sports.football.identify import jump_frames

    rows = np.array([(f, f / 25, 100 + 2 * f, 100, 140 + 2 * f, 200) for f in range(0, 121)], float)
    alone = {f: [list(rows[f, 2:6])] for f in range(121)}
    assert jump_frames(rows, alone, 30, 60) == [46]  # nobody around: halfway
    crossing = {f: boxes + ([[190, 101, 230, 201]] if 40 <= f <= 50 else []) for f, boxes in alone.items()}
    assert jump_frames(rows, crossing, 30, 60) == [45]  # where the two boxes overlap most
    crowd = {
        f: boxes + ([[100 + 2 * f + 10, 100, 140 + 2 * f + 10, 200]] if 22 <= f <= 100 else [])
        for f, boxes in alone.items()
    }
    assert jump_frames(rows, crowd, 20, 110) == [22, 101]  # among others for 3 s: a piece of its own


def test_a_name_goes_to_the_piece_seen_at_that_moment():
    """A track cut where it jumps: the moment named is in the short piece, the long one next to it is someone
    else (it used to get the name: the longest piece within a second)."""
    short = piece(7, 0, 10, (0, 0), (5, 0), looks([85, 0, 5], 1.75))
    long = piece(7, 10.4, 60, (5, 0), (20, 5), looks([25, 0, 0], 1.85))
    found, missing = anchored([short, long], {"Sam": [(7, 9.9)], "Léo": [(7, 30.0)], "Tom": [(7, 75.0)]})
    assert found["Sam"] == [short] and found["Léo"] == [long] and missing == [("Tom", 7, 75.0)]
    assert anchored([short, long], {"Sam": [(7, 10.2)]})[0]["Sam"] == [short]  # between the two: the nearest
    assert anchored([short, long], {"Sam": [(7, None)]})[0]["Sam"] == [long]  # no moment: the longest


def test_arms_and_feet_are_read_on_the_player_cut_out_of_what_is_behind():
    import cv2

    from nitomatch.sports.football.identify import look

    image = np.full((240, 200, 3), (40, 130, 40), np.uint8)  # grass (BGR)
    image[:60] = (235, 235, 235)  # white boards behind the head and shoulders
    box = (70, 20, 130, 220)
    somebody = np.zeros(image.shape[:2], bool)
    image[20:48, 88:112] = (150, 170, 210)  # head
    somebody[20:48, 88:112] = True
    image[50:125, 85:115] = (60, 240, 200)  # a yellow bib
    somebody[50:125, 85:115] = True
    image[55:120, 72:84] = (20, 20, 20)  # black sleeves
    somebody[55:120, 72:84] = True
    image[55:120, 116:128] = (20, 20, 20)
    somebody[55:120, 116:128] = True
    image[125:160, 85:115] = (30, 30, 30)  # shorts
    somebody[125:160, 85:115] = True
    image[160:205, 88:112] = (150, 170, 210)  # legs
    somebody[160:205, 88:112] = True
    image[205:220, 84:116] = (40, 40, 220)  # red shoes
    somebody[205:220, 84:116] = True
    found = look(image, box, somebody)
    lab = cv2.cvtColor(np.array([[(20, 20, 20), (40, 40, 220)]], np.float32) / 255, cv2.COLOR_BGR2Lab)[0]
    assert np.allclose(found["arms"], lab[0], atol=2) and np.allclose(found["feet"], lab[1], atol=2)
    assert found["hist"] is not None and abs(found["hist"].sum() - 1) < 1e-6
    plain = look(image, box)
    assert plain["arms"] is None and plain["feet"] is None and plain["shorts"] is not None
    # the white boards on both sides of the head do not count in his colours, his own white would
    assert found["hist"].reshape(8, 4, 4)[:, 0, 3].sum() < 0.05 < plain["hist"].reshape(8, 4, 4)[:, 0, 3].sum()
