"""The players found, kept as the owner named them (cards.py): a first name holds the whole card, and a place freed
is not filled again. Synthetic pieces and a tiny data folder (no video, no GPU)."""

import json
from pathlib import Path

import pytest

from nitomatch.sports.football import cards
from nitomatch.sports.football.config import from_dict
from nitomatch.sports.football.identify import identify, identify_match, squad, within
from nitomatch.sports.football.naming import load_names_file
from nitomatch.sports.football.review import (
    apply_names,
    mark_computed,
    names_fingerprint,
    pending,
    picks,
    piece_views,
    together,
)
from test_app import get, send, server  # noqa: F401  (the fixture)
from test_identify import config, piece, two_players


def sized(a: int, b: int = 2, **extra):
    return config(
        teams=[
            {"id": "A", "name": "Blancs", "colour": "white", "size": a},
            {"id": "B", "name": "Noirs", "colour": "black", "size": b},
        ],
        **extra,
    )


def document(cards_=(), blank=None, squad_=None) -> dict:
    """cards.json as `cards.save` writes it: (name, team, [(track, first frame, last frame)]) of camera cam1."""
    return {
        "cards": [{"name": n, "team": t, "pieces": {"cam1": [list(p) for p in ps]}} for n, t, ps in cards_],
        "blank": blank or {},
        "squad": squad_ or {"A": 3, "B": 2},
    }


def whole(*tracks):
    """The pieces of two_players() of these tracks, as cards.json lists them."""
    found = {p.track_id: p for p in two_players()}
    return [(t, found[t].first_frame, found[t].last_frame) for t in tracks]


def by_name(players):
    return {p.name or p.id: sorted(q.track_id for q in p.pieces) for p in players if p.pieces}


# ---- what the cards say of the pieces ------------------------------------------------------------------------------
def test_a_card_holds_all_its_pieces_whatever_they_look_like():
    """Track 4 looks like Léo and track 3 like Sam; the owner validated them the other way round: they stay so."""
    pieces = two_players()
    held = cards.held(pieces, document([("Sam", "A", whole(1, 4, 5)), ("Léo", "A", whole(2, 3, 6))]), "cam1")
    assert sorted(p.track_id for p in held.names["Sam"]) == [1, 4, 5]
    players, left = identify_match(pieces, sized(2), held=held)
    assert by_name(players) == {"Sam": [1, 4, 5], "Léo": [2, 3, 6]} and not left
    # with only one piece named each (what names.yaml alone says), the looks deal the rest
    without, _ = identify_match(two_players(), sized(2), {"Sam": [(1, None)], "Léo": [(2, None)]})
    assert by_name(without) == {"Sam": [1, 3, 5], "Léo": [2, 4, 6]}


def test_a_piece_cut_otherwise_is_still_the_cards():
    """`teams` cut track 1 otherwise since the card was made: the piece most of whose frames the card holds is its."""
    pieces = [
        piece(1, 0, 6, (2, 5), (8, 5), {}),
        piece(1, 6.04, 10, (8, 5), (12, 5), {}),
        piece(9, 12, 20, (0, 0), (1, 1), {}),
    ]
    found = document([("Sam", "A", [(1, 0, 140)])])  # the card had frames 0-140 of track 1 (0 to 5.6 s)
    held = cards.held(pieces, found, "cam1")
    assert [(p.track_id, p.first_frame) for p in held.names["Sam"]] == [(1, 0)]  # 141 of 151 frames; the rest: none


def test_what_the_owner_points_at_comes_before_the_card():
    pieces = two_players()
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 6))]), "cam1")
    # named otherwise in names.yaml: track 3 is Léo, and track 5 is refused for Sam
    players, _ = identify_match(pieces, sized(2), {"Léo": [(3, None)]}, {"Sam": [(5, None)]}, held=held)
    found = by_name(players)
    assert 3 in found["Léo"] and 3 not in found["Sam"] and 5 not in found["Sam"] and 1 in found["Sam"]
    # said not to be a player in names.yaml: no card brings it back
    pieces = two_players()
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    players, left = identify_match(pieces, sized(2), tags={"none": [(3, None)]}, held=held)
    assert 3 in [p.track_id for p in left] and 3 not in by_name(players)["Sam"]


def test_a_card_that_is_not_a_player_is_left_out_and_one_too_many_is_dealt_again():
    pieces = two_players()
    found = document([("Sam", "A", whole(1, 3)), ("Léo", "A", whole(2, 4, 6)), ("@none", None, whole(5))])
    held = cards.held(pieces, found, "cam1")
    assert [p.track_id for p in held.none] == [5] and "@none" not in held.names
    players, left = identify_match(pieces, sized(3), held=held)
    assert [p.track_id for p in left] == [5] and by_name(players) == {"Sam": [1, 3], "Léo": [2, 4, 6]}
    # "@spare": nothing is said of its pieces, they go to the players they fit
    pieces = two_players()
    found = document([("Sam", "A", whole(1, 3)), ("Léo", "A", whole(2, 4, 6)), ("@spare", None, whole(5))])
    held = cards.held(pieces, found, "cam1")
    assert not held.none and set(held.names) == {"Sam", "Léo"}
    players, left = identify_match(pieces, sized(3), held=held)
    assert not left and by_name(players) == {"Sam": [1, 3, 5], "Léo": [2, 4, 6]}


def test_a_named_player_stays_in_the_team_of_his_card():
    """The camera sees two of Léo's pieces in the other team's colour (one of them the piece names.yaml points at):
    Léo is still one player, of the team his card was in."""
    pieces = two_players()
    for p in pieces:
        if p.track_id in (2, 4):
            p.team = p.group = "B"
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    players, _ = identify_match(pieces, sized(2, 2), {"Léo": [(2, None)], "Sam": [(1, None)]}, held=held)
    named = {p.name: p for p in players if p.name}
    assert named["Léo"].team == "A" and sorted(q.track_id for q in named["Léo"].pieces) == [2, 4, 6]
    assert [p for p in players if p.team == "B" and p.pieces] == []
    # a name of the match file still gives its team first
    listed = sized(2, 2, players=[{"name": "Léo", "team": "B"}])
    pieces = two_players()
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    players, _ = identify_match(pieces, listed, held=held)
    assert next(p for p in players if p.name == "Léo").team == "B"


# ---- how many players a team gets ----------------------------------------------------------------------------------
def test_a_place_freed_is_not_filled_again():
    """Three players announced, two real ones: the owner gave the third card the first name of one of the two (or
    said it was one too many). The team has two players from then on, not a third one made of what is left."""
    c = sized(3)
    pieces = two_players()
    before, _ = identify_match(pieces, c)
    assert len([p for p in before if p.team == "A"]) == 3  # as many as announced, one of them empty here
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    after, left = identify_match(pieces, c, held=held)
    assert [p.name for p in after if p.team == "A"] == ["Sam", "Léo"] or [p.name for p in after if p.team == "A"] == [
        "Léo",
        "Sam",
    ]
    assert not left
    # a card left without a name keeps its place: the owner may name it later
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))], {"A": 1}), "cam1")
    assert len([p for p in identify_match(pieces, c, held=held)[0] if p.team == "A"]) == 3
    # a player added to the composition since: one more place
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    assert len([p for p in identify_match(pieces, sized(4), held=held)[0] if p.team == "A"]) == 3


def test_the_count_of_a_pool_follows_the_cards():
    c = sized(6)
    pieces = two_players()
    named = {"Sam": [pieces[0]], "Léo": [pieces[1]]}
    held = cards.Held(blank={"A": 1}, squad={"A": 6, "B": 2})
    assert within({"A": 6}, {"A": pieces}, named, {"Sam", "Léo"}, held, c) == {"A": 3}
    held = cards.Held(blank={}, squad={"A": 6, "B": 2})
    assert within({"A": 6}, {"A": pieces}, named, {"Sam", "Léo"}, held, c) == {"A": 2}
    assert within({"A": 1}, {"A": pieces}, named, {"Sam", "Léo"}, held, c) == {"A": 2}  # never fewer than named
    # a team the cards know nothing of: as the match file says
    assert within({"A": 6}, {"A": pieces}, named, {"Sam", "Léo"}, cards.Held(squad={"B": 2}), c) == {"A": 6}
    assert squad(c, "A") == 6


def test_the_owners_names_are_kept_before_a_number_read():
    """More names than places: the ones the owner gave stay, not the one a shirt number gave."""
    pieces = two_players() + [piece(7, 31, 60, (5, 5), (6, 6), {})]
    pieces[-1].number = 9
    held = cards.held(pieces, document([("Sam", "A", whole(1, 3, 5)), ("Léo", "A", whole(2, 4, 6))]), "cam1")
    players, _ = identify(pieces, sized(2), held=held)
    assert sorted(p.name for p in players if p.team == "A") == ["Léo", "Sam"]


# ---- the file: written when names are saved, read by the page ------------------------------------------------------
def project(root: Path, players=None) -> tuple[Path, object]:
    """runs/m1 with one camera and three players found (two of team A, one of team B), all synthetic."""
    run = root / "runs" / "m1"
    (run / "cam1").mkdir(parents=True)
    rows = ["frame,time,track_id,kind,conf,x1,y1,x2,y2"]
    for track, first, last in [(1, 0, 99), (2, 0, 99), (3, 100, 199), (4, 0, 199), (5, 100, 199)]:
        rows += [
            f"{f},{f / 25:.2f},{track},person,0.9,{10 * track},60,{10 * track + 20},120" for f in range(first, last + 1)
        ]
    (run / "cam1" / "tracks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    players = players or [
        {"id": "A1", "name": None, "team": "A", "role": "player", "pieces": {"cam1": [[1, 0, 99], [3, 100, 199]]}},
        {"id": "A2", "name": None, "team": "A", "role": "player", "pieces": {"cam1": [[2, 0, 99], [5, 100, 199]]}},
        {"id": "B1", "name": None, "team": "B", "role": "player", "pieces": {"cam1": [[4, 0, 199]]}},
    ]
    (run / "players.json").write_text(json.dumps({"cameras": ["cam1"], "players": players}), encoding="utf-8")
    found = from_dict(
        {
            "cameras": [{"id": "cam1", "file": "a.avi"}],
            "teams": [{"id": "A", "name": "Blancs", "size": 2}, {"id": "B", "name": "Autres", "size": 2}],
        }
    )
    return run, found


def players_of(run: Path) -> list[dict]:
    return json.loads((run / "players.json").read_text(encoding="utf-8"))["players"]


def test_a_name_saved_keeps_the_whole_player_found(tmp_path):
    run, c = project(tmp_path)
    apply_names(run, c, {"A1": "Léo"})
    found = cards.read(run)
    assert found["cards"] == [{"name": "Léo", "team": "A", "pieces": {"cam1": [[1, 0, 99], [3, 100, 199]]}}]
    assert found["blank"] == {"A": 1, "B": 1} and found["squad"] == {"A": 2, "B": 2} and found["said"] == 1
    # the page shows the name before anything is computed
    assert cards.names_of(players_of(run), found) == {"A1": "Léo"}
    # names.yaml still gets the player's longest pieces (the examples of the team's colours)
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["1", "3"]}
    # one by one: the second name does not lose the first
    apply_names(run, c, {"B1": "Noah"})
    assert cards.names_of(players_of(run), cards.read(run)) == {"A1": "Léo", "B1": "Noah"}
    assert cards.read(run)["blank"] == {"A": 1}


def test_two_players_found_given_one_name_are_one_card(tmp_path):
    run, c = project(tmp_path)
    apply_names(run, c, {"A1": "Léo"})
    apply_names(run, c, {"A2": "Léo"})
    found = cards.read(run)
    assert [(k["name"], k["pieces"]["cam1"]) for k in found["cards"]] == [
        ("Léo", [[1, 0, 99], [3, 100, 199], [2, 0, 99], [5, 100, 199]])
    ]
    assert found["blank"] == {"B": 1}
    assert found["cards"][0]["team"] == "A"
    # ...and with a player found of the other team (a few pieces seen in the wrong colour): the team of the one
    # seen most
    apply_names(run, c, {"B1": "Léo"})
    assert [k["team"] for k in cards.read(run)["cards"]] == ["A"]
    apply_names(run, c, {"B1": ""})
    # renamed after all: each player found keeps its own lines of names.yaml
    apply_names(run, c, {"A2": "Sam"})
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["1", "3"], "Sam": ["2", "5"]}
    assert cards.names_of(players_of(run), cards.read(run)) == {"A1": "Léo", "A2": "Sam"}
    # a first name corrected: nobody else has the old one, everything said under it follows
    apply_names(run, c, {"A2": "Samuel"})
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["1", "3"], "Samuel": ["2", "5"]}


def test_a_card_set_aside_and_taken_back(tmp_path):
    run, c = project(tmp_path)
    apply_names(run, c, {"A1": "Léo", "A2": "@spare", "B1": "@none"})
    found = cards.read(run)
    assert cards.names_of(players_of(run), found) == {"A1": "Léo", "A2": "@spare", "B1": "@none"}
    assert found["blank"] == {}  # neither is a player still to name
    names = load_names_file(run / "cam1" / "names.yaml")
    assert names == {"Léo": ["1", "3"], "@none": ["4"]}  # "@spare" says nothing of the pieces
    # taken back before anything is computed
    apply_names(run, c, {"A2": "", "B1": "Noah"})
    found = cards.read(run)
    assert cards.names_of(players_of(run), found) == {"A1": "Léo", "B1": "Noah"} and found["blank"] == {"A": 1}
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": ["1", "3"], "Noah": ["4"]}
    assert not [k for k in found["cards"] if k["name"].startswith("@")]


def test_the_cards_follow_a_calculation_and_forget_other_tracks(tmp_path):
    run, c = project(tmp_path)
    (run / "match.json").write_text("{}", encoding="utf-8")
    mark_computed(run, names_fingerprint(run))
    assert not pending(run)
    apply_names(run, c, {"A1": "Léo", "B1": "@none"})
    assert pending(run)
    said = names_fingerprint(run)
    # computed: Léo holds another piece now, the card that was not a player is gone from the players found
    after = [
        {"id": "A1", "name": "Léo", "team": "A", "pieces": {"cam1": [[1, 0, 99], [3, 100, 199], [5, 100, 150]]}},
        {"id": "A2", "name": None, "team": "A", "pieces": {"cam1": [[2, 0, 99]]}},
    ]
    (run / "players.json").write_text(json.dumps({"cameras": ["cam1"], "players": after}), encoding="utf-8")
    cards.refresh(run, c)
    mark_computed(run, said)
    found = cards.read(run)
    assert not pending(run) and found["blank"] == {"A": 1}
    assert {k["name"]: k["pieces"]["cam1"] for k in found["cards"]} == {
        "@none": [[4, 0, 199]],  # kept: its pieces are still nobody's at the next calculation
        "Léo": [[1, 0, 99], [3, 100, 199], [5, 100, 150]],
    }
    # a name taken away changes nothing in names.yaml here, and still asks for a calculation
    (run / "cam1" / "names.yaml").unlink()
    mark_computed(run, names_fingerprint(run))
    apply_names(run, c, {"A2": "@spare"})
    assert pending(run)
    # the video detected again: other tracks, the cards say nothing of them
    with (run / "cam1" / "tracks.csv").open("a", encoding="utf-8") as file:
        file.write("200,8.00,9,person,0.9,10,60,30,120\n")
    assert cards.read(run) is None and cards.held([], cards.read(run), "cam1") is None
    cards.refresh(run, c)  # nothing to refresh: the old file is left, unread
    apply_names(run, c, {"A2": "Sam"})  # naming again starts from the players found now
    assert cards.names_of(after, cards.read(run)) == {"A1": "Léo", "A2": "Sam"}


def test_two_players_seen_at_once_are_two_people(tmp_path):
    run, _ = project(tmp_path)
    from nitomatch.sports.football.review import boxes

    rows = {"cam1": boxes(run, "cam1")}
    found = together(players_of(run), rows)
    # A1 and A2 are seen together all along (8 s), each of them with B1 too
    assert found["A1"]["A2"] == pytest.approx(8.0, abs=0.1) and found["A2"]["B1"] == pytest.approx(8.0, abs=0.1)
    apart = [
        {"id": "A1", "pieces": {"cam1": [[1, 0, 99]]}},
        {"id": "A2", "pieces": {"cam1": [[3, 100, 199]]}},
        {"id": "A3", "pieces": {"cam1": [[5, 180, 199], [2, 90, 99]]}},  # 0.4 s and 0.8 s with the others: not enough
    ]
    assert together(apart, rows) == {}
    # one view per piece, the longest first chosen, in time order
    views = piece_views(players_of(run)[0], rows, limit=5)
    assert [(v["track"], v["seconds"]) for v in views] == [(1, 4.0), (3, 4.0)]
    assert len(piece_views(players_of(run)[0], rows, limit=1)) == 1


def test_the_pictures_of_a_card_come_from_where_the_player_spends_his_time():
    """A player found made of one long piece and of short ones: the card shows the long piece (several views of
    it, at different times), not a short piece that happens to have a tall box (often someone else)."""
    import numpy as np

    def track(first, last, height):  # frame, time, x1, y1, x2, y2
        return np.array([[f, f / 25, 100, 100, 140, 100 + height] for f in range(first, last + 1)], dtype=float)

    rows = {"cam1": {1: track(0, 999, 80), 2: track(1000, 1019, 300)}, "cam2": {7: track(0, 399, 120)}}
    player = {"id": "A1", "pieces": {"cam1": [[1, 0, 999], [2, 1000, 1019]], "cam2": [[7, 0, 399]]}}
    views = picks(player, rows, 4)
    assert sorted((v["camera"], v["track"]) for v in views) == [("cam1", 1)] * 3 + [("cam2", 7)]
    assert views[0]["track"] == 7  # the biggest first
    # the three views of the long piece are spread over it, away from its two ends
    frames = sorted(v["frame"] for v in views if v["track"] == 1)
    assert 100 <= frames[0] < 367 <= frames[1] < 634 <= frames[2] < 900
    # fewer frames than views, no piece, no view asked: nothing breaks
    assert len(picks({"id": "A2", "pieces": {"cam1": [[2, 1000, 1001]]}}, rows, 6)) == 2
    assert picks({"id": "A3", "pieces": {}}, rows, 6) == [] and picks(player, rows, 0) == []


# ---- the routes the naming page uses -------------------------------------------------------------------------------
def test_names_are_saved_one_by_one_and_computed_once(server):  # noqa: F811
    """The page saves each first name at once ({recompute: false}): nothing is computed, the players found show the
    name, and the match says a calculation is owed."""
    base, root = server
    run = root / "runs" / "m1"
    (run / "match.json").write_text("{}", encoding="utf-8")
    mark_computed(run, names_fingerprint(run))
    status, answer = send(
        f"{base}/api/matches/m1/names", "POST", json.dumps({"names": {"A1": "Léo"}, "recompute": False})
    )
    assert status == 200 and answer == {"saved": ["cam1"], "pending": True}
    status, _, body = get(f"{base}/api/matches/m1/players?views=6")
    (found,) = json.loads(body)
    assert found["name"] == "Léo" and found["computed"] is None and found["state"] is None and found["together"] == {}
    status, _, body = get(f"{base}/api/matches/m1")
    info = json.loads(body)
    assert info["named"] == 1 and info["pending"] is True and info["job"] is None
    # set aside: no longer a name, still told to the page
    send(f"{base}/api/matches/m1/names", "POST", json.dumps({"names": {"A1": "@none"}, "recompute": False}))
    (found,) = json.loads(get(f"{base}/api/matches/m1/players")[2])
    assert found["name"] is None and found["state"] == "none"
    assert json.loads(get(f"{base}/api/matches/m1")[2])["named"] == 0


def test_a_picture_that_is_not_him(server):  # noqa: F811
    """The page shows one picture per piece of a player found; one said not to be him is a refusal in names.yaml."""
    base, root = server
    run = root / "runs" / "m1"
    (run / "cam1" / "teams.csv").write_text(
        "track_id,first_frame,last_frame,team,role,group,confidence,colour,L,a,b,samples\n"
        "7,0,29,A,player,A,0.9,white,80,0,0,10\n",
        encoding="utf-8",
    )
    views = json.loads(get(f"{base}/api/matches/m1/players/A1/views?limit=10")[2])
    assert [(v["camera"], v["track"], v["said"], v["refused"]) for v in views] == [("cam1", 7, None, None)]
    assert views[0]["seconds"] == pytest.approx(1.2, abs=0.1) and "crop?camera=cam1&track=7" in views[0]["picture"]
    body = {"camera": "cam1", "track": 7, "at": views[0]["time"], "who": "!Léo"}
    status, answer = send(f"{base}/api/matches/m1/tag", "POST", json.dumps(body))
    assert status == 200 and [(t["who"], t["refused"]) for t in answer["tags"]] == [("Léo", True)]
    assert load_names_file(run / "cam1" / "names.yaml") == {"Léo": [f"!7@{views[0]['time']:.1f}"]}
    views = json.loads(get(f"{base}/api/matches/m1/players/A1/views")[2])
    assert views[0]["refused"] == "Léo" and views[0]["said"] is None
    # saying who it is takes the refusal's place (a piece is one person)
    send(f"{base}/api/matches/m1/tag", "POST", json.dumps({**body, "who": "Sam"}))
    assert load_names_file(run / "cam1" / "names.yaml") == {"Sam": [f"7@{views[0]['time']:.1f}"]}
    status, answer = send(f"{base}/api/matches/m1/tag", "POST", json.dumps({**body, "who": "!@none"}))
    assert status == 400
    with pytest.raises(Exception):
        get(f"{base}/api/matches/m1/players/Z9/views")
