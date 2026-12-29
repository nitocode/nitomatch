"""The line-up over the whole match: every piece of track to one of the players, all at once (synthetic pieces)."""

import numpy as np

from nitomatch.sports.football.identify import Piece, Player, identify_match
from nitomatch.sports.football.lineup import NEUTRAL, Looks, assign, lineup, look_costs, second_outfits, ways
from test_identify import config

RNG = np.random.default_rng(1)
# what tells people apart here: shirt, shorts, legs, the colours of the whole box, the height
SAM = dict(torso=[80.0, 0, 5], shorts=[20.0, 0, 0], legs=[70.0, 10, 15], bins=(3, 40), height=1.75)
LEO = dict(torso=[30.0, 40, 20], shorts=[75.0, 0, 5], legs=[25.0, 0, 0], bins=(70, 100), height=1.88)
TOM = dict(torso=[55.0, -30, 30], shorts=[40.0, 20, -30], legs=[50.0, 0, 0], bins=(20, 120), height=1.80)
JACKET = dict(torso=[25.0, 5, -35], shorts=[75.0, 0, 5], legs=[25.0, 0, 0], bins=(55, 100), height=1.88)


def outfit(torso, shorts, legs, bins, height, n=12, noise=1.0):
    hist = np.full(128, 0.2 / 128)
    hist[list(bins)] += 0.4
    return {
        "head": np.array([40.0, 5, 10]) + RNG.normal(0, noise, 3),
        "torso": np.array(torso, float) + RNG.normal(0, noise, 3),
        "shorts": np.array(shorts, float) + RNG.normal(0, noise, 3),
        "legs": np.array(legs, float) + RNG.normal(0, noise, 3),
        "hist": hist / hist.sum(),
        "height": height + RNG.normal(0, 0.01),
        "n": n,
        "n_height": n,
    }


def piece(track, t0, t1, xy0, xy1, who, team="A", **more):
    return Piece(
        track,
        int(t0 * 25),
        int(t1 * 25),
        team,
        team,
        t0,
        t1,
        np.array(xy0, float),
        np.array(xy1, float),
        t1 - t0,
        outfit(**{**who, **more}) if who else {},
    )


def player(pid, *pieces, name=None):
    return Player(pid, pid[0], pid[0], "player", list(pieces), name)


def tracks(players):
    return [sorted(p.track_id for p in pl.pieces) for pl in players]


def two_players():
    """Sam runs left to right, Léo right to left, each seen in three pieces of 9-10 s."""
    return [
        piece(1, 0, 10, (2, 5), (12, 5), SAM),
        piece(2, 0, 9, (30, 10), (21, 10), LEO),
        piece(3, 11, 20, (13, 6), (20, 9), SAM),
        piece(4, 10, 19, (20, 9), (12, 6), LEO),
        piece(5, 21, 30, (20, 9), (30, 9), SAM),
        piece(6, 20, 30, (12, 6), (3, 6), LEO),
    ]


def test_the_looks_of_one_player_and_of_two():
    same = look_costs(Looks.of([outfit(**SAM)]), Looks.of([outfit(**SAM)]))[0, 0]
    other = look_costs(Looks.of([outfit(**SAM)]), Looks.of([outfit(**LEO)]))[0, 0]
    assert same < 1.0 < NEUTRAL < 4.0 < other
    assert look_costs(Looks.of([{}]), Looks.of([outfit(**SAM)]))[0, 0] == NEUTRAL  # nothing to compare: neutral


def test_every_piece_goes_to_its_player_and_a_third_person_to_nobody():
    pieces = two_players()
    passer_by = piece(9, 2, 8, (15, 15), (16, 15), TOM)  # seen at the same time as both, looking like neither
    found, left = lineup(pieces + [passer_by], [player("A1", pieces[0]), player("A2", pieces[1])])
    assert tracks(found) == [[1, 3, 5], [2, 4, 6]] and [p.track_id for p in left] == [9]


def test_a_tracker_jump_at_a_crossing_is_undone_by_the_looks():
    """Sam and Léo cross; after it, the track that went on from Sam's place shows Léo, and the other way round."""
    pieces = [
        piece(1, 0, 10, (2, 5), (15, 7.5), SAM),
        piece(2, 0, 10, (30, 10), (17, 9), LEO),
        piece(3, 10.5, 20, (16, 8), (25, 9), LEO),
        piece(4, 10.5, 20, (16.5, 8.5), (6, 6), SAM),
    ]
    found, left = lineup(pieces, [player("A1", pieces[0]), player("A2", pieces[1])])
    assert tracks(found) == [[1, 4], [2, 3]] and not left


def test_the_only_player_missing_is_the_piece_that_looks_like_nobody():
    """Léo takes a jacket off for a while: unlike himself, but Sam is seen elsewhere at that time, so it is him. Seen
    like that long enough, the jacket becomes his second outfit."""
    pieces = two_players()
    pieces[3] = piece(4, 10, 19, (20, 9), (12, 6), JACKET)
    pieces.append(piece(7, 31, 75, (3, 6), (25, 10), JACKET))
    pieces.append(piece(8, 31, 75, (30, 9), (8, 4), SAM))
    players = [player("A1", pieces[0]), player("A2", pieces[1])]
    found, left = lineup(pieces, players)
    assert tracks(found) == [[1, 3, 5, 8], [2, 4, 6, 7]] and not left
    choice = np.array([{1: 0, 3: 0, 5: 0, 8: 0}.get(p.track_id, 1) for p in pieces])
    table = Looks.of([p.looks for p in pieces])
    unlike = look_costs(table, Looks.of([outfit(**SAM), outfit(**LEO)]))
    first, second = second_outfits(pieces, choice, unlike, table)
    assert first is None and second is not None
    assert look_costs(Looks.of([outfit(**JACKET)]), Looks.of([second]))[0, 0] < 1.0


def test_what_the_owner_named_holds_whatever_it_looks_like():
    pieces = two_players()
    named = {"Sam": [pieces[3]]}  # track 4 looks like Léo: the owner says it is Sam
    players = [player("A1", pieces[0], name="Sam"), player("A2", pieces[1], name="Léo")]
    found, _ = lineup(pieces, players, named)
    sam = next(p for p in found if p.name == "Sam")
    assert 4 in [p.track_id for p in sam.pieces]
    # and a piece refused to a name never gets it
    found, _ = lineup(pieces, players, refused={id(pieces[2]): {"Sam"}})
    sam = next(p for p in found if p.name == "Sam")
    assert 3 not in [p.track_id for p in sam.pieces]


def test_a_bib_seen_in_the_other_colour_stays_with_its_player():
    """Robin's bib over a red shirt is seen as the other team's colour on one piece: it still looks like Robin, who is
    seen nowhere else then; it is his (the team is a clue, not a wall)."""
    leo = [
        piece(1, 0, 10, (2, 5), (12, 5), LEO, team="B"),
        piece(3, 11, 20, (13, 6), (20, 9), LEO, team="A"),
        piece(5, 21, 30, (20, 9), (28, 9), LEO, team="B"),
    ]
    sam = [piece(2, 0, 30, (5, 12), (6, 12), SAM, team="A")]
    found, left = lineup(leo + sam, [Player("A1", "A", "A", "player", sam), Player("B1", "B", "B", "player", leo[:1])])
    assert tracks(found) == [[2], [1, 3, 5]] and not left


def test_two_boxes_on_one_player_for_an_instant():
    """The tracker starts a new track on Sam before it drops the old one: both are his, the old one is cut where
    the new one starts (one player, one place at a time)."""
    pieces = [piece(1, 0, 10.6, (2, 5), (12, 5), SAM), piece(2, 10, 20, (11.5, 5), (20, 9), SAM)]
    found, left = lineup(pieces, [player("A1", pieces[0])])
    first, second = found[0].pieces
    assert not left and first.end_t == second.start_t == 10 and first.last_frame < second.first_frame
    cost, possible = ways(np.array([-0.6, -0.6, 0.5]), np.array([0.5, 14.0, 30.0]))
    assert list(possible) == [True, False, False]  # 14 m away at the same time, 30 m in half a second: someone else


def test_the_cheapest_line_up_wins():
    """`assign` alone: three pieces, two players. The second piece looks a little like player 0, a lot like player 1:
    player 1 gets it, and player 0 the third one."""
    pieces = [
        piece(1, 0, 5, (0, 0), (1, 0), None),
        piece(2, 6, 10, (1, 0), (2, 0), None),
        piece(3, 11, 15, (2, 0), (3, 0), None),
    ]
    costs = np.array([[-1.0, 2.0], [-0.5, -3.0], [-1.0, 5.0]])
    assert list(assign(pieces, costs, np.full(3, 4.0))) == [0, 1, 0]
    assert list(assign(pieces, costs + 20, np.full(3, 4.0))) == [-1, -1, -1]  # like nobody at all: left out


def test_identify_then_the_line_up_leaves_nothing_behind():
    pieces = two_players()
    names = {"Sam": [(1, None)], "Léo": [(2, None)]}
    found, left = identify_match(
        pieces, config(players=[{"name": "Sam", "team": "A"}, {"name": "Léo", "team": "A"}]), names
    )
    by_name = {p.name: sorted(q.track_id for q in p.pieces) for p in found if p.pieces}
    assert by_name == {"Sam": [1, 3, 5], "Léo": [2, 4, 6]} and not left
    # a team with nobody listed has five players: found or not, each one is there (with no piece yet)
    found, _ = identify_match(pieces, config())
    assert sorted(p.id for p in found if p.team == "A") == ["A1", "A2", "A3", "A4", "A5"]
    assert sorted(len(p.pieces) for p in found if p.team == "A") == [0, 0, 0, 3, 3]


def test_a_piece_left_out_is_the_only_player_it_can_be():
    """Three players of a team. Two are seen all along; the third one's piece from 10 to 20 s was left out (he
    took his jacket off): he is the only one it can be. Two players free then: nobody can tell. A second box on
    a player already there: nobody's."""
    from nitomatch.sports.football.lineup import complete

    def seen(track, t0, t1, xy0, xy1):
        p = piece(track, t0, t1, xy0, xy1, None)
        t = np.arange(t0, t1 + 1e-9, 0.5)
        p.path = np.c_[t, np.linspace(xy0[0], xy1[0], len(t)), np.linspace(xy0[1], xy1[1], len(t))]
        return p

    pieces = [
        seen(1, 0, 30, (5, 5), (5, 5)),
        seen(2, 0, 30, (15, 5), (15, 5)),
        seen(3, 0, 9, (20, 10), (22, 10)),
        seen(4, 10, 20, (22, 10), (24, 10)),
        seen(5, 21, 30, (24, 10), (25, 10)),
    ]
    yes = np.ones((5, 3), bool)
    assert list(complete(pieces, np.array([0, 1, 2, -1, 2]), yes, yes)) == [0, 1, 2, 2, 2]
    pieces[1] = seen(2, 0, 8, (15, 5), (15, 5))  # the second player is not seen after 8 s either
    assert complete(pieces, np.array([0, 1, 2, -1, 2]), yes, yes)[3] == -1
    pieces[1] = seen(2, 0, 30, (15, 5), (15, 5))
    pieces[3] = seen(4, 10, 20, (5.4, 5), (5.4, 5))  # a second box on the first player
    assert complete(pieces, np.array([0, 1, 2, -1, 2]), yes, yes)[3] == -1
    far = [*pieces[:3], seen(4, 10, 20, (2, 17), (2, 17)), pieces[4]]  # 20 m from where he was a second before
    assert complete(far, np.array([0, 1, 2, -1, 2]), yes, yes)[3] == -1


def walked(track, t0, t1, way, who, **more):
    """A piece with its way on the pitch: `way` = [(seconds, x, y)...], straight in between."""
    way = np.array(way, float)
    t = np.arange(t0, t1 + 1e-9, 0.5)
    p = piece(track, t0, t1, way[0, 1:], way[-1, 1:], who, **more)
    p.path = np.c_[t, np.interp(t, way[:, 0], way[:, 1]), np.interp(t, way[:, 0], way[:, 2])]
    return p


def test_a_track_born_on_a_player_is_his_though_his_old_one_went_off_with_someone_else():
    """Sam stands at (10, 5). At 20 s Léo runs past him: a new track is born on Sam, the old one leaves with Léo
    for 3 s before it dies, 12 m away. Seen at once for 3 s and ending far from where the new one starts, the two
    could not be one player: the new track, 20 s of Sam, was left to nobody. They were on the same player when
    the new one was born: the old one stops there."""
    old = walked(1, 0, 23, [(0, 10, 5), (20, 10, 5), (23, 22, 5)], SAM, n=30)
    new = walked(3, 20, 40, [(20, 10.3, 5), (40, 10.3, 5)], SAM, n=30)
    leo = [
        walked(2, 0, 19.5, [(0, 2, 5), (19.5, 9, 5)], LEO, n=30),
        walked(4, 24, 40, [(24, 24, 5), (40, 28, 9)], LEO, n=30),
    ]
    found, left = lineup([old, new, *leo], [player("A1", old, name="Sam"), player("A2", leo[0], name="Leo")])
    assert tracks(found) == [[1, 3], [2, 4]] and not left
    first, second = found[0].pieces
    assert first.end_t == second.start_t == 20.0 and first.last_frame < second.first_frame  # cut where they met
    # born 6 m from where the old track was then: someone else's, as before
    apart = walked(3, 20, 40, [(20, 10.3, 11), (40, 10.3, 11)], SAM, n=30)
    found, left = lineup([old, apart, *leo], [player("A1", old, name="Sam"), player("A2", leo[0], name="Leo")])
    assert tracks(found)[0] == [1] and [p.track_id for p in left] == [3]


def test_the_same_box_going_on_in_the_image_is_the_same_player_wherever_the_pitch_puts_it():
    """Sam goes half behind someone: his track dies, a new one is born on what is left of his box, his head and
    shoulders. Its bottom is his waist: on the pitch that is 13 m further, where he cannot have run in 0.2 s. In
    the image the new box is inside the old one."""
    old = piece(1, 0, 20, (10, 5), (14, 6), SAM, n=30)
    half = piece(3, 20.2, 40, (1, 2), (14, 8), SAM, n=30)
    leo = piece(2, 0, 40, (25, 12), (25, 12), LEO, n=60)
    old.boxes = np.array([[400, 200, 440, 310], [470, 220, 503, 328]], float)
    half.boxes = np.array([[480, 210, 500, 254], [600, 200, 640, 300]], float)
    found, left = lineup([old, half, leo], [player("A1", old, name="Sam"), player("A2", leo, name="Leo")])
    assert tracks(found) == [[1, 3], [2]] and not left
    half.boxes = np.array([[700, 210, 720, 254], [600, 200, 640, 300]], float)  # born elsewhere in the image: not him
    found, left = lineup([old, half, leo], [player("A1", old, name="Sam"), player("A2", leo, name="Leo")])
    assert tracks(found) == [[1], [2]] and [p.track_id for p in left] == [3]


def test_on_a_full_pitch_the_goalkeeper_takes_no_outfield_piece():
    """4K test match: the goalkeeper, hardly filmed by a camera that follows play, was the one player of his team
    left free, and took the substitutes, the public and field players. On a full-size pitch he only takes what
    teams.py found keeping goal, whatever it looks like; on a small pitch his team's pieces may still be him."""

    def keeper_piece():
        p = walked(2, 0, 10, [(0, 2, 34), (10, 3, 33)], TOM)
        p.group = "A-goalkeeper"
        return p

    def pieces_and_players():
        pieces = [
            walked(1, 0, 10, [(0, 40, 20), (10, 45, 25)], SAM),
            keeper_piece(),
            walked(3, 12, 20, [(12, 46, 25), (20, 50, 30)], SAM),
            walked(4, 40, 50, [(40, 30, 40), (50, 33, 42)], TOM),  # in that colour, out of goal: not found keeping it
            walked(5, 40, 50, [(40, 50, 25), (50, 52, 26)], SAM),
        ]
        keeper = Player("A-goalkeeper1", "A-goalkeeper", "A", "goalkeeper", [pieces[1]])
        return pieces, [player("A1", pieces[0]), keeper]

    pieces, players = pieces_and_players()
    found, left = lineup(pieces, players, length_m=105.0, keeper_reach_m=35.0)
    assert tracks(found) == [[1, 3, 5], [2]] and [p.track_id for p in left] == [4]
    pieces, players = pieces_and_players()
    found, left = lineup(pieces, players)  # five-a-side: no such rule
    assert tracks(found) == [[1, 3, 5], [2, 4]] and not left
    # found alone at the back 40 m out, play in the other half (28 Dec match): it is him all the same
    pieces, players = pieces_and_players()
    out = walked(6, 20, 28, [(20, 40, 34), (28, 41, 35)], TOM)
    out.group = "A-goalkeeper"
    found, left = lineup([*pieces, out], players, length_m=105.0, keeper_reach_m=35.0)
    assert tracks(found) == [[1, 3, 5], [2, 6]] and [p.track_id for p in left] == [4]
