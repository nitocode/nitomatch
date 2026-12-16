"""The line-up: the players the owner confirms on a picture keep their identity, who is said not to play never
does, and the team of a side follows from the players named on it."""

import numpy as np

from nitomatch.sports.volleyball import players

FPS = 30.0
NET_Y = 9.0


def people_of(pieces):
    """People from pieces of track: (track, first row, last row, place on the floor (x, y), box left)."""
    rows, tracks, floor, boxes = [], [], [], []
    for track, first, last, (x, y), left in pieces:
        for row in range(first, last + 1):
            rows.append(row)
            tracks.append(track)
            floor.append((x + 0.01 * (row - first), y))
            boxes.append((left, 100.0, left + 40.0, 220.0))
    n = len(rows)
    floor = np.array(floor)
    return players.People(
        row=np.array(rows, np.int32),
        view=np.zeros(n, np.int32),
        box=np.array(boxes),
        points=np.zeros((n, 17, 3)),
        feet=np.zeros((n, 2)),
        head=np.zeros((n, 2)),
        height=np.full(n, 120.0),
        floor=floor,
        shirt=np.tile([30.0, 180.0, 220.0], (n, 1)),
        track=np.array(tracks, np.int32),
        path=floor.copy(),
        jump=np.zeros(n),
    )


def test_a_player_confirmed_keeps_their_identity_and_a_referee_stays_out():
    people = people_of(
        [
            (0, 0, 29, (2.0, 3.0), 100.0),  # the player confirmed as A3
            (1, 40, 79, (2.5, 3.2), 110.0),  # ...found again 0.3 s later, a little further: a new track
            (2, 0, 79, (5.0, 4.0), 400.0),  # someone the owner says is not a player (a referee walking in)
            (3, 0, 79, (4.0, 14.0), 700.0),  # a player of the other side, not named
        ]
    )
    frames = np.arange(80) * 2  # 60 fps read one frame in two
    lineup = {
        "moments": {
            "0": {
                "frame": 20,  # row 10
                "players": [{"box": [101, 101, 139, 219], "id": "A3"}],
                "others": [{"box": [400, 100, 440, 220]}],
            }
        }
    }
    named, out = players.lineup_tracks(people, lineup, frames)
    assert named == {0: "A3"} and out == {2}
    chosen = {0: 0, 1: 0, 3: 1}  # the referee left out, as players.read does
    roster = players.name_lineup(people, chosen, named, FPS, NET_Y)
    ids = {track: roster.ids[people.player[people.track == track][0]] for track in (0, 1, 3)}
    assert ids == {0: "A3", 1: "A3", 3: "B1"}
    assert (people.player[people.track == 2] == -1).all()
    assert roster.team[roster.ids.index("B1")] == 1


def test_past_its_identities_a_team_takes_nobody_new():
    pieces = [(k, 0, 59, (1.0 + k, 3.0), 50.0 * k) for k in range(players.IDS)]  # a full team, all at once
    pieces.append((99, 0, 59, (4.5, 6.0), 900.0))  # one more person on that side the whole time
    people = people_of(pieces)
    frames = np.arange(60)
    lineup = {
        "moments": {
            "0": {
                "frame": 5,
                "players": [{"box": [50.0 * k, 100, 50.0 * k + 40, 220], "id": f"A{k + 1}"} for k in range(6)],
            }
        }
    }
    named, out = players.lineup_tracks(people, lineup, frames)
    chosen = {n: 0 for n in np.unique(people.track)}
    roster = players.name_lineup(people, {int(n): s for n, s in chosen.items()}, named, FPS, NET_Y, on_court=6)
    assert sum(team == 0 for team in roster.team) <= players.IDS
    assert sorted(roster.ids)[:6] == ["A1", "A2", "A3", "A4", "A5", "A6"]


def test_shirt_numbers_join_a_player_and_keep_two_apart():
    people = people_of(
        [
            (0, 0, 29, (2.0, 3.0), 100.0),  # number 7...
            (1, 60, 89, (7.0, 7.0), 300.0),  # ...found again 1 s later on the other side of the half: still 7
            (2, 0, 29, (5.0, 4.0), 500.0),  # number 12...
            (3, 32, 61, (5.1, 4.0), 520.0),  # ...and a piece that follows it closely, but reads 3: another player
        ]
    )
    chosen = {0: 0, 1: 0, 2: 0, 3: 0}
    roster = players.name_lineup(people, chosen, {}, FPS, NET_Y, numbers={0: 7, 1: 7, 2: 12, 3: 3})
    who = {n: people.player[people.track == n][0] for n in range(4)}
    assert who[0] == who[1] and who[2] != who[3]
    assert sorted(n for n in roster.number if n is not None) == [3, 7, 12]
    assert roster.number[who[0]] == 7 and roster.team[who[0]] == 0


def test_the_number_the_owner_gave_takes_the_tracks_that_read_it():
    people = people_of([(0, 0, 29, (2.0, 3.0), 100.0), (1, 80, 99, (8.0, 8.0), 300.0)])
    lineup_named = {0: "A3"}
    roster = players.name_lineup(people, {0: 0, 1: 0}, lineup_named, FPS, NET_Y, numbers={1: 9}, said={"A3": 9})
    assert roster.ids == ["A3"] and (people.player[people.track == 1] == 0).all()


def test_a_track_gets_a_number_only_when_said_firmly():
    from nitomatch.sports.volleyball import numbers

    track = np.array([0] * 6 + [1] * 6 + [2] * 2)
    readings = {
        "index": np.arange(14),
        "number": np.array([7, 7, 7, 7, 1, -1, 7, 4, 9, 2, 5, 3, 8, -1]),
        "sure": np.full(14, 0.9, np.float32),
        "turned": np.full(14, 0.5, np.float32),
    }
    assert numbers.of_tracks(track, readings) == {0: 7}  # 1: said a different number each time; 2: said once
    readings["turned"][:6] = 0.05  # seen from the side: not read
    assert numbers.of_tracks(track, readings) == {}


def test_a_track_that_reads_two_numbers_is_cut_where_it_leaps():
    from nitomatch.sports.volleyball import numbers

    rows = np.arange(20)
    track = np.zeros(20, np.int64)
    box = np.array([[100.0 + (300 if r >= 12 else 0), 100, 140, 220] for r in rows])  # leaps at row 12
    readings = {
        "index": np.array([0, 2, 4, 6, 14, 16, 18]),
        "number": np.array([7, 7, 7, 7, 12, 12, 12]),
        "sure": np.full(7, 0.8, np.float32),
        "turned": np.full(7, 0.5, np.float32),
    }
    cut = numbers.cut(track, rows, box, readings)
    assert (cut[:12] == 0).all() and (cut[12:] == 1).all()
    assert numbers.of_tracks(cut, readings) == {0: 7, 1: 12}
    readings["number"][4] = 7  # one view of 12 only after the 7s: not enough to cut
    readings["number"][5] = 7
    assert (numbers.cut(track, rows, box, readings) == 0).all()


def crossing(swapped_from: int | None, rows: int = 100):
    """Fixed slots (vA's tracker), 2 a side: on side A, #7 walks from x 2 to 6 and #12 from 6 to 2, so they cross
    around row 50; side B's two players stand still and are never read. The tracker gave slot 0 to #7 and slot 1
    to #12, exchanged from `swapped_from` on. Each A player is read every 5 rows."""
    slot, row, floor, index, number = [], [], [], [], []
    for r in range(rows):
        x7 = 2.0 + 4.0 * r / (rows - 1)
        swapped = swapped_from is not None and r >= swapped_from
        for person, x, side_slot in ((7, x7, 0), (12, 8.0 - x7, 1)):
            k = len(slot)
            slot.append(1 - side_slot if swapped else side_slot)
            row.append(r)
            floor.append((x, 4.0))
            if r % 5 == 0:
                index.append(k)
                number.append(person)
        for s, x in ((2, 3.0), (3, 6.0)):
            slot.append(s)
            row.append(r)
            floor.append((x, 14.0))
    readings = {
        "index": np.array(index),
        "number": np.array(number),
        "sure": np.full(len(index), 0.8, np.float32),
        "turned": np.full(len(index), 0.5, np.float32),
    }
    return np.array(slot), np.array(row), np.array(floor), readings


def test_team_mates_exchanged_by_the_slots_are_put_back_by_their_numbers():
    from nitomatch.sports.volleyball import numbers

    slot, row, floor, readings = crossing(swapped_from=60)
    fixed, named, moved = numbers.repair_slots(slot, row, floor, 2, readings, FPS)
    assert named == {0: 7, 1: 12}  # the number each slot read the most
    read = dict(zip(readings["index"].tolist(), readings["number"].tolist()))
    apart = [k for k in read if abs(2 * floor[k, 0] - 8.0) >= numbers.MEET_M]  # not while they stand together
    assert all(read[k] == (7 if fixed[k] == 0 else 12) for k in apart)  # every view on its own slot again
    assert any(read[k] != (7 if slot[k] == 0 else 12) for k in apart)  # which was not so before
    assert moved > 0
    assert (fixed[slot >= 2] == slot[slot >= 2]).all()  # side B untouched


def test_slots_that_were_never_exchanged_are_left_alone():
    from nitomatch.sports.volleyball import numbers

    slot, row, floor, readings = crossing(swapped_from=None)
    fixed, named, moved = numbers.repair_slots(slot, row, floor, 2, readings, FPS)
    assert (fixed == slot).all() and moved == 0 and named == {0: 7, 1: 12}
    assert numbers.repair_slots(slot, row, floor, 2, None, FPS) == (slot, {}, 0)  # nothing read
