"""Shirt numbers: the patch of the back, the vote of a piece, what `identify` does with a number. No video; the
reader itself is only checked for its shapes (it is taught by `football numbers-train`)."""

import numpy as np
import pytest

from nitomatch.sports.football import numbers
from nitomatch.sports.football.config import from_dict
from nitomatch.sports.football.identify import Piece, identify_match, numbered, shirt_number

cv2 = pytest.importorskip("cv2")


def pose(left_shoulder, right_shoulder, left_hip, right_hip, sure=0.9):
    points = np.zeros((17, 3))
    for k, xy in ((5, left_shoulder), (6, right_shoulder), (11, left_hip), (12, right_hip)):
        points[k] = (*xy, sure)
    return points


def test_the_torso_is_set_upright_with_shoulders_and_hips_at_their_lines():
    image = np.zeros((400, 400, 3), np.uint8)
    cv2.line(image, (150, 100), (250, 100), (255, 255, 255), 3)  # the line of the shoulders
    cv2.line(image, (160, 230), (240, 230), (0, 0, 255), 3)  # the line of the hips
    patch, turned = numbers.torso(image, pose((150, 100), (250, 100), (160, 230), (240, 230)))
    assert patch.shape == (numbers.PATCH, numbers.PATCH, 3)
    rows = patch.sum(axis=(1, 2))
    assert abs(int(np.argmax(patch[:, :, 1].sum(axis=1))) - numbers.SHOULDERS * numbers.PATCH) <= 1
    red_only = patch[:, :, 2].astype(int) - patch[:, :, 1]
    assert abs(int(np.argmax(red_only.sum(axis=1))) - numbers.HIPS * numbers.PATCH) <= 1
    assert rows.sum() > 0 and turned == pytest.approx(100 / 130, abs=0.01)  # from behind: the left shoulder on the left


def test_a_player_seen_from_the_front_or_not_found_gives_no_back():
    image = np.zeros((400, 400, 3), np.uint8)
    _, turned = numbers.torso(image, pose((250, 100), (150, 100), (240, 230), (160, 230)))
    assert turned < -numbers.BACK  # his left shoulder on the right of the picture: he faces the camera
    patch, turned = numbers.torso(image, pose((150, 100), (250, 100), (160, 230), (240, 230), sure=0.1))
    assert patch is None and turned == 0.0


def test_a_leaning_player_is_set_upright():
    image = np.zeros((400, 400, 3), np.uint8)
    top, bottom = np.array([200.0, 100.0]), np.array([260.0, 204.0])  # the torso leans by 30 degrees
    down = (bottom - top) / np.linalg.norm(bottom - top)
    across = np.array([down[1], -down[0]]) * 40
    cv2.line(image, tuple(int(v) for v in top), tuple(int(v) for v in bottom), (255, 255, 255), 3)  # his spine
    patch, _ = numbers.torso(image, pose(top + across, top - across, bottom + across, bottom - across))
    columns = np.flatnonzero(patch[:, :, 0].sum(axis=0) > 0.5 * patch[:, :, 0].sum(axis=0).max())
    assert abs(columns.mean() - numbers.PATCH / 2) <= 2 and len(columns) <= 6  # a vertical line in the middle


def test_what_the_reader_says_of_a_patch():
    count = np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9]])
    first = np.tile(np.eye(10)[7] * 0.9 + 0.01, (3, 1))
    second = np.tile(np.eye(10)[2] * 0.9 + 0.01, (3, 1))
    number, sure = numbers.said(count, first, second)
    assert number.tolist() == [-1, 7, 72]
    assert sure == pytest.approx([0.9, 0.8 * 0.91, 0.9 * 0.91 * 0.91])  # the count and each digit, together


def test_a_piece_takes_the_number_its_views_said_the_most():
    views = [(7, 0.9), (7, 0.8), (7, 0.7), (1, 0.6), (-1, 0.9), (4, 0.3)]
    number, weight, share = numbers.vote(views)
    assert number == 7 and weight == pytest.approx(2.4) and share == pytest.approx(2.4 / 3.0)
    assert numbers.number_of(views) == 7
    assert numbers.number_of([(7, 0.9)]) is None  # said once: not enough
    assert numbers.number_of([(7, 0.9), (7, 0.9), (9, 0.9), (9, 0.8)]) is None  # two numbers said as much
    assert numbers.number_of([(-1, 0.9)] * 10) is None and numbers.vote([])[0] is None


def test_one_digit_of_a_number_half_hidden_counts_for_that_number():
    # 15 seen whole three times; an arm over the 1 twice (reads 5), over the 5 once (reads 1)
    views = [(15, 0.8), (15, 0.8), (15, 0.7), (5, 0.9), (5, 0.8), (1, 0.6)]
    number, weight, share = numbers.vote(views)
    assert number == 15 and share == pytest.approx(1.0)
    assert weight == pytest.approx(2.3 + numbers.PART * (1.7 + 0.6))
    # but a digit said more often than the number holding it stays itself: the player is the 5, 15 was misread
    assert numbers.vote([(5, 0.9), (5, 0.9), (5, 0.9), (15, 0.6)])[0] == 5


def test_the_views_of_a_track_are_big_whole_and_apart():
    rows = np.array(
        [
            [f, f / 25, 100.0, 100.0, 160.0, 100.0 + tall]
            for f, tall in ((0, 150), (2, 150), (7, 150), (14, 60), (21, 150))
        ]
    )
    frames = {int(r[0]): [list(r[2:6])] for r in rows}
    found = numbers.views(rows, frames, 1920, 1080)
    assert found[:, 0].tolist() == [0, 7, 21]  # frame 2 too soon after the first, frame 14 too small


def test_readings_are_kept_and_forgotten_when_the_tracks_change(tmp_path):
    tracks = tmp_path / "tracks.csv"
    tracks.write_text("frame,time\n", encoding="utf-8")
    read = {(3, 120): (7, 0.8, 0.6), (4, 126): (-1, 0.0, -0.5)}
    path = numbers.save(tmp_path / numbers.CACHE, read, "1:abc")
    again = numbers.load(path, tracks, "1:abc")
    assert set(again) == set(read) and again[(3, 120)] == pytest.approx((7, 0.8, 0.6))
    assert numbers.load(path, tracks, "1:def") == {}  # another reader: what it would say is not known
    import os

    later = path.stat().st_mtime + 10
    os.utime(tracks, (later, later))  # the tracks were made again: track 3 is somebody else now
    assert numbers.load(path, tracks, "1:abc") == {}


def config(**extra):
    return from_dict(
        {
            "cameras": [{"id": "cam1", "file": "a.mp4"}],
            "teams": [
                {"id": "A", "name": "Bleus", "colour": "blue", "size": 3},
                {"id": "B", "name": "Violets", "colour": "purple", "size": 3},
            ],
            **extra,
        }
    )


def look():
    """Everybody looks the same: one kit, one height. Only the number tells the players apart."""
    return {
        "head": np.array([40.0, 5, 10]),
        "torso": np.array([30.0, 10, -40]),
        "shorts": np.array([30.0, 8, -35]),
        "legs": np.array([45.0, 10, 15]),
        "hist": np.full(128, 1 / 128),
        "height": 1.78,
        "n": 10,
        "n_height": 10,
    }


def piece(track, t0, t1, xy0, xy1, number=None, team="A"):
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
        look(),
        number=number,
    )


def test_the_same_number_is_the_same_player_wherever_he_comes_back():
    # a camera that follows play: the 7 and the 12 leave the picture and come back where the other one was
    pieces = [
        piece(1, 0, 10, (20, 30), (30, 30), 7),
        piece(2, 0, 10, (60, 30), (50, 30), 12),
        piece(3, 14, 24, (50, 32), (55, 35), 7),
        piece(4, 14, 24, (30, 32), (25, 35), 12),
        piece(5, 28, 38, (56, 35), (60, 30), 7),
        piece(6, 28, 38, (24, 35), (20, 30)),
    ]
    players, left = identify_match(pieces, config())
    by_number = {p.number: sorted(q.track_id for q in p.pieces) for p in players if p.number is not None}
    assert by_number[7] == [1, 3, 5] and by_number[12][:2] == [2, 4]
    assert all(p.name is None for p in players)  # a number is not a name: nobody was named
    # where they were last seen says the opposite: without the numbers the two players are swapped
    for p in pieces:
        p.number = None
    players, _ = identify_match(pieces, config())
    assert sorted(q.track_id for q in next(p for p in players if any(q.track_id == 1 for q in p.pieces)).pieces) != [
        1,
        3,
        5,
    ]


def test_a_number_of_the_match_file_gives_the_name():
    pieces = [piece(1, 0, 10, (20, 30), (30, 30), 7), piece(2, 0, 10, (60, 30), (50, 30), 12)]
    listed = config(players=[{"name": "Alex", "team": "A", "number": 7}])
    assert set(numbered(pieces, listed)) == {"Alex", "A#12"}
    players, _ = identify_match(pieces, listed)
    alex = next(p for p in players if p.name == "Alex")
    assert alex.number == 7 and [q.track_id for q in alex.pieces] == [1]
    assert shirt_number("A#12", listed) == (None, 12) and shirt_number("Alex", listed) == ("Alex", 7)


def test_a_team_never_gets_more_numbers_than_players():
    # 3 players in the team: the 18 read on one short piece among four numbers is a misreading of the 13
    pieces = [
        piece(1, 0, 10, (20, 30), (30, 30), 7),
        piece(2, 20, 30, (20, 30), (30, 30), 7),
        piece(3, 0, 10, (40, 30), (50, 30), 12),
        piece(4, 20, 30, (40, 30), (50, 30), 12),
        piece(5, 0, 10, (60, 30), (70, 30), 13),
        piece(6, 20, 30, (60, 30), (70, 30), 13),
        piece(7, 12, 14, (60, 30), (61, 30), 18),
    ]
    assert set(numbered(pieces, config())) == {"A#7", "A#12", "A#13"}
    said_by_the_owner = {id(pieces[0])}
    assert pieces[0] not in numbered(pieces, config(), said_by_the_owner)["A#7"]


def test_a_number_seen_once_in_a_team_and_often_in_the_other_is_not_a_player_of_the_first():
    # the 20 of the purple team, one piece of him taken for a blue shirt
    pieces = [
        piece(1, 0, 10, (20, 30), (30, 30), 20, "B"),
        piece(2, 20, 30, (20, 30), (30, 30), 20, "B"),
        piece(3, 40, 50, (20, 30), (30, 30), 20, "A"),
        piece(4, 0, 10, (60, 30), (70, 30), 7, "A"),
    ]
    assert set(numbered(pieces, config())) == {"B#20", "A#7"}
    # read once in each team: two players can wear the same number
    assert set(numbered([pieces[0], pieces[2], pieces[3]], config())) == {"B#20", "A#20", "A#7"}


def test_digits_written_with_a_pen_are_ten_different_digits_with_their_holes_open():
    from nitomatch.sports.football import numbers_train

    for seed in range(20):
        masks = numbers_train.penned(np.random.default_rng(seed))
        assert sorted(masks) == list("0123456789")
        assert all(m.shape[0] == numbers_train.GLYPH and m.dtype == np.uint8 and m.max() == 255 for m in masks.values())
        for digit, holes in (("0", 1), ("8", 2), ("6", 1), ("9", 1), ("1", 0), ("7", 0)):
            # the ink in one piece; the paper around it and in each hole: so many pieces more
            ink = (masks[digit] > 127).astype(np.uint8)
            paper = cv2.copyMakeBorder(1 - ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
            assert cv2.connectedComponents(ink)[0] - 1 == 1, (seed, digit)
            assert cv2.connectedComponents(paper)[0] - 1 == 1 + holes, (seed, digit)
        # no two digits alike, whatever the hand: set to the same size, they differ on a tenth of their ink at least
        same = {d: cv2.resize(m, (48, 64), interpolation=cv2.INTER_AREA) > 127 for d, m in masks.items()}
        for a in "0123456789":
            for b in "0123456789":
                if a < b:
                    apart = (same[a] ^ same[b]).sum() / max(same[a].sum(), same[b].sum())
                    assert apart > 0.1, (seed, a, b, apart)


def test_the_reader_answers_three_things_and_learns_from_drawn_shirts():
    torch = pytest.importorskip("torch")
    from nitomatch.sports.football import numbers_train

    if not numbers_train.fonts():
        pytest.skip("no font of the list on this computer")
    patches, labels = numbers_train.chunk((0, 16))
    assert patches.shape == (16, numbers.PATCH, numbers.PATCH) and patches.dtype == np.uint8
    assert set(labels[:, 0].tolist()) <= {0, 1, 2} and labels[:, 1:].min() >= 0 and labels[:, 1:].max() <= 9
    assert (labels[labels[:, 0] == 0, 1:] == 0).all()  # no number: no digits
    model = numbers.network()
    answers = model(numbers.normalise(torch.from_numpy(patches)))
    assert [tuple(a.shape) for a in answers] == [(16, 3), (16, 10), (16, 10)]
    loss, right = numbers_train.loss_of(answers, torch.from_numpy(labels))
    assert loss.item() > 0 and right.shape == (16,)


def test_the_fonts_of_the_list_are_found_as_ttf_or_otf(tmp_path, monkeypatch):
    from nitomatch.sports.football import numbers_train

    (tmp_path / "urw-base35").mkdir()
    for name in ("urw-base35/NimbusSans-Bold.otf", "DejaVuSans-Bold.TTF", "NimbusSans-Regular.otf", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(numbers_train, "FONT_FOLDERS", [str(tmp_path)])
    found = numbers_train.fonts()
    assert sorted(p.name for p in found) == ["DejaVuSans-Bold.TTF", "NimbusSans-Bold.otf"]
