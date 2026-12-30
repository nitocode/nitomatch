"""The table found by itself: from heat maps made with a known camera, without the network."""

import cv2
import numpy as np
import pytest
from table_tennis_rally import BEHIND, SIZE, camera

from nitomatch.sports.table_tennis import find_table
from nitomatch.sports.table_tennis.find_table import Found, best_table, once, pick, windows
from nitomatch.sports.table_tennis.table import in_order
from nitomatch.sports.table_tennis.table_search import best, search

VIEW = (1280, 704)
MIDDLE = (SIZE[0] / 2, SIZE[1] / 2)


def heat_of(places, hidden=(), wrong=()):
    """What a good network would say: a hot spot on each place seen; `wrong`: {place: another spot, hotter}."""
    ys, xs = np.mgrid[: VIEW[1], : VIEW[0]]
    heat, peaks = np.zeros((13, VIEW[1], VIEW[0]), np.float32), {}
    for c, (x, y) in enumerate(places):
        spots = [] if c in hidden else [(x, y, 0.8)]
        spots += [(*dict(wrong)[c], 0.95)] if c in dict(wrong) else []
        for px, py, hot in spots:
            heat[c] = np.maximum(heat[c], hot * np.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2 * 6**2)))
        peaks[c] = np.array(sorted(spots, key=lambda p: -p[2]), float).reshape(-1, 3)
    return heat, peaks


def table_in(heat, peaks):
    return best_table(heat, peaks, MIDDLE, SIZE[0], np.random.default_rng(0))


def places():
    return camera().project(find_table.PLACES)


def off_by(corners):
    """The worst corner, as a share of the table's longest side."""
    return Found(corners, 0).apart(Found(places()[find_table.AROUND], 0))


@pytest.mark.parametrize("hidden", [(), (0,), (0, 5), (1, 3, 11)])
def test_the_table_is_found_with_corners_hidden(hidden):
    corners, score = table_in(*heat_of(places(), hidden))
    assert off_by(corners) < 0.002
    assert score > 0.8 * (13 - len(hidden)) - 0.5


def test_hotter_spots_elsewhere_do_not_carry_the_table_away():
    corners, _ = table_in(*heat_of(places(), wrong=((0, (100, 90)), (5, (1200, 650)), (8, (30, 600)))))
    assert off_by(corners) < 0.002


def test_spots_that_make_no_table_are_not_believed():
    rng = np.random.default_rng(3)
    got = table_in(*heat_of(rng.uniform((50, 50), (1230, 650), (13, 2))))
    assert got is None or not Found(*got).there


def test_nothing_hot_no_table():
    assert table_in(np.zeros((13, VIEW[1], VIEW[0]), np.float32), {c: np.zeros((0, 3)) for c in range(13)}) is None


def test_one_table_seen_twice_is_one_table():
    a = np.array(BEHIND)
    got = once([Found(a, 5.0), Found(np.roll(a, 1, axis=0) + 4, 6.0), Found(a + [60, 20], 4.0), Found(a / 4, 4.5)])
    assert [f.score for f in got] == [6.0, 4.5]
    assert Found(a, 0).apart(got[0]) < 0.02


def test_the_largest_table_surely_there_is_picked():
    a = np.array(BEHIND)
    near, far, doubtful = Found(a, 7.5), Found(a / 3, 9.0), Found(a * 2, find_table.SURE - 0.1)
    assert pick([far, near, doubtful]) is near
    assert pick([doubtful]) is None


def test_a_larger_table_does_not_win_when_much_less_sure_or_not_checked():
    a = np.array(BEHIND)
    sure, vague = Found(a, 9.0), Found(a * 2, 0.7 * 9.0)
    assert pick([sure, vague]) is sure
    checked, pale = Found(a, 7.0, edges=0.8), Found(a * 2, 7.0)
    assert pick([pale, checked]) is checked


@pytest.mark.parametrize("size", [(1920, 1080), (1440, 1080), (1080, 1920)])
def test_the_windows_see_the_whole_picture(size):
    seen = np.zeros((size[1], size[0]), bool)
    for x, y, w in windows(*size)[1:]:
        h = w * VIEW[1] / VIEW[0]
        seen[max(0, round(y - h / 2)) : round(y + h / 2) + 1, max(0, round(x - w / 2)) : round(x + w / 2) + 1] = True
    assert seen.all()


class Finder:
    """A finder that sees one table, a little beside where it is."""

    def __init__(self, off=3.0):
        self.off = off

    def finds(self, img):
        return [find_table.TableFinder.on_edges(img, Found(np.array(BEHIND) + self.off, 6.0))]


def drawn():
    img = np.full((SIZE[1], SIZE[0], 3), 70, np.uint8)
    cv2.fillPoly(img, [np.array(BEHIND, np.int32)], (230, 230, 230), cv2.LINE_AA)
    a = np.array(BEHIND)
    cv2.fillPoly(img, [(a.mean(0) + 0.96 * (a - a.mean(0))).astype(np.int32)], (130, 70, 20), cv2.LINE_AA)
    return img


def test_what_is_proposed_is_on_the_edges_or_says_that_it_is_not(monkeypatch):
    monkeypatch.setattr(find_table, "_FINDER", Finder())
    got = find_table.propose(drawn())
    assert got["how"] == "lines" and got["confidence"] == "high" and got["edges"] > 0.9
    assert np.abs(in_order(np.array(got["corners"])) - in_order(np.array(BEHIND))).max() < 2
    blank = find_table.propose(np.full((SIZE[1], SIZE[0], 3), 70, np.uint8))
    assert blank["how"] == "given" and blank["confidence"] == "medium" and blank["edges"] == 0


def test_a_side_half_hidden_lowers_the_confidence(monkeypatch):
    monkeypatch.setattr(find_table, "_FINDER", Finder())
    img = drawn()
    (x0, y0), (x1, y1) = BEHIND[0], BEHIND[1]
    middle = (int((x0 + x1) / 2), int((y0 + y1) / 2))
    cv2.rectangle(img, (middle[0] - 100, middle[1] - 60), (middle[0] + 100, middle[1] + 60), (40, 40, 160), -1)
    assert find_table.propose(img)["confidence"] == "medium"


def seen(corners, edges, **more):
    return {"corners": [list(map(float, c)) for c in corners], "edges": edges, **more}


HERE, NEXT = np.array(BEHIND), np.array(BEHIND) / 3 + 40


def test_the_picture_that_shows_the_table_best_is_proposed():
    assert best([]) == (None, False)
    assert best([seen(HERE, 0.0), seen(HERE + 2, 0.8), seen(HERE, 0.5)]) == (1, False)
    assert best([seen(HERE, 0.95)]) == (0, False)  # it may be the next table: another picture has to agree
    assert best([seen(HERE, 0.95), seen(HERE[::-1], 0.1)]) == (0, True)  # whatever corner comes first
    assert best([seen(NEXT, 0.95), seen(HERE, 0.6), seen(HERE, 0.7)]) == (2, False)


def test_a_table_refused_only_comes_back_when_there_is_nothing_else():
    three = [seen(HERE, 0.9), seen(HERE, 0.8), seen(NEXT, 0.3)]
    assert best(three, [0])[0] == 2
    assert best(three, [0, 2])[0] == 1
    assert best(three, [0, 1, 2])[0] is None


def test_the_search_stops_when_two_pictures_agree_and_goes_through_all_of_them_otherwise():
    looked = []

    def look(edges):
        def at(t):
            looked.append(t)
            return seen(HERE, edges) if edges is not None else None

        return at

    assert search(look(0.95), 100)["t"] == 5 and looked == [5, 50]
    looked.clear()
    assert search(look(0.5), 100)["edges"] == 0.5 and len(looked) == 8
    looked.clear()
    assert search(look(None), 6) is None and looked[0] == 3 and max(looked) < 6


def test_the_route_looks_at_one_picture_at_a_time(monkeypatch):
    from fastapi import HTTPException

    from nitomatch.sports.table_tennis import api

    monkeypatch.setattr(find_table, "_FINDER", Finder())
    first = api._searched(lambda t: drawn(), 60.0, api.TableSearch(start=5))
    assert first["looked"] == 1 and first["best"] == 0 and not first["done"]
    then = api._searched(lambda t: drawn(), 60.0, api.TableSearch(start=5, looked=1, seen=first["seen"]))
    assert then["done"] and [s["t"] for s in then["seen"]] == [5, 30] and then["seen"][0]["confidence"] == "high"
    with pytest.raises(HTTPException) as error:
        api._searched(lambda t: drawn(), 60.0, api.TableSearch(refused=[0]))
    assert error.value.status_code == 422

    def missing(img):
        raise FileNotFoundError("table.pt is missing")

    monkeypatch.setattr(find_table, "propose", missing)
    with pytest.raises(HTTPException) as error:
        api._searched(lambda t: drawn(), 60.0, api.TableSearch())
    assert error.value.status_code == 503
