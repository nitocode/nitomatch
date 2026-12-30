"""A table washed out by daylight: the ball over it is brought out, and any other table is left as filmed."""

import cv2
import numpy as np
import pytest
from table_tennis_rally import BEHIND, camera

from nitomatch.sports.table_tennis import glare, streaks

W, H = 1280, 720
WASHED, BLUE = (254, 210, 170), (130, 70, 30)  # the same table (BGR), in the sun and out of it
CENTRE = tuple(int(v) for v in np.mean(BEHIND, axis=0))


def hall(colour, seed=0):
    im = np.full((H, W, 3), 60, np.uint8)
    cv2.fillConvexPoly(im, np.round(BEHIND).astype(np.int32), colour)
    noise = np.random.default_rng(seed).integers(-2, 3, im.shape)
    return np.clip(im + noise, 0, 255).astype(np.uint8)


def ball(im, at=CENTRE, colour=(225, 200, 190)):
    return cv2.circle(im.copy(), at, 4, colour, -1)


def surface(colour, looks=glare.KEPT_LOOKS):
    s = glare.Surface(BEHIND, W, H)
    x0, y0, w, h = s.window
    for i in range(looks):
        s.look(hall(colour, i)[y0 : y0 + h, x0 : x0 + w])
    return s


def test_a_table_that_is_not_pale_is_left_as_filmed():
    im = ball(hall(BLUE))
    assert surface(BLUE).paint(im, 0, 0) is im


def test_nothing_is_painted_before_the_bare_table_is_known():
    im = ball(hall(WASHED))
    assert surface(WASHED, glare.FEWEST - 1).paint(im, 0, 0) is im


@pytest.mark.parametrize("colour", [(225, 200, 190), (255, 232, 205)], ids=["darker", "brighter"])
def test_the_ball_shows_bright_on_a_dark_table(colour):
    im = ball(hall(WASHED, 99), colour=colour)
    before = im.copy()
    out = surface(WASHED).paint(im, 0, 0)
    x, y = CENTRE
    assert out[y, x].min() > 100
    assert streaks.warm(out)[y, x] > streaks.warm(out)[y, x + 30] + 80
    np.testing.assert_allclose(out[y, x + 30], glare.DARK, atol=25)
    assert np.array_equal(im, before)  # the picture given is kept for the people's detector


def test_only_the_surface_is_painted():
    im = hall(WASHED, 99)
    changed = (surface(WASHED).paint(im, 0, 0) != im).any(axis=2)
    around = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(around, np.round(BEHIND).astype(np.int32), 1)
    around = cv2.dilate(around, np.ones((5, 5), np.uint8)) > 0
    assert changed[around].mean() > 0.8 and not changed[~around].any()


@pytest.mark.parametrize("at", [(-300, -200), (0, 0), (40, -20)])
def test_a_window_is_painted_as_the_whole_picture_is(at):
    im, s = ball(hall(WASHED, 99)), surface(WASHED)
    x0, y0 = CENTRE[0] + at[0], CENTRE[1] + at[1]
    part = im[y0 : y0 + 192, x0 : x0 + 256]
    assert np.array_equal(s.paint(part, x0, y0), s.paint(im, 0, 0)[y0 : y0 + 192, x0 : x0 + 256])


def test_a_window_beside_the_table_is_left_alone():
    im = hall(WASHED)[:32, :32]
    assert surface(WASHED).paint(im, 0, 0) is im


def test_someone_leaning_over_the_table_is_not_taken_for_it():
    s = surface(WASHED)
    x0, y0, w, h = s.window
    leaning = cv2.circle(hall(WASHED), CENTRE, 40, (40, 40, 200), -1)[y0 : y0 + h, x0 : x0 + w]
    for _ in range(glare.KEPT_LOOKS // 2):
        s.look(leaning)
    x, y = CENTRE
    np.testing.assert_allclose(s.paint(hall(WASHED, 99), 0, 0)[y, x], glare.DARK, atol=25)


def test_the_second_look_finds_the_ball_again():
    """`streaks.py` looks for something brighter than the surface: over a washed out table the ball is not."""
    again, s = streaks.Streaks(camera(), W, H), surface(WASHED)
    x0, y0, w, h = again.window
    three = [ball(hall(WASHED, i), (CENTRE[0] + 25 * (i - 1), CENTRE[1])) for i in range(3)]
    cut = [im[y0 : y0 + h, x0 : x0 + w] for im in three]
    assert not len(again.find(*cut))
    found = again.find(*[s.paint(im, x0, y0) for im in cut])
    assert len(found) and np.hypot(*(found[0, :2] - CENTRE)) < 3


def test_a_frame_painted_once_gives_the_same_windows():
    im, s = ball(hall(WASHED, 99)), surface(WASHED)
    for x0, y0 in ((CENTRE[0] - 300, CENTRE[1] - 200), CENTRE, (CENTRE[0] + 40, CENTRE[1] - 20)):
        part = im[y0 : y0 + 192, x0 : x0 + 256]
        assert np.array_equal(s.paint(part, x0, y0, (7, im)), s.paint(part, x0, y0))
    assert list(s.painted) == [7]
    x0, y0, w, h = s.window
    s.look(hall(WASHED)[y0 : y0 + h, x0 : x0 + w])
    assert not s.painted  # the bare table is not the same any more


@pytest.mark.parametrize("levels", [4, 256])
def test_the_middle_of_the_last_looks_is_their_median(levels):
    rng = np.random.default_rng(levels)
    m, looks = glare.Middle(5), []
    for _ in range(14):
        looks = [*looks, rng.integers(0, levels, (6, 9, 3)).astype(np.uint8)][-5:]
        m.add(looks[-1])
        assert len(m) == len(looks)
        assert np.array_equal(m.value(), np.median(np.stack(looks), axis=0))
