"""Court orientation (nitobad/court.py): the click order of the corners must not mirror the court."""

import numpy as np

from nitobad.court import Court

# corners of a court seen from behind side A, in the expected order (side A baseline left -> right, ...)
PROPER = np.array([[400.0, 900.0], [1500.0, 900.0], [1250.0, 300.0], [650.0, 300.0]])


def test_reversed_click_order_is_not_a_mirror():
    mirrored = PROPER[[1, 0, 3, 2]]  # each baseline clicked right -> left
    a, b = Court(PROPER), Court(mirrored)
    px = np.array([[700.0, 800.0], [1300.0, 450.0]])
    assert np.allclose(a.to_court(px), b.to_court(px))


def test_side_a_right_is_plus_x():
    c = Court(PROPER)
    # a side-A player facing the net (towards +y) has +x on the right: on screen, to the right
    left, right = c.to_image(np.array([[1.0, 2.0], [5.0, 2.0]]))
    assert right[0] > left[0]


def test_players_keep_their_numbers_when_clicked_the_other_way():
    from types import SimpleNamespace

    from nitobad.tracker import initial_players

    def people(court):
        feet = np.array([[500.0, 850.0], [1300.0, 850.0], [800.0, 350.0], [1100.0, 350.0]])
        pts = court.to_court(feet)
        return [
            SimpleNamespace(court=p, conf=0.9, bbox=np.array([f[0] - 40, f[1] - 200, f[0] + 40, f[1]]))
            for p, f in zip(pts, feet)
        ]

    proper, mirrored = Court(PROPER), Court(PROPER[[1, 0, 3, 2]])
    assert not proper.mirrored and mirrored.mirrored
    a = initial_players(people(proper), 2, proper.mirrored)
    b = initial_players(people(mirrored), 2, mirrored.mirrored)
    # players are numbered left to right as the corners were clicked (that is how the user
    # named them in the preview): reversed click order, reversed numbering, same people
    ia = [i for _, i in a]
    assert [i for _, i in b] == [ia[1], ia[0], ia[3], ia[2]]
