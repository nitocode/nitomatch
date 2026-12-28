"""The camera of a table tennis match: it turns, it zooms, it changes its place between two games, and other pictures
are shown in between."""

import cv2
import numpy as np
import pytest

from nitomatch.sports.table_tennis.steady import MOST_VIEWS, Steady

W, H = 1280, 720
TABLE = np.array([[461.0, 349.0], [433.0, 438.0], [847.0, 440.0], [818.0, 349.0]])


def hall(seed: int = 3) -> np.ndarray:
    """Boards and marks all around."""
    rng = np.random.default_rng(seed)
    im = np.full((H, W, 3), 60, np.uint8)
    for x, y, a, b in zip(*(rng.integers(lo, hi, 500) for lo, hi in ((0, W), (0, H), (4, 26), (4, 16)))):
        cv2.rectangle(im, (int(x), int(y)), (int(x + a), int(y + b)), [int(v) for v in rng.integers(0, 230, 3)], -1)
    return cv2.GaussianBlur(im, (3, 3), 0)


def with_table(im: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The table: dark, a white border inside its corners."""
    c = np.round(corners * 16).astype(np.int32)
    middle = corners.mean(axis=0)
    inside = np.round((middle + (corners - middle) * [0.985, 0.94]) * 16).astype(np.int32)
    out = im.copy()
    around = np.round((middle + (corners - middle) * 1.12)).astype(np.int32)
    cv2.fillConvexPoly(out, around, (45, 45, 45))
    cv2.fillConvexPoly(out, c, (240, 240, 240), cv2.LINE_AA, 4)
    cv2.fillConvexPoly(out, inside, (50, 45, 40), cv2.LINE_AA, 4)
    return out


def zoomed(k: float, dx: float = 12.0, dy: float = -7.0) -> np.ndarray:
    return np.array([[k, 0, W / 2 * (1 - k) + dx], [0, k, H / 2 * (1 - k) + dy], [0, 0, 1.0]])


def put(M: np.ndarray, p: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float64(p)[None], M)[0]


def seen_by(M: np.ndarray, im: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(im, M, (W, H), borderMode=cv2.BORDER_REFLECT)


@pytest.fixture(scope="module")
def reference():
    return with_table(hall(), TABLE)


@pytest.mark.parametrize("k", [0.85, 0.9, 1.1, 1.15])
def test_a_zoom_is_followed(reference, k):
    eye, M = Steady(reference, TABLE), zoomed(k)
    got = eye.find(seen_by(M, reference))
    assert got is not None
    assert np.linalg.norm(put(got, TABLE) - put(M, TABLE), axis=1).max() < 1.5


def moved(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hall seen a little smaller, much of what is around the table changed (lit boards, another height of the
    camera), and the table some pixels away from where the hall puts it. Its corners, the picture."""
    M = zoomed(0.9)
    im = seen_by(M, hall())
    x0, y0, x1, y1 = 150, 250, 1130, 550
    im[y0:y1, x0:x1] = seen_by(M, hall(8))[y0:y1, x0:x1]
    corners = put(M, TABLE) + [[-2, -3], [-3, 4], [3, 4], [2, -3]]
    return corners, with_table(im, corners)


def test_a_camera_that_changed_its_place(reference):
    """The scenery no longer moves as one: the table itself says where it is, and the view is followed from there."""
    eye = Steady(reference, TABLE)
    corners, frame = moved(reference)
    got = eye.find(frame)
    assert got is not None and len(eye.views) == 2
    assert np.linalg.norm(put(got, TABLE) - corners, axis=1).max() < 1.5
    turn = np.array([[1, 0, 6.0], [0, 1, -3.0], [0, 0, 1]])
    got = eye.find(seen_by(turn, frame))
    assert got is not None and len(eye.views) == 2  # the same place: no other reference
    assert np.linalg.norm(put(got, TABLE) - put(turn, corners), axis=1).max() < 1.5
    # and back to the first one
    got = eye.find(reference)
    assert got is not None and np.linalg.norm(put(got, TABLE) - TABLE, axis=1).max() < 1.5


def test_another_view_is_refused(reference):
    eye = Steady(reference, TABLE)
    banner = (slice(600, 700), slice(40, 400))  # the banner of the television stays in its place on every picture
    for other in (hall(21), with_table(hall(22), TABLE), np.full((H, W, 3), 90, np.uint8)):
        other = other.copy()
        other[banner] = reference[banner]
        assert eye.find(other) is None
    # the hall without the table where it should be
    assert Steady(reference, TABLE)._elsewhere(hall(), eye._gray(hall()), np.eye(3)) is None
    assert len(eye.views) == 1 <= MOST_VIEWS
