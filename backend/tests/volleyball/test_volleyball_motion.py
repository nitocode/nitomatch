"""How the camera moved (motion.py), on drawn pictures: what a broadcast lays over its pictures is not taken for
the hall."""

import cv2
import numpy as np

from nitomatch.sports.volleyball import motion

W, H = 960, 540


def hall(seed: int) -> np.ndarray:
    """A textured picture of somewhere: blocks of random grey, blurred a little."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (H // 12, W // 12), np.uint8)
    picture = cv2.resize(small, (W, H), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(cv2.GaussianBlur(picture, (3, 3), 0), cv2.COLOR_GRAY2BGR)


def with_score(picture: np.ndarray, home: int = 3) -> np.ndarray:
    """The channel's score box, at the same place on every picture."""
    out = picture.copy()
    cv2.rectangle(out, (200, 460), (760, 520), (30, 30, 30), -1)
    for k, word in enumerate(("PARTAIN", "HOLTING", "SETS")):
        cv2.putText(out, word, (215 + 190 * k, 500), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 240), 2)
    cv2.putText(out, str(home), (720, 505), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 140, 255), 3)
    return out


def test_the_score_box_of_a_broadcast_is_found_and_a_still_camera_has_none():
    pictures = [with_score(hall(seed), home=seed % 3) for seed in range(12)]
    mask = motion.overlays(pictures)
    assert mask is not None and mask.shape == (H, W)
    assert mask[470:515, 215:700].mean() > 0.5  # the box's letters
    assert mask[:400].mean() < 0.01  # not the hall
    still = [with_score(hall(1)) for _ in range(12)]  # a camera that never moves: the hall stays too
    assert motion.overlays(still) is None
    assert motion.overlays([hall(seed) for seed in range(12)]) is None  # no overlay at all


def views_found(pictures: list[np.ndarray], overlay=None) -> list[int]:
    follower = motion.Follower(W, H, overlay)
    for number, picture in enumerate(pictures):
        follower.add(number, picture)
    view, _, _ = motion.views(follower.result())
    return view.tolist()


def test_two_cameras_showing_the_same_score_stay_two_views():
    one, other = with_score(hall(1)), with_score(hall(2))
    pictures = [one] * 8 + [other] * 8
    mask = motion.overlays([with_score(hall(seed)) for seed in range(12)])
    for overlay in (mask, None):  # without the mask, looking at the pictures tells them apart
        view = views_found(pictures, overlay)
        assert view[:8] == [0] * 8 and len(set(view[8:])) == 1 and view[8] not in (-1, 0)


def test_a_camera_that_pans_stays_one_view():
    big = cv2.resize(hall(3), (W * 2, H * 2))
    pictures = [with_score(big[100 : 100 + H, dx : dx + W]) for dx in range(0, 160, 10)]
    view = views_found(pictures)
    assert view == [0] * len(pictures)
