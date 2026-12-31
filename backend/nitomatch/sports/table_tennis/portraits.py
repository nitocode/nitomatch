"""Who stands at which end when the match starts, shown before the analysis so that each name is given to a face.

The score is kept by side, A or B, and somebody has to say which of them plays from which end. Asked in words, the
question is easy to get wrong, and the whole match then goes to the wrong player. So the first minute of the part to
analyse is looked at, and the two players are proposed: the names are written under their pictures.

How the pictures are chosen is every racket sport's (nitobad/portraits.py); who plays in one is told here, from the table.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import cv2
import numpy as np

from nitobad.detect import Detection
from nitobad.portraits import (  # noqa: F401 (what the others read here)
    AT_S,
    FACES_S,
    FACES_WITHIN_S,
    FACING,
    SAME_VIEW,
    SHAPE,
    Seen,
    alike,
    best_faces,
    facing,
    first_pair,
    framed,
)

from .camera import Camera, orient
from .players import on_floor, place_worth
from .table import Table

WIDEST = 1280  # pixels: enough to find the players, who are the largest people of the picture
PLAYER = 0.25  # of `players.place_worth`: less is nobody's place
CLEAR = 0.6  # ... from here a player, when nobody else at that end is worth more than
RIVAL = 0.5  # ... this share of it: no other picture is needed


def _placed(people: list[Detection], cam: Camera) -> None:
    for d, p in zip(people, on_floor(cam, [d.foot_img for d in people]) if people else ()):
        d.court = p


def _at(people: list[Detection], end: int) -> tuple[Detection, float, bool] | None:
    """The player of that end among people placed on the floor, how sure that is, and whether it is clear."""
    by_worth = sorted(((place_worth(d, end), i) for i, d in enumerate(people)), reverse=True)
    if not by_worth or by_worth[0][0] < PLAYER:
        return None
    best, i = by_worth[0]
    rival = by_worth[1][0] if len(by_worth) > 1 else 0.0
    return people[i], best - rival / 2, bool(best >= CLEAR and rival <= RIVAL * best)


def pair(people: list[Detection], cam: Camera) -> Seen | None:
    """The player at each end of the table among the people of a picture, or None when one is missing."""
    _placed(people, cam)
    near, far = _at(people, 0), _at(people, 1)
    if near is None or far is None or near[0] is far[0]:
        return None
    return Seen((near[0], far[0]), min(near[1], far[1]), near[2] and far[2])


def search(
    picture: Callable[[float], np.ndarray],
    find: Callable[[np.ndarray], list[Detection]],
    corners: Iterable,
    corners_t: float,
    start: float,
    end: float,
    refused: Iterable[float] = (),
) -> dict | None:
    """{"t", "clear", "players": {"t", "box"} of the one at end 0, then at end 1}, or None. `picture(t)`: that of the
    video at `t`; `find`: the people of a picture; `corners`: the table's, on the picture at `corners_t`; `box`: what to
    show of the picture at `t`."""
    first = picture(corners_t)
    k, cam = _seen_from(first, corners)
    best = first_pair(picture, first, lambda img: pair(find(_reduced(img, k)), cam), start, end, refused)
    if best is None:
        return None
    t, got = best
    return {"t": t, "clear": got.clear, "players": [_shown(d, t, k) for d in got.people]}


def faces(
    picture: Callable[[float], np.ndarray],
    pictures: Callable[[list[float]], Iterable[np.ndarray]],
    find: Callable[[np.ndarray], list[Detection]],
    corners: Iterable,
    corners_t: float,
    start: float,
    end: float,
    found_t: float,
    refused: Iterable[float] = (),
) -> dict | None:
    """The two players that `search` found in the picture at `found_t`, each in the picture where the face is seen best:
    same answer, or None when they are not there. `pictures(times)`: those of the video at these times, in order."""
    k, cam = _seen_from(picture(corners_t), corners)
    first = picture(found_t)
    known = pair(find(_reduced(first, k)), cam)
    if known is None:
        return None

    def among(img):
        people = find(_reduced(img, k))
        _placed(people, cam)
        return [[got[0]] if got and got[2] else [] for got in (_at(people, 0), _at(people, 1))]

    best = best_faces(pictures, first, known, among, start, end, found_t, refused, FACES_WITHIN_S)
    return {"t": found_t, "clear": known.clear, "players": [_shown(d, t, k) for t, d in best]}


def _shown(d: Detection, t: float, k: float) -> dict:
    return {"t": t, "box": [round(v / k, 1) for v in framed(d)]}


def _seen_from(first: np.ndarray, corners: Iterable) -> tuple[float, Camera]:
    """How much the pictures are reduced, and the camera, from the picture the corners were placed on."""
    k = min(1.0, WIDEST / first.shape[1])
    return k, _camera(_reduced(first, k), np.asarray(corners, float) * k)


def _reduced(img: np.ndarray, k: float) -> np.ndarray:
    return img if k == 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)


def _camera(img: np.ndarray, corners: np.ndarray) -> Camera:
    h, w = img.shape[:2]
    table = Table(orient(corners, w, h, img))
    return Camera.calibrate(table, w, h, img)
