"""Who stands at which end when the match starts, shown before the analysis so that each name is given to a face.

The score is kept by side, A or B, and somebody has to say which of them plays from which end. Asked in words, the
question is easy to get wrong, and the whole match then goes to the wrong player. So the first minute of the part to
analyse is looked at, and the two players are proposed: the names are written under their pictures.

They are first found in ONE picture: the players change ends after every game, so two pictures could show the same person
twice. And it is the earliest one that shows them well, as this is about who stands where at the start.

The camera being behind one of them, that picture often shows a back. So a face is then looked for in the pictures that
follow, for each of the two apart: somebody at the same end, whose outfit is that of the player found there and not the
other's, which a change of ends would show.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from nitobad.detect import Detection, appearance_distance

from .camera import Camera, orient
from .players import on_floor, place_worth
from .table import Table

AT_S = (2.0, 8.0, 14.0, 20.0, 27.0, 35.0, 45.0, 58.0)  # after the start: the pictures looked at, in this order
SAME_S = 0.5  # a picture refused, and one this close to it, show the same thing
WIDEST = 1280  # pixels: enough to find the players, who are the largest people of the picture
PLAYER = 0.25  # of `players.place_worth`: less is nobody's place
CLEAR = 0.6  # ... from here a player, when nobody else at that end is worth more than
RIVAL = 0.5  # ... this share of it: no other picture is needed
SHOWN = 0.5  # of a person's height: down to the waist, where a face and an outfit are told
ABOVE = 0.13  # of it: from the top of what is shown to the nose
SHAPE = 0.8  # width over height of what is shown
SAME_VIEW = (
    0.35  # of `alike`, with the picture the table is confirmed on: less is another camera's (0.8 for a still one)
)

FACES_S = 90.0  # after the start: how long a face is looked for
FACES_EVERY_S = 2.0
FACES_WITHIN_S = 15.0  # of waiting: the best seen so far is then kept
FACING = 0.93  # of `facing`: no other picture is needed
SAME_PLACE = 0.6  # of `alike`, with the picture the players were found in: the ends are still where they were
OUTFIT = 0.05  # how much closer an outfit must be to the player's own than to the other's (`appearance_distance`)
SAME_OUTFIT = 0.62  # ... and how far from it at most
NOSE, L_EYE, R_EYE, L_SHO, R_SHO, L_HIP, R_HIP = 0, 1, 2, 5, 6, 11, 12


@dataclass
class Pair:
    """The two players of a picture, end 0 first."""

    people: tuple[Detection, Detection]
    sure: float  # 0..1, of the less sure of the two
    clear: bool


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


def pair(people: list[Detection], cam: Camera) -> Pair | None:
    """The player at each end of the table among the people of a picture, or None when one is missing."""
    _placed(people, cam)
    near, far = _at(people, 0), _at(people, 1)
    if near is None or far is None or near[0] is far[0]:
        return None
    return Pair((near[0], far[0]), min(near[1], far[1]), near[2] and far[2])


def facing(d: Detection) -> float:
    """How well somebody's face is seen, 0 (from behind, from the side) to 1 (from the front, standing straight)."""
    nose, left, right = d.kpts[NOSE], d.kpts[L_EYE], d.kpts[R_EYE]
    apart, tall = float(left[0] - right[0]), float(d.bbox[3] - d.bbox[1])
    if apart <= 0 or tall <= 0:  # somebody who faces us has the left eye on the right of the picture
        return 0.0
    turned = abs(float(nose[0]) - float(left[0] + right[0]) / 2) / apart
    trunk = float(d.kpts[[L_HIP, R_HIP], 1].mean() - d.kpts[[L_SHO, R_SHO], 1].mean()) / tall  # short: bent over
    seen = float(min(nose[2], left[2], right[2]))
    return seen * min(1.0, max(0.0, 1.3 - turned)) * min(1.0, apart / tall / 0.03) * min(1.0, max(0.0, trunk) / 0.22)


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """How much two pictures show the same scenery, whatever the light and the people: 1 the same, about 0 another view."""
    seen = []
    for img in (a, b):
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 72), interpolation=cv2.INTER_AREA)
        small = small.astype(np.float32)
        seen.append(cv2.GaussianBlur(small, (0, 0), 1) - cv2.GaussianBlur(small, (0, 0), 6))
    x, y = (s - s.mean() for s in seen)
    size = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum()) / size if size > 1e-3 else 1.0


def framed(d: Detection) -> list[float]:
    """What to show of somebody: [x, y, width, height] in the picture's pixels, always of the same shape."""
    x0, y0, x1, y1 = map(float, d.bbox)
    tall = y1 - y0
    h = SHOWN * tall
    w = SHAPE * h
    head = d.kpts[:5]  # nose, eyes, ears: somebody who leans has the head beside the middle of the box
    seen = head[head[:, 2] > 0.4]
    if not len(seen):
        return [round(v, 1) for v in ((x0 + x1 - w) / 2, y0 - 0.06 * tall, w, h)]
    x = (float(seen[:, 0].mean()) + (x0 + x1) / 2) / 2
    return [round(v, 1) for v in (x - w / 2, float(seen[:, 1].mean()) - ABOVE * tall, w, h)]


def moments(start: float, end: float) -> list[float]:
    """The times looked at (seconds of the video), in the part to analyse."""
    room = max(0.0, end - start)
    return [start + t for t in AT_S if t < room] or [start + room / 2]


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
    left = [t for t in moments(start, end) if all(abs(t - r) > SAME_S for r in refused)]
    best: tuple[float, Pair] | None = None
    for t in left:
        img = picture(t)
        got = pair(find(_reduced(img, k)), cam) if alike(first, img) >= SAME_VIEW else None
        if got and (best is None or got.clear or got.sure > best[1].sure):
            best = t, got
        if got and got.clear:
            break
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
    best = [(facing(d), found_t, d) for d in known.people]
    times = np.arange(start + FACES_EVERY_S / 2, min(end, start + FACES_S), FACES_EVERY_S).tolist()
    times = [t for t in times if all(abs(t - r) > SAME_S for r in refused)]
    until = time.monotonic() + FACES_WITHIN_S
    for t, img in zip(times, pictures(times)):
        if min(b[0] for b in best) >= FACING or time.monotonic() > until:
            break
        if alike(first, img) < SAME_PLACE:
            continue
        people = find(_reduced(img, k))
        _placed(people, cam)
        for e in (0, 1):
            got = _at(people, e)
            if best[e][0] >= FACING or got is None or not got[2] or facing(got[0]) <= best[e][0]:
                continue
            own, other = (appearance_distance(got[0].app, known.people[i].app) for i in (e, 1 - e))
            if own + OUTFIT < other and own < SAME_OUTFIT:
                best[e] = facing(got[0]), t, got[0]
    return {"t": found_t, "clear": known.clear, "players": [_shown(d, t, k) for _, t, d in best]}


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
