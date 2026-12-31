"""The players at the start of a match, shown before the analysis so that each name is written under a face. Shared by the
racket sports: a sport says who plays in a picture (`Seen`), the rest is here.

They are first found in ONE picture: the players change ends during a match, so two pictures could show the same person
twice. And it is the earliest one that shows them well, as this is about who stands where at the start.

The camera being behind some of them, that picture often shows a back. So a face is then looked for in the pictures that
follow, for each player apart: somebody at the same end, whose outfit is that of the player found there and not another's,
which a change of ends would show.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .detect import Detection, appearance_distance

AT_S = (2.0, 8.0, 14.0, 20.0, 27.0, 35.0, 45.0, 58.0)  # after the start: the pictures looked at, in this order
SAME_S = 0.5  # a picture refused, and one this close to it, show the same thing
SHOWN = 0.5  # of a person's height: down to the waist, where a face and an outfit are told
ABOVE = 0.08  # of it: above the nose, at least
SPARE = 0.1  # of what is shown, at the top: a page may show it in a square, which cuts that much of it
SHAPE = 0.8  # width over height of what is shown
SAME_VIEW = (
    0.35  # of `alike`, with the picture the corners are confirmed on: less is another camera's (0.8 for a still one)
)

FACES_S = 90.0  # after the start: how long a face is looked for
FACES_EVERY_S = 2.0
FACES_WITHIN_S = 15.0  # of waiting: the best seen so far is then kept
FACING = 0.93  # of `facing`: no other picture is needed
SAME_PLACE = 0.6  # of `alike`, with the picture the players were found in: the ends are still where they were
OUTFIT = 0.05  # how much closer an outfit must be to the player's own than to the other's (`appearance_distance`)
SAME_OUTFIT = 0.62  # ... and how far from it at most
NOSE, L_EYE, R_EYE, L_SHO, R_SHO, L_HIP, R_HIP = 0, 1, 2, 5, 6, 11, 12

Picture = Callable[[float], np.ndarray]


@dataclass
class Seen:
    """The players of a picture: those of end 0, then those of end 1; from left to right when an end has two."""

    people: tuple[Detection, ...]
    sure: float  # 0..1, of the least sure of them
    clear: bool  # nobody else could be one of them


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


def framed(d: Detection, shown: float = SHOWN) -> list[float]:
    """What to show of somebody: [x, y, width, height] in the picture's pixels, always of the same shape. `shown`: how
    much of their height, from the head."""
    x0, y0, x1, y1 = map(float, d.bbox)
    tall = y1 - y0
    h = shown * tall
    w = SHAPE * h
    spare = SPARE * h
    head = d.kpts[:5]  # nose, eyes, ears: somebody who leans has the head beside the middle of the box
    seen = head[head[:, 2] > 0.4]
    if not len(seen):
        return [round(v, 1) for v in ((x0 + x1 - w) / 2, y0 - 0.01 * tall - spare, w, h)]
    x = (float(seen[:, 0].mean()) + (x0 + x1) / 2) / 2
    return [round(v, 1) for v in (x - w / 2, float(seen[:, 1].mean()) - ABOVE * tall - spare, w, h)]


def moments(start: float, end: float) -> list[float]:
    """The times looked at (seconds of the video), in the part to analyse."""
    room = max(0.0, end - start)
    return [start + t for t in AT_S if t < room] or [start + room / 2]


def first_pair(
    picture: Picture,
    first: np.ndarray,
    read: Callable[[np.ndarray], Seen | None],
    start: float,
    end: float,
    refused: Iterable[float] = (),
    within: float | None = None,
    same_view: float = SAME_VIEW,
) -> tuple[float, Seen] | None:
    """The players in the earliest picture that shows them well, and its time. `first`: the picture the corners were
    placed on; `read(img)`: who plays in a picture; `within`: seconds of waiting, when a picture is long to read."""
    until = None if within is None else time.monotonic() + within
    best: tuple[float, Seen] | None = None
    for t in moments(start, end):
        if any(abs(t - r) <= SAME_S for r in refused):
            continue
        if until is not None and time.monotonic() > until:
            break
        img = picture(t)
        got = read(img) if alike(first, img) >= same_view else None
        if got and (best is None or got.clear or got.sure > best[1].sure):
            best = t, got
        if got and got.clear:
            break
    return best


def best_faces(
    pictures: Callable[[list[float]], Iterable[np.ndarray]],
    first: np.ndarray,
    known: Seen,
    among: Callable[[np.ndarray], list[list[Detection]]],
    start: float,
    end: float,
    found_t: float,
    refused: Iterable[float] = (),
    within: float = FACES_WITHIN_S,
) -> list[tuple[float, Detection]]:
    """Each player `known` in the picture at `found_t` (`first`), in the picture where the face is seen best: its time and
    the person. `pictures(times)`: those of the video, in order; `among(img)`: for each player, who it could be there."""
    best = [(facing(d), found_t, d) for d in known.people]
    times = np.arange(start + FACES_EVERY_S / 2, min(end, start + FACES_S), FACES_EVERY_S).tolist()
    times = [t for t in times if all(abs(t - r) > SAME_S for r in refused)]
    until = time.monotonic() + within
    for t, img in zip(times, pictures(times)):
        if min(b[0] for b in best) >= FACING or time.monotonic() > until:
            break
        if alike(first, img) < SAME_PLACE:
            continue
        for k, people in enumerate(among(img)):
            for d in people:
                if best[k][0] >= FACING or facing(d) <= best[k][0]:
                    continue
                apart = [appearance_distance(d.app, p.app) for p in known.people]
                own = apart.pop(k)
                if own + OUTFIT < min(apart) and own < SAME_OUTFIT:
                    best[k] = facing(d), t, d
    return [(t, d) for _, t, d in best]
