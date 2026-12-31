"""Who plays from which end when the match starts, shown before the analysis so that each name is written under a face.

The score is kept by side, A or B, and somebody has to say which of them plays from the camera's end. Asked in words, the
question is easy to get wrong, and the whole match then goes to the wrong player. So the first minute of the part to
analyse is looked at, and the players are proposed end by end: one each in singles, two in doubles.

How the pictures are chosen is every racket sport's (nitobad/portraits.py); who plays in one is told here, from the court.
The far players are small: they are looked for once more in zooms on their half, as the analysis does (detect.py), and
shown whole, their outfit telling more than their face. Padel runs this very file, on its own court.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from nitobad.detect import Detection
from nitobad.portraits import SHOWN, Seen, best_faces, first_pair, framed
from nitobad.tracker import merge_detections

from .court import LENGTH, NET_Y, PADEL, WIDTH, Court
from .detect import TILE_IMGSZ, far_box, sweep_tiles

HEIGHT_M = 1.8  # a standing player
PLAYER = 0.25  # of `worth`: less is nobody's place
CLEAR = 0.6  # ... from here a player, when nobody else at that end is worth more than
RIVAL = 0.5  # ... this share of it: no other picture is needed
SURE = 0.65 if PADEL else 0.5  # of the detector's confidence: a far tennis player is rarely surer
# where a player may stand: metres outside the sidelines and behind the baseline that count little by little less. In
# padel the public sits right behind the glass, where nobody plays from
ASIDE_M, BEHIND_M, BEHIND_FREE_M = (0.7, 0.4, 0.1) if PADEL else (2.0, 2.5, 4.5)
AT_NET_M = 3.0  # beside the net, outside the lines: an umpire, a bench
SMALL = 160  # pixels: a player less tall is shown whole
CLOSER_M = 12.0  # metres of the far baseline a zoom covers: this runs on a processor too, where each one is long
SAME_BODY = 0.7  # of the smaller box inside the other: two boxes of one person
WITHIN_S = 25.0  # of waiting for the players: what is seen so far is then proposed
STILL = 0.5  # of `alike`: the court is where its corners were placed

# the people of several pictures, looked for at this size (None: the detector's own)
Find = Callable[[list[np.ndarray], int | None], list[list[Detection]]]


def worth(d: Detection, end: int, court: Court) -> float:
    """How much somebody of the picture is where a player of that end stands, 0..1. Their `court` place is known."""
    x, y = map(float, d.court)
    if (y < NET_Y) != (end == 0) or not np.isfinite((x, y)).all():
        return 0.0
    aside = max(0.0, -x, x - WIDTH)
    behind = max(0.0, (-y if end == 0 else y - LENGTH) - BEHIND_FREE_M)
    if aside > 4 * ASIDE_M or behind > 4 * BEHIND_M:
        return 0.0
    tall = float(d.bbox[3] - d.bbox[1]) / max(1e-6, HEIGHT_M * across(court, x, y))
    if not 0.45 < tall < 1.7:  # somebody nearer or further than the floor under their feet says: they are not on it
        return 0.0
    w = min(1.0, float(d.conf) / SURE) * float(np.exp(-((aside / ASIDE_M) ** 2) - (behind / BEHIND_M) ** 2))
    return 0.3 * w if aside > 0.3 and abs(y - NET_Y) < AT_NET_M else w


def across(court: Court, x: float, y: float) -> float:
    """Pixels per metre across the court there: about those of somebody's height."""
    a, b = court.to_image(np.array([[x - 0.5, y], [x + 0.5, y]]))
    return float(np.linalg.norm(b - a))


def people_of(img: np.ndarray, court: Court, find: Find, count: int = 1, closer: bool = True) -> list[Detection]:
    """The people of a picture with their place on the court. `closer`: the far half is looked at in zooms too, when its
    `count` players are not clear without."""
    people = _placed(find([img], None)[0], court)
    if not closer:
        return people
    seen = _at(people, 1, court, count)
    return people if seen and seen[2] else _placed(_closer(img, people, court, find), court)


def _placed(people: list[Detection], court: Court) -> list[Detection]:
    for d in people:
        d.court = court.to_court(d.foot_img[None])[0]
    return people


def _closer(img: np.ndarray, people: list[Detection], court: Court, find: Find) -> list[Detection]:
    """Those people, with what zooms on the far half show of them and of others."""
    h, w = img.shape[:2]
    far = far_box(court, w, h)
    if far is not None:
        tw = int(np.clip(CLOSER_M * across(court, WIDTH / 2, LENGTH), 96, w))
        tiles = sweep_tiles(far, tw, min(h, round(tw * 3 / 4)), w, h)
        closer = find([img[y0:y1, x0:x1] for x0, y0, x1, y1 in tiles], TILE_IMGSZ)
        whole = []
        for (x0, y0, x1, y1), dets in zip(tiles, closer):
            for d in dets:
                bx0, _, bx1, by1 = d.bbox
                # cut by the zoom's edge and not the picture's: seen whole in the next one, or in the picture
                if (bx0 <= 2 and x0 > 0) or (bx1 >= x1 - x0 - 2 and x1 < w) or (by1 >= y1 - y0 - 2 and y1 < h):
                    continue
                d.bbox = d.bbox + np.array([x0, y0, x0, y0], float)
                d.kpts[:, :2] += np.array([x0, y0], np.float32)
                d.foot_img = d.foot_img + np.array([x0, y0], float)
                whole.append(d)
        for d in whole:  # two zooms overlap: each person once
            people = merge_detections([people], {0: [d]})[0]
    return people


def _same(a: Detection, b: Detection) -> bool:
    """Two boxes of one person: one is nearly inside the other."""
    x0, y0 = np.maximum(a.bbox[:2], b.bbox[:2])
    x1, y1 = np.minimum(a.bbox[2:], b.bbox[2:])
    least = min(float(np.prod(d.bbox[2:] - d.bbox[:2])) for d in (a, b))
    return max(0.0, x1 - x0) * max(0.0, y1 - y0) > SAME_BODY * max(1.0, least)


def _at(people: list[Detection], end: int, court: Court, count: int) -> tuple[list[Detection], float, bool] | None:
    """The `count` players of that end, from left to right in the picture, how sure that is, and whether it is clear."""
    by_worth: list[tuple[float, Detection]] = []
    for w, i in sorted(((worth(d, end, court), i) for i, d in enumerate(people)), reverse=True):
        if not any(_same(people[i], d) for _, d in by_worth):
            by_worth.append((w, people[i]))
    if len(by_worth) < count or by_worth[count - 1][0] < PLAYER:
        return None
    last = by_worth[count - 1][0]
    rival = by_worth[count][0] if len(by_worth) > count else 0.0
    them = sorted((d for _, d in by_worth[:count]), key=lambda d: float(d.bbox[0] + d.bbox[2]))
    return them, last - rival / 2, bool(last >= CLEAR and rival <= RIVAL * last)


def seen_in(people: list[Detection], court: Court, count: int) -> Seen | None:
    """The players of a picture, those of the camera's end first, or None when one is missing."""
    near, far = _at(people, 0, court, count), _at(people, 1, court, count)
    if near is None or far is None:
        return None
    return Seen((*near[0], *far[0]), min(near[1], far[1]), near[2] and far[2])


def search(
    picture: Callable[[float], np.ndarray],
    find: Find,
    court: Court,
    corners_t: float,
    start: float,
    end: float,
    refused: Iterable[float] = (),
    count: int = 1,
) -> dict | None:
    """{"t", "clear", "players": [{"t", "box", "end"}]}, or None: `count` players at the camera's end (0), then as many
    at the other (1). `picture(t)`: that of the video at `t`; `court`: from the corners on the picture at `corners_t`;
    `box`: what to show of the picture at `t`."""

    def read(img):
        return seen_in(people_of(img, court, find, count), court, count)

    best = first_pair(picture, picture(corners_t), read, start, end, refused, WITHIN_S, STILL)
    if best is None:
        return None
    t, got = best
    return _answer(t, got.clear, [(t, d) for d in got.people], count)


def faces(
    picture: Callable[[float], np.ndarray],
    pictures: Callable[[list[float]], Iterable[np.ndarray]],
    find: Find,
    court: Court,
    start: float,
    end: float,
    found_t: float,
    refused: Iterable[float] = (),
    count: int = 1,
) -> dict | None:
    """The players that `search` found in the picture at `found_t`, each in the picture where the face is seen best: same
    answer, or None when they are not there. `pictures(times)`: those of the video at these times, in order."""
    first = picture(found_t)
    known = seen_in(people_of(first, court, find, count), court, count)
    if known is None:
        return None

    def among(img):
        people = people_of(img, court, find, count, closer=False)  # a face that needs a zoom would not be told
        out = []
        for e in (0, 1):
            got = _at(people, e, court, count)
            out += [got[0] if got and got[2] else []] * count
        return out

    best = best_faces(pictures, first, known, among, start, end, found_t, refused)
    return _answer(found_t, known.clear, best, count)


def _answer(t: float, clear: bool, people: list[tuple[float, Detection]], count: int) -> dict:
    players = []
    for k, (at, d) in enumerate(people):
        small = float(d.bbox[3] - d.bbox[1]) < SMALL
        players.append({"t": at, "box": framed(d, 1.12 if small else SHOWN), "end": k // count})
    return {"t": t, "clear": clear, "players": players}
