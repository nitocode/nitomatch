"""What the goalkeeper's body did: the dives, the blocks, the jumps, read from their posture alone.

No ball is needed for it, and no marked goal: a goalkeeper who goes to ground was beaten or made a save, and that
is where the analysis starts from on every kind of video (the ball of a shot from 25 m is a few blurred pixels).

A goalkeeper is "up" while they stand as tall as usual with the trunk where it usually points, "down" when they
are lying or folded (`Body.tall`, `Body.lean`). Going down is a move:

- a *dive* when the body went sideways (DIVE_M) or the trunk ended across (DIVE_LEAN);
- a *block* when it went down where it stood: the spread or the knee of a one-on-one, a ball smothered at the
  feet, low hands on a shot along the ground.

Staying up, a *jump* is the body rising (JUMP_M) with a hand above the head: a high ball caught, punched or
tipped over.

Each move is timed (`start`: the body starts moving; `landed`: it comes to rest; `up`: standing again) and
measured in metres at the goalkeeper's own scale: how far the body went, how far and how high the furthest hand
got. A replay of the same move, played again by the editing, is found by its pixels: the same body at the same
places of the image (`replays`).
"""

from __future__ import annotations

import numpy as np

from .keeper import ANKLES, WRISTS, Body

UP_TALL, DOWN_TALL = 0.72, 0.56  # as a share of the goalkeeper's height: standing from, lying or folded under
UP_LEAN, DOWN_LEAN = 35.0, 55.0  # degrees from the usual trunk: standing under, lying from
UP_S = 0.7  # a move is over when the goalkeeper has been standing again for this long
SHORT_S = 0.12  # a time down shorter than this is the detector's doubt
MOVING = 0.9  # m/s: the move starts when the body goes faster than this...
BEFORE_S = 1.2  # ...looked for this long before it is down
REST = 1.0  # m/s: landed when the body is slower than this...
LAND_S = 0.9  # ...or this long after it went down
DIVE_M = 0.5  # sideways, from which going down is a dive
DIVE_LEAN = 65.0  # ...or the trunk this far across
LENS = 0.35  # a box this share of the image is someone at the lens (setting the camera), not a move
JUMP_M = 0.25  # the body rises this much above where it was...
JUMP_BASE_S = 0.8  # ...this long before
JUMP_HAND_M = 0.15  # ...with a hand this far above the head...
FOLDING = 0.92  # standing: at least this share of the usual height
STRETCHED = 1.12  # ...or the body this much longer than when standing (the arms above it)
REPLAY = 0.12  # the same move again: its path is this close to the first (share of the body's size)...
REPLAY_POINTS = 4  # ...compared at this many moments, from going down to landed
REPLAY_S = 30.0  # ...and it comes at most this long after


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def posture(body: Body) -> np.ndarray:
    """Each frame's state: 1 up, -1 down, as it was before when in between or unseen (0 until first known)."""
    n = len(body.t)
    state = np.zeros(n, np.int8)
    with np.errstate(invalid="ignore"):
        down = (body.tall < DOWN_TALL) | (body.lean > DOWN_LEAN)
        up = (body.tall > UP_TALL) & ~(body.lean > UP_LEAN)
    down &= np.isfinite(body.tall)
    current = 0
    for i in range(n):
        if down[i]:
            current = -1
        elif up[i]:
            current = 1
        state[i] = current
    return state


def _axes(body: Body) -> tuple[np.ndarray, np.ndarray]:
    """The unit directions "up" and "to the right of the image" for this view."""
    up = body.upright / max(float(np.linalg.norm(body.upright)), 1e-9)
    return up, np.array([-up[1], up[0]])


def _first(flags: np.ndarray, start: int, stop: int, default: int) -> int:
    hits = np.flatnonzero(flags[start:stop])
    return start + int(hits[0]) if len(hits) else default


def _hand(body: Body, start: int, a: int, b: int, floor: np.ndarray) -> dict:
    """The furthest a hand got from where the body started, between frames a and b: sideways (metres, to the
    right of the image) and how high above the floor it was then."""
    up, right = _axes(body)
    best = None
    for i in range(a, b):
        for wrist in WRISTS:
            point = body.points[i, wrist]
            if not np.isfinite(point).all() or not np.isfinite(body.scale[i]):
                continue
            side = float((point - body.centre[start]) @ right) / body.scale[i]
            high = float((point - floor) @ up) / body.scale[i]
            if best is None or abs(side) > abs(best[0]):
                best = (side, high, i)
    if best is None:
        return {}
    return {"reach_m": round(best[0], 2), "reach_height_m": round(max(0.0, best[1]), 2), "reach_frame": best[2]}


def _floor(body: Body, at: int) -> np.ndarray:
    """Where the goalkeeper's feet are on frame `at` (the lower ankle; the bottom of the box when unseen)."""
    up, _ = _axes(body)
    ankles = body.points[at, list(ANKLES)]
    ankles = ankles[np.isfinite(ankles).all(axis=1)]
    if len(ankles):
        return ankles[np.argmin(ankles @ up)]
    box = body.box[at]
    return np.array([(box[0] + box[2]) / 2, box[3]])


def _rise(body: Body, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much higher the body is than a moment before (metres, NaN when unknown), and the frames where the
    goalkeeper is in the air for a high ball: risen by JUMP_M, a hand above the head, still upright."""
    t, n = body.t, len(body.t)
    up, _ = _axes(body)
    step = float(np.median(np.diff(t)))
    lag = max(1, int(round(JUMP_BASE_S / step)))
    with np.errstate(invalid="ignore"):
        height = (body.centre @ up) / body.scale  # metres along "up" (grows going up)
    rise = np.full(n, np.nan)
    for i in range(lag, n):
        before = height[max(0, i - lag) : max(1, i - lag // 3)]
        before = before[np.isfinite(before)]
        if len(before) >= 3:
            rise[i] = height[i] - np.median(before)
    head = body.points[:, 0] @ up  # the nose
    hands = np.fmax(body.points[:, WRISTS[0]] @ up, body.points[:, WRISTS[1]] @ up)
    with np.errstate(invalid="ignore"):
        above = (hands - head) / body.scale >= JUMP_HAND_M
        high = (rise >= JUMP_M) & (above | (body.tall >= STRETCHED)) & (state == 1)
    return rise, high


def moves(body: Body, image: tuple[int, int]) -> list[dict]:
    """The goalkeeper's dives, blocks and jumps in a sequence, in time order. `image`: its width and height."""
    t, n = body.t, len(body.t)
    if n < 5:
        return []
    state = posture(body)
    up, right = _axes(body)
    step = float(np.median(np.diff(t)))
    rise, high = _rise(body, state)
    down = state == -1
    # a move lasts until the goalkeeper has been standing again for UP_S
    merged: list[list[int]] = []
    for a, b in _runs(down | high):
        if merged and t[a] - t[merged[-1][1] - 1] <= UP_S:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    area = image[0] * image[1]
    found = []
    for a, b in merged:
        went_down, jumped = bool(down[a:b].any()), bool(high[a:b].any())
        if t[b - 1] - t[a] + step < SHORT_S:
            continue
        # standing before it, somewhere in the second before: else the sequence starts on someone lying down
        back = max(0, a - int(round(BEFORE_S / step)))
        if a == 0 or not (state[back:a] == 1).any():
            continue
        box = body.box[max(back, a - 3)]
        if np.isfinite(box).all() and (box[2] - box[0]) * (box[3] - box[1]) > LENS * area:
            continue
        # the start of the move: after the last calm moment before it
        with np.errstate(invalid="ignore"):
            calm = body.speed[back:a] <= MOVING
        still = np.flatnonzero(calm & (state[back:a] == 1))
        start = back + int(still[-1]) if len(still) else back
        if start >= a - 2:
            # never fast: went down where they stood. The move starts when the body starts folding
            with np.errstate(invalid="ignore"):
                usual = (body.tall[back:a] >= FOLDING) & ~(body.lean[back:a] > UP_LEAN / 2)
            if usual.any():
                start = back + int(np.flatnonzero(usual)[-1])
        if went_down:  # landed: the body at rest again, on the ground
            first = a + int(np.flatnonzero(down[a:b])[0])
            last = min(n, first + int(round(LAND_S / step)) + 1, b + 1)
            with np.errstate(invalid="ignore"):
                rest = body.seen[first:last] & (body.speed[first:last] < REST)
            landed = first + int(np.flatnonzero(rest)[0]) if rest.any() else min(n - 1, last - 1)
        else:  # back on their feet
            first, landed = a + int(np.nanargmax(rise[a:b])), min(b, n - 1)
        moved = (body.centre[landed] - body.centre[start]) / body.scale[landed]
        if not np.isfinite(moved).all():
            continue
        sideways, dropped = float(moved @ right), float(-(moved @ up))
        with np.errstate(invalid="ignore"):
            leans = body.lean[a:b]
            lean = float(np.nanmax(leans)) if np.isfinite(leans).any() else float("nan")
            speeds = body.speed[start : landed + 1]
            fastest = float(np.nanmax(speeds)) if np.isfinite(speeds).any() else float("nan")
        floor = _floor(body, start)
        hand = _hand(body, start, start, min(n, landed + int(round(0.2 / step)) + 1), floor)
        if went_down:
            across = np.isfinite(lean) and lean >= DIVE_LEAN and abs(sideways) >= 0.25
            kind = "dive" if abs(sideways) >= DIVE_M or jumped or across else "block"
        else:
            kind = "jump"
        reach = hand.get("reach_m", sideways)
        towards = sideways if kind == "dive" else (reach if abs(reach) >= 0.3 else 0.0)
        if kind == "jump":  # how high the hands went
            tops = (
                np.fmax(body.points[a:b, WRISTS[0]] @ up, body.points[a:b, WRISTS[1]] @ up) - floor @ up
            ) / body.scale[a:b]
            if np.isfinite(tops).any():
                hand["reach_height_m"] = round(float(np.nanmax(tops)), 2)
            towards = sideways if abs(sideways) >= 0.5 else 0.0
        found.append(
            {
                "kind": kind,
                "start": int(body.frame[start]),
                "down": int(body.frame[first]),
                "landed": int(body.frame[landed]),
                "up": int(body.frame[b]) if b < n else None,
                "start_s": round(float(t[start]), 3),
                "landed_s": round(float(t[landed]), 3),
                "move_s": round(float(t[landed if went_down else first] - t[start]), 2),
                "recovery_s": round(float(t[b] - t[landed]), 2) if b < n and went_down else None,
                "sideways_m": round(sideways, 2),
                "dropped_m": round(dropped, 2),
                "speed_ms": round(fastest, 1) if np.isfinite(fastest) else None,
                "lean_deg": round(lean) if np.isfinite(lean) else None,
                "image_side": "right" if towards > 0 else "left" if towards < 0 else "centre",
                "airborne": jumped,
                **hand,
            }
        )
    return found


def path_of(body: Body, down: int, landed: int, points: int = REPLAY_POINTS) -> np.ndarray | None:
    """Where the goalkeeper's box was at `points` moments between two frames of the video (going down, landed):
    (points, 4), or None when they are unseen there."""
    a, b = np.searchsorted(body.frame, [down, landed])
    b = min(max(b, a + 1), len(body.frame) - 1)
    if b <= a:
        return None
    at = np.linspace(a, b, points).round().astype(int)
    boxes = body.box[at]
    return boxes if np.isfinite(boxes).all() else None


def same_move(first: np.ndarray, second: np.ndarray) -> bool:
    """Are two paths (see `path_of`) the same pixels, as a replay shows them? Two dives of a match never are:
    the goalkeeper would have to land twice on the same spot of the image, to a hand's width."""
    size = float(np.mean(np.sqrt((first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1]))))
    return float(np.abs(first - second).mean()) <= REPLAY * max(size, 1.0)
