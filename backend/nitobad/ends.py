"""Players changing ends: between two games, and in the middle of a deciding one.

The tracker (tracker.py) keeps one group of slots for each half of the court: whoever plays there. When the two
sides change ends, the slots of each half go on with the players of the other one. What the players wear says
when it happened: each player's outfit is learnt around the frame where they were named, and from some moment on
the people of one half wear what those of the other half wore. That needs two sides that do not dress alike;
otherwise nothing is changed, and each game is to be analysed on its own.

The rally analysis (events.py) goes on by halves of the court, which is what the shuttle and the camera know;
the score, the names and the statistics follow the people (Analysis.follow_people)."""

from __future__ import annotations

import numpy as np

from .tracker import _hellinger, _iou

LEARN_S = 12.0  # outfits are learnt on this much of clear boxes, the nearest to the frame of the names
MIN_LEARN_S = 1.0  # a player seen less than this (clearly) does not count
MIN_LEAN = 0.12  # a box must on average be this much closer to its own side's outfits than to the other's
CHANGE_COST = 15.0  # seconds of clear evidence a change of ends must explain
QUIET = 0.25  # a second that says less than this (1: as clear as when the outfits were learnt) says nothing


def _clear(dets: list, i: int) -> bool:
    """Nobody else in this box: its colours are its own."""
    return dets[i].app is not None and all(_iou(dets[i].bbox, d.bbox) == 0.0 for k, d in enumerate(dets) if k != i)


def other_ends(all_dets: list[list], assign: np.ndarray, fps: float, init_frame: int) -> np.ndarray | None:
    """(n,) bool: the frames where each side plays in the half the other one had when the players were named; None
    when what they wear does not tell the two sides apart.
    `assign`: what the tracker holds, [slot][frame], the slots of one half first."""
    slots, n = assign.shape
    per_side = slots // 2
    step = max(1, int(round(fps / 5)))
    frames = np.arange(init_frame % step, n, step)
    seen: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(slots)]
    for f in frames:
        dets = all_dets[f]
        for k in range(slots):
            i = assign[k, f]
            if i >= 0 and _clear(dets, i):
                seen[k].append((int(f), np.asarray(dets[i].app, dtype=np.float64)))
    outfits: list[np.ndarray | None] = []
    for s in seen:
        near = sorted(s, key=lambda v: abs(v[0] - init_frame))[: int(LEARN_S * fps / step)]
        outfits.append(np.mean([app for _, app in near], axis=0) if len(near) >= MIN_LEARN_S * fps / step else None)
    halves = [[o for o in outfits[side * per_side : (side + 1) * per_side] if o is not None] for side in (0, 1)]
    if not halves[0] or not halves[1]:
        return None
    # how much closer each box is to the outfits its half began with than to those of the other half
    seconds = int(np.ceil(n / fps))
    total, count, own = np.zeros(seconds), np.zeros(seconds), []
    for k, s in enumerate(seen):
        if not s or outfits[k] is None:
            continue
        side = k // per_side
        apps = np.array([app for _, app in s])
        mine, theirs = (np.min([_hellinger(apps, o) for o in halves[h]], axis=0) for h in (side, 1 - side))
        lean = theirs - mine
        at = np.array([f for f, _ in s])
        order = np.argsort(np.abs(at - init_frame))[: int(LEARN_S * fps / step)]
        own.append(float(np.mean(lean[order])))
        np.add.at(total, (at / fps).astype(int), lean)
        np.add.at(count, (at / fps).astype(int), 1.0)
    usual = float(np.mean(own))
    if usual < MIN_LEAN:
        return None  # the two sides dress alike
    says = np.clip(total / np.maximum(count, 1.0) / usual, -1.0, 1.0)
    # the likeliest halves, second by second (Viterbi: 0 as named, 1 the other way round)
    cost = np.zeros((seconds + 1, 2))
    back = np.zeros((seconds + 1, 2), dtype=int)
    begun = int(init_frame / fps)
    for t in range(seconds):
        for h in (0, 1):
            stay, change = cost[t, h], cost[t, 1 - h] + CHANGE_COST
            back[t + 1, h] = h if stay <= change else 1 - h
            cost[t + 1, h] = min(stay, change) + max(0.0, -says[t] if h == 0 else says[t])
            if t == begun and h == 1:
                cost[t + 1, h] += 1e6
    half = np.zeros(seconds, dtype=int)
    h = int(np.argmin(cost[seconds]))
    for t in range(seconds - 1, -1, -1):
        half[t] = h
        h = back[t + 1, h]
    out = half[np.minimum((np.arange(n) / fps).astype(int), seconds - 1)].astype(bool)
    # the change itself is somewhere in the stretch that says nothing (a pause, a cut): in its middle
    for t in np.flatnonzero(np.diff(half)) + 1:
        a, b = t, t
        while a > 0 and abs(says[a - 1]) < QUIET:
            a -= 1
        while b < seconds and abs(says[b]) < QUIET:
            b += 1
        out[int(a * fps) : int(b * fps)] = bool(half[t - 1])
        out[int((a + b) / 2 * fps) : int(b * fps)] = bool(half[t])
    return out


def exchange(assign: np.ndarray, ends: np.ndarray | None) -> np.ndarray:
    """By people instead of by halves of the court (or back): where the sides have changed ends, the slots of one
    half are those of the other."""
    out = assign.copy()
    if ends is None:
        return out
    out[:, ends] = np.roll(assign, assign.shape[0] // 2, axis=0)[:, ends]
    return out
