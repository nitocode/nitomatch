"""The ball through a sequence, and where it is against the goalkeeper.

The stock detector sees a ball on a quarter of the frames of a goal camera, and "balls" where there are none: a
head, a glove, a lamp, a mark on the floor. As in football's ball.py, the weak boxes are all kept and the ball is
the path through them that a ball can fly (`..ball.follow`), once what cannot be the ball is left out:

- a box on someone's head, of the size of a head (HEAD);
- a box that is there from the start of the sequence to its end (STILL): a lamp, a mark, a spare ball by the net.

What the path says is said against the goalkeeper, at their scale (`keeper.Body`):

- `gap`: how far the ball is from their nearest hand, foot or trunk, in metres;
- `depth`: how wide the ball is against a ball at the goalkeeper's distance. 1: next to them. Above BEHIND: nearer
  the camera than they are, so, for a camera in or behind the goal, behind them. Under AHEAD: out on the pitch.

`around` reads the moments before and after a move in those terms: the ball coming, in the goalkeeper's hands,
going back out, or behind them (in the goal, or past a post: see actions.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ball import follow as follow_boxes
from .keeper import ANKLES, WRISTS, Body, size_of

MIN_PX, MAX_SHARE = 3.0, 0.3  # a ball is at least this wide, and at most this share of the image's height
HEAD = 0.14  # the head of someone, as a share of their size (see keeper.size_of): its radius
HEAD_SURE = 0.5  # a box on a head is kept from this score
CELL_PX = 16  # the image cut in squares of this size...
STILL_SHARE = 0.4  # ...a square with a box on this share of the frames of the sequence...
STILL_S = 2.0  # ...of a sequence at least this long, at its start and at its end, is something that does not move
BRIDGE_S = 0.2  # unseen for this long at most, the ball is placed between where it was and is
BEHIND, AHEAD = 1.3, 0.8  # see `depth` above
NEAR_M = 0.5  # the ball is "at" the goalkeeper within this of a hand, a foot or the trunk...
HELD_S = 0.5  # ...and held when it stays there this long
HELD_SHARE = 0.6  # ...on this share of the frames it is seen on
BEFORE_S, AFTER_S = 2.5, 2.5  # what is read around a move
COMING_M = 1.0  # the ball is coming when it got this much nearer the goalkeeper...
COMING_S = 1.2  # ...over this long at most


def candidates(frame, box, conf, people_frame, people_box, people_points, fps: float, height: int) -> np.ndarray:
    """The ball boxes of a sequence that may be the ball: rows (frame, time, conf, x1, y1, x2, y2) in frame order."""
    frame, box, conf = np.asarray(frame), np.asarray(box, float).reshape(-1, 4), np.asarray(conf, float)
    if not len(frame):
        return np.zeros((0, 7))
    width = np.minimum(box[:, 2] - box[:, 0], box[:, 3] - box[:, 1])
    centre = np.c_[(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2]
    keep = (width >= MIN_PX) & (width <= MAX_SHARE * height)
    # heads
    people_frame = np.asarray(people_frame)
    sizes = size_of(people_box) if len(people_frame) else np.zeros(0)
    for k in np.flatnonzero(keep & (conf < HEAD_SURE)):
        same = np.flatnonzero(people_frame == frame[k])
        for p in same:
            nose = people_points[p, 0]
            if nose[2] >= 0.3:
                head = nose[:2]
            else:
                head = np.array([(people_box[p, 0] + people_box[p, 2]) / 2, people_box[p, 1] + HEAD * sizes[p]])
            radius = HEAD * sizes[p]
            if np.linalg.norm(centre[k] - head) <= radius and 0.5 * radius <= width[k] <= 3.0 * radius:
                keep[k] = False
                break
    # what does not move
    frames = np.unique(frame)
    if len(frames) >= STILL_S * fps * 0.5 and (frames[-1] - frames[0]) / fps >= STILL_S:
        cell = (centre[:, 0] // CELL_PX).astype(np.int64) * 100003 + (centre[:, 1] // CELL_PX).astype(np.int64)
        third = (frames[-1] - frames[0]) / 3
        for value in np.unique(cell[keep]):
            mine = np.flatnonzero(keep & (cell == value))
            seen = np.unique(frame[mine])
            early, late = (seen <= frames[0] + third).any(), (seen >= frames[-1] - third).any()
            if len(seen) >= STILL_SHARE * len(frames) and early and late:
                keep[mine] = False
    rows = np.c_[frame, frame / fps, conf, box][keep]
    return rows[np.argsort(rows[:, 0], kind="stable")]


@dataclass
class Ball:
    """The ball through one sequence: one row per frame analysed, NaN where it is not seen."""

    frame: np.ndarray  # (F,)
    t: np.ndarray  # (F,)
    seen: np.ndarray  # (F,) the detector saw it on this frame (False: placed between two sightings, or unseen)
    centre: np.ndarray  # (F, 2) pixels
    width: np.ndarray  # (F,) pixels
    conf: np.ndarray  # (F,)
    gap: np.ndarray  # (F,) metres from the goalkeeper's nearest hand, foot or trunk
    depth: np.ndarray  # (F,) its width against a ball at the goalkeeper's distance

    @property
    def share_seen(self) -> float:
        return float(self.seen.mean()) if len(self.seen) else 0.0


def ball(rows: np.ndarray, body: Body, fps: float, ball_m: float = 0.22) -> Ball:
    """The ball of a sequence from its candidate boxes (`candidates`), against the goalkeeper `body`."""
    n = len(body.frame)
    centre, width, conf = np.full((n, 2), np.nan), np.full(n, np.nan), np.full(n, np.nan)
    seen = np.zeros(n, bool)
    if len(rows):
        kept = rows[follow_boxes(rows, fps)]
        at = np.searchsorted(body.frame, kept[:, 0].astype(int))
        ok = (at < n) & (body.frame[np.minimum(at, n - 1)] == kept[:, 0].astype(int))
        at, kept = at[ok], kept[ok]
        seen[at] = True
        centre[at] = np.c_[(kept[:, 3] + kept[:, 5]) / 2, (kept[:, 4] + kept[:, 6]) / 2]
        width[at] = np.minimum(kept[:, 5] - kept[:, 3], kept[:, 6] - kept[:, 4])
        conf[at] = kept[:, 2]
        known = np.flatnonzero(seen)
        for a, b in zip(known[:-1], known[1:]):
            if b - a > 1 and body.t[b] - body.t[a] <= BRIDGE_S:
                for column in (centre[:, 0], centre[:, 1], width):
                    column[a + 1 : b] = np.interp(body.t[a + 1 : b], [body.t[a], body.t[b]], [column[a], column[b]])
    # against the goalkeeper
    parts = [body.points[:, k] for k in (*WRISTS, *ANKLES)] + [body.centre]
    with np.errstate(invalid="ignore"):
        gaps = np.array([np.linalg.norm(centre - part, axis=1) for part in parts])
        gap = np.where(
            np.isfinite(gaps).any(axis=0), np.nanmin(np.where(np.isfinite(gaps), gaps, np.inf), axis=0), np.nan
        )
        gap = np.maximum(gap - width / 2, 0.0) / body.scale
        depth = width / (ball_m * body.scale)
    return Ball(body.frame, body.t, seen, centre, width, conf, gap, depth)


def held(found: Ball) -> list[tuple[int, int]]:
    """The spans (row from, row after) where the goalkeeper has the ball: at them for HELD_S or more."""
    with np.errstate(invalid="ignore"):
        near = found.gap <= NEAR_M
    known = np.isfinite(found.gap)
    spans, start, last = [], None, None
    for i in range(len(near) + 1):
        if i < len(near) and near[i]:
            start = i if start is None else start
            last = i
            continue
        # the ball unseen for a moment in the goalkeeper's arms does not end the span; seen elsewhere does
        if i < len(near) and not known[i] and start is not None and found.t[i] - found.t[last] <= 1.0:
            continue
        if start is not None:
            inside = slice(start, last + 1)
            long = found.t[last] - found.t[start]
            if long >= HELD_S and near[inside].sum() >= HELD_SHARE * known[inside].sum():
                spans.append((start, last + 1))
            start = None
    return spans


def around(found: Ball, start: int, landed: int) -> dict:
    """What the ball did around a move of the goalkeeper (rows `start` to `landed` of the sequence): see the
    keys below. Every one is None or False when the ball was not seen enough to tell."""
    t, n = found.t, len(found.t)
    known = np.isfinite(found.gap)
    out = {
        "seen_before": 0,  # frames the ball is seen on before the move ends
        "seen_after": 0,  # ...and after
        "coming": False,  # it came at the goalkeeper before or during the move
        "first": None,  # the row where it starts coming
        "touch": None,  # the row where it is nearest the goalkeeper
        "touch_m": None,  # ...and how near (metres)
        "held": False,  # the goalkeeper has it after the move
        "behind": False,  # it is behind the goalkeeper after the move
        "behind_rows": np.zeros(0, int),  # ...on these rows
        "out": False,  # it goes back out on the pitch after the move
        "out_side": None,  # ...to this side of the image ("left", "right")
    }
    lo = int(np.searchsorted(t, t[start] - BEFORE_S))
    hi = int(np.searchsorted(t, t[landed] + AFTER_S))
    before = np.flatnonzero(known[lo : landed + 1]) + lo
    out["seen_before"] = len(before)
    # the touch: nearest the goalkeeper, from a moment before the move to a moment after it
    a, b = int(np.searchsorted(t, t[start] - 0.3)), min(n, int(np.searchsorted(t, t[landed] + 0.35)) + 1)
    window = np.flatnonzero(known[a:b]) + a
    touch = None
    if len(window):
        touch = int(window[np.argmin(found.gap[window])])
        out["touch"], out["touch_m"] = touch, round(float(found.gap[touch]), 2)
    # coming: it got nearer by COMING_M within COMING_S before the touch (or the landing)
    until = touch if touch is not None else landed
    span = np.flatnonzero(known[lo : until + 1] & (t[lo : until + 1] >= t[until] - COMING_S)) + lo
    if len(span) >= 2:
        furthest = int(span[np.argmax(found.gap[span])])
        nearest = int(span[np.argmin(found.gap[span])])
        if furthest < nearest and found.gap[furthest] - found.gap[nearest] >= COMING_M:
            out["coming"], out["first"] = True, furthest
    after = np.flatnonzero(known[landed:hi]) + landed
    after = after[after > (touch if touch is not None else landed)]
    out["seen_after"] = len(after)
    if len(after):
        with np.errstate(invalid="ignore"):
            near = found.gap[after] <= NEAR_M
            behind = (found.depth[after] >= BEHIND) & ~near
            ahead = (found.depth[after] <= AHEAD) & (found.gap[after] >= 2 * NEAR_M)
        long = t[after[-1]] - t[after[0]]
        out["held"] = bool(near.sum() >= max(3, HELD_SHARE * len(after)) and long >= HELD_S * 0.6)
        out["behind"] = bool(behind.sum() >= 2)
        out["behind_rows"] = after[behind]
        if ahead.sum() >= 2 and not out["held"]:
            out["out"] = True
            where = found.centre[after[ahead]][-1, 0] - found.centre[after[0], 0]
            out["out_side"] = "right" if where > 0 else "left"
    return out
