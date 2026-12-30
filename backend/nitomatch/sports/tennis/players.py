"""The players, sample by sample, from the people detected (detect.py).

A tennis player never crosses the net during a point, so a slot is "the player at end A" (the camera's end) or "at
end B"; players change ends after the odd games, and the score tells who stands where. The detections of an end are
joined from sample to sample into stretches, and the player is the chain of stretches worth the most over the whole
video (best_chain): seen surely, near the court, not standing still for long. Nothing is followed blindly from a
first picture: a match video is often cut between the points, and a player jumps from one place to another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nitobad.analysis import clean_trajectory, ground_contact
from nitobad.detect import Detection
from nitobad.tracker import _drop_hidden_feet, _iou

from .court import LENGTH, NET_Y, POST_OUT, WIDTH, Court

BEHIND_M = 7.0  # metres behind a baseline a player may stand (a deep return, a defensive rally)
WIDE_M = 3.5  # metres outside the doubles sidelines


def _could_play(d: Detection, side: int) -> bool:
    x, y = d.court
    if not (-WIDE_M <= x <= WIDTH + WIDE_M):
        return False
    return -BEHIND_M <= y <= NET_Y - 0.3 if side == 0 else NET_Y + 0.3 <= y <= LENGTH + BEHIND_M


def _near_lines(d: Detection, side: int) -> float:
    """Metres from the court (0 inside the doubles lines of the side's half)."""
    x, y = d.court
    dx = max(0.0, -x, x - WIDTH)
    dy = max(0.0, -y, y - NET_Y) if side == 0 else max(0.0, NET_Y - y, y - LENGTH)
    return float(np.hypot(dx, dy))


# ------------------------------------------------------------------ who the player is, over the whole video
RUN_BODIES_S = 4.5  # body heights a sprinting player crosses in a second (8 m/s for 1.8 m)
LOST_S = 0.35  # a stretch of detections ends when its person is not seen for longer
STILL_BODIES = 0.5  # somebody who stays within half a body height for STILL_S is no player in play
STILL_S = 12.0
JUMP_COST = 6.0  # sure detections a change to a place too far to run to costs (a cut in the video, an error)


@dataclass
class Stretch:
    """One person followed from detection to detection without a hole: (sample, index in the sample's people)."""

    members: list[tuple[int, int]]
    score: float = 0.0
    chosen: bool = False  # the owner pointed at this person
    owner: int = -1  # of a piece: the stretch it was cut from

    @property
    def f0(self) -> int:
        return self.members[0][0]

    @property
    def f1(self) -> int:
        return self.members[-1][0]


def _centre(d: Detection) -> tuple[float, float, float]:
    """Middle of the box, and the body's height, in pixels. The motion is judged in the picture, in body heights:
    from a camera 2 m up, one pixel is half a metre of depth at the far baseline."""
    x0, y0, x1, y1 = d.bbox
    return (x0 + x1) / 2, (y0 + y1) / 2, max(float(y1 - y0), 8.0)


def _steps(a: Detection, b: Detection) -> float:
    """How far apart two detections are, in body heights."""
    ax, ay, ah = _centre(a)
    bx, by, bh = _centre(b)
    h = max(ah, bh)
    return float(np.hypot(ax - bx, ay - by)) / h


def _covered(a: np.ndarray, b: np.ndarray) -> float:
    """Part of the smaller box that lies in the other one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return float(w * h / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))))


def stretches(people: list[list[Detection]], side: int, fps: float) -> list[Stretch]:
    """The people of one end joined from sample to sample, the closest pair first."""
    lost = max(1, int(round(LOST_S * fps)))
    live: list[Stretch] = []
    out: list[Stretch] = []
    for f, dets in enumerate(people):
        idx = [i for i, d in enumerate(dets) if _could_play(d, side)]
        # the same person detected twice (the first pass and a zoom, a box on the upper body only): the whole one
        top = max((_centre(dets[i])[2] for i in idx), default=1.0)
        idx.sort(key=lambda i: -(dets[i].conf + 0.5 * _centre(dets[i])[2] / top))
        kept: list[int] = []
        for i in idx:
            if all(_covered(dets[i].bbox, dets[j].bbox) < 0.6 for j in kept):
                kept.append(i)
        out += [s for s in live if f - s.f1 > lost]
        live = [s for s in live if f - s.f1 <= lost]
        pairs = []
        for si, s in enumerate(live):
            g, j = s.members[-1]
            for i in kept:
                d = _steps(people[g][j], dets[i])
                if d <= 0.35 + RUN_BODIES_S * (f - g) / fps:
                    pairs.append((d, si, i))
        pairs.sort()
        used_s, used_d = set(), set()
        for _d, si, i in pairs:
            if si in used_s or i in used_d:
                continue
            used_s.add(si)
            used_d.add(i)
            live[si].members.append((f, i))
        live += [Stretch([(f, i)]) for i in kept if i not in used_d]
    return out + live


def _weigh(s: Stretch, people: list[list[Detection]], side: int, fps: float) -> np.ndarray:
    """What each detection of a stretch is worth as the player: a point when it is sure and close to the court, next
    to nothing for somebody who stands still for long (an umpire, a ball boy, a spectator)."""
    dets = [people[f][i] for f, i in s.members]
    cx = np.array([_centre(d)[0] for d in dets])
    cy = np.array([_centre(d)[1] for d in dets])
    h = float(np.median([_centre(d)[2] for d in dets]))
    f = np.array([m[0] for m in s.members])
    near = np.array([_near_lines(d, side) for d in dets])
    wide = np.array([max(0.0, -d.court[0], d.court[0] - WIDTH) for d in dets])
    worth = np.array([d.conf for d in dets]) * np.clip(1.15 - near / BEHIND_M - wide / WIDE_M, 0.02, 1.0)
    win = STILL_S * fps
    if f[-1] - f[0] >= 0.5 * win:
        lo = np.searchsorted(f, f - win / 2)
        hi = np.searchsorted(f, f + win / 2, side="right")
        still = np.array(
            [
                max(np.ptp(cx[a:b]), np.ptp(cy[a:b])) < STILL_BODIES * h and f[b - 1] - f[a] >= 0.45 * win
                for a, b in zip(lo, hi)
            ]
        )
        worth = np.where(still, 0.05 * worth, worth)
    return worth


PIECE_S = 0.4  # the chain is made of pieces this long: it can leave a stretch in the middle


def pieces(sts: list[Stretch], people: list[list[Detection]], side: int, fps: float) -> list[Stretch]:
    """The stretches weighed and cut into short pieces (`owner`: the stretch each comes from)."""
    n = max(3, int(round(PIECE_S * fps)))
    out = []
    for k, s in enumerate(sts):
        worth = _weigh(s, people, side, fps)
        for a in range(0, len(s.members), n):
            bonus = 1e3 if s.chosen else 0.0
            out.append(Stretch(s.members[a : a + n], float(worth[a : a + n].sum()) + bonus, s.chosen, k))
    out.sort(key=lambda p: (p.f1, p.f0))
    return out


def best_chain(ps: list[Stretch], people: list[list[Detection]], fps: float) -> list[Stretch]:
    """The pieces that make one player: no two at once, the most worth, and few leaps between them. The slot is never
    "lost": after a hole or a cut in the video it goes on with whoever plays there. `ps` sorted by their end."""
    if not ps:
        return []
    m = len(ps)
    best = np.array([p.score for p in ps])
    back = np.full(m, -1)
    ends = np.array([p.f1 for p in ps])
    top = np.zeros(m, int)  # the best chain among the pieces 0..i
    look = 4.0 * fps  # further back than this, how the player got there says nothing
    for j, p in enumerate(ps):
        last = int(np.searchsorted(ends, p.f0, side="left"))  # pieces 0..last - 1 end before this one
        old = int(np.searchsorted(ends, p.f0 - look, side="left"))
        value, arg = 0.0, -1
        if old > 0 and best[top[old - 1]] - 1.0 > value:
            value, arg = best[top[old - 1]] - 1.0, int(top[old - 1])
        first = people[p.f0][p.members[0][1]]
        for i in range(old, last):
            cost = 0.0
            if ps[i].owner != p.owner:
                g, k = ps[i].members[-1]
                far = _steps(people[g][k], first) - 0.35 - RUN_BODIES_S * (p.f0 - g) / fps
                cost = 1.0 + (min(JUMP_COST, 4.0 * far) if far > 0 else 0.0)
            if best[i] - cost > value:
                value, arg = best[i] - cost, i
        best[j] += value
        back[j] = arg
        top[j] = j if j == 0 or best[j] > best[top[j - 1]] else top[j - 1]
    out = []
    j = int(np.argmax(best))
    while j >= 0:
        out.append(ps[j])
        j = int(back[j])
    return out[::-1]


def assign_players(
    people: list[list[Detection]], fps: float, pps: int, mirrored: bool, boxes: list | None = None, at: int = 0
) -> np.ndarray:
    """(2 pps, n) index of each slot's detection per sample, -1 where it is not seen."""
    n = len(people)
    out = np.full((2 * pps, n), -1, int)
    for side in (0, 1):
        sts = stretches(people, side, fps)
        if boxes and len(boxes) == 2 * pps and 0 <= at < n:
            for box in boxes[side * pps : (side + 1) * pps]:
                b = np.asarray(box, float)
                hits = [(_iou(b, people[f][i].bbox), s) for s in sts for f, i in s.members if f == at]
                if hits:
                    top = max(hits, key=lambda t: t[0])
                    if top[0] >= 0.3:
                        top[1].chosen = True
        ps = pieces(sts, people, side, fps)
        chains = []
        for _ in range(pps):
            chain = best_chain(ps, people, fps)
            if not chain:
                break
            chains.append(chain)
            used = {m for p in chain for m in p.members}
            ps = [p for p in ps if not used.intersection(p.members)]

        def first_x(chain):
            f, i = chain[0].members[0]
            return people[f][i].court[0]

        chains.sort(key=first_x, reverse=mirrored)
        for k, chain in enumerate(chains):
            for s in chain:
                for f, i in s.members:
                    out[side * pps + k, f] = i
    return out


LOOK_EVERY = 10  # samples: how often a player's outfit is kept


@dataclass
class Players:
    """Per slot (end A's players first, by court x as the corners were clicked, then end B's), per sample:
    pos (k, n, 2) court metres (smoothed, NaN when unknown), foot (k, n, 2) picture pixels, bbox (k, n, 4),
    kpts (k, n, 17, 3), observed (k, n), init (the sample the slots were filled at)."""

    pos: np.ndarray
    foot: np.ndarray
    bbox: np.ndarray
    kpts: np.ndarray
    observed: np.ndarray
    side: np.ndarray  # (k,) 0 = end A, 1 = end B
    init: int
    looks: np.ndarray | None = None  # (k, n // LOOK_EVERY + 1, d): the outfit's colours (who.py), NaN when unseen

    def arrays(self) -> dict:
        return {"pos": self.pos.astype(np.float32), "foot": self.foot.astype(np.float32),
                "bbox": self.bbox.astype(np.float32), "kpts": self.kpts.astype(np.float16),
                "observed": self.observed, "side": self.side}  # fmt: skip


def whole_legs(d: Detection, court: Court) -> None:
    """A player behind the net: a detector may stop the box at the tape, though the knees are seen below it (RF-DETR
    does). The box goes down to the feet, or they would stand metres farther from the net. People beside the net (the
    umpire's chair) are left as they are."""
    h = float(d.bbox[3] - d.bbox[1])
    knees, ankles = d.kpts[13:15], d.kpts[15:17]
    if h <= 0 or (knees[:, 2] < 0.5).any() or knees[:, 1].min() < d.bbox[3] - 0.05 * h:
        return
    foot = np.array([float(ankles[:, 0].mean()), float(ankles[:, 1].max()) + 0.02 * h])
    x, y = court.to_court(foot[None])[0]
    if y < NET_Y or not -POST_OUT <= x <= WIDTH + POST_OUT:
        return
    d.bbox = np.asarray(d.bbox, np.float64).copy()
    d.bbox[3] = float(ankles[:, 1].max()) + 0.05 * h
    d.foot_img = foot


def follow(
    people: list[list[Detection]],
    court: Court,
    fps: float,
    pps: int,
    init_time: float = 0.0,
    boxes: list | None = None,
) -> Players:
    """Track every player. `fps`: samples per second; `boxes`: the players pointed at during the setup on the
    sample of `init_time` (slot order), else found automatically."""
    n = len(people)
    for dets in people:
        if dets:
            for d in dets:
                whole_legs(d, court)
            pts = court.to_court(np.array([d.foot_img for d in dets]))
            for d, p in zip(dets, pts):
                d.court = p
    start = min(max(int(round(init_time * fps)), 0), n - 1)
    assign = assign_players(people, fps, pps, court.mirrored, boxes, start)
    if (assign < 0).all(axis=1).any():
        raise RuntimeError("No moment shows every player on the court: check the court corners and singles/doubles.")
    k = 2 * pps
    foot = np.full((k, n, 2), np.nan)
    bbox = np.full((k, n, 4), np.nan)
    kpts = np.full((k, n, 17, 3), np.nan, np.float32)
    pos = np.full((k, n, 2), np.nan)
    size = next((len(d.app) for dets in people for d in dets if getattr(d, "app", None) is not None), 0)
    looks = np.full((k, n // LOOK_EVERY + 1, size), np.nan, np.float16)
    for pid in range(k):
        for f in range(n):
            i = assign[pid, f]
            if i >= 0:
                d = people[f][i]
                foot[pid, f] = d.foot_img
                bbox[pid, f] = d.bbox
                kpts[pid, f] = d.kpts
                if size and f % LOOK_EVERY == 0 and d.app is not None:
                    looks[pid, f // LOOK_EVERY] = d.app
        cleaned = ground_contact(_drop_hidden_feet(foot[pid], kpts[pid], fps), fps)
        placed = (assign[pid] >= 0) & np.isfinite(cleaned[:, 0])
        raw = np.full((n, 2), np.nan)
        raw[placed] = court.to_court(cleaned[placed])
        pos[pid] = clean_trajectory(raw, fps, vmax=8.5)
    side = np.array([0] * pps + [1] * pps)
    return Players(pos=pos, foot=foot, bbox=bbox, kpts=kpts, observed=assign >= 0, side=side, init=start, looks=looks)


CUT_BODIES = 0.55  # body heights the players jump, from where they were going to where they are, when the film is cut
CUT_NEAR_S = 0.2  # both at the same moment


def cuts(players: Players, sps: float) -> np.ndarray:
    """Samples where the film was cut: the players of both ends are suddenly somewhere else. Many match videos are cut between the
    points, and nothing goes on from one side of a cut to the other. The camera's own movement is already taken out."""
    k, n = players.pos.shape[:2]
    found = np.zeros((2, n))
    win = np.lib.stride_tricks.sliding_window_view
    for s in range(k):
        b = players.bbox[s].astype(np.float64)
        at = np.flatnonzero(np.isfinite(b[:, 0]))
        if len(at) < 9:
            continue
        b = b[at]
        c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], axis=1)
        tall = np.maximum(win(b[:, 3] - b[:, 1], 4)[:-3].mean(axis=1), 8.0)
        # four sights of the player before, three after (row i: before is i..i+3, after i+4..i+6)
        before, after = win(c, 4, axis=0)[:-3], np.median(win(c, 3, axis=0)[4:], axis=2)
        old, new = before[..., :2].mean(axis=2), before[..., 2:].mean(axis=2)
        away = np.hypot(*(after - new - 0.75 * (new - old)).T) / tall
        hole = (at[4:-2] - at[3:-3] - 1) / sps  # not seen in between: they had the time to run
        jump = np.where(hole <= 0.5, away - RUN_BODIES_S * hole, 0.0)
        end = int(players.side[s])
        found[end, at[4:-2]] = np.maximum(found[end, at[4:-2]], jump)

    def widest(x: np.ndarray, half: int) -> np.ndarray:
        return win(np.pad(x, half), 2 * half + 1).max(axis=1)

    near = max(1, int(round(CUT_NEAR_S * sps)))
    both = np.minimum(widest(found[0], near), widest(found[1], near))
    total = np.where(both > CUT_BODIES, found.sum(axis=0), 0.0)
    top = np.flatnonzero((total > 0) & (total >= widest(total, int(0.5 * sps))))
    return top[np.diff(top, prepend=-n) > 0.5 * sps]
