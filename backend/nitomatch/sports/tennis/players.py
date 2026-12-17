"""The players, sample by sample, from the people detected (detect.py).

The shared tracker (nitobad.tracker) keeps a fixed slot per player and per end of the court: a tennis player never
crosses the net during a point, so a slot is "the player at end A" (the camera's end) or "at end B". Players change
ends during the match (after the odd games): who stands in a slot is told later, per game, by their outfits
(identity.py). What changes from badminton is the size of the court and how far players go: a tennis player
returns from 2 to 6 m behind the baseline and chases wide balls metres outside the sidelines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from nitobad.analysis import clean_trajectory, ground_contact
from nitobad.detect import Detection
from nitobad.tracker import (
    TrackerConfig,
    _drop_hidden_feet,
    _iou,
    chosen_players,
    player_motion,
    track,
)

from .court import LENGTH, NET_Y, WIDTH, Court

BEHIND_M = 7.0  # metres behind a baseline a player may stand (a deep return, a defensive rally)
WIDE_M = 3.5  # metres outside the doubles sidelines
IN_PLAY_M = 1.5  # around the lines: where somebody is surely a player rather than a spectator
MOVING_M = 0.25


def tracker_config(players_per_side: int, fps: float, mirrored: bool) -> TrackerConfig:
    return TrackerConfig(
        players_per_side=players_per_side,
        fps=fps,
        court_width=WIDTH,
        court_length=LENGTH,
        net_y=NET_Y,
        net_tolerance=0.8,  # a volley at the net: the feet project a little over it
        lateral_margin=WIDE_M,
        back_margin=BEHIND_M,
        gate_base=1.8,  # a sprinting tennis player covers more than a badminton player between samples
        gate_growth=0.25,
        gate_max=6.0,
        reacquire_after_s=1.0,
        play_margin=1.5,
        flip_x=mirrored,
        fix_swaps=players_per_side == 2,
    )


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


def pick(dets: list[Detection], pps: int, mirrored: bool, motion: list[float] | None = None):
    """The players of one sample: per end, people who could play there, ranked by how close to the lines they
    stand, whether they move, then the detector's confidence. None when an end lacks players."""
    chosen = []
    for side in (0, 1):
        cands = [i for i, d in enumerate(dets) if _could_play(d, side)]

        def rank(i):
            near = _near_lines(dets[i], side)
            moving = motion is not None and motion[i] >= MOVING_M
            return (near > IN_PLAY_M, not moving, round(near, 1), -dets[i].conf)

        cands.sort(key=rank)
        picked: list[int] = []
        for i in cands:
            if any(_iou(dets[i].bbox, dets[j].bbox) > 0.3 for j in picked):
                continue
            picked.append(i)
            if len(picked) == pps:
                break
        if len(picked) < pps:
            return None
        picked.sort(key=lambda i: -dets[i].court[0] if mirrored else dets[i].court[0])
        chosen += [(side, i) for i in picked]
    return chosen


def find_start(people: list[list[Detection]], pps: int, mirrored: bool, preferred: int, gap: int) -> tuple[int, list]:
    """The sample closest to `preferred` where every player is clearly there (feet near the lines, sure detections)."""
    n = len(people)
    best, best_score, best_init = None, None, None
    for off in range(n):
        for f in (preferred + off, preferred - off) if off else (preferred,):
            if not 0 <= f < n:
                continue
            dets = people[f]
            motion = player_motion(dets, [people[g] for g in (f - gap, f + gap) if 0 <= g < n])
            init = pick(dets, pps, mirrored, motion)
            if init is None:
                continue
            near = sum(_near_lines(dets[i], s) <= IN_PLAY_M for s, i in init)
            score = (near, min(dets[i].conf for _, i in init))
            if near == len(init) and score[1] > 0.6:
                return f, init
            if best_score is None or score > best_score:
                best, best_score, best_init = f, score, init
        if best is not None and off > 3 * gap:
            break
    if best is None:
        raise RuntimeError("No moment shows every player on the court: check the court corners and singles/doubles.")
    return best, best_init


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

    def arrays(self) -> dict:
        return {"pos": self.pos.astype(np.float32), "foot": self.foot.astype(np.float32),
                "bbox": self.bbox.astype(np.float32), "kpts": self.kpts.astype(np.float16),
                "observed": self.observed, "side": self.side}  # fmt: skip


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
            pts = court.to_court(np.array([d.foot_img for d in dets]))
            for d, p in zip(dets, pts):
                d.court = p
    cfg = tracker_config(pps, fps, court.mirrored)
    preferred = min(max(int(round(init_time * fps)), 0), n - 1)
    init = None
    if boxes:
        init = chosen_players(people[preferred], boxes, pps, cfg)
        start = preferred
    if init is None:
        start, init = find_start(people, pps, court.mirrored, preferred, gap=max(1, int(round(0.5 * fps))))
    assign = track(people, cfg, start, init)
    k = 2 * pps
    foot = np.full((k, n, 2), np.nan)
    bbox = np.full((k, n, 4), np.nan)
    kpts = np.full((k, n, 17, 3), np.nan, np.float32)
    pos = np.full((k, n, 2), np.nan)
    for pid in range(k):
        for f in range(n):
            i = assign[pid, f]
            if i >= 0:
                d = people[f][i]
                foot[pid, f] = d.foot_img
                bbox[pid, f] = d.bbox
                kpts[pid, f] = d.kpts
        cleaned = ground_contact(_drop_hidden_feet(foot[pid], kpts[pid], fps), fps)
        placed = (assign[pid] >= 0) & np.isfinite(cleaned[:, 0])
        raw = np.full((n, 2), np.nan)
        raw[placed] = court.to_court(cleaned[placed])
        pos[pid] = clean_trajectory(raw, fps, vmax=8.5)
    side = np.array([0] * pps + [1] * pps)
    return Players(pos=pos, foot=foot, bbox=bbox, kpts=kpts, observed=assign >= 0, side=side, init=start)
