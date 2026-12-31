"""Offline multi-player tracker.

Badminton gives us strong priors that generic trackers ignore:
  * the number of players is known (1 or 2 per side),
  * a player never crosses the net during a rally,
  * players stay on or near the court.
We therefore keep a fixed set of player "slots" per side and solve a small
assignment problem every frame (Hungarian), combining distance on the court
plane and a colour-appearance cue. Tracking runs forward and backward from an
initialisation frame where every player is clearly visible. A last pass over the
whole video (fix_swaps) puts the names back when two partners were exchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .court import COURT_LENGTH, COURT_WIDTH, NET_Y
from .detect import L_ANK, R_ANK, Detection, appearance_distance

INF = 1e6


@dataclass
class TrackerConfig:
    players_per_side: int = 2
    fps: float = 30.0
    # the court, in metres (court.py's system: x across from 0, y along from side A's
    # baseline): a badminton court by default, another net sport passes its own
    court_width: float = COURT_WIDTH
    court_length: float = COURT_LENGTH
    net_y: float = NET_Y
    net_tolerance: float = 0.5  # metres a foot projection may spill over the net
    lateral_margin: float = 1.5  # metres outside the sidelines still tracked (next courts start ~2 m away)
    back_margin: float = 3.5  # metres behind the baselines still tracked
    gate_base: float = 1.4  # max jump (m) between consecutive matches
    gate_growth: float = 0.15  # extra metres allowed per missed frame
    gate_max: float = 4.5
    app_weight: float = 1.6
    reacquire_after_s: float = 1.5
    # a player lost for longer than keep_outside_s, or found far from where they were heading,
    # is only taken back within play_margin metres of the lines: the people standing farther
    # out (spectators, an umpire, a coach) are followed only as the continuation of a player
    # who walked there. None: anywhere the tracker looks (see _on_side)
    play_margin: float | None = 0.75
    keep_outside_s: float = 0.25
    # a slot that has held somebody out of the lines, or nobody, for this long goes back to a
    # person no slot holds who stands in its side's lines and wears what its player wears: a
    # player who walked out past a spectator can leave the slot on them (see _take_back).
    # None: never
    take_back_s: float | None = None
    # only the people playing. A player lost for longer than reacquire_after_s (after a cut in the
    # video, for instance) is only taken back in the lines, wherever they stand there: by then
    # nothing says that the person by the lines, within play_margin, is the player rather than an
    # umpire or a spectator. And a player followed farther out than play_margin is the box that
    # carries on their last one, not somebody who stands where they were running to
    only_players: bool = False
    # players are numbered left to right as the corners were clicked (court.mirrored)
    flip_x: bool = False
    # ignore the people who stand still just outside the lines for most of the video (line
    # judges, service judge): off by default, see static_spots
    ignore_static_officials: bool = False
    # each side of the net is one team in one outfit (doubles in matching kits, beach
    # volleyball): near the net, a player clearly wearing one team's outfit is only looked
    # for on that team's side. Off by default, see _outfit_rule
    one_outfit_per_side: bool = False
    # put the partners' names back after a crossing, from their outfits (fix_swaps); a sport
    # whose partners always wear one kit turns it off: their outfits cannot tell them apart
    fix_swaps: bool = True
    # when the initialisation frame does not show every player (6 a side filmed from behind an
    # end line: part of the far team is always hidden), start with the players it shows and give
    # each empty slot to somebody who then stands in its side's lines (see _take_up). Off: track
    # raises when the initialisation frame does not show every player
    partial_start: bool = False
    # (alpha, beta) of an alpha-beta filter on each slot's position: the slot moves alpha of the
    # way from where it expected the player to the detection matched, and corrects its velocity
    # by beta of the difference, so the next frame is searched from a steadier point (a far
    # player's floor point shakes by up to a metre from one frame to the next). The detections
    # matched are unchanged. None: the slot jumps to each detection matched
    position_smoothing: tuple[float, float] | None = None


MAX_SPEED_MS = 9.0  # a sprinting player, the cap on a smoothed slot's velocity at any frame rate


class _Slot:
    def __init__(self, pid: int, side: int, det: Detection):
        self.pid = pid
        self.side = side
        self.pos = det.court.copy()
        self.vel = np.zeros(2)
        self.app = None if det.app is None else det.app.copy()
        self.missed = 0
        self.away = 0  # frames since the slot last held somebody in the lines
        self.outfit = self.app  # `app` as it was then
        self.box = det.bbox  # where they were last seen in the picture

    def predict(self) -> np.ndarray:
        return self.pos + self.vel * min(self.missed + 1, 6)

    def update(self, det: Detection, update_app: bool, cfg: TrackerConfig | None = None) -> None:
        if cfg is not None and cfg.position_smoothing is not None:
            alpha, beta = cfg.position_smoothing
            steps = self.missed + 1
            expected = self.pos + self.vel * steps
            off = det.court - expected
            new = expected + alpha * off
            self.vel = self.vel * (0.85**self.missed) + beta * off / steps
            cap = MAX_SPEED_MS / cfg.fps
        else:
            new = det.court
            step = new - self.pos
            self.vel = 0.55 * self.vel * (0.85**self.missed) + 0.45 * step / (self.missed + 1)
            cap = 0.3  # ~9 m/s at 30 fps: physical limit for a sprinting player
        speed = np.linalg.norm(self.vel)
        if speed > cap:
            self.vel *= cap / speed
        self.pos = new.copy()
        self.box = det.bbox
        self.missed = 0
        if update_app and det.app is not None:
            self.app = det.app.copy() if self.app is None else 0.93 * self.app + 0.07 * det.app

    def miss(self) -> None:
        self.missed += 1
        self.pos = self.pos + self.vel
        self.vel *= 0.8


def _on_side(det: Detection, side: int, cfg: TrackerConfig) -> bool:
    x, y = det.court
    if not (-cfg.lateral_margin <= x <= cfg.court_width + cfg.lateral_margin):
        return False
    if side == 0:
        return -cfg.back_margin <= y <= cfg.net_y + cfg.net_tolerance
    return cfg.net_y - cfg.net_tolerance <= y <= cfg.court_length + cfg.back_margin


def _in_play(det: Detection, side: int, cfg: TrackerConfig) -> bool:
    """Feet within cfg.play_margin of the lines of the side's half court (or no guard)."""
    if cfg.play_margin is None:
        return True
    x, y = det.court
    m = cfg.play_margin
    if not (-m <= x <= cfg.court_width + m):
        return False
    if side == 0:
        return -m <= y <= cfg.net_y + cfg.net_tolerance
    return cfg.net_y - cfg.net_tolerance <= y <= cfg.court_length + m


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _ious(a: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """`_iou` of a box with each of `boxes` (n, 4)."""
    x1, y1 = np.maximum(a[0], boxes[:, 0]), np.maximum(a[1], boxes[:, 1])
    x2, y2 = np.minimum(a[2], boxes[:, 2]), np.minimum(a[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter
    return np.divide(inter, ua, out=np.zeros_like(inter), where=ua > 0)


def merge_detections(all_dets: list[list[Detection]], extra: dict[int, list[Detection]]) -> list[list[Detection]]:
    """First-pass detections with the zoomed ones: a player seen by both keeps the zoomed
    version (bigger for the detector, finer keypoints), a player only the zoom saw is added."""
    out = list(all_dets)
    for f, zooms in extra.items():
        cur = list(all_dets[f])
        boxes = np.array([c.bbox for c in cur + zooms])  # room for every zoom, those of `cur` first
        for z in zooms:
            ious = _ious(z.bbox, boxes[: len(cur)])  # with a public in the picture, dozens of people
            k = int(np.argmax(ious)) if len(ious) else -1
            if k < 0 or ious[k] <= 0.5:
                k = len(cur)
                cur.append(z)
            cur[k], boxes[k] = z, z.bbox
        out[f] = cur
    return out


def _drop_hidden_feet(foot: np.ndarray, kpts: np.ndarray, fps: float, max_gap_s: float = 2.0) -> np.ndarray:
    """Foot points without the frames where no ankle is seen (legs hidden by a partner, an
    opponent or the net: the point is then only guessed from the upper body), as long as
    the feet are seen again within `max_gap_s`: the trajectory goes straight through
    rather than follow guesses. Longer than that, a guess is better than nothing."""
    seen = (np.nan_to_num(kpts[:, [L_ANK, R_ANK], 2]) > 0.35).any(axis=1) & np.isfinite(foot[:, 0])
    idx = np.flatnonzero(seen)
    out = foot.copy()
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= max_gap_s * fps:
            out[a + 1 : b] = np.nan
    return out


IN_LINES_M = 0.3  # feet this far past a line still count as in the lines (foot point noise)
MOVING_M = 0.25  # metres moved around a frame that tell a player from someone standing still


def _candidates(
    dets: list[Detection],
    side: int,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
) -> list[int]:
    """The people who may be a player of `side` on a single frame: on its half court, or
    just around it."""
    out = []
    for i, d in enumerate(dets):
        x, y = d.court
        if not (-0.6 <= x <= court_width + 0.6):
            continue
        if side == 0 and not (-1.5 <= y <= net_y - 0.25):
            continue
        if side == 1 and not (net_y + 0.25 <= y <= court_length + 1.5):
            continue
        out.append(i)
    return out


def _in_lines(
    det: Detection,
    side: int,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
) -> bool:
    x, y = det.court
    m = IN_LINES_M
    if not (-m <= x <= court_width + m):
        return False
    return -m <= y <= net_y if side == 0 else net_y <= y <= court_length + m


def player_motion(dets: list[Detection], around: list[list[Detection]]) -> list[float]:
    """How far each person of a frame moved, in metres, judged from frames a little before
    and after (`around`): the distance to the closest person of each of them, the largest.
    Somebody standing still gets ~0; a frame where nobody is seen tells nothing."""
    out = []
    for d in dets:
        m = 0.0
        for other in around:
            if other:
                m = max(m, min(float(np.linalg.norm(o.court - d.court)) for o in other))
        out.append(min(m, 3.0))
    return out


def unclear_pick(
    dets: list[Detection],
    players_per_side: int,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
) -> bool:
    """True when the lines alone do not tell the players of a frame: on a side, more people
    than players around the half court, and not exactly as many players in its lines.
    Then their motion is worth looking at (player_motion)."""
    for side in (0, 1):
        cands = _candidates(dets, side, court_width, court_length, net_y)
        inside = sum(_in_lines(dets[i], side, court_width, court_length, net_y) for i in cands)
        if len(cands) > players_per_side and inside != players_per_side:
            return True
    return False


def tracked_side(det: Detection, cfg: TrackerConfig) -> int | None:
    """The side whose player this person could be for the tracker (see _on_side), None when
    they stand too far from the court to ever be followed."""
    side = 0 if det.court[1] < cfg.net_y else 1
    return side if _on_side(det, side, cfg) else None


def chosen_players(
    dets: list[Detection], boxes: list, players_per_side: int, cfg: TrackerConfig
) -> list[tuple[int, int]] | None:
    """The players the user chose at setup, found among the detections of their frame: a box
    [x1, y1, x2, y2] per player in slot order (side A's, then side B's). None when one of
    them is not found again there, or stands where its side's player cannot be followed."""
    if len(boxes) != 2 * players_per_side:
        return None
    out: list[tuple[int, int]] = []
    for pid, box in enumerate(boxes):
        side = pid // players_per_side
        ious = [_iou(np.asarray(box, dtype=np.float64), d.bbox) for d in dets]
        k = int(np.argmax(ious)) if ious else -1
        if k < 0 or ious[k] < 0.3 or any(k == j for _, j in out) or not _on_side(dets[k], side, cfg):
            return None
        out.append((side, k))
    return out


def initial_players(
    dets: list[Detection],
    players_per_side: int,
    flip_x: bool = False,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
    motion: list[float] | None = None,
) -> list[tuple[int, int]] | None:
    """Pick the players in a single frame, on a court of the given size (badminton's
    by default).

    Returns a list of (side, det_index) ordered side A then side B, each side
    sorted by x, or None when the frame does not show every player clearly.

    People standing right behind a baseline or by a sideline (spectators, an umpire, line
    judges) are often seen more surely than a player half turned away: those with their
    feet in the lines come first, then those who move (`motion`, metres per detection, see
    player_motion), and the detector's confidence only after.
    """
    chosen: list[tuple[int, int]] = []
    for side in (0, 1):
        cands = _candidates(dets, side, court_width, court_length, net_y)

        def rank(i: int) -> tuple:
            moving = motion is not None and motion[i] >= MOVING_M
            return (not _in_lines(dets[i], side, court_width, court_length, net_y), not moving, -dets[i].conf)

        cands.sort(key=rank)
        picked: list[int] = []
        for i in cands:
            if any(_iou(dets[i].bbox, dets[j].bbox) > 0.3 for j in picked):
                continue
            picked.append(i)
            if len(picked) == players_per_side:
                break
        if len(picked) < players_per_side:
            return None
        if players_per_side == 2 and np.linalg.norm(dets[picked[0]].court - dets[picked[1]].court) < 0.7:
            return None
        # numbering by court x, as the corners were clicked: names stay on the same players
        picked.sort(key=lambda i: -dets[i].court[0] if flip_x else dets[i].court[0])
        chosen += [(side, i) for i in picked]
    return chosen


def pick_players(
    all_dets: list[list[Detection]],
    f: int,
    players_per_side: int,
    flip_x: bool = False,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
    gap: int = 15,
) -> list[tuple[int, int]] | None:
    """initial_players on frame f of a video, with who moves when the lines do not settle it
    (`gap` frames before and after)."""
    dets, n = all_dets[f], len(all_dets)
    motion = None
    if unclear_pick(dets, players_per_side, court_width, court_length, net_y):
        motion = player_motion(dets, [all_dets[g] for g in (f - gap, f + gap) if 0 <= g < n])
    return initial_players(dets, players_per_side, flip_x, court_width, court_length, net_y, motion)


def find_init_frame(
    all_dets: list[list[Detection]],
    players_per_side: int,
    preferred: int = 0,
    search: int | None = None,
    flip_x: bool = False,
    court_width: float = COURT_WIDTH,
    court_length: float = COURT_LENGTH,
    net_y: float = NET_Y,
    gap: int = 15,
) -> int | None:
    """Closest frame to `preferred` where every player is clearly detected (court size as
    in initial_players), with their feet in the lines if such a frame is near. `gap`:
    frames before and after a frame looked at to tell who moves (half a second)."""
    n = len(all_dets)
    search = n if search is None else search
    best, best_score = None, (-1, -1.0)
    for off in range(0, search):
        for f in (preferred + off, preferred - off) if off else (preferred,):
            if not 0 <= f < n:
                continue
            dets = all_dets[f]
            init = pick_players(all_dets, f, players_per_side, flip_x, court_width, court_length, net_y, gap)
            if init is None:
                continue
            inside = sum(_in_lines(dets[i], side, court_width, court_length, net_y) for side, i in init)
            score = (inside, min(dets[i].conf for _, i in init))
            if inside == len(init) and score[1] > 0.6:
                return f
            if score > best_score:
                best, best_score = f, score
        if best is not None and off > 45:
            return best
    return best


SAME_BOX = 0.3  # overlap of the boxes of one person from one frame to the next
BACK_IN_S = 0.4  # take_back_s: the person stands in the lines this long first,
BACK_IN_APP = 0.45  # and their outfit is at most this far from the player's (appearance_distance)


def _take_back(
    dets: list[Detection],
    f: int,
    slots: list[_Slot],
    cfg: TrackerConfig,
    assign: np.ndarray,
    waiting: list[dict],
    step: int,
) -> list[dict]:
    """After frame f was assigned: give a slot whose holder has been out of the lines (or unseen) for
    cfg.take_back_s back to its player, when somebody no slot holds stands in the side's lines.

    Whoever the slot held meanwhile was not its player, who cannot be in two places: those frames
    are emptied. `waiting`: who no slot holds in the lines, one dict per person (side, pos, count),
    kept from one frame to the next; the new list is returned. `step`: 1 forward in time, -1 back."""
    held = [int(i) for i in assign[[s.pid for s in slots], f] if i >= 0]
    for s in slots:
        i = assign[s.pid, f]
        if i >= 0 and _in_lines(dets[i], s.side, cfg.court_width, cfg.court_length, cfg.net_y):
            s.away, s.outfit = 0, s.app
        else:
            s.away += 1
    now: list[dict] = []
    for i, d in enumerate(dets):
        if i in held or any(_iou(d.bbox, dets[j].bbox) > 0.3 for j in held):
            continue
        for side in (0, 1):
            if not _in_lines(d, side, cfg.court_width, cfg.court_length, cfg.net_y):
                continue
            near = [w for w in waiting if w["side"] == side and np.linalg.norm(w["pos"] - d.court) < TAKE_UP_STEP_M]
            w = min(near, key=lambda w: np.linalg.norm(w["pos"] - d.court), default=None)
            if w is not None:
                waiting = [o for o in waiting if o is not w]
            now.append({"side": side, "pos": d.court.copy(), "count": (w["count"] if w else 0) + 1, "det": i})
            break
    need_in, need_out = BACK_IN_S * cfg.fps, cfg.take_back_s * cfg.fps
    for w in sorted(now, key=lambda w: -w["count"]):
        if w["count"] < need_in:
            continue
        d = dets[w["det"]]
        free = [s for s in slots if s.side == w["side"] and s.away >= need_out]
        s = min(free, key=lambda s: appearance_distance(s.outfit, d.app), default=None)
        if s is None:
            continue
        unlike = appearance_distance(s.outfit, d.app)
        i = assign[s.pid, f]
        if d.app is not None and s.outfit is not None:
            if unlike > BACK_IN_APP or (i >= 0 and unlike >= appearance_distance(s.outfit, dets[i].app)):
                continue
        held_since = [f - step * k for k in range(s.away)]
        assign[s.pid, held_since] = -1
        s.app = s.outfit
        s.pos, s.vel, s.box, s.missed, s.away = d.court.copy(), np.zeros(2), d.bbox, 0, 0
        assign[s.pid, f] = w["det"]
        now = [o for o in now if o is not w]
    return now


TAKE_UP_S = 0.5  # partial_start: an empty slot is given to somebody seen this long in its side's lines,
TAKE_UP_STEP_M = 0.6  # moving at most this much from one frame to the next,
TAKE_UP_AWAY_M = 1.0  # and farther than this from every player the side's slots hold


def partial_players(dets: list[Detection], cfg: TrackerConfig) -> list[tuple[int, int]]:
    """The players a single frame shows (partial_start): on each side the people with their feet in
    its lines, the surest first, players_per_side at most, two boxes of one person counted once;
    (side, det_index) ordered side A then side B, each side by court x as in initial_players."""
    chosen: list[tuple[int, int]] = []
    for side in (0, 1):
        cands = [i for i, d in enumerate(dets) if _in_lines(d, side, cfg.court_width, cfg.court_length, cfg.net_y)]
        cands.sort(key=lambda i: -dets[i].conf)
        picked: list[int] = []
        for i in cands:
            if any(_iou(dets[i].bbox, dets[j].bbox) > 0.3 for j in picked):
                continue
            picked.append(i)
            if len(picked) == cfg.players_per_side:
                break
        picked.sort(key=lambda i: -dets[i].court[0] if cfg.flip_x else dets[i].court[0])
        chosen += [(side, i) for i in picked]
    return chosen


def find_partial_start(all_dets: list[list[Detection]], cfg: TrackerConfig) -> int:
    """The frame of the first third of the video that shows the most players (partial_players),
    the surest of them on a tie: where a partial_start tracking begins."""
    best, best_score = 0, (-1, -1.0)
    for f in range(max(1, len(all_dets) // 3)):
        init = partial_players(all_dets[f], cfg)
        score = (len(init), float(np.mean([all_dets[f][i].conf for _, i in init])) if init else 0.0)
        if score > best_score:
            best, best_score = f, score
    return best


def _take_up(
    all_dets: list[list[Detection]],
    order: range,
    slots: list[_Slot],
    cfg: TrackerConfig,
    assign: np.ndarray,
    on_side=None,
) -> None:
    """_run forward over `order`, giving each empty slot of a side to somebody no slot holds who
    stands in that side's lines for TAKE_UP_S in a row, each step within TAKE_UP_STEP_M, and
    farther than TAKE_UP_AWAY_M from the side's players (partial_start). The slots taken up are
    appended to `slots`."""
    per = cfg.players_per_side
    held_pids = {s.pid for s in slots}
    free = {side: [p for p in range(side * per, (side + 1) * per) if p not in held_pids] for side in (0, 1)}
    need = max(1, round(TAKE_UP_S * cfg.fps))
    pending: list[dict] = []  # somebody seen in a side's lines: {side, pos, count, last}
    for f in order:
        _run(all_dets, range(f, f + 1), slots, cfg, assign, on_side)
        if not (free[0] or free[1]):
            continue
        dets = all_dets[f]
        held = {int(i) for i in assign[:, f] if i >= 0}
        seen: list[int] = []
        for i, d in enumerate(dets):
            if i in held or any(_iou(d.bbox, dets[j].bbox) > 0.3 for j in held):
                continue
            for side in (0, 1):
                if not free[side] or not _in_lines(d, side, cfg.court_width, cfg.court_length, cfg.net_y):
                    continue
                if any(s.side == side and np.linalg.norm(s.pos - d.court) < TAKE_UP_AWAY_M for s in slots):
                    continue
                near = [p for p in pending if p["side"] == side and p["last"] == f - 1]
                p = min(near, key=lambda p: np.linalg.norm(p["pos"] - d.court), default=None)
                if p is None or np.linalg.norm(p["pos"] - d.court) > TAKE_UP_STEP_M or id(p) in seen:
                    p = {"side": side, "pos": d.court.copy(), "count": 0, "last": f}
                    pending.append(p)
                p["pos"], p["count"], p["last"] = d.court.copy(), p["count"] + 1, f
                seen.append(id(p))
                if p["count"] >= need:
                    pid = free[side].pop(0)
                    slots.append(_Slot(pid, side, d))
                    assign[pid, f] = i
                    pending = [q for q in pending if q is not p]
                    held.add(i)
                break
        pending = [p for p in pending if p["last"] == f]


def _run(
    all_dets: list[list[Detection]],
    order: range,
    slots: list[_Slot],
    cfg: TrackerConfig,
    assign: np.ndarray,
    on_side=None,
) -> None:
    on_side = _on_side if on_side is None else on_side
    reacquire = int(cfg.reacquire_after_s * cfg.fps)
    keep_outside = int(round(cfg.keep_outside_s * cfg.fps))
    waiting: list[dict] = []
    for f in order:
        dets = all_dets[f]
        # both sides in one assignment: a detection within the net tolerance is a candidate
        # for the slots of both sides, and must go to one slot at most
        sides = [[on_side(d, side, cfg) for side in (0, 1)] for d in dets]
        cand = [i for i, ok in enumerate(sides) if ok[0] or ok[1]]
        if not cand:
            for s in slots:
                s.miss()
                s.away += 1
            waiting = []
            continue
        in_play = {(i, side): _in_play(dets[i], side, cfg) for i in cand for side in (0, 1) if sides[i][side]}
        cost = np.full((len(slots), len(cand)), INF)
        for a, s in enumerate(slots):
            pred = s.predict()
            gate = min(cfg.gate_base + cfg.gate_growth * s.missed, cfg.gate_max)
            lost = s.missed > reacquire
            for b, i in enumerate(cand):
                if not sides[i][s.side]:
                    continue
                d = dets[i]
                dist = float(np.linalg.norm(d.court - pred))
                app = appearance_distance(s.app, d.app)
                back_in = lost and cfg.only_players
                if back_in and not _in_lines(d, s.side, cfg.court_width, cfg.court_length, cfg.net_y):
                    continue
                if dist > gate and not back_in and not (lost and app < 0.45):
                    continue
                # somebody standing away from the lines: only the player who was just
                # there, never a spectator taken for a player the detector lost
                if not in_play[i, s.side] and (s.missed > keep_outside or dist > cfg.gate_base):
                    continue
                if cfg.only_players and not in_play[i, s.side] and _iou(s.box, d.bbox) < SAME_BOX:
                    continue
                cost[a, b] = dist + cfg.app_weight * app + (1.0 - d.conf) * 0.5
        rows, cols = linear_sum_assignment(cost)
        matched = set()
        for a, b in zip(rows, cols):
            if cost[a, b] >= INF:
                continue
            s, i = slots[a], cand[b]
            crowded = any(_iou(dets[i].bbox, dets[j].bbox) > 0.15 for j in range(len(dets)) if j != i)
            s.update(dets[i], update_app=not crowded, cfg=cfg)
            assign[s.pid, f] = i
            matched.add(a)
        for a, s in enumerate(slots):
            if a not in matched:
                s.miss()
        if cfg.take_back_s is not None:
            waiting = _take_back(dets, f, slots, cfg, assign, waiting, order.step)


MIN_OUTFIT_GAP = 0.3  # Hellinger distance between two partners' outfits below which they look alike
SWAP_NEAR, SWAP_FAR = 3.0, 60.0  # cost of changing who is who: where partners meet / anywhere else
MEET_M = 1.5  # partners closer than this can be mistaken for one another


def _hellinger(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance of each row of x (colour histograms) to the histogram c, in [0, 1]."""
    bc = np.sqrt(np.clip(x, 0, None)) @ np.sqrt(np.clip(c, 0, None))
    bc = bc / np.maximum(np.sqrt(x.sum(axis=1) * c.sum()), 1e-9)
    return np.sqrt(np.clip(1.0 - bc, 0.0, None))


@dataclass
class _Evidence:
    """What one thing two partners wear (`cue`: a colour histogram of the detections) says of who is
    who on every frame: > 0 when the tracks wear what they should."""

    sig: np.ndarray  # (n,)
    near: np.ndarray  # (n,) bool: frames where a swap is physically possible
    gap: float  # how different the two partners are


def _evidence(all_dets, assign: np.ndarray, a: int, b: int, cue: str, fps: float, init_frame: int) -> _Evidence | None:
    """The two partners in slots `a` and `b`, learnt from the frames where both are clearly apart,
    against what every box that touches no other one shows; None when they are too seldom seen."""
    n = assign.shape[1]
    frames, da, db = [], [], []  # both partners clearly apart: their outfits are learnt here
    lone: list[tuple[int, int, np.ndarray]] = []  # (frame, 0 = track a / 1 = track b, outfit seen)
    near = np.ones(n, bool)
    for f in range(n):
        i, j = assign[a, f], assign[b, f]
        dets = all_dets[f]
        if i >= 0 and j >= 0:
            di, dj = dets[i], dets[j]
            apart = np.linalg.norm(di.court - dj.court) > MEET_M and _iou(di.bbox, dj.bbox) == 0.0
            near[f] = not apart
            wi, wj = getattr(di, cue), getattr(dj, cue)
            if apart and wi is not None and wj is not None:
                frames.append(f)
                da.append(wi)
                db.append(wj)
                continue
        # one partner hidden or the two close together: a box that touches no other
        # one still shows who it is
        for which, k in ((0, i), (1, j)):
            if (
                k >= 0
                and getattr(dets[k], cue) is not None
                and all(_iou(dets[k].bbox, d.bbox) == 0.0 for m, d in enumerate(dets) if m != k)
            ):
                lone.append((f, which, getattr(dets[k], cue)))
    if len(frames) < 20:
        return None
    frames = np.array(frames)
    da, db = np.array(da, dtype=np.float64), np.array(db, dtype=np.float64)
    # each partner's outfit: from the frames around the initialisation frame (where the
    # names are right by definition), then refined on the whole video
    order = np.argsort(np.abs(frames - init_frame))[: max(20, int(2 * fps))]
    ca, cb = da[order].mean(axis=0), db[order].mean(axis=0)
    x = np.concatenate([da, db])
    for _ in range(5):
        is_a = _hellinger(x, ca) <= _hellinger(x, cb)
        if is_a.all() or not is_a.any():
            break
        ca, cb = x[is_a].mean(axis=0), x[~is_a].mean(axis=0)
    sig = np.zeros(n)
    sig[frames] = (_hellinger(da, cb) - _hellinger(da, ca)) - (_hellinger(db, cb) - _hellinger(db, ca))
    if lone:
        lf = np.array([f for f, _, _ in lone])
        sign = np.array([1.0 if which == 0 else -1.0 for _, which, _ in lone])
        la = np.array([seen for _, _, seen in lone], dtype=np.float64)
        np.add.at(sig, lf, sign * (_hellinger(la, cb) - _hellinger(la, ca)))
    return _Evidence(sig, near, float(_hellinger(ca[None], cb)[0]))


def fix_swaps(all_dets: list[list[Detection]], assign: np.ndarray, cfg: TrackerConfig, init_frame: int) -> int:
    """Undo identity swaps between the two partners of a side, from what they wear.

    The frame-by-frame tracker follows positions: when two partners cross or hide one
    another (seen from the side, the far pair does it all the time), it can come out
    with the names exchanged, and nothing brings them back. Here the whole video is
    looked at again: each partner's outfit is learnt from the frames where both are
    clearly apart, then the most likely sequence of "straight / swapped" is decoded
    (Viterbi) from what every box that touches no other one shows, changing only
    where the partners meet or one of them was lost.
    The names given on the initialisation frame are the truth. Two partners in the same
    kit are told apart by their shoes. Returns the number of frames relabelled; nothing is
    touched when the shoes are alike too.
    """
    if cfg.players_per_side != 2:
        return 0
    n = assign.shape[1]
    fixed = 0
    for side in (0, 1):
        a, b = 2 * side, 2 * side + 1
        seen = _evidence(all_dets, assign, a, b, "app", cfg.fps, init_frame)
        if seen is not None and seen.gap < MIN_OUTFIT_GAP:
            seen = _evidence(all_dets, assign, a, b, "shoes", cfg.fps, init_frame)
        if seen is None or seen.gap < MIN_OUTFIT_GAP:
            continue
        sig = seen.sig
        switch = np.where(seen.near | np.roll(seen.near, 1), SWAP_NEAR, SWAP_FAR)
        # Viterbi over two states: 0 = straight, 1 = swapped
        cost = np.zeros((n, 2))
        back = np.zeros((n, 2), dtype=np.int8)
        emit = np.stack([-sig, sig], axis=1)
        emit[init_frame, 1] += 1e6
        cost[0] = emit[0]
        for f in range(1, n):
            for s in (0, 1):
                stay, change = cost[f - 1, s], cost[f - 1, 1 - s] + switch[f]
                back[f, s] = s if stay <= change else 1 - s
                cost[f, s] = min(stay, change) + emit[f, s]
        state = int(np.argmin(cost[-1]))
        for f in range(n - 1, -1, -1):
            if state == 1:
                assign[a, f], assign[b, f] = assign[b, f], assign[a, f]
                fixed += 1
            state = int(back[f, state])
    return fixed


STATIC_SHARE = 0.5  # an official's spot is occupied in more than this share of the frames
STATIC_OUT_M = 0.2  # ... and lies at least this far outside the court lines
STATIC_RADIUS_M = 0.7  # detections this close to a spot are ignored
_GRID_M, _CELL_HALF_M = 0.2, 0.4


def static_spots(all_dets: list[list[Detection]], cfg: TrackerConfig) -> list[tuple[float, float]]:
    """Where officials stand: spots outside the court lines (by STATIC_OUT_M) that somebody
    occupies in more than STATIC_SHARE of the frames of the video. Players do not stand on
    one spot outside the lines for half a match; a line judge or a service judge does, and
    when a player is not detected the tracker can take the official instead. Searched where
    detections can be candidates (the court and the tracker's margins)."""
    from scipy import ndimage

    xs = np.arange(-cfg.lateral_margin, cfg.court_width + cfg.lateral_margin + 1e-9, _GRID_M)
    ys = np.arange(-cfg.back_margin, cfg.court_length + cfg.back_margin + 1e-9, _GRID_M)
    share = np.zeros((len(ys), len(xs)))
    for dets in all_dets:
        hit = np.zeros_like(share, dtype=bool)
        for d in dets:
            hit |= np.outer(np.abs(ys - d.court[1]) < _CELL_HALF_M, np.abs(xs - d.court[0]) < _CELL_HALF_M)
        share += hit
    share /= max(1, len(all_dets))
    X, Y = np.meshgrid(xs, ys)
    m = STATIC_OUT_M
    outside = (X < -m) | (X > cfg.court_width + m) | (Y < -m) | (Y > cfg.court_length + m)
    labels, n = ndimage.label((share > STATIC_SHARE) & outside)
    spots = []
    for k in range(1, n + 1):
        w = np.where(labels == k, share, 0.0)  # the spot: centre of the patch
        spots.append((round(float((w * X).sum() / w.sum()), 2), round(float((w * Y).sum() / w.sum()), 2)))
    return spots


OUTFIT_NET_BAND_M = 2.0  # metres each side of the net where the outfit decides the side
OUTFIT_LEARN_AWAY_M = 2.0  # outfits are learnt from boxes at least this far from the net
MIN_TEAM_GAP = 0.3  # outfits closer than this (Hellinger) are not told apart
OUTFIT_MARGIN = 0.2  # share of that distance a box must lean towards one outfit
OCCLUDED_SHARE = 0.3  # part of a box a box in front may cover before its colours are not its own


def _team_outfits(all_dets, assign: np.ndarray, cfg: TrackerConfig):
    """(outfit of side 0, outfit of side 1, distance between them) from what each side's
    slots hold away from the net, in boxes that touch no other one; None when a side has
    fewer than 2 s of such boxes."""
    out = []
    for side in (0, 1):
        apps = []
        for pid in range(side * cfg.players_per_side, (side + 1) * cfg.players_per_side):
            for f in range(assign.shape[1]):
                i = assign[pid, f]
                if i < 0:
                    continue
                d = all_dets[f][i]
                if d.app is None or abs(d.court[1] - cfg.net_y) < OUTFIT_LEARN_AWAY_M:
                    continue
                if any(_iou(d.bbox, o.bbox) > 0 for k, o in enumerate(all_dets[f]) if k != i):
                    continue
                apps.append(d.app)
        if len(apps) < 2 * cfg.fps:
            return None
        apps = np.array(apps, dtype=np.float64)
        dist = _hellinger(apps, apps.mean(axis=0))
        out.append(apps[dist <= np.percentile(dist, 80)].mean(axis=0))  # the 20 % least like it dropped
    return out[0], out[1], float(_hellinger(out[0][None], out[1])[0])


def _occluded(d: Detection, others) -> bool:
    """A box in front of this one (its bottom lower in the picture) covers a good part of it."""
    x1, y1, x2, y2 = d.bbox
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    for o in others:
        if o.bbox[3] <= y2:
            continue
        w = min(x2, o.bbox[2]) - max(x1, o.bbox[0])
        h = min(y2, o.bbox[3]) - max(y1, o.bbox[1])
        if w > 0 and h > 0 and w * h / area > OCCLUDED_SHARE:
            return True
    return False


def _outfit_rule(all_dets, assign: np.ndarray, cfg: TrackerConfig):
    """The side test of the one-outfit-per-side rule, from a first tracking `assign`: each
    side's outfit is learnt where position alone is reliable (away from the net); a detection
    leaning towards one outfit by OUTFIT_MARGIN of the gap between the two, and not hidden
    behind another box, is labelled with that team; within OUTFIT_NET_BAND_M of the net a
    labelled detection is a candidate for its team's side only, on whichever side its feet
    were projected (a jump at the net throws them over). None when the two outfits are
    closer than MIN_TEAM_GAP: then the teams cannot be told apart and nothing changes."""
    outfits = _team_outfits(all_dets, assign, cfg)
    if outfits is None or outfits[2] < MIN_TEAM_GAP:
        print("[nitobad] tracking: the two sides' outfits are not told apart, one-outfit rule not applied")
        return None
    c0, c1, gap = outfits
    team = {}
    for dets in all_dets:
        for k, d in enumerate(dets):
            if d.app is None or _occluded(d, [o for m, o in enumerate(dets) if m != k]):
                continue
            a = np.asarray(d.app, dtype=np.float64)[None]
            lean = float(_hellinger(a, c1)[0] - _hellinger(a, c0)[0]) / gap
            if abs(lean) > OUTFIT_MARGIN:
                team[id(d)] = 0 if lean > 0 else 1

    def on_side(det: Detection, side: int, cfg: TrackerConfig) -> bool:
        t = team.get(id(det))
        if t is None or abs(det.court[1] - cfg.net_y) >= OUTFIT_NET_BAND_M:
            return _on_side(det, side, cfg)
        return t == side and -cfg.lateral_margin <= det.court[0] <= cfg.court_width + cfg.lateral_margin

    return on_side


def track(
    all_dets: list[list[Detection]], cfg: TrackerConfig, init_frame: int, init: list[tuple[int, int]] | None = None
) -> np.ndarray:
    """Return assign[pid, frame] = detection index (or -1).

    `init`: who is who on the initialisation frame, as (side, detection index) per player,
    when it is already known (a second tracking of the same video); found otherwise.
    With cfg.ignore_static_officials the detections near static_spots are left out of the
    tracking; the indices returned are still those of all_dets."""
    if cfg.ignore_static_officials:
        spots = static_spots(all_dets, cfg)
        if spots:
            r = STATIC_RADIUS_M
            keep = [
                [i for i, d in enumerate(dets) if all(np.hypot(*(d.court - s)) >= r for s in spots)]
                for dets in all_dets
            ]
            print(f"[nitobad] tracking: officials' spots ignored {spots}")
            sub = [[all_dets[f][i] for i in k] for f, k in enumerate(keep)]
            if init is not None:
                pos = {i: j for j, i in enumerate(keep[init_frame])}
                if any(i not in pos for _, i in init):
                    raise ValueError("a player given on the initialisation frame stands on an official's spot")
                init = [(side, pos[i]) for side, i in init]
            sub_assign = _track(sub, cfg, init_frame, init)
            out = np.full_like(sub_assign, -1)
            for f, k in enumerate(keep):
                held = sub_assign[:, f] >= 0
                out[held, f] = np.asarray(k, dtype=np.int32)[sub_assign[held, f]]
            return out
    return _track(all_dets, cfg, init_frame, init)


def _track(
    all_dets: list[list[Detection]], cfg: TrackerConfig, init_frame: int, init: list[tuple[int, int]] | None
) -> np.ndarray:
    n = len(all_dets)
    n_players = 2 * cfg.players_per_side
    assign = np.full((n_players, n), -1, dtype=np.int32)
    if init is None:
        init = initial_players(
            all_dets[init_frame], cfg.players_per_side, cfg.flip_x, cfg.court_width, cfg.court_length, cfg.net_y
        )
    partial = init is None and cfg.partial_start
    if partial:
        init = partial_players(all_dets[init_frame], cfg)
    if init is None:
        raise ValueError("players not visible on the initialisation frame")
    # slot of each player given: side A's first, then side B's (all of them unless partial)
    pids, count = [], [0, 0]
    for side, _ in init:
        pids.append(side * cfg.players_per_side + count[side])
        count[side] += 1

    def make_slots() -> list[_Slot]:
        return [_Slot(pid, side, all_dets[init_frame][i]) for pid, (side, i) in zip(pids, init)]

    def run(on_side=None) -> None:
        for pid, (_, i) in zip(pids, init):
            assign[pid, init_frame] = i
        # with a partial start, the players taken up on the way are followed forward only
        forward = _take_up if partial else _run
        forward(all_dets, range(init_frame + 1, n), make_slots(), cfg, assign, on_side)
        _run(all_dets, range(init_frame - 1, -1, -1), make_slots(), cfg, assign, on_side)

    run()
    if cfg.one_outfit_per_side:
        rule = _outfit_rule(all_dets, assign, cfg)
        if rule is not None:
            assign[:] = -1
            run(rule)
    swapped = fix_swaps(all_dets, assign, cfg, init_frame) if cfg.fix_swaps else 0
    if swapped:
        print(f"[nitobad] tracking: partners' names put back on {swapped} frames ({swapped / cfg.fps:.1f} s)")
    return assign
