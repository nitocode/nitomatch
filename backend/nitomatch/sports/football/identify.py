"""Joins the pieces of tracks into players (step `identify`), camera by camera.

A track breaks when players cross or hide each other, and `teams` cuts a track where it jumps to a player of
another colour: on a 5-minute clip, about 100 pieces per camera for 10 players. `identify` joins them back into as
many players as the match file gives (`size`, or the players listed; 5 per team when it says nothing), team by
team:

- two pieces seen at the same time are two people;
- nobody teleports: from the end of a piece to the start of the next one, at most ~7 m/s;
- the more alike they look (colours of head, torso, shorts, legs; height in metres), the likelier one player;
- a shirt number read on the video (numbers.py) is a name: in a team, the pieces with the same number are one
  player, two numbers are two players.

All the colours of a team are one pool: `teams` can split one shirt in several colours (light and shade), and those
must not become extra players. A team never gets more players than the match file says. What the owner said in
names.yaml comes first: a named piece is that player (and of their team, whatever its colour), "@A" is someone of
team A, "@none" is not a player.

In each pool, the pieces are joined group by group: again and again the two groups most likely to be one player,
compared on the appearance of all their pieces (not only the neighbouring ones: a piece seen badly cannot bridge two
players), until K players are left. The join can get stuck before (every pair left is seen at the same time
somewhere): two groups that look the same, kept apart by a few pieces of someone else, are then joined without
those pieces (`settle`). The pieces left go to the player they can belong to and look like; one seen clearly that
looks like none of them is left out rather than given to the least unlike (it made players of several people).
Writes players.json next to tracks.csv. The looks read from the video are kept in looks.npz: running the step again
(after naming players) reads only what is new.
"""

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...images import read_image, write_image
from .frames import GRID_S

MIN_PIECE_S = 0.5  # shorter pieces are left out
PATH_S = 0.5  # the way of a piece is kept every this many seconds
END_S = 0.4  # a piece's start / end position: median over its first / last this many seconds
OVERLAP_S = 0.2  # two pieces of one player may overlap this much (the tracker restarts a box)
MAX_GAP_S = 120.0  # the unseen-time cost stops growing after this
REACH_M, SPEED = 2.0, 7.0  # a link is impossible beyond REACH_M + SPEED * gap metres
NEAR_M, PACE = 1.0, 2.5  # typical distance between two pieces of one player: NEAR_M + PACE * gap
GAP_COST = 0.05  # per second unseen: prefer the closest piece in time
# Appearance: what tells two players of the same team apart. Measured on the test clips (AUC, 1 = perfect):
# legs and shoes 0.80-0.87, colour histogram 0.75-0.81, torso 0.66-0.72, height 0.64-0.75; all together 0.85.
# The arms (the sides of the box, at the height of the torso) and the feet tell apart two teammates in the same bib
# and the same shorts: bare arms against black sleeves, blue shoes against red ones (23 Nov match: two players told
# apart by nothing else, and taken for each other). Both need the player cut out of what is behind him (FG_DIFF).
BANDS = {
    "head": (0.0, 0.14),
    "torso": (0.15, 0.50),
    "shorts": (0.52, 0.70),
    "legs": (0.72, 0.95),
    "arms": (0.18, 0.48),
    "feet": (0.92, 1.0),
}
SCALES = {"head": 15.0, "torso": 5.0, "shorts": 5.0, "legs": 7.0, "arms": 7.0, "feet": 9.0, "hist": 0.1, "height": 0.05}
FG_DIFF = 30  # a pixel this far (any colour channel) from the pitch with nobody on it is somebody
FG_BAND = 0.3  # the torso is read on the player's own pixels when they fill this share of its band
EMPTY_FRAMES = 41  # the pitch with nobody on it: the median of this many frames spread over the video
EMPTY = "empty.jpg"  # ...kept next to tracks.csv
LOOKS_VERSION = 2  # looks.npz made otherwise (no arms, no feet) is read again from the video
APPEARANCE = 4.0  # weight of the appearance against the position
UNSEEN = 1.0  # appearance cost when a piece has no clear view (cut by the edge, overlapped)
SAMPLE_S = 0.5  # one look at a piece every this many seconds...
MAX_LOOKS = 400  # ...at most this many per piece (40 until the tracks were cut where the look changes: a
#                         track of 5 minutes was then looked at every 8 s, too far apart to see it change player)
CUT_STEPS = 48  # where a long piece changes look is first searched at this many places, then around the best
MIN_LOOKS = 5  # pieces with fewer clear looks join a player afterwards, on where they are
MIN_BOX_PX = 45  # boxes smaller than this (far away) give no look: their colours are too blurred
CAP = 9.0  # no single clue can cost more than this
SURE = 2.5  # once k players are found, groups still join below this cost (about the same player)
CLASH_SHARE = 0.25  # the join stuck with more than k groups: two groups looking the same (appearance cost below
CLASH_LOOK = 4.0  # CLASH_LOOK, a player against himself) kept apart by pieces seen at the same time or out of
#                         reach, less than CLASH_SHARE of the smaller one: one player, those pieces taken out (someone
#                         else's, put back afterwards). Match of 23 Nov: one player was two groups 0.1 apart, kept apart
#                         by 11 % of moments, the second one scattered over his teammates. Two teammates are seen at
#                         the same time far more (both on the pitch) and look less alike.
ATTACH_LOOK = 12.0  # a piece seen clearly, left after the join, goes to a player only if it looks this much like
#                         him at most (3 times a player against himself): else it is left out. Match of 23 Nov: the
#                         Rouges' main shirt colour 64-94 % of each one's time -> 90-98 %, for 9 % of the time left out
# How much each clue tells two teammates apart (23 Nov match, 6 looks a side, AUC, team without bibs - team in
# bibs: colour histogram 0.94-0.99, torso 0.93-0.72, shorts 0.83-0.84, arms 0.82-0.77, legs 0.79-0.80, feet
# 0.74-0.89, height 0.64-0.82, head 0.69-0.65): its weight in `look_cost`
CLUES = {"head": 0.4, "torso": 1.5, "shorts": 1.2, "legs": 1.0, "arms": 1.0, "feet": 1.0, "hist": 2.0, "height": 0.6}
CUT_LOOK = 3.0  # a piece whose two parts look less alike than this (look_cost: about 1 for one player, 4 for
CUT_MIN_LOOKS = 4  # two teammates), each seen clearly this many times: the track jumped to someone else, cut there
CUT_GAP_S = 2.0  # ...between two clear looks, where its box crosses another one (CUT_TOUCH); crossing others
CUT_TOUCH = 0.1  # for longer than this (or the looks this far apart, no crossing seen): what is between is a
#                         piece of its own
LOOKS = "looks.npz"  # the looks read from the video, next to tracks.csv
SEEK_FRAMES = 250  # reading the video: further than this to the next look, jump rather than decode


@dataclass
class Piece:
    track_id: int
    first_frame: int
    last_frame: int
    group: str
    team: str
    start_t: float
    end_t: float
    start_xy: np.ndarray
    end_xy: np.ndarray
    seen_s: float
    looks: dict = field(default_factory=dict)  # appearance: Lab per body band, colour histogram, height (m)
    path: np.ndarray | None = None  # where it goes: rows (time, x_m, y_m) every PATH_S (lineup.complete)
    boxes: np.ndarray | None = None  # its first and its last box in the image (2, 4): lineup.touching
    number: int | None = None  # the shirt number read on it (numbers.py), when one was

    @property
    def key(self) -> tuple[int, int, int]:
        return self.track_id, self.first_frame, self.last_frame

    @property
    def height(self) -> float | None:
        return self.looks.get("height")


def clue_distance(a: dict, b: dict, name: str) -> float | None:
    if a.get(name) is None or b.get(name) is None:
        return None
    if name == "hist":
        return float(1 - np.sum(np.sqrt(a[name] * b[name])))  # 0 = same colours, 1 = nothing in common
    if name == "height":
        return abs(a[name] - b[name])
    from .teams import WEIGHTS

    return float(np.linalg.norm((a[name] - b[name]) * WEIGHTS))


def appearance_cost(a: dict, b: dict) -> float:
    """How unlike two appearances look: about 0.5 for the same player, 2 or more for two teammates."""
    found = [clue_distance(a, b, n) for n in SCALES]
    terms = [min((d / SCALES[n]) ** 2, CAP) for n, d in zip(SCALES, found) if d is not None]
    return float(np.mean(terms)) if terms else UNSEEN


def look_cost(a: dict, b: dict) -> float | None:
    """appearance_cost with each clue weighted by how well it tells teammates apart (CLUES): about 1 for one
    player, 4 or more for two teammates; None when nothing can be compared."""
    total = weight = 0.0
    for name, scale in SCALES.items():
        d = clue_distance(a, b, name)
        if d is not None:
            total += CLUES[name] * min((d / scale) ** 2, CAP)
            weight += CLUES[name]
    return total / weight if weight else None


def changes(looks: list[dict], heights_m: list[float]) -> list[int]:
    """Where the look of a piece changes for good (the track jumped to another player): indices k such that the
    looks before k and from k on are two people. The clearest change first, then each side again. The place is
    searched on the averages of each side (they are furthest apart exactly where the look changes; medians hardly
    move while one side is mostly one person), then judged on the medians (a few odd looks do not make a change)."""

    def blend(part):
        out = {}
        for name in list(BANDS) + ["hist"]:
            values = [x[name] for x in part if x.get(name) is not None]
            out[name] = np.mean(values, axis=0) if len(values) >= 3 else None
        return out

    def apart(lo, k, hi):  # as look_cost, without its ceiling: two very different people must not tie everywhere
        a, b = blend(looks[lo:k]), blend(looks[k:hi])
        found = [(clue_distance(a, b, name), name) for name in a]
        return sum(CLUES[name] * (d / SCALES[name]) ** 2 for d, name in found if d is not None) if found else -1.0

    out, todo = [], [(0, len(looks))]
    while todo:
        lo, hi = todo.pop()
        first, last = lo + CUT_MIN_LOOKS, hi - CUT_MIN_LOOKS
        if last < first:
            continue
        step = max(1, (last - first) // CUT_STEPS)
        _, k = max((apart(lo, k, hi), -k) for k in range(first, last + 1, step))
        if step > 1:  # then every place around the best one
            _, k = max((apart(lo, j, hi), -j) for j in range(max(first, -k - step), min(last, -k + step) + 1))
        k = -k
        cost = look_cost(summarise(looks[lo:k], heights_m[lo:k]), summarise(looks[k:hi], heights_m[k:hi]))
        if cost is not None and cost > CUT_LOOK:
            out.append(k)
            todo += [(lo, k), (k, hi)]
    return sorted(out)


def overlaps(box, others) -> float:
    """The most the box overlaps one of the others (intersection over union), itself left out."""
    others = np.asarray(others, float).reshape(-1, 4)
    others = others[np.abs(others - np.asarray(box, float)).sum(axis=1) > 1e-6]
    if not len(others):
        return 0.0
    x1, y1, x2, y2 = box
    inter = np.clip(np.minimum(x2, others[:, 2]) - np.maximum(x1, others[:, 0]), 0, None) * np.clip(
        np.minimum(y2, others[:, 3]) - np.maximum(y1, others[:, 1]), 0, None
    )
    union = (x2 - x1) * (y2 - y1) + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) - inter
    return float((inter / np.maximum(union, 1e-9)).max())


def jump_frames(rows: np.ndarray, frames: dict, before: int, after: int) -> list[int]:
    """A track looks like someone else from frame `after` on, and like before up to frame `before`: where it
    jumped. rows = the track (frame, time, x1, y1, x2, y2), frames = frame -> every person box. Returns the first
    frames of the new pieces: one (the frame where its box crosses another one the most; halfway when it crosses
    nobody), or two when it is among others for long (what is between is nobody's for sure)."""
    between = rows[(rows[:, 0] > before) & (rows[:, 0] < after)]
    touch = np.array([overlaps(r[2:6], frames.get(int(r[0]), [])) for r in between])
    met = np.flatnonzero(touch >= CUT_TOUCH)
    if len(met):
        first, last = between[met[0]], between[met[-1]]
        if last[1] - first[1] > CUT_GAP_S:
            return [int(first[0]), int(last[0]) + 1]
        return [int(between[int(np.argmax(touch))][0])]
    if len(between) and between[-1, 1] - between[0, 1] > CUT_GAP_S:
        return [before + 1, after]
    return [(before + after) // 2 + 1]


def motion_cost(a: Piece, b: Piece) -> float | None:
    """Cost of `b` coming after `a` for one player, from where and when they end and start; None when impossible
    (seen at the same time, or too far to run there)."""
    gap = b.start_t - a.end_t
    if gap < -OVERLAP_S:
        return None
    gap = max(gap, 0.0)
    dist = float(np.linalg.norm(b.start_xy - a.end_xy))
    if dist > REACH_M + SPEED * gap:
        return None
    return min((dist / (NEAR_M + PACE * gap)) ** 2, CAP) + GAP_COST * min(gap, MAX_GAP_S)


def overlap(a: Piece, b: Piece) -> bool:
    """Seen at the same time (more than OVERLAP_S): two different people."""
    first, second = sorted((a, b), key=lambda p: p.start_t)
    return second.start_t < first.end_t - OVERLAP_S


class Group:
    """A player being put together: pieces that never overlap in time, their common appearance, and the name
    given in names.yaml when some of its pieces were named."""

    def __init__(self, pieces: list[Piece], name: str | None = None, refused: set | frozenset = frozenset()):
        self.pieces = sorted(pieces, key=lambda p: p.start_t)
        self.looks = prototype(self.pieces)
        self.name = name
        self.refused = set(refused)  # names some of its pieces must not get ("!1083@84" in names.yaml)

    @property
    def seen_s(self) -> float:
        return sum(p.seen_s for p in self.pieces)

    def __add__(self, other: "Group") -> "Group":
        return Group(self.pieces + other.pieces, self.name or other.name, self.refused | other.refused)


def prototype(pieces: list[Piece]) -> dict:
    """The appearance of a group of pieces: each clue averaged, weighted by how many looks gave it."""
    out = {}
    for name in list(BANDS) + ["hist", "height"]:
        count = "n_height" if name == "height" else "n"
        values = [(p.looks[name], p.looks.get(count, 1)) for p in pieces if p.looks.get(name) is not None]
        out[name] = (
            np.average(np.array([v for v, _ in values], dtype=float), axis=0, weights=[w for _, w in values])
            if values
            else None
        )
    return out


def merge_cost(a: Group, b: Group) -> float | None:
    """How unlikely it is that two groups are one player; None when impossible (two different names, they overlap
    in time, or a junction between their pieces cannot be run)."""
    if a.name and b.name and a.name != b.name:
        return None
    if (a.name and a.name in b.refused) or (b.name and b.name in a.refused):
        return None
    merged = sorted([(p, 0) for p in a.pieces] + [(p, 1) for p in b.pieces], key=lambda x: x[0].start_t)
    junctions = []
    for (x, gx), (y, gy) in zip(merged, merged[1:]):
        if gx == gy:
            continue
        cost = motion_cost(x, y)
        if cost is None:
            return None
        junctions.append(cost)
    return APPEARANCE * appearance_cost(a.looks, b.looks) + float(np.mean(junctions))


def cluster(
    pieces: list[Piece],
    k: int,
    named: dict[str, list[Piece]] | None = None,
    refused: dict[int, set] | None = None,
    sure: frozenset | set = frozenset(),
) -> list[Group]:
    """At most k players from the pieces, named ones then biggest first. `named` = pieces the owner named in
    names.yaml: each name starts as one group; `refused` = id(piece) -> names that piece must not get. Then the
    pieces seen clearly enough are joined, group by group (`join`); then every other piece, longest first, goes to
    the player it can belong to (seen at other times, reachable on foot) and looks most like. A piece that fits
    nobody is left out. `sure` = the names the owner gave himself: when there are more groups than k, they are kept
    before the ones named by a shirt number read."""
    if k <= 0:
        return []
    named, refused = named or {}, refused or {}

    def group(chosen, name=None):
        return Group(chosen, name, set().union(*(refused.get(id(p), set()) for p in chosen)))

    start, taken = [], set()
    for name, chosen in named.items():
        kept = []
        for piece in sorted(chosen, key=lambda p: -p.seen_s):  # two named pieces seen at once: keep the longest
            if not any(overlap(piece, q) for q in kept) and name not in refused.get(id(piece), set()):
                kept.append(piece)
        if kept:
            start.append(group(kept, name))
            taken.update(id(p) for p in kept)
    clear = [group([p]) for p in pieces if p.looks.get("n", 0) >= MIN_LOOKS and id(p) not in taken]
    players = settle(Joiner(start + clear).join(k), k, taken) if start + clear else []
    if sure:
        players.sort(key=lambda g: (g.name not in sure, g.name is None, -g.seen_s))
    players = players[:k]
    taken = {id(p) for g in players for p in g.pieces}
    for piece in sorted((p for p in pieces if id(p) not in taken), key=lambda p: -p.seen_s):
        alone = group([piece])
        costs = [(merge_cost(g, alone), n) for n, g in enumerate(players)]
        costs = [(c, n) for c, n in costs if c is not None]
        if costs:
            n = min(costs)[1]
            # seen clearly and like none of the players free then: someone else, or one of them while another piece
            # took his place; left out rather than given to the least unlike
            if (
                piece.looks.get("n", 0) >= MIN_LOOKS
                and APPEARANCE * appearance_cost(players[n].looks, alone.looks) > ATTACH_LOOK
            ):
                continue
            players[n] = players[n] + alone
        elif len(players) < k:
            players.append(alone)
    return sorted(players, key=lambda g: (g.name is None, -g.seen_s))


def motion_costs(gap: np.ndarray, dist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """motion_cost for many junctions at once: (costs, possible)."""
    ahead = np.maximum(gap, 0.0)
    possible = (gap >= -OVERLAP_S) & (dist <= REACH_M + SPEED * ahead)
    cost = np.minimum((dist / (NEAR_M + PACE * ahead)) ** 2, CAP) + GAP_COST * np.minimum(ahead, MAX_GAP_S)
    return cost, possible


class Joiner:
    """Groups being joined, their pieces in arrays: the cost of joining one group with every other one is computed
    at once (the same as merge_cost, pair by pair, but hundreds of times faster on a whole match)."""

    def __init__(self, groups: list[Group]):
        self.groups = list(groups)
        n = len(self.groups)
        pieces = [p for g in self.groups for p in g.pieces]
        self.label = np.array([k for k, g in enumerate(self.groups) for _ in g.pieces], int)
        self.start = np.array([p.start_t for p in pieces], float)
        self.end = np.array([p.end_t for p in pieces], float)
        self.sxy = np.array([p.start_xy for p in pieces], float).reshape(-1, 2)
        self.exy = np.array([p.end_xy for p in pieces], float).reshape(-1, 2)
        self.alive = np.ones(n, bool)
        self.names = np.array([g.name for g in self.groups], dtype=object)
        self.proto, self.valid = {}, {}
        for name in SCALES:
            size = 128 if name == "hist" else 1 if name == "height" else 3
            self.proto[name] = np.zeros((n, size))
            self.valid[name] = np.zeros(n, bool)
        for k, g in enumerate(self.groups):
            self.set_looks(k, g.looks)
        self.neighbours()

    def set_looks(self, k: int, looks: dict):
        for name in SCALES:
            value = looks.get(name)
            self.valid[name][k] = value is not None
            if value is not None:
                self.proto[name][k] = np.ravel(value)

    def neighbours(self):
        """For each piece, the start of the piece before and after it in its own group."""
        order = np.lexsort((self.start, self.label))
        lab, start = self.label[order], self.start[order]
        first = np.r_[True, lab[1:] != lab[:-1]]
        last = np.r_[lab[1:] != lab[:-1], True]
        before = np.where(first, -np.inf, np.r_[-np.inf, start[:-1]])
        after = np.where(last, np.inf, np.r_[start[1:], np.inf])
        self.before, self.after = np.empty_like(before), np.empty_like(after)
        self.before[order], self.after[order] = before, after

    def appearance(self, g: int) -> np.ndarray:
        total, count = np.zeros(len(self.groups)), np.zeros(len(self.groups))
        for name, scale in SCALES.items():
            if not self.valid[name][g]:
                continue
            a, every = self.proto[name][g], self.proto[name]
            if name == "hist":
                d = 1 - np.sqrt(np.clip(every * a, 0, None)).sum(axis=1)
            elif name == "height":
                d = np.abs(every[:, 0] - a[0])
            else:
                from .teams import WEIGHTS

                d = np.linalg.norm((every - a) * WEIGHTS, axis=1)
            term = np.minimum((d / scale) ** 2, CAP)
            total += np.where(self.valid[name], term, 0.0)
            count += self.valid[name]
        return np.where(count > 0, total / np.maximum(count, 1), UNSEEN)

    def row(self, g: int) -> np.ndarray:
        """The cost of joining group g with each group (inf: impossible, itself, or already joined)."""
        n = len(self.groups)
        mine = np.flatnonzero(self.label == g)
        mine = mine[np.argsort(self.start[mine], kind="stable")]
        gs, ge, gsxy, gexy = self.start[mine], self.end[mine], self.sxy[mine], self.exy[mine]
        other = np.flatnonzero((self.label != g) & self.alive[self.label])
        cost = np.full(n, np.inf)
        if not len(mine) or not len(other):
            return cost
        hs, he = self.start[other], self.end[other]
        # in the two groups' pieces put in time order, a junction is where the group changes: before a piece of
        # the other group comes the last piece of g that starts before it, unless a piece of its own came between
        prev = np.searchsorted(gs, hs, "right") - 1
        nxt = prev + 1
        p, q = np.clip(prev, 0, len(gs) - 1), np.clip(nxt, 0, len(gs) - 1)
        j1 = (prev >= 0) & (gs[p] > self.before[other])
        j2 = (nxt < len(gs)) & (gs[q] < self.after[other])
        c1, ok1 = motion_costs(hs - ge[p], np.linalg.norm(self.sxy[other] - gexy[p], axis=1))
        c2, ok2 = motion_costs(gs[q] - he, np.linalg.norm(gsxy[q] - self.exy[other], axis=1))
        lab = self.label[other]
        bad = np.bincount(lab, weights=((j1 & ~ok1) | (j2 & ~ok2)).astype(float), minlength=n) > 0
        total = np.bincount(lab, weights=np.where(j1 & ok1, c1, 0.0) + np.where(j2 & ok2, c2, 0.0), minlength=n)
        count = np.bincount(lab, weights=j1.astype(float) + j2.astype(float), minlength=n)
        cost = APPEARANCE * self.appearance(g) + total / np.maximum(count, 1)
        cost[bad | (count == 0) | ~self.alive] = np.inf
        cost[g] = np.inf
        # two names never join; nor a name and a piece refused to it
        name = self.groups[g].name
        if name:
            cost[np.array([m is not None and m != name for m in self.names], bool)] = np.inf
            cost[np.array([name in (h.refused if h is not None else ()) for h in self.groups], bool)] = np.inf
        for refused in self.groups[g].refused:
            cost[self.names == refused] = np.inf
        return cost

    def join(self, k: int) -> list[Group]:
        n = len(self.groups)
        costs = np.full((n, n), np.inf)
        for g in range(n):
            costs[g] = self.row(g)
        best, pick = costs.min(axis=1), costs.argmin(axis=1)
        left = n
        while left > 1:
            i = int(np.argmin(best))
            j = int(pick[i])
            cost = best[i]
            if not np.isfinite(cost) or (left <= k and cost > SURE):
                break  # k players: only the near-certain joins go on (a player this camera never sees must not keep
                #         two halves of another apart)
            self.groups[i] = self.groups[i] + self.groups[j]
            self.groups[j] = None
            self.label[self.label == j] = i
            self.alive[j] = False
            self.names[i], self.names[j] = self.groups[i].name, None
            self.set_looks(i, self.groups[i].looks)
            self.neighbours()
            left -= 1
            costs[j, :] = costs[:, j] = np.inf
            best[j] = np.inf
            new = self.row(i)
            costs[i, :] = costs[:, i] = new
            best[i], pick[i] = new.min(), new.argmin()
            stale = np.flatnonzero(((pick == i) | (pick == j)) & self.alive)
            stale = stale[stale != i]
            if len(stale):
                best[stale], pick[stale] = costs[stale].min(axis=1), costs[stale].argmin(axis=1)
            better = new < best
            best[better], pick[better] = new[better], i
        found = [g for g in self.groups if g is not None]
        return sorted(found, key=lambda g: (g.name is None, -g.seen_s))


def join(groups: list[Group], k: int) -> list[Group]:
    """Again and again, joins the two groups most likely to be one player (alike, and able to run from one piece
    to the next), never two groups seen at the same time nor two names, until k are left. Returns k groups: the
    named ones, then the biggest."""
    if not groups:
        return []
    return Joiner(groups).join(k)[:k]


def clashing(a: list[Piece], b: list[Piece]) -> tuple[list[Piece], list[Piece]]:
    """The pieces of a, and those of b, seen at the same time as a piece of the other."""
    sa, ea = np.array([p.start_t for p in a]), np.array([p.end_t for p in a])
    sb, eb = np.array([p.start_t for p in b]), np.array([p.end_t for p in b])
    both = np.maximum.outer(sa, sb) < np.minimum.outer(ea, eb) - OVERLAP_S
    return [a[i] for i in np.flatnonzero(both.any(axis=1))], [b[j] for j in np.flatnonzero(both.any(axis=0))]


def unreachable(a: list[Piece], b: list[Piece]) -> list[tuple[Piece, Piece]]:
    """The junctions between the pieces of a and those of b that cannot be run: (one piece, the next one)."""
    merged = sorted([(p, 0) for p in a] + [(p, 1) for p in b], key=lambda x: x[0].start_t)
    return [(x, y) for (x, gx), (y, gy) in zip(merged, merged[1:]) if gx != gy and motion_cost(x, y) is None]


def trim(a: Group, b: Group, fixed: set) -> tuple[list[Piece], list[Piece]] | None:
    """a and b without the pieces that keep them apart: where they are seen at the same time, the side that loses
    less; at a junction that cannot be run, the shorter piece. None when it takes more than CLASH_SHARE of the
    smaller group, or a piece in `fixed`."""
    first, second = list(a.pieces), list(b.pieces)
    budget, lost = CLASH_SHARE * min(a.seen_s, b.seen_s), 0.0
    while True:
        in_a, in_b = clashing(first, second)
        if in_a or in_b:
            sides = sorted(
                [(sum(p.seen_s for p in in_a), in_a), (sum(p.seen_s for p in in_b), in_b)], key=lambda x: x[0]
            )
            gone = next((found for _, found in sides if not any(id(p) in fixed for p in found)), None)
        else:
            pairs = unreachable(first, second)
            if not pairs:
                return first, second
            gone = []
            for x, y in pairs:
                choice = [p for p in sorted((x, y), key=lambda p: p.seen_s) if id(p) not in fixed]
                if not choice:
                    return None
                gone.append(choice[0])
        if not gone:
            return None
        lost += sum(p.seen_s for p in {id(p): p for p in gone}.values())
        if lost > budget:
            return None
        ids = {id(p) for p in gone}
        first, second = [p for p in first if id(p) not in ids], [p for p in second if id(p) not in ids]
        if not first or not second:
            return None


def settle(groups: list[Group], k: int, fixed: set = frozenset()) -> list[Group]:
    """The join stopped with more than k groups (every pair left clashes somewhere): joins two groups that look the
    same (CLASH_LOOK) but for a few pieces seen at the same time as the other or out of its reach (see trim): those
    pieces are left for later. The most alike first. Pieces in `fixed` (named ones, by id) are never left. Returns
    the groups, named ones then the biggest."""
    groups = list(groups)
    while len(groups) > k:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                if a.name and b.name and a.name != b.name:
                    continue
                look = APPEARANCE * appearance_cost(a.looks, b.looks)
                if look > CLASH_LOOK or (best is not None and look >= best[0]):
                    continue
                kept = trim(a, b, fixed)
                if kept is None:
                    continue
                first, second = Group(kept[0], a.name, a.refused), Group(kept[1], b.name, b.refused)
                if merge_cost(first, second) is not None:
                    best = (look, a, b, first + second)
        if best is None:
            break
        _, a, b, joined = best
        groups = [g for g in groups if g is not a and g is not b] + [joined]
    return sorted(groups, key=lambda g: (g.name is None, -g.seen_s))


def at_once(pieces: list[Piece]) -> int:
    """How many of these pieces are seen at the same time, most of the time (95th percentile, at least 1)."""
    if not pieces:
        return 0
    times = np.arange(min(p.start_t for p in pieces), max(p.end_t for p in pieces) + 1e-9, 1.0)
    counts = [sum(p.start_t <= t <= p.end_t for p in pieces) for t in times]
    return max(1, int(np.percentile(counts, 95)))


def pools(pieces: list[Piece], config, forced: dict[int, str] | None = None) -> dict[str, list[Piece]]:
    """Who can be whom: one pool per team (all its colours: a colour is a clue, not a wall), one per goalkeeper
    colour of the match file (whoever is in goal in that bib), one per colour of no team. `forced` = id(piece) ->
    team the owner gave it (a name of the match file, "@A"): it comes before the colour."""
    forced = forced or {}
    team_ids = {t.id for t in config.teams}
    out = defaultdict(list)
    for p in pieces:
        team = forced.get(id(p))
        if team is None and p.team in team_ids and not p.group.endswith("-goalkeeper"):
            team = p.team
        out[team if team else p.group].append(p)
    return dict(out)


def squad(config, team_id: str) -> int:
    """How many different players a team has in this match, substitutes included: its size in the match file, else
    the players it lists, else (and at least, once the match file says how many play) a full side (formats.py:
    five when it says nothing)."""
    from .formats import of

    return of(config).squad(config, team_id)


def slots(config, found: dict[str, list[Piece]]) -> dict[str, int]:
    """How many players to find in each pool: a team's squad (`squad`), less one per goalkeeper colour of the
    team; a colour of no team: as many as are seen at once, but none when the match file gives the composition of
    both teams (everybody is in a team: it would only make up extra players)."""
    team_ids = {t.id for t in config.teams}
    known = all(config.team_size(t) for t in team_ids)
    out = {}
    for key, members in found.items():
        if key in team_ids:
            keepers = sum(1 for k, m in found.items() if k.endswith("-goalkeeper") and m and m[0].team == key)
            out[key] = max(squad(config, key) - keepers, 1)
        elif key.endswith("-goalkeeper"):
            out[key] = 1
        else:
            out[key] = 0 if known else at_once(members)
    return out


def whole(box, others: list, width: int, height: int) -> bool:
    """The person is seen whole: not cut by the image edge, nobody overlapping them."""
    x1, y1, x2, y2 = box
    if x1 < 2 or y1 < 2 or x2 > width - 2 or y2 > height - 2:
        return False
    area = (x2 - x1) * (y2 - y1)
    return not any(
        max(0, min(x2, o[2]) - max(x1, o[0])) * max(0, min(y2, o[3]) - max(y1, o[1])) > 0.05 * area
        for o in others
        if tuple(o) != tuple(box)
    )


def band_lab(
    image: np.ndarray, box, top: float, bottom: float, somebody: np.ndarray | None = None
) -> np.ndarray | None:
    """Median Lab of a horizontal band of the body (middle half of the box width), grass left out. With
    `somebody` (the pixels that are not the empty pitch): the player's own pixels, whatever their colour, when
    they fill a third of the band at least. A fluo yellow bib has the hue of grass: taken out as grass on one
    crop and not on the next, the torso of one player was dark here and bright there (FG_BAND)."""
    import cv2

    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    r0, r1 = max(int(y1 + top * h), 0), min(int(y1 + bottom * h), image.shape[0])
    c0, c1 = max(int(x1 + 0.25 * w), 0), min(int(x1 + 0.75 * w), image.shape[1])
    if r1 - r0 < 2 or c1 - c0 < 2:
        return None
    crop = image[r0:r1, c0:c1]
    if somebody is not None:
        his = somebody[r0:r1, c0:c1]
        if his.sum() >= FG_BAND * his.size:
            return np.median(cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[his], axis=0)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    grass = (hsv[:, 0] >= 30) & (hsv[:, 0] <= 90) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2Lab).reshape(-1, 3)[~grass]
    return np.median(lab, axis=0) if len(lab) >= 3 else None


def colour_histogram(image: np.ndarray, box, somebody: np.ndarray | None = None) -> np.ndarray | None:
    """Colours of the whole box (hue x saturation x value, 8 x 4 x 4), grass left out, summing to 1. With
    `somebody` (the pixels of the image that are not the empty pitch), what is behind the player on both sides of
    the box is left out too (boards, a wall, another player further away): the middle half of the box always counts
    (a white shirt in front of white boards is still his)."""
    import cv2

    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(x1, 0), max(y1, 0)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    keep = cv2.bitwise_not(cv2.inRange(hsv, (30, 51, 41), (90, 255, 255)))
    if somebody is not None:
        his = somebody[y1:y2, x1:x2].copy()
        w = crop.shape[1]
        his[:, w // 4 : w - w // 4] = True
        keep[~his] = 0
    hist = cv2.calcHist([hsv], [0, 1, 2], keep, [8, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
    return hist / hist.sum() if hist.sum() > 0 else None


def part_lab(
    image: np.ndarray, somebody: np.ndarray, box, top: float, bottom: float, sides: bool, least: int = 10
) -> np.ndarray | None:
    """Median Lab of the player's own pixels (`somebody`) in a band of the box: on its two sides only (the arms),
    or over its whole width, green pixels left out (the feet, with the shade under them)."""
    import cv2

    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h = y2 - y1
    r0, r1 = max(int(y1 + top * h), 0), min(int(np.ceil(y1 + bottom * h)), image.shape[0])
    c0, c1 = max(x1, 0), min(x2, image.shape[1])
    if r1 - r0 < 2 or c1 - c0 < 4:
        return None
    crop, his = image[r0:r1, c0:c1], somebody[r0:r1, c0:c1].copy()
    if sides:
        his[:, (c1 - c0) // 4 : (c1 - c0) - (c1 - c0) // 4] = False
    else:
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(int)
        his &= ~((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 50) & (hsv[..., 2] > 40))
    if his.sum() < least:
        return None
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[his]
    return np.median(lab, axis=0)


def look(image: np.ndarray, box, somebody: np.ndarray | None = None) -> dict:
    """What a person looks like in one image. `somebody` = the pixels that are not the empty pitch (see `empty_pitch`):
    without it, no arms and no feet (they cannot be told from what is behind them)."""
    out = {name: band_lab(image, box, *BANDS[name]) for name in ("head", "shorts", "legs")}
    out["torso"] = band_lab(image, box, *BANDS["torso"], somebody=somebody)
    out["arms"] = None if somebody is None else part_lab(image, somebody, box, *BANDS["arms"], sides=True)
    out["feet"] = None if somebody is None else part_lab(image, somebody, box, *BANDS["feet"], sides=False)
    out["hist"] = colour_histogram(image, box, somebody)
    return out


def steadied(image: np.ndarray, calibration, seconds: float, step: int = 32) -> np.ndarray:
    """A frame as the calibration frame would show it: the camera turned since (drift.py), every pixel goes back
    to its place. The places are worked out every `step` pixels and drawn out in between."""
    import cv2

    height, width = image.shape[:2]
    scale = width / calibration.model.width
    ys, xs = np.arange(0, height + step, step), np.arange(0, width + step, step)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2).astype(float)
    there = calibration.drift.moved(calibration.model, [seconds], grid / scale) * scale
    there = np.where(np.isfinite(there), there, -1.0).reshape(len(ys), len(xs), 2).astype(np.float32)
    full = cv2.resize(there, (int(xs[-1]) + 1, int(ys[-1]) + 1), interpolation=cv2.INTER_LINEAR)[:height, :width]
    return cv2.remap(image, full[..., 0], full[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def empty_pitch(video: Path, cache: Path | None = None, calibration=None) -> np.ndarray | None:
    """The pitch with nobody on it: for each pixel, the median of EMPTY_FRAMES frames spread over the video (a fixed
    camera: players pass, the pitch stays). Kept in `cache` (an image). None when the video cannot be read.
    `calibration` following a camera that moved (its drift): each frame is first put back as the calibration
    frame would show it, else the median mixes two pictures of the pitch. None for a camera that follows play:
    no picture holds the whole pitch it sweeps, and the players are then looked at without being cut out of
    what is behind them (no arms, no feet: see `look`)."""
    import cv2

    moved = calibration is not None and getattr(calibration, "drift", None) is not None
    if moved and getattr(calibration.drift, "follows", False):
        return None
    newest = Path(video).stat().st_mtime
    if moved and cache is not None and cache.with_name("drift.json").exists():
        newest = max(newest, cache.with_name("drift.json").stat().st_mtime)
    if cache is not None and cache.exists() and cache.stat().st_mtime >= newest:
        found = read_image(cache)
        if found is not None:
            return found
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    for index in np.linspace(0.02 * total, 0.98 * total, EMPTY_FRAMES).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = capture.read()
        if ok:
            frames.append(steadied(image, calibration, index / fps) if moved else image)
    capture.release()
    if len(frames) < 5:
        return None
    stack = np.stack(frames)
    out = np.empty_like(frames[0])
    for a in range(0, out.shape[0], 90):  # by strips: the median of the whole stack at once takes gigabytes
        out[a : a + 90] = np.median(stack[:, a : a + 90], axis=0).astype(np.uint8)
    if cache is not None:
        write_image(cache, out, quality=95)
    return out


def summarise(looks: list[dict], heights_m: list[float]) -> dict:
    """One appearance per piece: median colour of each band, mean histogram, median height (when seen enough)."""
    out = {}
    for name in BANDS:
        values = [x[name] for x in looks if x.get(name) is not None]
        out[name] = np.median(values, axis=0) if len(values) >= 3 else None
    hists = [x["hist"] for x in looks if x.get("hist") is not None]
    out["hist"] = np.mean(hists, axis=0) if len(hists) >= 3 else None
    found = [h for h in heights_m if np.isfinite(h) and 1.2 < h < 2.3]
    out["height"] = float(np.median(found)) if len(found) >= 3 else None
    out["n"], out["n_height"] = len(looks), len(found)
    return out


def behind(empty: np.ndarray, rows: slice, columns: slice, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """What the empty pitch shows behind image[rows, columns], the picture having moved by `shift` (dx, dy) pixels
    there since the empty pitch was made (a camera that turned); the edge of the picture is drawn out."""
    if shift == (0, 0):
        return empty[rows, columns]
    height, width = empty.shape[:2]
    ys = np.clip(np.arange(rows.start, min(rows.stop, height)) - shift[1], 0, height - 1)
    xs = np.clip(np.arange(columns.start, min(columns.stop, width)) - shift[0], 0, width - 1)
    return empty[np.ix_(ys, xs)]


def read_looks(video: Path, plan: dict[int, list], empty: np.ndarray | None = None, calibration=None) -> dict:
    """Reads the video once, in order; plan = frame -> [(key, box)]; returns key -> look. Jumps over long stretches
    with nothing to read (a second run reads only the few new looks). `empty` = the pitch with nobody on it
    (empty_pitch), to cut the players out of what is behind them; `calibration` following a camera that moved:
    the empty pitch is then looked at where it moved to, around each box. Only the planned frames become pictures
    (frames.py)."""
    import cv2

    from .frames import frames, size

    looks = {}
    fps = size(video)[2] or 25.0
    drift = getattr(calibration, "drift", None) if calibration is not None else None
    for frame_no, image in frames(video, plan, seek=SEEK_FRAMES):
        somebody = None
        if empty is not None and empty.shape == image.shape:
            # only around the boxes: comparing the whole image on every frame tripled the reading time
            somebody = np.zeros(image.shape[:2], bool)
            boxes = np.array([box for _, box in plan[frame_no]], float).reshape(-1, 4)
            shifts = np.zeros((len(boxes), 2), int)
            if drift is not None and len(boxes):
                scale = image.shape[1] / calibration.model.width
                middle = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2] / scale
                home = drift.still(calibration.model, np.full(len(boxes), frame_no / fps), middle)
                shifts = np.nan_to_num(np.round((middle - home) * scale)).astype(int)
            for (_, box), shift in zip(plan[frame_no], shifts):
                x1, y1, x2, y2 = (int(v) for v in box)
                part = (slice(max(y1 - 2, 0), y2 + 3), slice(max(x1 - 2, 0), x2 + 3))
                back = behind(empty, part[0], part[1], (int(shift[0]), int(shift[1])))
                somebody[part] = cv2.absdiff(image[part], back).max(axis=2) > FG_DIFF
        for key, box in plan[frame_no]:
            looks[key] = look(image, box, somebody)
    return looks


def save_looks(path: Path, looks: dict) -> Path:
    """looks.npz: the look of each (track, frame) read, NaN where a clue could not be measured."""
    keys = sorted(looks)
    bands = np.full((len(keys), len(BANDS), 3), np.nan, np.float32)
    hist = np.full((len(keys), 128), np.nan, np.float16)
    for i, key in enumerate(keys):
        for b, name in enumerate(BANDS):
            if looks[key].get(name) is not None:
                bands[i, b] = looks[key][name]
        if looks[key].get("hist") is not None:
            hist[i] = looks[key]["hist"]
    np.savez_compressed(
        path,
        version=np.array(LOOKS_VERSION),
        track=np.array([k[0] for k in keys], np.int64),
        frame=np.array([k[1] for k in keys], np.int64),
        bands=bands,
        hist=hist,
    )
    return path


def load_looks(path: Path, tracks_csv: Path) -> dict:
    """looks.npz when it is newer than tracks.csv (the same tracks) and than drift.json (the players are cut out
    of the pitch behind them: where it is, once the camera has moved), and made the same way, else {}."""
    drift = tracks_csv.with_name("drift.json")
    if not path.exists() or path.stat().st_mtime < tracks_csv.stat().st_mtime:
        return {}
    if drift.exists() and path.stat().st_mtime < drift.stat().st_mtime:
        return {}
    try:
        data = np.load(path)
        if "version" not in data or int(data["version"]) != LOOKS_VERSION:
            return {}
        out = {}
        bands, hist = data["bands"].astype(float), data["hist"].astype(float)
        for i, (t, f) in enumerate(zip(data["track"].tolist(), data["frame"].tolist())):
            look_ = {name: (None if np.isnan(bands[i, b, 0]) else bands[i, b]) for b, name in enumerate(BANDS)}
            look_["hist"] = None if np.isnan(hist[i, 0]) else hist[i]
            out[(t, f)] = look_
        return out
    except (OSError, KeyError, ValueError):
        return {}


def clear_views(rows: np.ndarray, frames: dict, width: int, height: int, on: set[int] | None = None) -> np.ndarray:
    """The clear views of a track, one every SAMPLE_S seconds at most from its start (the same whatever pieces
    `teams` cuts it into, so that looks read once serve again): tall enough, seen whole. `on`: the frames to take
    them from (frames.shared), the same for every track; None: any frame. A track with no clear view on the grid
    (shorter than its step, or hidden there) takes them from its own frames, as without it."""

    def taken(on):
        out, last = [], -1e9
        soon = SAMPLE_S - (GRID_S / 2 if on is not None else 0.0)  # on the grid, a frame or so short is fine
        for row in rows:
            if (
                row[1] - last >= soon
                and (on is None or int(row[0]) in on)
                and row[5] - row[3] >= MIN_BOX_PX
                and whole(row[2:6], frames[int(row[0])], width, height)
            ):
                out.append(row)
                last = row[1]
        return np.array(out, float).reshape(-1, 6)

    views = taken(on)
    return views if len(views) or on is None else taken(None)


def load_pieces(
    tracks_csv: Path, teams_csv: Path, calibration, video: Path | None = None, log=None, on: set[int] | None = None
) -> list[Piece]:
    """The pieces of teams.csv that can be someone's (a team colour, a goalkeeper, a colour of its own), with where
    they start and end on the pitch and how they look (read from the video when given; looks already read are
    taken from looks.npz). `on`: the frames the looks are taken from (frames.shared); None: any frame."""
    from .ground import place
    from .lens import heights
    from .stats import on_pitch
    from .teams import load_people, read

    rows, frames = load_people(tracks_csv)
    model = calibration.model
    found, grid = [], {}  # found: (track, piece of teams.csv, its rows on the pitch, their metres, its clear views)
    for tid, pieces in read(teams_csv).items():
        if tid not in rows:
            continue
        r = rows[tid]
        where = None  # where the track stands, legs hidden or not (ground.py)
        for p in pieces:
            if p["role"] in ("sideline", "referee", "outsider") or p["group"] in ("other", "unknown", "sideline", ""):
                continue
            mine = (r[:, 0] >= p["first_frame"]) & (r[:, 0] <= p["last_frame"])
            part = r[mine]
            if len(part) < 2:
                continue
            if where is None:
                where = place(calibration, r[:, 1], r[:, 2:6])[0]
            metres = where[mine]
            inside = on_pitch(metres, calibration.length_m, calibration.width_m, goal_width_m=calibration.goal_width_m)
            part, metres = part[inside], metres[inside]
            if len(part) < 2 or part[-1, 1] - part[0, 1] < MIN_PIECE_S:
                continue
            # the clear views of this piece, at most MAX_LOOKS spread over it
            if tid not in grid:
                grid[tid] = clear_views(r, frames, model.width, model.height, on)
            clear = grid[tid][np.isin(grid[tid][:, 0], part[:, 0])]
            if len(clear) > MAX_LOOKS:
                clear = clear[np.linspace(0, len(clear) - 1, MAX_LOOKS).astype(int)]
            found.append((tid, p, part, metres, clear))
    cache = tracks_csv.with_name(LOOKS)
    looks = load_looks(cache, tracks_csv)
    plan = defaultdict(list)
    for tid, _, _, _, clear in found:
        for row in clear:
            if (tid, int(row[0])) not in looks:
                plan[int(row[0])].append(((tid, int(row[0])), row[2:6]))
    if video and plan:
        if log:
            log(
                f"looks to read in the video: {sum(len(v) for v in plan.values())} "
                f"({len(looks)} read before, in {cache.name})"
            )
        looks.update(read_looks(video, plan, empty_pitch(video, tracks_csv.with_name(EMPTY), calibration), calibration))
        save_looks(cache, looks)
    out = []
    for tid, p, part, metres, clear in found:
        clear = clear[[(tid, int(f)) in looks for f in clear[:, 0]]] if len(clear) else clear
        mine = [looks[(tid, int(f))] for f in clear[:, 0]]
        tall = [float(h) for h in heights(model, calibration.still(clear[:, 1], clear[:, 2:6]))] if len(clear) else []
        # a track that jumped to another player of the same team: one piece per person (see `changes`)
        edges = [int(part[0, 0])]
        for k in changes(mine, tall):
            edges += jump_frames(part, frames, int(clear[k - 1, 0]), int(clear[k, 0]))
        edges.append(int(part[-1, 0]) + 1)
        for n, (lo, hi) in enumerate(zip(edges, edges[1:])):
            keep = (part[:, 0] >= lo) & (part[:, 0] < hi)
            rows_, xy = part[keep], metres[keep]
            if len(rows_) < 2 or rows_[-1, 1] - rows_[0, 1] < MIN_PIECE_S:
                continue
            t = rows_[:, 1]
            first = p["first_frame"] if n == 0 else lo
            last = p["last_frame"] if n == len(edges) - 2 else hi - 1
            piece = Piece(
                tid,
                first,
                last,
                p["group"],
                p["team"],
                float(t[0]),
                float(t[-1]),
                np.median(xy[t <= t[0] + END_S], axis=0),
                np.median(xy[t >= t[-1] - END_S], axis=0),
                float(t[-1] - t[0]),
            )
            seen = (clear[:, 0] >= lo) & (clear[:, 0] < hi) if len(clear) else np.zeros(0, bool)
            piece.looks = summarise([x for x, ok in zip(mine, seen) if ok], [h for h, ok in zip(tall, seen) if ok])
            every = np.unique(np.r_[np.searchsorted(t, np.arange(t[0], t[-1], PATH_S)), len(t) - 1])
            piece.path = np.c_[t[every], xy[every]]
            piece.boxes = rows_[[0, -1], 2:6].copy()
            out.append(piece)
    return out


@dataclass
class Player:
    id: str
    group: str
    team: str | None
    role: str
    pieces: list[Piece] = field(default_factory=list)
    name: str | None = None
    number: int | None = None  # the shirt number read on the video (or given with the name in the match file)

    @property
    def seen_s(self) -> float:
        return sum(p.seen_s for p in self.pieces)

    @property
    def height(self) -> float | None:
        h = [(p.height, p.seen_s) for p in self.pieces if p.height is not None]
        return float(np.average([v for v, _ in h], weights=[w for _, w in h])) if h else None


def anchored(pieces: list[Piece], names: dict[str, list[tuple[int, float | None]]]) -> tuple[dict, list]:
    """The pieces named in names.yaml: {name: [pieces]}, and the anchors that match no piece. A bare track number
    is its longest piece; track@seconds is the piece seen at that time (the nearest one within a second when none
    is: a track is cut where it jumps to someone else, the piece next to the moment named is another person)."""
    out, missing = defaultdict(list), []
    by_track = defaultdict(list)
    for p in pieces:
        by_track[p.track_id].append(p)
    for name, anchors in names.items():
        for track, at in anchors:
            mine = by_track.get(track, [])
            if at is not None:

                def away(p):
                    return max(p.start_t - at, at - p.end_t, 0.0)

                mine = sorted((p for p in mine if away(p) <= 1.0), key=lambda p: (away(p), -p.seen_s))[:1]
            if not mine:
                missing.append((name, track, at))
                continue
            piece = max(mine, key=lambda p: p.seen_s)
            if all(piece is not q for q in out[name]):
                out[name].append(piece)
    return dict(out), missing


NUMBER = "#"  # a player known by his shirt number only is named "<team>#<number>" while the pieces are joined


def numbered(pieces: list[Piece], config, taken: set = frozenset()) -> dict[str, list[Piece]]:
    """The pieces on which a shirt number was read (numbers.py), as names: {name: [pieces]}. The same number in a
    team is one player: the one of the match file who wears it when it lists him, else "<team>#<number>". A team
    never gets more numbers than its squad has players, substitutes included (`squad`: not the number on the pitch
    at one time; the numbers read on the most pieces are kept: a number read on
    one piece only, among too many, is a misreading). A number read on one piece of a team and on several of the
    other team is left out of the first: more likely a player of the other team whose colour was taken for this
    one's than two players with the same number, one of them seen once. `taken` = id of the pieces the owner
    named: his word comes first."""
    team_ids = {t.id for t in config.teams}
    found = defaultdict(list)
    for p in pieces:
        if p.number is not None and p.team in team_ids and id(p) not in taken:
            found[(p.team, p.number)].append(p)
    for (team, number), chosen in list(found.items()):
        if len(chosen) == 1 and any(len(found.get((other, number), [])) > 1 for other in team_ids - {team}):
            del found[(team, number)]
    out = {}
    for team in team_ids:
        mine = sorted(
            ((sum(p.seen_s for p in chosen), number, chosen) for (t, number), chosen in found.items() if t == team),
            key=lambda x: (-len(x[2]), -x[0]),
        )
        for _, number, chosen in mine[: squad(config, team)]:
            listed = next((pl.name for pl in config.players if pl.team == team and pl.number == number), None)
            out[listed or f"{team}{NUMBER}{number}"] = chosen
    return out


def shirt_number(name: str | None, config) -> tuple[str | None, int | None]:
    """A player's name as `numbered` made it -> (the name to show, his number): "A#7" is nobody's name."""
    if not name:
        return None, None
    team, mark, number = name.partition(NUMBER)
    if mark and number.isdigit() and team in {t.id for t in config.teams}:
        return None, int(number)
    return name, next((pl.number for pl in config.players if pl.name == name), None)


def owner_said(
    pieces: list[Piece],
    config,
    names: dict | None = None,
    refusals: dict | None = None,
    tags: dict | None = None,
    held=None,
) -> tuple[dict, dict, dict, set]:
    """What names.yaml says of the pieces: {name: [pieces]}, id(piece) -> the team the owner gave it (a name of the
    match file, "@A"), id(piece) -> names it must not get, and the ids of the pieces said not to be a player.
    Then the cards (`held`, cards.Held: the players found as the owner named them): their pieces are that player's,
    in his team, unless names.yaml says otherwise of a piece (named, refused, given to the other team or to
    nobody). The pieces whose shirt number was read are named too (`numbered`), after the owner's."""
    team_ids = [t.id for t in config.teams]
    named, _ = anchored(pieces, names or {})
    tagged, _ = anchored(pieces, tags or {})
    outsiders = {id(p) for p in tagged.get("none", [])}
    forced = {}  # id(piece) -> the team the owner gave it, before its colour
    for team, chosen in tagged.items():
        if team in team_ids:
            forced.update({id(p): team for p in chosen})
    for name, chosen in named.items():
        team = config.team_of(name)
        if team:
            forced.update({id(p): team for p in chosen})
    refused = defaultdict(set)
    for name, chosen in anchored(pieces, refusals or {})[0].items():
        for p in chosen:
            refused[id(p)].add(name)
    if held is not None:
        pointed = {id(p) for chosen in named.values() for p in chosen} | outsiders
        for name, chosen in named.items():  # a name the match file does not list: in the team its card was in
            team = held.teams.get(name)
            if team and not config.team_of(name):
                for p in chosen:
                    forced.setdefault(id(p), team)
        for name, chosen in held.names.items():
            team = config.team_of(name) or held.teams.get(name)
            for p in chosen:
                if id(p) in pointed or name in refused[id(p)] or (team and forced.get(id(p), team) != team):
                    continue
                if all(p is not q for q in named.get(name, [])):
                    named.setdefault(name, []).append(p)
                if team:
                    forced[id(p)] = team
        outsiders |= {id(p) for p in held.none if id(p) not in pointed and id(p) not in forced}
    said = {id(p) for chosen in named.values() for p in chosen} | outsiders | set(forced)
    for name, chosen in numbered(pieces, config, said).items():
        chosen = [p for p in chosen if name not in refused[id(p)]]
        if chosen:
            named[name] = named.get(name, []) + chosen
    return named, forced, refused, outsiders


def identify_match(
    pieces: list[Piece],
    config,
    names: dict | None = None,
    refusals: dict | None = None,
    tags: dict | None = None,
    held=None,
    length_m: float | None = None,
) -> tuple[list[Player], list[Piece]]:
    """The players of the match and the pieces left out: `identify` finds what each player looks like (the pieces
    it is sure of), then every piece is given again, all at once, to the player it fits (lineup.py). `length_m`:
    the pitch's, for where a goalkeeper can stand (formats.py: on a full-size pitch, within a third of the length
    of a goal line; None: anywhere). A team the
    first pass found short of players gets the missing ones, with no look yet: as many as the match file says, or,
    once the owner named the players found (`held`, cards.py), the ones he named and as many others as he left
    without a name."""
    from .cards import others
    from .lineup import lineup

    players, _ = identify(pieces, config, names, refusals, tags, held)
    named, forced, refused, outsiders = owner_said(pieces, config, names, refusals, tags, held)
    own = owner_names(names, held)
    for team in config.teams:
        have = [p for p in players if p.team == team.id]
        taken = {p.id for p in players}
        full = squad(config, team.id)
        spare = others(held, config, team.id) if held is not None else None
        if spare is not None:
            full = min(full, sum(1 for p in have if p.name in own) + spare)
        for n in range(1, squad(config, team.id) + 1):
            if len(have) >= full:
                break
            if f"{team.id}{n}" not in taken:
                have.append(Player(f"{team.id}{n}", team.id, team.id, "player"))
                players.append(have[-1])
    kept = [p for p in pieces if id(p) not in outsiders]
    from .formats import of

    reach = of(config).play.keeper_reach
    found, left = lineup(
        kept,
        players,
        named,
        refused,
        forced,
        length_m=length_m,
        keeper_reach_m=reach * length_m if reach and length_m else None,
    )
    for player in found:  # "A#7" was a name only to join the pieces: the player has a number, and no name yet
        player.name, player.number = shirt_number(player.name, config)
    return found, left + [p for p in pieces if id(p) in outsiders]


def owner_names(names: dict | None, held=None) -> set[str]:
    """The names the owner gave himself: the ones of names.yaml and of his cards (not a shirt number read)."""
    return set(names or {}) | set(held.names if held is not None else ())


def within(counts: dict[str, int], found: dict[str, list[Piece]], named: dict, own: set, held, config) -> dict:
    """How many players to find in each pool once the owner named the players found (`held`, cards.py): the ones he
    named there, plus as many others as he left without a name in that team, and no more than before. A place freed
    by two players found given one name is not filled again with what is left: it made a new player to name at each
    calculation. Never fewer than he named: his word comes before the match file's count."""
    from .cards import NO_TEAM, others

    team_ids = {t.id for t in config.teams}
    out = dict(counts)
    for key, members in found.items():
        team = key if key in team_ids else members[0].team if members and members[0].team in team_ids else NO_TEAM
        spare = others(held, config, team)
        if spare is None:
            continue
        mine = {id(p) for p in members}
        here = sum(1 for name in own if any(id(p) in mine for p in named.get(name, [])))
        out[key] = max(min(counts.get(key, 0), here + spare), here)
    return out


def identify(
    pieces: list[Piece],
    config,
    names: dict | None = None,
    refusals: dict | None = None,
    tags: dict | None = None,
    held=None,
) -> tuple[list[Player], list[Piece]]:
    """Players per pool (a team, a goalkeeper colour, a colour of no team), and the pieces left out. `names` =
    names.yaml read by naming.read_names, `refusals` = the same with refused=True ("that piece is not this
    player"), `tags` = naming.read_tags ("@A": someone of team A, "@none": not a player), `held` = the players
    found as the owner named them (cards.held), when he did."""
    team_ids = [t.id for t in config.teams]
    named, forced, refused, outsiders = owner_said(pieces, config, names, refusals, tags, held)
    kept = [p for p in pieces if id(p) not in outsiders]
    found = pools(kept, config, forced)
    counts = slots(config, found)
    own = owner_names(names, held)
    if held is not None:
        counts = within(counts, found, named, own, held, config)
    players, used = [], set()
    for key in sorted(found, key=lambda g: (g not in team_ids, g)):
        members = found[key]
        mine = {id(p) for p in members}
        here = {name: [p for p in chosen if id(p) in mine] for name, chosen in named.items()}
        here = {name: chosen for name, chosen in here.items() if chosen}
        if key in team_ids:
            team, role = key, "player"
        else:
            team = members[0].team if members[0].team in team_ids else None
            role = "goalkeeper" if key.endswith("-goalkeeper") else "player" if team else "unknown"
        for n, group in enumerate(cluster(members, counts.get(key, 0), here, refused, own), start=1):
            players.append(Player(f"{key}{n}", key, team, role, group.pieces, group.name))
            used.update(id(p) for p in group.pieces)
    # one name in two pools (a goalkeeper bib, a colour of no team...): one player
    merged = []
    for player in players:
        same = next((m for m in merged if player.name and m.name == player.name), None)
        if same is None:
            merged.append(player)
        else:
            same.pieces = sorted(same.pieces + player.pieces, key=lambda p: p.start_t)
            if same.team is None:
                same.team = player.team
    for player in merged:  # a name of the match file: that player's team, whatever the colours said
        team = config.team_of(player.name) if player.name else None
        if not team and held is not None and player.name in own:
            team = held.teams.get(player.name)  # ...or the team of the card the owner named
        if team:
            player.team = team
    return merged, [p for p in pieces if id(p) not in used]


def write(path: Path, camera: str, players: list[Player], left_out: list[Piece]) -> Path:
    document = {
        "format": "nitofoot.players",
        "version": 1,
        "camera": camera,
        "players": [
            {
                "id": pl.id,
                "name": pl.name,
                "number": pl.number,
                "team": pl.team,
                "group": pl.group,
                "role": pl.role,
                "seen_s": round(pl.seen_s, 1),
                "height_m": None if pl.height is None else round(pl.height, 2),
                "pieces": [list(p.key) for p in pl.pieces],
            }
            for pl in players
        ],
        "left_out": [[*p.key, p.group] for p in left_out],
    }
    path.write_text(json.dumps(document, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def read(path: Path) -> dict | None:
    """players.json, or None when it is not there."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def run(tracks_csv: Path, calibration, config, camera: str, video: Path | None = None, log=None) -> dict:
    teams_csv = tracks_csv.with_name("teams.csv")
    if not teams_csv.exists():
        raise FileNotFoundError(f"{teams_csv} not found: run `football teams` first")
    from .drift import follow
    from .naming import read_names, read_tags

    calibration = follow(calibration, tracks_csv.parent)  # the camera may have turned since it was calibrated
    from .formats import of
    from .frames import shared
    from .numbers import run as read_numbers
    from .teams import load_people

    rows, frames = load_people(tracks_csv)
    on = shared(rows, calibration, of(config, calibration.goal_width_m).pitch)
    pieces = load_pieces(tracks_csv, teams_csv, calibration, video, log=log, on=on)

    numbers = read_numbers(
        tracks_csv,
        video,
        [p for p in pieces if p.team in {t.id for t in config.teams}],
        rows,
        frames,
        calibration.model.width,
        calibration.model.height,
        log=log,
        on=on,
    )
    names = read_names(tracks_csv.with_name("names.yaml"), [t.id for t in config.teams])
    refusals = read_names(tracks_csv.with_name("names.yaml"), [t.id for t in config.teams], refused=True)
    tags = read_tags(tracks_csv.with_name("names.yaml"))
    from . import cards

    # the players found as the owner named them (cards.json of the match, one folder up): they stay as he saw them
    held = cards.held(pieces, cards.read(tracks_csv.parent.parent), camera)
    players, left_out = identify_match(pieces, config, names, refusals, tags, held, calibration.length_m)
    players = [p for p in players if p.pieces]  # a player of the match file this camera never saw: not written
    out = write(tracks_csv.with_name("players.json"), camera, players, left_out)
    return {
        "path": out,
        "players": players,
        "left_out": left_out,
        "pieces": len(pieces),
        "names": names,
        "tags": tags,
        "held": None if held is None else sum(len(v) for v in held.names.values()) + len(held.none),
        "missing": anchored(pieces, names)[1] + anchored(pieces, tags)[1],
        "numbers": numbers,
    }
