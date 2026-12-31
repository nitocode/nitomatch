"""Which of the two partners is which, all along the match.

The tracks know the two players of an end, not who they are: when partners cross, leave the picture or change ends, the
one followed as "the first" may become the other. What is said of a player (the name, the racket hand) and what is
counted for one (metres, shots, energy) needs the person.

First the pair at each end (`ends`): the score tells it too, but it is worked out from the points and may believe in a
change of ends that did not happen; the outfits are looked at instead whenever they are clear. The score itself is
left alone. Then the partners (`tell`). Three things tell them apart, about three times a second:

  * the outfit, when the partners are not dressed alike: what each one wears is learnt from the match itself;
  * the side of the court: partners keep theirs (the drive, the reverse) but for some serves and some points;
  * nobody turns into somebody else: a change costs a lot in full view, little when the two are close together or
    unseen, next to nothing between two points.

The most likely story over the whole match is kept (Viterbi). A person is `2 * side + k`: k = 0 for the first name of the
pair, who was on the left of the picture when the four were named.
"""

from __future__ import annotations

import numpy as np

from nitobad.analysis import REST_SPEED, smooth, stabilize

from .players import LOOK_EVERY

ROUNDS = 6  # of learning what each one wears
LOOK_MOST = 1.0  # what one sight of the outfits says at most (log-likelihood ratio): the next one repeats it
LOOK_SHARE = 0.35
SIDE_SHARE = 0.06  # what the places say each time: a whole rally weighs, a moment does not
SIDE_M = 1.5  # metres between the partners, across, from which their places are clear
SWITCH, SWITCH_NEAR, SWITCH_BETWEEN = 4.5, 2.0, 1.0
NEAR_BODIES = 0.6  # partners closer than this in the picture, in body heights, may be taken for each other
AGREE = 0.1  # how much the points must agree on the outfits (-1..1) for these to say who stands where
AGREE_POINT = 0.05  # ... and one point, else it is as the one before

# the energy of a player, 0..100: what each metre and each shot takes, what a second of standing still gives back, and
# what is not given back any more (the share of all that was spent, up to a limit): a long match shows
METRE, SHOT, REST = 0.5, 1.5, 1.6
STILL = 0.9  # m/s: resting below
WEAR, WEAR_MOST, LEAST = 0.02, 45.0, 5.0
FASTEST = 7.5  # m/s: more is the film being cut, or another person followed
UNSEEN_S = 0.6  # a player not seen for longer than this is not said to run


def _path(says: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """The most likely of two states at each moment. `says`: for state 0 above 0; `cost[i]`: of a change before i."""
    n = len(says)
    best = np.array([says[0] / 2, -says[0] / 2])
    back = np.zeros((n, 2), int)
    for i in range(1, n):
        stay, move = best, best[::-1] - cost[i]
        back[i] = np.where(move > stay, [1, 0], [0, 1])
        best = np.maximum(stay, move) + [says[i] / 2, -says[i] / 2]
    out = np.zeros(n, int)
    out[-1] = int(best[1] > best[0])
    for i in range(n - 1, 0, -1):
        out[i - 1] = back[i, out[i]]
    return out


def _outfits(a: np.ndarray, b: np.ndarray, turned: np.ndarray) -> np.ndarray:
    """What the outfits of the two slots say at each moment, from what each partner wears by the present story."""
    known = np.isfinite(a[:, 0]) & np.isfinite(b[:, 0]) if a.shape[1] else np.zeros(len(a), bool)
    says = np.zeros(len(a))
    if known.sum() < 8:
        return says
    one = np.where(turned[:, None] == 1, b, a)[known]
    two = np.where(turned[:, None] == 1, a, b)[known]
    way = np.median(one, axis=0) - np.median(two, axis=0)
    size = float(np.linalg.norm(way))
    if size < 1e-6:
        return says
    way /= size
    p, q = one @ way, two @ way
    spread = np.sqrt((np.var(p) + np.var(q)) / 2 + 1e-6)
    apart = float(np.median(p) - np.median(q))
    # the difference between the two slots: the light, the end they play from go away with it. One seen alone says less
    middle = float(np.median(p) + np.median(q)) / 2
    more = np.where(known, (a - b) @ way, np.where(np.isfinite(a[:, 0]), a @ way - middle, middle - b @ way))
    says = np.clip(LOOK_SHARE * apart * more / spread**2, -LOOK_MOST, LOOK_MOST)
    return np.nan_to_num(says)


def _pair(players, at: np.ndarray, end: np.ndarray, points: np.ndarray) -> np.ndarray:
    """0 / 1 at each moment `at` (samples): whether the pair's first slot is its first partner or the other one.
    `end`: where the pair plays; `points`: the number of the point being played."""
    m = np.arange(len(at))
    one, two = 2 * end, 2 * end + 1
    looks = players.looks
    if looks is not None and looks.shape[2]:
        rows = np.minimum(at // LOOK_EVERY, looks.shape[1] - 1)
        a, b = (np.sqrt(np.clip(looks[s, rows].astype(np.float64), 0, None)) for s in (one, two))
        a, b = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9) for x in (a, b))
    else:
        a = b = np.zeros((len(at), 0))
    across = (players.pos[one, at, 0] - players.pos[two, at, 0]) * np.where(end == 0, 1, -1)
    seen = players.observed[one, at] & players.observed[two, at]
    place = np.where(np.isfinite(across) & seen, -SIDE_SHARE * np.tanh(across / SIDE_M), 0.0)
    box_a, box_b = players.bbox[one, at], players.bbox[two, at]
    tall = np.fmax(box_a[:, 3] - box_a[:, 1], box_b[:, 3] - box_b[:, 1])
    gap = np.abs(box_a[:, [0, 2]].mean(axis=1) - box_b[:, [0, 2]].mean(axis=1)) / tall
    near = ~seen | ~(gap > NEAR_BODIES)
    near[1:] |= near[:-1].copy()
    cost = np.where(near, SWITCH_NEAR, SWITCH)
    cost[1:][(np.diff(points) != 0) | (np.diff(end) != 0)] = SWITCH_BETWEEN
    turned = _path(place, cost)
    for _ in range(ROUNDS):
        new = _path(place + _outfits(a, b, turned), cost)
        if (new == turned).all():
            break
        turned = new
    return turned[m]


def tell(players, sides_at: np.ndarray, starts: list[int], named: int | None = None) -> np.ndarray:
    """(4, n): the person in each slot, at each sample. `sides_at`: the pair at each end, per sample (-1: not known);
    `starts`: the first sample of each point; `named`: the sample of the picture the four were named on."""
    n = players.pos.shape[1]
    known = np.flatnonzero(sides_at[:, 0] >= 0)
    if not len(known):
        return np.full((4, n), -1)
    # before the first point and after the last one: as during it
    sides = sides_at[known[np.clip(np.searchsorted(known, np.arange(n), side="right") - 1, 0, None)]]
    at = np.arange(0, n, LOOK_EVERY)
    points = np.searchsorted(np.asarray(starts), at, side="right")
    first = int(np.clip(named if named is not None else starts[0] if starts else 0, 0, n - 1))
    out = np.full((4, n), -1)
    each = np.minimum(np.arange(n) // LOOK_EVERY, len(at) - 1)
    for side in (0, 1):
        end = np.where(sides[:, 0] == side, 0, 1)
        turned = _pair(players, at, end[at], points)
        i = first // LOOK_EVERY
        # on one picture when the four were named on it, else over the first point
        span = slice(i, i + 1) if named is not None else slice(i, max(i + 1, int((points <= points[i]).sum())))
        e = end[at[span]]
        x = players.pos[2 * e, at[span], 0] - players.pos[2 * e + 1, at[span], 0]
        left = np.where(turned[span] == 1, -x, x)  # below 0: the first partner is on the left
        if np.nansum(np.tanh(left / SIDE_M)) > 0:
            turned = 1 - turned
        k = turned[each]
        rows = np.arange(n)
        out[2 * end, rows] = 2 * side + k
        out[2 * end + 1, rows] = 2 * side + 1 - k
    return out


def ends(players, spans: list[tuple[int, int]]) -> list[bool] | None:
    """For each point (first and last sample): whether the pairs have changed ends since the first one. None when the
    outfits do not say.

    A pair is its two outfits, in no order. Every point is compared with every other, the pairs as they stand against
    the pairs exchanged, and the points are split in two so as to agree the most with all these comparisons at once."""
    n, looks = len(spans), players.looks
    if n < 2 or looks is None or not looks.shape[2]:
        return None
    worn = np.full((n, 4, looks.shape[2]), np.nan)
    for i, (a, b) in enumerate(spans):
        for s in range(4):
            x = looks[s, a // LOOK_EVERY : b // LOOK_EVERY + 1].astype(np.float64)
            x = x[np.isfinite(x[:, 0])]
            if len(x) > 1:
                m = np.sqrt(np.clip(np.median(x, axis=0), 0, None))
                worn[i, s] = m / max(float(np.linalg.norm(m)), 1e-9)
    flat = worn.reshape(4 * n, -1)
    # both have length 1: how far apart they are comes from their product
    far = np.sqrt(np.clip(2 - 2 * flat @ flat.T, 0, None)).reshape(n, 4, n, 4).transpose(0, 2, 1, 3)

    def pairs(e: int, f: int) -> np.ndarray:
        """How different the pair at end e of each point is from the one at end f of each other, the best way round."""
        d = far[:, :, 2 * e : 2 * e + 2, 2 * f : 2 * f + 2]
        ways = np.stack([d[..., [0, 1], [0, 1]], d[..., [0, 1], [1, 0]]])
        known = np.isfinite(ways)
        mean = np.where(known, ways, 0).sum(axis=-1) / np.where(known.any(axis=-1), known.sum(axis=-1), np.nan)
        return np.fmin(mean[0], mean[1])

    same, other = pairs(0, 0) + pairs(1, 1), pairs(0, 1) + pairs(1, 0)
    says = np.nan_to_num((other - same) / np.maximum(other + same, 1e-9))
    np.fill_diagonal(says, 0)
    group = np.where(np.linalg.eigh((says + says.T) / 2)[1][:, -1] < 0, -1, 1)
    agree = group * (says @ group) / (n - 1)
    if np.median(agree) < AGREE:
        return None
    out: list[bool] = []
    for g, a in zip(group, agree):
        out.append(bool(g != group[0]) if a >= AGREE_POINT or not out else out[-1])
    return out


def paces(pos: np.ndarray, observed: np.ndarray, sps: float) -> np.ndarray:
    """(k, n) metres per second of each slot; 0 where nobody is seen or the film jumps."""
    out = np.zeros(pos.shape[:2])
    wide = max(1, int(round(UNSEEN_S * sps)))
    for s in range(len(pos)):
        p = stabilize(pos[s].astype(np.float64), sps)
        if len(p) < 7:
            continue
        v = smooth(np.linalg.norm(np.gradient(p, axis=0), axis=1)[:, None] * sps, sps, 0.3)[:, 0]
        lately = np.convolve(observed[s], np.ones(2 * wide + 1), "same") > 0
        out[s] = np.where(np.isfinite(v) & (v > REST_SPEED) & (v < FASTEST) & lately, v, 0.0)
    return out


def of_people(values: np.ndarray, who: np.ndarray) -> np.ndarray:
    """What is known by slot, by person."""
    out = np.zeros_like(values)
    for p in range(len(values)):
        out[p] = np.where(who == p, values, 0).sum(axis=0)
    return out


def energy(pace: np.ndarray, struck: list[tuple[int, int]], sps: float) -> np.ndarray:
    """(4, n), 0..100: the energy left to each person. `pace`: metres per second by person; `struck`: (sample, person)
    of every shot. It goes down with the metres run and the shots played, and comes back, less and less, at rest."""
    n = pace.shape[1]
    spent = METRE * pace / sps
    for f, p in struck:
        if 0 <= p < len(pace) and 0 <= f < n:
            spent[p, f] += SHOT
    rest = REST * np.clip(1 - pace / STILL, 0, 1) / sps
    top = 100 - np.minimum(WEAR * np.cumsum(spent, axis=1), WEAR_MOST)
    # a few times a second is enough: a long match is read again at each correction
    step = max(1, int(sps // 5))
    marks = np.arange(0, n, step)
    lost, back = (np.add.reduceat(x, marks, axis=1) for x in (spent, rest))
    out, now = np.empty((len(pace), len(marks))), np.full(len(pace), 100.0)
    for i in range(len(marks)):
        now = np.clip(np.minimum(now - lost[:, i] + back[:, i], top[:, marks[i]]), LEAST, 100)
        out[:, i] = now
    return np.stack([np.interp(np.arange(n), marks, row) for row in out])


def changes(who: np.ndarray, sps: float) -> list:
    """`who` as match.json keeps it: [seconds, [the person in each slot]] each time it changes."""
    if not who.shape[1]:
        return []
    at = np.r_[0, np.flatnonzero((np.diff(who, axis=1) != 0).any(axis=0)) + 1]
    return [[round(int(f) / sps, 3), who[:, f].tolist()] for f in at]


def read(said: list | None, n: int, sps: float) -> np.ndarray:
    """The other way round: (4, n), -1 when match.json does not say (an analysis made before)."""
    out = np.full((4, n), -1)
    for t, slots in said or ():
        out[:, int(round(t * sps)) :] = np.asarray(slots)[:, None]
    return out


def table(pace, struck, sps: float, names: list, hands: list) -> list[dict]:
    """One line a player: what is said of them, what they ran and hit, the energy they were left with."""
    left = energy(pace, struck, sps)
    return [
        {
            "name": names[p],
            "side": p // 2,
            "hand": hands[p][0],
            "hand_how": hands[p][1],
            "shots": sum(q == p for _, q in struck),
            "distance_m": round(float(pace[p].sum() / sps), 1),
            "energy_min": round(float(left[p].min()), 1),
            "energy_end": round(float(left[p, -1]), 1),
        }
        for p in range(4)
    ]


def _word(given, side: int, k: int) -> str:
    """What was said of a player in [[a1, a2], [b1, b2]], "" when nothing was."""
    try:
        return str(given[side][k] or "").strip()
    except (IndexError, TypeError):
        return ""


def said_names(players) -> list[str]:
    return [_word(players, p // 2, p % 2) for p in range(4)]


def said_hands(player_hands, hands: dict) -> list[tuple[str, str]]:
    """(hand, how it is known) of the four: said of the player, else of the pair, else right-handed as most are."""
    out = []
    for p in range(4):
        for hand in (_word(player_hands, p // 2, p % 2), (hands or {}).get("AB"[p // 2])):
            if hand in ("left", "right"):
                out.append((hand, "given"))
                break
        else:
            out.append(("right", "default"))
    return out


def follow(players, points, sides_at: np.ndarray, sps: float, named: float | None = None) -> np.ndarray:
    """(4, n): the person in each slot all along. `points`: those kept; `sides_at`: the pair at each end by the score,
    per sample; `named`: seconds of the picture the four were named on."""
    spans = [(p.f0, p.f1) for p in points]
    exchanged = ends(players, spans)
    sides = sides_at.copy()
    if exchanged is not None:
        first, before = sides_at[spans[0][0]], 0
        for (_, f1), other in zip(spans, exchanged):
            sides[before : f1 + 1] = first[::-1] if other else first
            before = f1 + 1
        sides[before:] = sides[before - 1]  # after the last point: as during it
    at = None if named is None else int(round(named * sps))
    return tell(players, sides, [a for a, _ in spans], at if at is None or 0 <= at < len(sides) else None)


class People:
    """The four of a match, for what build() needs of them."""

    def __init__(self, players, points, sides_at, sps: float, names, player_hands, hands, named: float | None):
        self.players, self.sps = players, sps
        self.names, self.hands = said_names(names), said_hands(player_hands, hands)
        self.who = follow(players, points, sides_at, sps, named)

    def of(self, hit) -> int:
        """Who played a shot, 0..3."""
        return int(self.who[hit.slot, min(max(hit.f, 0), self.who.shape[1] - 1)])

    def hand_of(self, hit) -> str:
        return self.hands[self.of(hit)][0]

    def to_json(self, hits_by_point) -> dict:
        pace = of_people(paces(self.players.pos, self.players.observed, self.sps), self.who)
        struck = [(h.f, self.of(h)) for hits in hits_by_point for h in hits]
        return {"people": table(pace, struck, self.sps, self.names, self.hands), "who": changes(self.who, self.sps)}
