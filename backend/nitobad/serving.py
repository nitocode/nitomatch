"""Who serves, from the way the players stand.

The serve itself is often not seen (a small shuttle leaving a hand, behind a player), and the first shot that
is seen may be the serve, its return or the shot after it. The players say more: a side that serves from its
right court stands the same way every time it does, and never quite the way it stands to receive. So:

  * the serve setups of a match are gathered by likeness, for each side: where its players stand and how
    (their joints). The setups of a group have one server and, as a rule, one service court;
  * which server a group stands for is not known at first. The rules tie the groups together: the winner of a
    point serves the next one, from its right court when its score is even, so a side changes courts between
    one of its serves and the next one; and every rally brings its clues (the first shot seen, the shuttle in
    a hand, how the rally ended), weak one by one, that a whole group shares;
  * how far the clues can be trusted is read on the video itself: on some, the first shot seen is nearly
    always the return, on others it is anybody's.

It is a factor graph: a chain (the rallies, tied by the rules) and stars (the groups), solved by belief
propagation from several first guesses; the likeliest solution is kept. Its answer is one more clue for the
decoding of the score (scoring.py), which has the last word.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .detect import L_ANK, L_HIP, L_SHO, R_ANK, R_HIP, R_SHO
from .scoring import NEW_GAME_P, PASS_P, START_P, Candidate

# joint -> weight in the likeness of two stances (the hands tell the most: shuttle held, racket ready)
JOINTS = {L_SHO: 1.0, R_SHO: 1.0, 7: 1.5, 8: 1.5, 9: 2.0, 10: 2.0, L_HIP: 1.0, R_HIP: 1.0, 13: 1.0, 14: 1.0}
JOINTS |= {L_ANK: 1.0, R_ANK: 1.0}
FAR_JOINT = 0.4  # heights: a joint further apart than this counts as this much (a joint badly seen)
PLACE_W = 0.15  # one metre apart on the court counts as every joint this many heights apart
FAR_PLACE = 2.0  # m
SAME_STANCE = 0.15  # setups less far apart than this, on average, are one group
SIDE_P = 0.97  # a setup of a group has the server of the group
COURT_P = 0.93  # ... and its service court, for a group that has one
MIXED_P = 0.15  # a group whose setups come from both courts (its players always stand alike)
READ_P = 0.8  # the service court read from the places of the players (events._serve_clues) is the right one
CUT_MISSED_P = 0.25  # a point may well have been taken out where an edited video was cut
# clue -> how often it is right before the video says better, and how many rallies that is worth
TRUST = {"flight": (0.75, 12.0), "return": (0.8, 12.0), "serve": (0.6, 12.0), "holder": (0.8, 12.0)}
GUESSES = 4  # the largest groups are tried both ways: 2^4 first guesses
ROUNDS = 24

# What a rally may be: a point served by a side from its right (0) or left (1) court, or no point (the last one)
KINDS = [(0, 0), (0, 1), (1, 0), (1, 1)]
# What a group may stand for: a server, and its court (None: either)
MEANS = [(s, c) for s in (0, 1) for c in (0, 1, None)]
# The match between two rallies: is the score of each side odd, and who serves next
_STATES = [(a, b, s) for a in (0, 1) for b in (0, 1) for s in (0, 1)]


def _won_by(w: int) -> np.ndarray:
    M = np.zeros((8, 8))
    for i, (a, b, _) in enumerate(_STATES):
        M[i, _STATES.index((1 - a, b, 0) if w == 0 else (a, 1 - b, 1))] = 1.0
    return M


_WON = (_won_by(0), _won_by(1))
_EITHER = 0.5 * (_WON[0] + _WON[1])
_STARTS = np.array([[float(s == q and (a, b)[q] == c) for a, b, s in _STATES] for q, c in KINDS])
_STAR = np.full((len(MEANS), 5), 0.25)  # [what the group stands for][what the rally is]
for _m, (_s, _c) in enumerate(MEANS):
    for _k, (_q, _p) in enumerate(KINDS):
        _STAR[_m, _k] = (SIDE_P if _q == _s else 1 - SIDE_P) * (
            0.5 if _c is None else COURT_P if _p == _c else 1 - COURT_P
        )


# ------------------------------------------------------------------ stances
def stance(players: list, f0: int, f1: int) -> list:
    """How the players of a side stand between two frames: for each, (joints from the hips, in heights; place on
    the court) or None when he is not seen."""
    out = []
    for p in sorted(players, key=lambda p: p.pid):
        k = p.kpts[f0:f1]
        ok = p.observed[f0:f1] & np.isfinite(k[:, :, 0]).all(axis=1) & np.isfinite(p.pos[f0:f1]).all(axis=1)
        if ok.sum() < 3:
            out.append(None)
            continue
        k = k[ok]
        xy = np.where(k[:, :, 2:3] > 0.25, k[:, :, :2], np.nan)
        hips = np.mean(k[:, [L_HIP, R_HIP], :2], axis=1, keepdims=True)
        seen = np.isfinite(xy[:, :, 0]).sum(axis=0) >= 2
        rel = np.full((k.shape[1], 2), np.nan)
        rel[seen] = np.nanmedian(xy[:, seen] - hips, axis=0) / max(float(np.median(p.height_px[f0:f1][ok])), 1.0)
        out.append((rel, np.median(p.pos[f0:f1][ok], axis=0)))
    return out


def apart(one: list, two: list) -> float:
    """How differently a side stands in two setups, in player heights (2: nothing to compare)."""
    js = list(JOINTS)
    w = np.array([JOINTS[j] for j in js])
    total, n = 0.0, 0
    for a, b in zip(one, two):
        if a is None or b is None:
            continue
        d = np.minimum(np.linalg.norm(a[0][js] - b[0][js], axis=1), FAR_JOINT)
        ok = np.isfinite(d)
        if ok.sum() < 6:
            continue
        total += float((d[ok] * w[ok]).sum() / w[ok].sum())
        total += PLACE_W * min(float(np.linalg.norm(a[1] - b[1])), FAR_PLACE)
        n += 1
    return total / n if n else 2.0


def alike(stances: list) -> list[list[int]]:
    """The setups gathered by likeness: groups of two and more."""
    seen = [i for i, s in enumerate(stances) if any(p is not None for p in s)]
    if len(seen) < 2:
        return []
    D = np.zeros((len(seen), len(seen)))
    for x, i in enumerate(seen):
        for y in range(x):
            D[x, y] = D[y, x] = apart(stances[i], stances[seen[y]])
    names = fcluster(linkage(squareform(D, checks=False), "average"), SAME_STANCE, "distance")
    groups = [[seen[x] for x in np.flatnonzero(names == g)] for g in np.unique(names)]
    return [g for g in groups if len(g) > 1]


# ------------------------------------------------------------------ solving
@dataclass
class Servers:
    """What the stances say of every rally."""

    clue: np.ndarray  # [rally][server][right / left court]: how likely it is from the other setups of its groups
    known: np.ndarray  # [rally]: it belongs to a group
    trust: dict[str, float]  # how often each clue is right on this video
    margin: float  # how much likelier (log) than the next one that has other servers


def _clues(c: Candidate) -> list[tuple[str, int]]:
    """The clues to the server a rally brings: (kind, side it points to)."""
    out = []
    if c.first_side is not None and c.first_is_serve_p != 0.5:
        back = c.first_is_serve_p < 0.5
        out.append(("return", 1 - c.first_side) if back else ("serve", c.first_side))
    if c.holder is not None:
        out.append(("holder", c.holder))
    if c.flight is not None:
        out.append(("flight", c.flight))
    return out


def _means_prior(cands: list[Candidate], group: list[int]) -> np.ndarray:
    """What a group stands for before the rules are asked. The court read from the places of the players counts
    once: they stand alike in the whole group, so it is right or wrong for all of them."""
    read = [c.court == "right" for c in (cands[i] for i in group) if c.court is not None]
    right = 0.5 + ((sum(read) / len(read) if read else 0.5) - 0.5) * (2 * READ_P - 1)
    return np.array(
        [MIXED_P / 2 if c is None else (1 - MIXED_P) / 2 * (right if c == 0 else 1 - right) for _, c in MEANS]
    )


def who_serves(cands: list[Candidate], stances: list, start: tuple[int, int] = (0, 0)) -> Servers | None:
    """The likeliest servers. `stances`: for each rally, how each side stands at its start (several lists of
    sides when they are not to be compared: before and after a change of ends). None when no setup looks like
    another."""
    n = len(cands)
    groups = [g for side in range(len(stances[0]) if stances else 0) for g in alike([s[side] for s in stances])]
    if not groups:
        return None
    known = np.zeros(n, bool)
    for g in groups:
        known[g] = True

    # the chain: what happens from one rally to the next, for each kind the rally may be
    steps = np.zeros((n, 5, 8, 8))
    for i, c in enumerate(cands):
        m = CUT_MISSED_P if c.missed_p >= 0.2 else c.missed_p
        before = (1 - m) * (np.eye(8) + m * _EITHER + m * m * _EITHER @ _EITHER)
        after = c.win_p[0] * _WON[0] + c.win_p[1] * _WON[1]
        for k in range(4):
            steps[i, k] = c.real_p * (before * _STARTS[k]) @ after
        back = [1.0 if c.pass_to is None else PASS_P if s == c.pass_to else 1 - PASS_P for _, _, s in _STATES]
        steps[i, 4] = (1 - c.real_p) * 0.25 * np.diag(back)
        if c.new_ends:  # a new game: both scores start again, whoever serves
            again = np.array([[float((a, b) == (0, 0) and s == q) for a, b, s in _STATES] for _, _, q in _STATES])
            steps[i] = (NEW_GAME_P * again + (1 - NEW_GAME_P) * np.eye(8)) @ steps[i]
    first = np.array(
        [
            float((a, b) == (start[0] % 2, start[1] % 2)) if start != (0, 0) else START_P ** (a + b)
            for a, b, _ in _STATES
        ]
    )
    first /= first.sum()

    # what each rally says on its own: the court read, when no group speaks for it (the rest is in `clue`)
    alone = np.ones((n, 5))
    for i in np.flatnonzero(~known):
        c = cands[i]
        if c.court is not None:
            right = c.court_p if c.court == "right" else 1 - c.court_p
            alone[i, :4] = [2 * right, 2 * (1 - right)] * 2
    clues = [(i, kind, side) for i, c in enumerate(cands) for kind, side in _clues(c)]
    priors = [_means_prior(cands, g) for g in groups]
    sizes = [sum(cands[i].real_p for i in g) for g in groups]
    big = sorted(range(len(groups)), key=lambda g: -sizes[g])[:GUESSES]
    guesses = np.array(list(itertools.product((0, 1), repeat=len(big))))
    B = len(guesses)

    # messages from each group to its rallies: [guess, member, kind]
    say = [np.full((B, len(g), 5), 0.2) for g in groups]
    for q, g in enumerate(big):
        for b in range(B):
            say[g][b, :, :4] = [0.36 if s == guesses[b, q] else 0.04 for s, _ in KINDS]
    trust = {kind: np.full(B, p) for kind, (p, _) in TRUST.items()}
    side_of = np.array([s for s, _ in KINDS])
    rows = np.arange(B)
    for turn in range(ROUNDS):
        own = np.repeat(alone[None], B, axis=0)
        for i, kind, side in clues:
            t = trust[kind][:, None]
            own[:, i, :4] *= 2 * np.where(side_of == side, t, 1 - t)
        heard = np.ones((B, n, 5))
        for g, m in zip(groups, say):
            heard[:, g] *= m
        told = own * heard
        scale = told.sum(axis=2, keepdims=True)
        told = told / scale
        # forward and backward along the match
        move = np.einsum("bik,ikxy->bixy", told, steps)
        ahead, behind = np.zeros((B, n + 1, 8)), np.ones((B, n + 1, 8))
        ahead[:, 0] = first
        total = np.log(scale[:, :, 0]).sum(axis=1)
        for i in range(n):
            v = np.einsum("bx,bxy->by", ahead[:, i], move[:, i])
            z = v.sum(axis=1)
            total += np.log(np.maximum(z, 1e-300))
            ahead[:, i + 1] = v / np.maximum(z, 1e-300)[:, None]
        for i in range(n - 1, -1, -1):
            v = np.einsum("bxy,by->bx", move[:, i], behind[:, i + 1])
            behind[:, i] = v / np.maximum(v.max(axis=1), 1e-300)[:, None]
        rules = np.einsum("bix,ikxy,biy->bik", ahead[:, :-1], steps, behind[:, 1:])
        belief = rules * told
        belief /= np.maximum(belief.sum(axis=2, keepdims=True), 1e-300)
        # each group: what it stands for, from all its rallies but the one it answers
        fresh = []
        for g, m, p in zip(groups, say, priors):
            cavity = belief[:, g] / np.maximum(m, 1e-9)
            cavity /= cavity.sum(axis=2, keepdims=True)
            votes = np.log(np.maximum(np.einsum("bjk,mk->bjm", cavity, _STAR), 1e-12))
            everyone = votes.sum(axis=1) + np.log(p)
            total += np.logaddexp.reduce(everyone, axis=1) - np.log((cavity * m).sum(axis=2)).sum(axis=1)
            others = everyone[:, None] - votes
            others = np.exp(others - others.max(axis=2, keepdims=True))
            answer = others @ _STAR
            fresh.append(answer / answer.sum(axis=2, keepdims=True))
        for kind, (p, worth) in TRUST.items():
            total += worth * (p * np.log(trust[kind]) + (1 - p) * np.log(1 - trust[kind]))
        if turn == ROUNDS - 1:
            break
        say = [0.5 * a + 0.5 * b for a, b in zip(say, fresh)]
        serves = np.stack([belief[:, :, :2].sum(axis=2), belief[:, :, 2:4].sum(axis=2)], axis=2)
        for kind, (p, worth) in TRUST.items():
            mine = [(i, side) for i, q, side in clues if q == kind]
            if mine:
                right = sum(serves[:, i, side] for i, side in mine)
                points = sum(serves[:, i].sum(axis=1) for i, _ in mine)
                trust[kind] = np.clip((p * worth + right) / (worth + points), 0.5, 0.98)

    best = int(np.argmax(total))
    server = belief[:, :, 2:4].sum(axis=2) > belief[:, :, :2].sum(axis=2)
    real = (belief[best, :, :4].sum(axis=1) > 0.5) & known
    differ = (server[:, real] != server[best, real]).mean(axis=1) if real.any() else np.zeros(B)
    other = rows[differ > 0.15]
    margin = float(total[best] - total[other].max()) if len(other) else float("inf")
    clue = np.clip(heard[best, :, :4] / np.maximum(heard[best, :, :4].sum(axis=1, keepdims=True), 1e-300), 0.005, 1.0)
    return Servers(
        clue=clue.reshape(n, 2, 2),
        known=known,
        trust={kind: float(t[best]) for kind, t in trust.items()},
        margin=margin,
    )


def with_servers(cands: list[Candidate], who: Servers) -> list[Candidate]:
    """The rallies, with what the stances say of their servers and the trust their other clues deserve."""
    out = []
    for i, c in enumerate(cands):
        change: dict = {}
        if c.first_side is not None and c.first_is_serve_p != 0.5:
            change["first_is_serve_p"] = 1 - who.trust["return"] if c.first_is_serve_p < 0.5 else who.trust["serve"]
        if c.holder is not None:
            change["holder_p"] = who.trust["holder"]
        if c.flight is not None:
            change["flight_p"] = who.trust["flight"]
        if who.known[i]:
            change["stance"] = tuple(tuple(float(v) for v in side) for side in who.clue[i])
            change["court"] = None  # it was read from the places of the players: the group holds it
        out.append(replace(c, **change))
    return out
