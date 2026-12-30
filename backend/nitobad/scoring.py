"""Score reconstruction: which detected rallies are points, and who won each one.

Looking at one rally at a time is not enough (a landing can be misread, a
serve missed, a shuttle picked up between points looks like a short rally).
The rules of badminton tie the rallies together, so the whole match is decoded
at once (dynamic programming, the most likely sequence of points):

  * rally-point scoring: the winner of a point serves the next one;
  * service court: the serving side serves from its right service court when
    its score is even, from the left one when it is odd; server and receiver
    stand in diagonally opposite courts, i.e. both in their own right (or both
    in their own left) court, so the court seen at the serve gives the parity
    of the server's score even when the serve itself was not detected;
  * the end of each rally (landing seen in / out / net, 3D flight) is a clue
    to who won, with a confidence;
  * a short "rally" right after a point is often the shuttle being picked up
    or sent back to the server: each candidate has a probability of being a
    real point; when it is not one, the side it was sent to is the side that
    serves next, i.e. the winner of the last point; a point can also be missed
    entirely (at a cost);
  * doubles rotation: the two players of a side only swap service courts when
    their side wins a point on its own serve; which player stands in the right
    court on each side, seen at every serve, is an independent check that
    exposes points missed or counted twice. Casual players sometimes stand in
    the wrong courts and keep it so: a spontaneous swap is allowed, unlikely;
  * a game ends at 21 (2 points ahead, 30 at most), the score then restarts;
    players rest and change ends, so a game cannot end on a point that is
    followed by play right away (this stops a misread winner from being
    "repaired" by ending the game early and starting a new one);
  * optionally the user gives the final score, or every score of the game:
    the decoding then has to reach it / follow it exactly.

All costs are negative log-probabilities.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cancel import checkpoint

NEG = 1e9


def nlog(p: float) -> float:
    return -math.log(min(max(p, 1e-9), 1.0))


@dataclass
class Candidate:
    """What was observed for one detected rally."""

    real_p: float  # probability that it is a real point
    court: str | None = None  # service court seen at the start: "right" | "left" | None
    court_p: float = 0.5  # confidence in that court
    first_side: int | None = None  # side of the first hit seen
    first_is_serve_p: float = 0.5  # probability that this first hit is the serve (else the return)
    win_p: tuple[float, float] = (0.5, 0.5)  # P(evidence | side 0 won), P(evidence | side 1 won)
    missed_p: float = 0.03  # probability that a whole point was missed just before this rally
    pass_to: int | None = None  # if it is not a point: the shuttle sent back to this side (the winner serves)
    right_obs: tuple = (None, None)  # per side: which of its two players (0 / 1) stands in its right court
    right_p: float = 0.9
    holder: int | None = None  # side whose front player was seen with the shuttle in hand (the server)
    holder_p: float = 0.92
    flight: int | None = None  # side the first flight of the shuttle came from, after the players took their places
    flight_p: float = 0.5  # probability that this is the server
    # how likely each server and its service court are ([server][right, left]) from the way the players stand,
    # compared with the other serves of the match (serving.py)
    stance: tuple[tuple[float, float], tuple[float, float]] | None = None
    game_end_p: float = 1.0  # can a game end with this point? (no: play goes on at once after it)
    break_before_p: float = 1.0  # can a game have ended (on missed points) just before this rally?
    new_ends: bool = False  # the players have changed ends since the rally before: a new game, as a rule


@dataclass
class Decoded:
    real: list[bool] = field(default_factory=list)
    winner: list[int] = field(default_factory=list)  # -1 for rallies that are not points
    server: list[int] = field(default_factory=list)
    missed_before: list[list[int]] = field(default_factory=list)  # winners of points missed before rally i
    missed_after: list[int] = field(default_factory=list)  # winners of points missed after the last rally
    scores: list[tuple[int, int]] = field(default_factory=list)  # score after rally i (current game)
    fresh: list[bool] = field(default_factory=list)  # a new game started just before rally i (change of ends)
    cost: float = 0.0


def game_over(a: int, b: int, target: int = 21, cap: int = 30) -> bool:
    hi, lo = max(a, b), min(a, b)
    return hi >= cap or (hi >= target and hi - lo >= 2)


def _obs_cost(c: Candidate, server: int, server_score: int, bits: tuple[int, int] | None = None) -> float:
    """Cost of what was seen at the start of the rally, given the true server, its score
    and (doubles) which player of each side stands in its right court."""
    cost = 0.0
    if bits is not None:
        for side in (0, 1):
            o = c.right_obs[side]
            if o is not None:
                cost += nlog(c.right_p if o == bits[side] else 1 - c.right_p)
    if c.court is not None:
        true_court = "right" if server_score % 2 == 0 else "left"
        cost += nlog(c.court_p if c.court == true_court else 1 - c.court_p)
    if c.first_side is not None:
        p_serve = c.first_is_serve_p
        cost += nlog(p_serve if c.first_side == server else 1 - p_serve)
    if c.holder is not None:
        cost += nlog(c.holder_p if c.holder == server else 1 - c.holder_p)
    # against what they would cost if they said nothing: they are no reason to doubt that it is a point
    if c.flight is not None:
        cost += nlog(c.flight_p if c.flight == server else 1 - c.flight_p) - nlog(0.5)
    if c.stance is not None:
        cost += nlog(c.stance[server][server_score % 2]) - nlog(0.25)
    return cost


def _pass_cost(c: Candidate, last_winner: int) -> float:
    """A shuttle sent back between two points goes to the side that serves next."""
    if c.pass_to is None or last_winner not in (0, 1):
        return 0.0
    return nlog(PASS_P if last_winner == c.pass_to else 1 - PASS_P)


NEW_GAME_P = 0.9  # players who have changed ends start a game (else: the middle of a deciding game)
PASS_P = 0.85
SWAP_P = 0.04  # a side's players swap courts against the rules (and keep it so) at a point
START_P = 0.15  # the score at the start was left at 0-0 but the video may start during a game


def _swaps(bits: tuple[int, int]):
    """Where the players may stand at the next serve: as the rules say, or swapped by mistake."""
    ra, rb = bits
    keep = nlog(1 - SWAP_P)
    yield (ra, rb), 2 * keep
    yield (1 - ra, rb), keep + nlog(SWAP_P)
    yield (ra, 1 - rb), keep + nlog(SWAP_P)
    yield (1 - ra, 1 - rb), 2 * nlog(SWAP_P)


# --------------------------------------------------------- every score at once
# The state of a match before a rally: (points of side 0, points of side 1, who serves next: 0 / 1 / 2 = unknown,
# which player of side 0 stands in its right court, same for side 1). The costs of all the states are held in one
# array indexed by them, and a point moves the whole array at once.
CAP = 30
SHAPE = (CAP, CAP, 3, 2, 2)
_SW = np.full((2, 2, 2, 2), np.inf)  # [as the rules say][where they do stand]
for _u in (0, 1):
    for _v in (0, 1):
        for (_x, _y), _cost in _swaps((_u, _v)):
            _SW[_u, _v, _x, _y] = _cost
# [winner][a, b]: the point ends the game
_OVER = np.array(
    [[[game_over(a + (w == 0), b + (w == 1)) for b in range(CAP)] for a in range(CAP)] for w in (0, 1)], dtype=bool
)


def _serving(F: np.ndarray, srv: int) -> np.ndarray:
    """The costs of the states where side `srv` serves (or may: the first server is not known)."""
    return np.minimum(F[:, :, srv], F[:, :, 2])


def _after(P: np.ndarray, srv: int, w: int, end_cost: float, swaps: bool) -> np.ndarray:
    """Costs after a point served by `srv` and won by `w`, from those before it (P, [a, b, ra, rb]): the winner's
    score goes up, the two players of a side that scores on its own serve change courts, and a game that ends
    starts again at 0-0 with the players anyhow."""
    if w == srv:
        P = np.flip(P, axis=2 + w)
    over = _OVER[w]
    ended = P[over].min() + end_cost
    out = np.full(P.shape, np.inf)
    live = np.where(over[:, :, None, None], np.inf, P)
    if swaps:
        live = (live.reshape(CAP, CAP, 4, 1, 1) + _SW.reshape(4, 2, 2)).min(axis=2)
    if w == 0:
        out[1:] = live[:-1]
    else:
        out[:, 1:] = live[:, :-1]
    out[0, 0] = ended
    return out


def _obs_table(c: Candidate, srv: int) -> np.ndarray:
    """What was seen at the start of the rally, for every state ([a, b, ra, rb]), if `srv` serves."""
    t = np.array([[[_obs_cost(c, srv, par, (ra, rb)) for rb in (0, 1)] for ra in (0, 1)] for par in (0, 1)])
    par = np.arange(CAP) % 2
    return np.broadcast_to(t[par][:, None] if srv == 0 else t[par][None], (CAP, CAP, 2, 2))


class _Search:
    """The costs of every state before and after every rally."""

    def __init__(self, cands: list[Candidate], first: np.ndarray, max_missed: int):
        self.cands = cands
        self.obs = [[_obs_table(c, srv) for srv in (0, 1)] for c in cands]
        self.skip = [np.array([nlog(1 - c.real_p) + _pass_cost(c, s) for s in (0, 1, 2)]) for c in cands]
        # fronts[i][k]: before rally i, with k points before it that were not detected at all
        self.fronts: list[list[np.ndarray]] = []
        self.entry: list[np.ndarray] = []  # before a change of ends
        layer = first
        for i, c in enumerate(cands):
            checkpoint()  # a cancelled analysis stops here
            self.entry.append(layer)
            if c.new_ends:
                layer = _restart(layer)
            fronts = [layer]
            for _ in range(max_missed):
                fronts.append(self._missed(c, fronts[-1]))
            self.fronts.append(fronts)
            ways = [layer + self.skip[i][None, None, :, None, None]]
            for F in fronts:
                N = np.full(SHAPE, np.inf)
                for w in (0, 1):
                    N[:, :, w] = np.minimum(
                        *(_after(self._played(i, F, srv, w), srv, w, nlog(c.game_end_p), True) for srv in (0, 1))
                    )
                ways.append(N)
            layer = np.min(ways, axis=0)
        self.last = layer

    def _missed(self, c: Candidate, F: np.ndarray) -> np.ndarray:
        """One point more that was not detected."""
        cost = nlog(c.missed_p) + nlog(0.5)
        N = np.full(SHAPE, np.inf)
        for w in (0, 1):
            N[:, :, w] = np.minimum(
                *(_after(_serving(F, srv) + cost, srv, w, nlog(c.break_before_p), False) for srv in (0, 1))
            )
        return N

    def _point(self, i: int, w: int) -> float:
        c = self.cands[i]
        return nlog(c.real_p) + nlog(1 - c.missed_p) + nlog(c.win_p[w])

    def _played(self, i: int, F: np.ndarray, srv: int, w: int) -> np.ndarray:
        return _serving(F, srv) + self.obs[i][srv] + self._point(i, w)

    # ------------------------------------------------------ the way back
    def _before_ends(self, i: int, st: tuple) -> tuple[tuple, bool]:
        """The state before the players changed ends, from the one after: (state, a new game started)."""
        L = self.entry[i]
        if st[:2] != (0, 0):
            return st, False
        by_server = np.moveaxis(L, 2, 0)[st[2]]
        at = np.unravel_index(int(np.argmin(by_server)), by_server.shape)
        if float(L[st]) + nlog(1 - NEW_GAME_P) <= float(by_server[at]) + nlog(NEW_GAME_P):
            return st, False
        a, b, x, y = (int(v) for v in at)
        return (a, b, st[2], x, y), True

    def _origin(self, F: np.ndarray, st: tuple, cost, end_cost: float, swaps: bool) -> tuple[float, tuple, int]:
        """The likeliest state of F a point led to `st` from: (total cost, state, server). `cost(srv)`: what the
        point itself costs, for every state."""
        a, b, w, x, y = st
        best = (np.inf, None, -1)
        for srv in (0, 1):
            P = _serving(F, srv) + cost(srv)
            if (a, b) == (0, 0):
                P = np.where(_OVER[w][:, :, None, None], P, np.inf)
                at = np.unravel_index(int(np.argmin(P)), P.shape)
                total = float(P[at]) + end_cost
            else:
                pa, pb = (a - 1, b) if w == 0 else (a, b - 1)
                if pa < 0 or pb < 0:
                    continue
                here = np.flip(P[pa, pb], axis=w) if w == srv else P[pa, pb]  # as they stand after the point
                here = here + _SW[:, :, x, y] if swaps else np.where(_AT[x][y], here, np.inf)
                u, v = np.unravel_index(int(np.argmin(here)), (2, 2))
                total = float(here[u, v])
                if w == srv:
                    u, v = (1 - u, v) if w == 0 else (u, 1 - v)
                at = (pa, pb, u, v)
            if total < best[0]:
                pa, pb, u, v = (int(q) for q in at)
                s = srv if F[pa, pb, srv, u, v] <= F[pa, pb, 2, u, v] else 2
                best = (total, (pa, pb, s, u, v), srv)
        return best

    def path(self, st: tuple) -> tuple[list, tuple]:
        """The likeliest way to the state `st` after the last rally: for each rally None (not a point) or (winners
        of the points missed before it, server, winner), the state it started from, and before which rallies a new
        game started at a change of ends."""
        out: list = [None] * len(self.cands)
        self.fresh = [False] * len(self.cands)
        for i in range(len(self.cands) - 1, -1, -1):
            c, fronts, w = self.cands[i], self.fronts[i], st[2]
            best = (float(fronts[0][st]) + float(self.skip[i][w]), -1, None, -1)
            if w in (0, 1):
                for k, F in enumerate(fronts):
                    point = self._point(i, w)
                    total, prev, srv = self._origin(
                        F, st, lambda q, p=point: self.obs[i][q] + p, nlog(c.game_end_p), True
                    )
                    if total < best[0] - 1e-9:
                        best = (total, k, prev, srv)
            _, k, prev, srv = best
            if k < 0:
                if c.new_ends:
                    st, self.fresh[i] = self._before_ends(i, st)
                continue
            missed = []
            cost = nlog(c.missed_p) + nlog(0.5)
            for j in range(k, 0, -1):
                missed.append(prev[2])
                _, prev, _ = self._origin(fronts[j - 1], prev, lambda q: cost, nlog(c.break_before_p), False)
            out[i] = (missed[::-1], srv, w)
            st = prev
            if c.new_ends:
                st, self.fresh[i] = self._before_ends(i, st)
        return out, st


def _restart(layer: np.ndarray) -> np.ndarray:
    """The players have changed ends: the score starts again at 0-0 and the winner of the last point serves, the
    players standing anyhow; seldom, the game goes on (ends are changed in the middle of a deciding game)."""
    anew = np.full(SHAPE, np.inf)
    anew[0, 0] = layer.min(axis=(0, 1, 3, 4))[:, None, None] + nlog(NEW_GAME_P)
    return np.minimum(layer + nlog(1 - NEW_GAME_P), anew)


_AT = [[np.array([[(u, v) == (x, y) for v in (0, 1)] for u in (0, 1)]) for y in (0, 1)] for x in (0, 1)]


def _first_states(start: tuple[int, int], first_server: int | None, known: bool) -> np.ndarray:
    out = np.full(SHAPE, np.inf)
    srv = 2 if first_server is None else first_server
    out[min(start[0], CAP - 1), min(start[1], CAP - 1), srv] = 0.0
    if start == (0, 0) and not known:
        # the video may start during a game: the parity of the score at the start is
        # tried both ways for each side (the scores shown still count from 0-0)
        for da in (0, 1):
            for db in (0, 1):
                out[da, db, srv] = (da + db) * nlog(START_P)
    return out


def _last_states(final: tuple[int, int] | None, max_missed: int) -> np.ndarray:
    """Cost of ending in each state: nothing, or the points missed after the last rally to reach the final score."""
    if final is None:
        return np.zeros(SHAPE)
    out = np.full(SHAPE, np.inf)
    for a in range(CAP):
        for b in range(CAP):
            need = (final[0] - a, final[1] - b)
            if min(need) >= 0 and sum(need) <= max_missed + 1:
                out[a, b] = sum(need) * (nlog(0.05) + nlog(0.5))
    return out


def decode(
    cands: list[Candidate],
    start: tuple[int, int] = (0, 0),
    first_server: int | None = None,
    final: tuple[int, int] | None = None,
    sequence: list[tuple[int, int]] | None = None,
    max_missed: int = 2,
    start_known: bool = False,
) -> Decoded:
    """Most likely points. `sequence`: every score of the game (after each point), in order."""
    if sequence:
        return _decode_sequence(cands, start, sequence, max_missed)
    known = start_known or final is not None
    search = _Search(cands, _first_states(start, first_server, known), max_missed)
    total = search.last + _last_states(final, max_missed)
    at = tuple(int(v) for v in np.unravel_index(int(np.argmin(total)), SHAPE))
    if not np.isfinite(total[at]):  # the final score cannot be reached: ignore it
        return decode(cands, start, first_server, None, None, max_missed, start_known)
    path, began = search.path(at)
    tail = [0] * (final[0] - at[0]) + [1] * (final[1] - at[1]) if final is not None else []
    out = Decoded(missed_after=tail, cost=float(total[at]))
    a, b = began[:2]
    da, db = a - start[0], b - start[1]
    # scores after each rally (replayed forward, game resets included)
    for step, fresh in zip(path, search.fresh):
        missed, srv, w = step if step is not None else ([], -1, -1)
        if fresh:
            a = b = da = db = 0
        for x in missed + ([w] if step is not None else []):
            if game_over(a, b):
                a = b = da = db = 0
            a, b = (a + 1, b) if x == 0 else (a, b + 1)
        out.real.append(step is not None)
        out.winner.append(w)
        out.server.append(srv)
        out.missed_before.append(list(missed))
        out.fresh.append(fresh)
        out.scores.append((max(0, a - da), max(0, b - db)))
    return out


def _decode_sequence(
    cands: list[Candidate], start: tuple[int, int], seq: list[tuple[int, int]], max_missed: int
) -> Decoded:
    """Align the rallies with a known list of scores (one per point, in order)."""
    winners, prev = [], start
    for s in seq:
        if s[0] == prev[0] + 1 and s[1] == prev[1]:
            winners.append(0)
        elif s[1] == prev[1] + 1 and s[0] == prev[0]:
            winners.append(1)
        elif s in ((1, 0), (0, 1)):  # a new game
            winners.append(0 if s == (1, 0) else 1)
        else:
            raise ValueError(f"score {s} cannot follow {prev}")
        prev = s
    before = [start] + list(seq[:-1])
    best = None
    for first in (0, 1):  # the server of the first point is unknown: both are tried
        servers = [first] + winners[:-1]
        out = _align(cands, winners, servers, before, max_missed)
        if best is None or out.cost < best.cost:
            best = out
    a, b = start
    for i in range(len(cands)):
        for w in best.missed_before[i]:
            a, b = seq_step(a, b, w)
        if best.real[i]:
            a, b = seq_step(a, b, best.winner[i])
        best.scores[i] = (a, b)
    return best


def _align(
    cands: list[Candidate], winners: list[int], servers: list[int], before: list[tuple[int, int]], max_missed: int
) -> Decoded:
    """Best assignment of the rallies to the known points: dynamic programming over
    (rally, points played, where the players of each side stand)."""
    m, n = len(winners), len(cands)
    INF = NEG
    miss = nlog(0.05) + nlog(0.5)
    BITS = [(0, 0), (0, 1), (1, 0), (1, 1)]

    def after_point(p: int, bits: tuple[int, int]):
        ra, rb = bits
        if winners[p] == servers[p]:
            ra, rb = (1 - ra, rb) if winners[p] == 0 else (ra, 1 - rb)
        return _swaps((ra, rb))

    # dp[i][j][bits]: best cost after rally i, j points played, players standing as `bits`
    dp = [[{} for _ in range(m + 1)] for _ in range(n + 1)]
    bk = [[{} for _ in range(m + 1)] for _ in range(n + 1)]

    def relax(i, j, bits, v, back):
        if v < dp[i][j].get(bits, INF):
            dp[i][j][bits] = v
            bk[i][j][bits] = back

    for bits in BITS:
        relax(0, 0, bits, 0.0, None)
    # points missed before the first rally
    for j in range(min(max_missed, m)):
        for bits, v in list(dp[0][j].items()):
            for b2, extra in after_point(j, bits):
                relax(0, j + 1, b2, v + miss + extra, ("missed0", j, bits))
    for i, c in enumerate(cands):
        for j in range(m + 1):
            for bits, v0 in dp[i][j].items():
                # not a point
                relax(
                    i + 1,
                    j,
                    bits,
                    v0 + nlog(1 - c.real_p) + _pass_cost(c, winners[j - 1] if j > 0 else 2),
                    ("skip", j, bits),
                )
                # point j + k, after k points missed entirely
                frontier = [(j, bits, v0)]
                for k in range(max_missed + 1):
                    nf = []
                    for p, bb, vv in frontier:
                        if p >= m:
                            continue
                        srv = servers[p]
                        o = _obs_cost(c, srv, before[p][srv], bb)
                        base = vv + k * nlog(c.missed_p) + nlog(c.real_p) + o + nlog(c.win_p[winners[p]])
                        for b2, extra in after_point(p, bb):
                            relax(i + 1, p + 1, b2, base + extra, ("point", j, bits, p, bb))
                        if k < max_missed:
                            for b2, extra in after_point(p, bb):
                                nf.append((p + 1, b2, vv + nlog(0.5) + extra))
                    frontier = nf
    # points missed after the last rally
    best, end = INF, None
    for j in range(m + 1):
        if m - j > max_missed:
            continue
        for bits, v in dp[n][j].items():
            v2 = v + (m - j) * miss
            if v2 < best:
                best, end = v2, (j, bits)
    out = Decoded(
        real=[False] * n,
        winner=[-1] * n,
        server=[-1] * n,
        missed_before=[[] for _ in range(n)],
        missed_after=winners[end[0] :] if end else [],
        scores=[(0, 0)] * n,
        cost=best,
    )
    if end is None:
        return out
    j, bits = end
    for i in range(n, 0, -1):
        back = bk[i][j][bits]
        if back[0] == "skip":
            j, bits = back[1], back[2]
            continue
        _, pj, pbits, p, _ = back
        out.real[i - 1] = True
        out.winner[i - 1] = winners[p]
        out.server[i - 1] = servers[p]
        out.missed_before[i - 1] = winners[pj:p]
        j, bits = pj, pbits
    return out


def seq_step(a: int, b: int, w: int) -> tuple[int, int]:
    if game_over(a, b):
        a, b = 0, 0
    return (a + 1, b) if w == 0 else (a, b + 1)


def check_sequence(seq: list[tuple[int, int]], start: tuple[int, int] = (0, 0)) -> None:
    """Each score must follow the previous one by exactly one point (or start a new game)."""
    prev = start
    for s in seq:
        ok = s == (prev[0] + 1, prev[1]) or s == (prev[0], prev[1] + 1) or (game_over(*prev) and s in ((1, 0), (0, 1)))
        if not ok:
            raise ValueError(f"{s[0]}-{s[1]} cannot follow {prev[0]}-{prev[1]}")
        prev = s


def parse_scores(text: str) -> list[tuple[int, int]]:
    """'1-0, 1-1, 2-1' or one score per line -> [(1, 0), (1, 1), (2, 1)]."""
    out = []
    for tok in text.replace(",", "\n").replace(";", "\n").split():
        tok = tok.strip()
        if not tok:
            continue
        parts = tok.replace(":", "-").split("-")
        if len(parts) != 2 or not all(p.strip().isdigit() for p in parts):
            raise ValueError(f"not a score: {tok!r}")
        out.append((int(parts[0]), int(parts[1])))
    return out
