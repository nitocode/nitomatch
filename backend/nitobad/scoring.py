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
    game_end_p: float = 1.0  # can a game end with this point? (no: play goes on at once after it)
    break_before_p: float = 1.0  # can a game have ended (on missed points) just before this rally?


@dataclass
class Decoded:
    real: list[bool] = field(default_factory=list)
    winner: list[int] = field(default_factory=list)  # -1 for rallies that are not points
    server: list[int] = field(default_factory=list)
    missed_before: list[list[int]] = field(default_factory=list)  # winners of points missed before rally i
    missed_after: list[int] = field(default_factory=list)  # winners of points missed after the last rally
    scores: list[tuple[int, int]] = field(default_factory=list)  # score after rally i (current game)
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
    return cost


def _pass_cost(c: Candidate, last_winner: int) -> float:
    """A shuttle sent back between two points goes to the side that serves next."""
    if c.pass_to is None or last_winner not in (0, 1):
        return 0.0
    return nlog(PASS_P if last_winner == c.pass_to else 1 - PASS_P)


PASS_P = 0.85
SWAP_P = 0.04  # a side's players swap courts against the rules (and keep it so) at a point
BEAM = 25.0  # hypotheses this much less likely than the best one are dropped (e^-25)
START_P = 0.15  # the score at the start was left at 0-0 but the video may start during a game


def _swaps(bits: tuple[int, int]):
    """Where the players may stand at the next serve: as the rules say, or swapped by mistake."""
    ra, rb = bits
    keep = nlog(1 - SWAP_P)
    yield (ra, rb), 2 * keep
    yield (1 - ra, rb), keep + nlog(SWAP_P)
    yield (ra, 1 - rb), keep + nlog(SWAP_P)
    yield (1 - ra, 1 - rb), 2 * nlog(SWAP_P)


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
    if start == (0, 0) and final is None and not start_known:
        # the video may start during a game: the parity of the score at the start is
        # tried both ways for each side (the scores shown still count from 0-0)
        best = None
        for da in (0, 1):
            for db in (0, 1):
                out = decode(cands, (da, db), first_server, None, None, max_missed, start_known=True)
                out.cost += (da + db) * nlog(START_P)
                if best is None or out.cost < best[0].cost:
                    best = (out, da, db)
        out, da, db = best
        out.scores = [(x - da if (x, y) != (0, 0) else x, y - db if (x, y) != (0, 0) else y) for x, y in out.scores]
        out.scores = [(max(0, x), max(0, y)) for x, y in out.scores]
        return out
    # state: (a, b, next server: 0 / 1 / 2 = unknown, player of side 0 in its right court, same for side 1)
    State = tuple[int, int, int, int, int]
    srv0 = 2 if first_server is None else first_server
    layers: list[dict[State, tuple[float, tuple | None]]] = [
        {(start[0], start[1], srv0, ra, rb): (0.0, None) for ra in (0, 1) for rb in (0, 1)}
    ]

    def play(
        state: State, server: int, winner: int, swaps: bool = True, end_cost: float = 0.0
    ) -> list[tuple[State, float]]:
        a, b, _, ra, rb = state
        if winner == server:  # the serving side scores: its two players swap courts
            ra, rb = (1 - ra, rb) if winner == 0 else (ra, 1 - rb)
        a, b = (a + 1, b) if winner == 0 else (a, b + 1)
        if game_over(a, b):  # next game: score restarts, players may stand anyhow
            return [((0, 0, winner, x, y), end_cost) for x in (0, 1) for y in (0, 1)]
        if not swaps:
            return [((a, b, winner, ra, rb), 0.0)]
        return [((a, b, winner) + bits, extra) for bits, extra in _swaps((ra, rb))]

    for i, c in enumerate(cands):
        checkpoint()  # the search takes minutes on a long match: a cancelled analysis stops here
        nxt: dict[State, tuple[float, tuple | None]] = {}

        def push(st: State, cost: float, back: tuple) -> None:
            if cost < nxt.get(st, (NEG, None))[0]:
                nxt[st] = (cost, back)

        for st, (cost0, _) in layers[-1].items():
            # (1) not a point: the shuttle picked up or sent back to the next server...
            push(st, cost0 + nlog(1 - c.real_p) + _pass_cost(c, st[2]), ("skip", st))
            # (2) a point, possibly after up to `max_missed` points that were not detected at all
            frontier = [(st, cost0, ())]
            for k in range(max_missed + 1):
                new_frontier = []
                for s0, c0, missed in frontier:
                    for srv in (0, 1) if s0[2] == 2 else (s0[2],):
                        sc = s0[0] if srv == 0 else s0[1]
                        o = _obs_cost(c, srv, sc, (s0[3], s0[4]))
                        for w in (0, 1):
                            cc = c0 + nlog(c.real_p) + nlog(1 - c.missed_p) + o + nlog(c.win_p[w])
                            for s1, extra in play(s0, srv, w, end_cost=nlog(c.game_end_p)):
                                push(s1, cc + extra, ("point", st, missed, srv, w))
                        if k < max_missed:
                            for w in (0, 1):
                                for s1, extra in play(s0, srv, w, swaps=False, end_cost=nlog(c.break_before_p)):
                                    new_frontier.append((s1, c0 + extra + nlog(c.missed_p) + nlog(0.5), missed + (w,)))
                frontier = new_frontier
        if nxt:
            floor = min(v[0] for v in nxt.values()) + BEAM
            nxt = {k: v for k, v in nxt.items() if v[0] <= floor}
        layers.append(nxt)

    # end: optionally reach the final score (missed points after the last rally allowed)
    best_cost, best_state, tail = NEG, None, ()
    for st, (cost, _) in layers[-1].items():
        if final is None:
            if cost < best_cost:
                best_cost, best_state, tail = cost, st, ()
            continue
        # complete with missed points to reach the final score
        need = (final[0] - st[0], final[1] - st[1])
        if need[0] < 0 or need[1] < 0 or need[0] + need[1] > max_missed + 1:
            continue
        extra = (need[0] + need[1]) * (nlog(0.05) + nlog(0.5))
        if cost + extra < best_cost:
            best_cost, best_state, tail = cost + extra, st, (0,) * need[0] + (1,) * need[1]
    if best_state is None:  # the final score cannot be reached: ignore it
        return decode(cands, start, first_server, None, None, max_missed, start_known)
    return _backtrack(layers, best_state, best_cost, list(tail), start)


def _backtrack(layers, state, cost, tail, start) -> Decoded:
    n = len(layers) - 1
    out = Decoded(
        real=[False] * n,
        winner=[-1] * n,
        server=[-1] * n,
        missed_before=[[] for _ in range(n)],
        missed_after=tail,
        scores=[(0, 0)] * n,
        cost=cost,
    )
    st = state
    for i in range(n, 0, -1):
        _, back = layers[i][st]
        if back[0] == "skip":
            st = back[1]
            continue
        _, prev, missed, srv, w = back
        out.real[i - 1] = True
        out.winner[i - 1] = w
        out.server[i - 1] = srv
        out.missed_before[i - 1] = list(missed)
        st = prev
    # scores after each rally (replayed forward, game resets included)
    a, b = start
    for i in range(n):
        for w in out.missed_before[i]:
            a, b = (a + 1, b) if w == 0 else (a, b + 1)
            if game_over(a, b):
                a, b = 0, 0
        if out.real[i]:
            a, b = (a + 1, b) if out.winner[i] == 0 else (a, b + 1)
            out.scores[i] = (a, b)
            if game_over(a, b):
                a, b = 0, 0
        else:
            out.scores[i] = (a, b)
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
