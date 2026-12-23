"""Table tennis scoring (ITTF Laws 2.11 to 2.14) and the decoder that turns the points seen on a video into the
match's score.

A game goes to 11 with two points ahead; each player serves two points in a row, then one each from 10-10; whoever
served first in a game receives first in the next; ends change after every game, and in the deciding game when a side
first reaches 5. Two sides, 0 (A) and 1 (B).

Decoding: each point seen gives evidence of who won it (a probability), of the end the serve came from and of who
stands where (the outfits). Points the video does not show may be put back at a cost, and a rally that is not a point
(a let, a replay, a warm-up) left out at another. The serve is what makes the score readable: it changes sides after
every two points, whoever wins them, so a missed or doubled point shows at once. The owner may also give the final score of
the games, which players remember: only the points that lead there are then looked for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

GAMES_TO_WIN = (1, 2, 3, 4)
MISSED_KNOWN = 6  # points in a row that may be put back when the final score of the game is known


@dataclass(frozen=True)
class Format:
    games_to_win: int = 3  # best of 5, most of the FFTT's competitions
    points: int = 11

    def __post_init__(self) -> None:
        if self.games_to_win not in GAMES_TO_WIN:
            raise ValueError("format: 1 to 4 games to win")
        if self.points not in (11, 21):
            raise ValueError("format: games of 11 or 21 points")

    @property
    def turn(self) -> int:
        """Serves in a row."""
        return 2 if self.points == 11 else 5

    def ends_at(self, a: int, b: int) -> bool:
        """Whether a game can end at a-b."""
        high, low = max(a, b), min(a, b)
        return low >= 0 and high - low >= 2 and (high == self.points or (high > self.points and high - low == 2))

    def to_json(self) -> dict:
        return {"games_to_win": self.games_to_win, "points": self.points}

    @classmethod
    def from_json(cls, d: dict | None) -> Format:
        d = d or {}
        return cls(**{k: int(d[k]) for k in cls.__dataclass_fields__ if d.get(k) is not None})


@dataclass(frozen=True)
class Score:
    games: tuple[int, int] = (0, 0)
    points: tuple[int, int] = (0, 0)
    first: int = 0  # the side that served first in this game
    flipped: bool = False  # side 0 plays from end 1
    done: bool = False
    history: tuple[tuple[int, int], ...] = field(default=())  # points of the games played
    turn: int = 2
    target: int = 11

    def key(self) -> tuple:
        a, b = self.points
        if min(a, b) >= self.target:  # 11-11 and 13-13 are the same place
            low = min(a, b)
            k = (low - self.target) // 2 * 2
            a, b = a - k, b - k
        return (self.games, a, b, self.first, self.flipped, self.done)

    @property
    def server(self) -> int:
        a, b = self.points
        n, deuce = a + b, 2 * (self.target - 1)
        if n >= deuce:
            return self.first ^ (deuce // self.turn + n - deuce) % 2
        return self.first ^ (n // self.turn) % 2

    def end_of(self, side: int) -> int:
        return side ^ int(self.flipped)

    def text(self) -> str:
        """The games, then the points of the one being played once it has any."""
        games = [f"{a}-{b}" for a, b in self.history]
        return " ".join(games if self.done or (games and not any(self.points)) else [*games, "%d-%d" % self.points])

    def to_json(self) -> dict:
        return {
            "games": list(self.games),
            "points": list(self.points),
            "server": self.server,
            "done": self.done,
            "history": [list(h) for h in self.history],
            "ends": [self.end_of(0), self.end_of(1)],
            "text": self.text(),
        }


def new(fmt: Format, first: int = 0, flipped: bool = False) -> Score:
    return Score(first=first, flipped=flipped, turn=fmt.turn, target=fmt.points)


def win_point(s: Score, winner: int, fmt: Format) -> Score:
    """The score after `winner` wins the point."""
    if s.done:
        return s
    p = [*s.points]
    p[winner] += 1
    a, b = p[winner], p[1 - winner]
    if a >= fmt.points and a - b >= 2:
        g = [*s.games]
        g[winner] += 1
        done = g[winner] >= fmt.games_to_win
        return replace(
            s, games=(g[0], g[1]), points=(0, 0), first=1 - s.first, flipped=not s.flipped, done=done,
            history=(*s.history, (p[0], p[1])),
        )  # fmt: skip
    flip = s.flipped
    if s.games == (fmt.games_to_win - 1,) * 2 and fmt.games_to_win > 1 and a == (fmt.points - 1) // 2 and b < a:
        flip = not flip  # the deciding game: ends change when a side first reaches 5
    return replace(s, points=(p[0], p[1]), flipped=flip)


def replay(winners: list[int], fmt: Format, start: Score | None = None) -> list[Score]:
    s = start or new(fmt)
    out = []
    for w in winners:
        s = win_point(s, w, fmt)
        out.append(s)
    return out


def started(
    fmt: Format, games=(0, 0), points=(0, 0), server: int | None = None, near: int | None = None
) -> list[Score]:
    """The scores a video may start from: the one given, whoever served first and whoever stands at end 0 when that is
    not said. `server`: who serves the first point of the video; `near`: the side at end 0 then."""
    out = []
    for first in (0, 1):
        for flipped in (False, True):
            s = replace(new(fmt, first, flipped), games=tuple(games), points=tuple(points))
            if (server is None or s.server == server) and (near is None or s.end_of(near) == 0):
                out.append(s)
    return out


# ------------------------------------------------------------------ decoding
@dataclass
class Clue:
    """What one rally of the video tells. p_end0: probability that the player at end 0 won it; server_end: the end the
    serve came from; swapped: the ends are exchanged against the first point seen (who.py); point: probability that it
    is a point at all; fixed: the owner's word on the side that won."""

    p_end0: float | None = None
    server_end: int | None = None
    server_sure: float = 0.96
    swapped: bool | None = None
    swapped_sure: float = 0.9
    point: float = 0.97
    fixed: int | None = None
    kept: bool = False  # the owner said it is a point


def _nll(p: float) -> float:
    return -math.log(min(max(p, 1e-4), 1 - 1e-4))


def _seen(s: Score, c: Clue, flipped0: bool) -> float:
    cost = 0.0
    if c.swapped is not None:
        cost += _nll(c.swapped_sure if (s.flipped != flipped0) == c.swapped else 1 - c.swapped_sure)
    if c.server_end is not None:
        cost += _nll(c.server_sure if s.end_of(s.server) == c.server_end else 1 - c.server_sure)
    return cost


def _won(s: Score, c: Clue, w: int) -> float | None:
    if c.fixed is not None:
        return 0.0 if w == c.fixed else None
    if c.p_end0 is None:
        return _nll(0.5)
    return _nll(c.p_end0 if s.end_of(w) == 0 else 1 - c.p_end0)


@dataclass
class Decoded:
    winners: list[int]  # side that won each rally seen, -1: not a point
    missed: list[int]  # points put back before each one
    before: list[Score]
    after: list[Score]
    cost: float


def decode(
    clues: list[Clue],
    fmt: Format,
    start: list[Score] | None = None,
    missed_cost: float = 3.2,
    max_missed: int = 3,
    keep: int = 500,
    margin: float = 25.0,
    known: list[tuple[int, int]] | None = None,
) -> Decoded:
    """The most likely winners of the rallies seen (beam search over the scores). `missed_cost`: per point put back,
    its winner free. `known`: the final scores of the video's first games, as many as the owner gave."""
    starts = start or started(fmt)
    if len({s.flipped for s in starts}) == 2 and any(c.swapped is not None for c in clues):
        # who stands where is told against the first point: each way of starting is decoded for itself
        got = [decode(clues, fmt, [s for s in starts if s.flipped == f], missed_cost, max_missed, keep, margin, known)
               for f in (False, True)]  # fmt: skip
        return min(got, key=lambda d: d.cost)
    if not clues:
        return Decoded([], [], [], [], 0.0)
    flipped0 = starts[0].flipped
    known = known or []
    played = sum(starts[0].games)
    if known:
        max_missed = max(max_missed, MISSED_KNOWN)

    def key(s: Score) -> tuple:
        return (s.key(), s.points) if known else s.key()

    def leads(s: Score) -> bool:
        """Whether the score given by the owner can still be reached."""
        k = sum(s.games) - played
        if s.history and 0 < k <= len(known) and s.points == (0, 0) and s.history[-1] != known[k - 1]:
            return False
        return k >= len(known) or (s.points[0] <= known[k][0] and s.points[1] <= known[k][1])

    def left(s: Score) -> int:
        """Points to play before the games given are over."""
        k = sum(s.games) - played
        return max(0, sum(map(sum, known[k:])) - sum(s.points)) if k < len(known) else 0

    beam: dict[tuple, tuple[float, Score]] = {key(s): (0.0, s) for s in starts}
    trail: list[dict] = []
    for c in clues:
        before = {k: (cost, s, k, 0) for k, (cost, s) in beam.items()}
        layer = before
        for m in range(1, max_missed + 1):
            nxt: dict = {}
            for cost, s, origin, _ in layer.values():
                if s.done:
                    continue
                for w in (0, 1):
                    s2 = win_point(s, w, fmt)
                    if not leads(s2):
                        continue
                    k2 = key(s2)
                    if k2 not in nxt or cost + missed_cost < nxt[k2][0]:
                        nxt[k2] = (cost + missed_cost, s2, origin, m)
            layer = nxt
            for k, v in nxt.items():
                if k not in before or v[0] < before[k][0]:
                    before[k] = v
        step: dict = {}

        def put(k, v):
            if k not in step or v[0] < step[k][0]:
                step[k] = v

        for cost, s, origin, m in before.values():
            if m == 0 and not c.kept and c.fixed is None:
                put(key(s), (cost + _nll(1 - c.point), s, origin, 0, -1, s))
            if s.done:
                continue
            seen = _seen(s, c, flipped0) + _nll(c.point)
            for w in (0, 1):
                won = _won(s, c, w)
                if won is not None:
                    s2 = win_point(s, w, fmt)
                    if leads(s2):
                        put(key(s2), (cost + seen + won, s2, origin, m, w, s))
        if not step:  # the match was over: the owner's word changes nothing
            step = {k: (cost, s, k, 0, -1, s) for k, (cost, s) in beam.items()}
        best = min(v[0] for v in step.values())
        ranked = sorted(((v[0], k) for k, v in step.items() if v[0] <= best + margin), key=lambda r: r[0])[:keep]
        step = {k: step[k] for _, k in ranked}
        trail.append(step)
        beam = {k: (v[0], v[1]) for k, v in step.items()}
    k = min(trail[-1], key=lambda k: trail[-1][k][0] + missed_cost * left(trail[-1][k][1]))
    out = Decoded([], [], [], [], trail[-1][k][0])
    for step in reversed(trail):
        _, after, origin, m, w, bef = step[k]
        out.winners.append(w)
        out.missed.append(m)
        out.before.append(bef)
        out.after.append(after)
        k = origin
    for lst in (out.winners, out.missed, out.before, out.after):
        lst.reverse()
    return out
