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
from functools import lru_cache
from statistics import median

GAMES_TO_WIN = (1, 2, 3, 4)
# the time from the end of a point to the serve of the next, as a share of the video's usual one, is log-normal; a towel,
# a lost ball or a change of ends takes any time
PAUSE_S, PAUSE_SPREAD, RALLY_S = 10.0, 0.45, 3.0
ANY_PAUSE, ANY_PAUSE_S = 0.07, 120.0
MISSED_KNOWN = 6  # points in a row that may be put back when the final score is known, or the umpire's board read
# what the umpire's board shows: the score, sometimes the one before the last point, seldom something else. A mistake
# lasts until the umpire mends it, so only its beginning is unlikely
SHOWN_RIGHT, SHOWN_LATE, SHOWN_WRONG = 0.88, 0.1, 0.02 / 20
SHOWN_STILL = 1.5  # per number, while the same mistake lasts
SHOWN_OLD = 0.7  # the game before, still there
SHOWN_OTHER = 4.2  # the point given to the wrong player: once in seventy
BOARD_MARGIN = 12.0  # the board leaves little doubt: fewer scores are worth following
UNFINISHED, IN_GAME = 2.0, 2.0  # a video stops when the match is over; if not, seldom in the middle of a game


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
    span: tuple[float, float] | None = None  # seconds: from its first stroke to its last event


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
class Shown:
    """What the umpire's board showed while the score did not change: for its left and its right number, the share of
    the looks that read each number. Empty: hidden."""

    left: dict[int, float] = field(default_factory=dict)
    right: dict[int, float] = field(default_factory=dict)


HOWS = 4  # the left number is the player's at end 0, at end 1; or always side 0's, side 1's


def _numbers(points: tuple[int, int], flipped: bool, how: int) -> tuple[int, int]:
    """The board's two numbers for these points."""
    swap = how % 2 ^ (int(flipped) if how < 2 else 0)
    return (points[1], points[0]) if swap else points


def _board(s: Score, how: int, shown: Shown, off: tuple[int, int]) -> tuple[float, tuple[int, int]]:
    """What it costs that the board shows this when the score is `s`, and by how much it is wrong; `off`: by how much
    it was before."""
    best = _off(_numbers(s.points, s.flipped, how), shown, off)
    if s.points == (0, 0) and s.history:  # the game before may still be on it
        old = _off(_numbers(s.history[-1], not s.flipped, how), shown, (0, 0))
        if old[0] + SHOWN_OLD < best[0]:
            best = old[0] + SHOWN_OLD, (0, 0)
    return best


def _off(want: tuple[int, int], shown: Shown, off: tuple[int, int]) -> tuple[float, tuple[int, int]]:
    costs, now = [0.0, 0.0], list(off)
    for i, (n, looks) in enumerate(zip(want, (shown.left, shown.right))):
        if not looks:
            continue
        p = sum(v * (SHOWN_RIGHT if k == n else SHOWN_LATE if k == n - 1 else SHOWN_WRONG) for k, v in looks.items())
        now[i] = max(looks, key=looks.__getitem__) - n
        costs[i] = -math.log(p)
        if now[i] and now[i] == off[i]:
            costs[i] = min(costs[i], SHOWN_STILL)
    if now[0] + now[1] == 0 and abs(now[0]) == 1 and now != list(off):
        return min(sum(costs), SHOWN_OTHER), (now[0], now[1])
    return sum(costs), (now[0], now[1])


def _agrees(s: Score, how: int, shown: Shown) -> bool:
    """Whether the board shows this very score."""
    want = _numbers(s.points, s.flipped, how)
    return all(looks.get(n, 0.0) > 0.5 for n, looks in zip(want, (shown.left, shown.right)))


def usual_pause(clues: list[Clue]) -> float:
    """Seconds between two points of this video."""
    gaps = [b.span[0] - a.span[1] for a, b in zip(clues, clues[1:]) if a.span and b.span]
    return min(max(median(gaps), 0.5 * PAUSE_S), 2.0 * PAUSE_S) if len(gaps) >= 8 else PAUSE_S


@lru_cache(4096)
def _pause(gap: float, missed: int, usual: float) -> float:
    """What it costs that `missed` points were played, unseen, in these `gap` seconds, against none: nothing fits in the
    usual pause. A pause says nothing else: were an unusual one held against the points around it, leaving a point out
    would be the cheaper reading."""

    def density(n: int, x: float) -> float:
        middle, spread = (n + 1) * usual + n * RALLY_S, PAUSE_SPREAD / math.sqrt(n + 1)
        x = max(x, 0.1)
        z = math.log(x / middle) / spread
        return (1 - ANY_PAUSE) * math.exp(-0.5 * z * z) / (
            x * spread * math.sqrt(2 * math.pi)
        ) + ANY_PAUSE / ANY_PAUSE_S

    return math.log(density(0, gap) / density(missed, gap))


@dataclass
class Decoded:
    winners: list[int]  # side that won each rally seen, -1: not a point
    missed: list[int]  # points put back before each one
    before: list[Score]
    after: list[Score]
    cost: float
    told: list[bool] = field(default_factory=list)  # whether the umpire's board showed the score after each one


def decode(
    clues: list[Clue],
    fmt: Format,
    start: list[Score] | None = None,
    missed_cost: float = 3.2,
    max_missed: int = 3,
    keep: int = 500,
    margin: float = 25.0,
    known: list[tuple[int, int]] | None = None,
    board: list[Shown] | None = None,
) -> Decoded:
    """The most likely winners of the rallies seen (beam search over the scores). `missed_cost`: per point put back,
    its winner free. `known`: the final scores of the video's first games, as many as the owner gave. `board`: what
    the umpire's board showed before each rally ended, then after the last one."""
    starts = start or started(fmt)
    if len({s.flipped for s in starts}) == 2 and any(c.swapped is not None for c in clues):
        # who stands where is told against the first point: each way of starting is decoded for itself
        got = [decode(clues, fmt, [s for s in starts if s.flipped == f], missed_cost, max_missed, keep, margin, known,
                      board)
               for f in (False, True)]  # fmt: skip
        return min(got, key=lambda d: d.cost)
    if not clues:
        return Decoded([], [], [], [], 0.0)
    flipped0 = starts[0].flipped
    known = known or []
    played = sum(starts[0].games)
    if board:
        margin = min(margin, BOARD_MARGIN)
    if known or board:
        max_missed = max(max_missed, MISSED_KNOWN)

    def key(s: Score, how: int, off: tuple[int, int] = (0, 0)) -> tuple:
        return (s.key(), s.points if known or board else None, how, off)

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

    usual = usual_pause(clues)
    hows = range(HOWS) if board else (0,)
    # cost, score, when the last rally ended, a point or not, and by how much the board is wrong
    beam: dict[tuple, tuple] = {key(s, how): (0.0, s, None, (0, 0)) for s in starts for how in hows}
    trail: list[dict] = []
    for i, c in enumerate(clues):
        # by how the score stood and how many points were missed since
        layer = {k: (cost, s, k, 0) for k, (cost, s, _, _) in beam.items()}
        before = list(layer.values())
        for m in range(1, max_missed + 1):
            nxt: dict = {}
            for cost, s, origin, _ in layer.values():
                if s.done:
                    continue
                for w in (0, 1):
                    s2 = win_point(s, w, fmt)
                    if not leads(s2):
                        continue
                    k2 = key(s2, origin[2], origin[3])
                    if k2 not in nxt or cost + missed_cost < nxt[k2][0]:
                        nxt[k2] = (cost + missed_cost, s2, origin, m)
            layer = nxt
            before += nxt.values()
        step: dict = {}

        def put(k, v):
            if k not in step or v[0] < step[k][0]:
                step[k] = v

        for cost, s, origin, m in before:
            last, off = beam[origin][2:]
            how = origin[2]
            if board and not s.done:
                more, off = _board(s, how, board[i], off)
                cost += more
            if m == 0 and not c.kept and c.fixed is None:
                put(key(s, how, off), (cost + _nll(1 - c.point), s, origin, 0, -1, s, c.span and c.span[1], off))
            if s.done:
                continue
            seen = _seen(s, c, flipped0) + _nll(c.point)
            if c.span is not None and last is not None:
                seen += _pause(c.span[0] - last, m, usual)
            for w in (0, 1):
                won = _won(s, c, w)
                if won is not None:
                    s2 = win_point(s, w, fmt)
                    if leads(s2):
                        put(key(s2, how, off), (cost + seen + won, s2, origin, m, w, s, c.span and c.span[1], off))
        if not step:  # the match was over: the owner's word changes nothing
            step = {k: (cost, s, k, 0, -1, s, last, off) for k, (cost, s, last, off) in beam.items()}
        best = min(v[0] for v in step.values())
        ranked = sorted(((v[0], k) for k, v in step.items() if v[0] <= best + margin), key=lambda r: r[0])[:keep]
        step = {k: step[k] for _, k in ranked}
        trail.append(step)
        beam = {k: (v[0], v[1], *v[6:]) for k, v in step.items()}

    def end(k: tuple) -> float:
        """What it costs that the video stops there."""
        cost, s = trail[-1][k][:2]
        if known:
            cost += missed_cost * left(s)
        if not s.done:
            cost += UNFINISHED + IN_GAME * any(s.points)
        return cost + (_board(s, k[2], board[-1], trail[-1][k][7])[0] if board else 0.0)

    k = min(trail[-1], key=end)
    out = Decoded([], [], [], [], trail[-1][k][0])
    for step in reversed(trail):
        _, after, origin, m, w, bef = step[k][:6]
        out.winners.append(w)
        out.missed.append(m)
        out.before.append(bef)
        out.after.append(after)
        n = len(trail) - len(out.told)
        out.told.append(bool(board) and _agrees(after, k[2], board[n]))
        k = origin
    for lst in (out.winners, out.missed, out.before, out.after, out.told):
        lst.reverse()
    return out
