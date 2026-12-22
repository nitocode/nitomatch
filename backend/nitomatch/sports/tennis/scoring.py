"""Tennis scoring (ITF rules 5, 6 and appendix VI; FFT formats) and the decoder that turns the points seen on a
video into the match's score.

A score is a `Score`: sets won, games of the current set, points of the current game (or of the tie-break), who
serves. Two sides, 0 (end A at the start, "team A") and 1. `Format` holds the match's rules: sets to win, games per
set, the game score at which a tie-break is played, whether the last set is a match tie-break (super tie-break to
10), and no-ad ("point décisif": one deciding point at deuce).

Decoding: each point seen gives evidence of who won it (a probability), of who served (the serving side, read from
where the serve came from and the players' outfits) and of the court the serve came from (deuce or advantage
side: set by the number of points already played in the game, so it tells when a point was missed). Points the
video does not show (cut out, not found) may be inserted at a cost. A dynamic programme over the score states
finds the most likely sequence (`decode`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

POINT_NAMES = ("0", "15", "30", "40")


@dataclass(frozen=True)
class Format:
    sets_to_win: int = 2  # best of 3
    games: int = 6  # games to win a set (with two ahead, or a tie-break)
    tiebreak_at: int = 6  # a tie-break is played at tiebreak_at - tiebreak_at (0: never, advantage sets)
    tiebreak_points: int = 7
    final_tiebreak: int = 0  # 10: the deciding set is a match tie-break to 10
    no_ad: bool = False  # "point décisif"

    @classmethod
    def fft(cls, number: int) -> Format:
        """The French federation's formats (Règlements sportifs, art. 9)."""
        return {
            1: cls(2, 6, 6, 7, 0, False),
            2: cls(2, 6, 6, 7, 10, False),
            3: cls(2, 4, 4, 7, 10, True),
            4: cls(2, 6, 6, 7, 10, True),
            5: cls(2, 3, 2, 7, 10, True),
            6: cls(2, 4, 3, 7, 10, True),
            7: cls(2, 5, 4, 7, 10, True),
        }[number]

    def to_json(self) -> dict:
        return {
            "sets_to_win": self.sets_to_win,
            "games": self.games,
            "tiebreak_at": self.tiebreak_at,
            "tiebreak_points": self.tiebreak_points,
            "final_tiebreak": self.final_tiebreak,
            "no_ad": self.no_ad,
        }

    @classmethod
    def from_json(cls, d: dict | None) -> Format:
        if not d:
            return cls()
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass(frozen=True)
class Score:
    sets: tuple[int, int] = (0, 0)
    games: tuple[int, int] = (0, 0)
    points: tuple[int, int] = (0, 0)  # in the game, or in the tie-break
    server: int = 0  # side serving this point
    tiebreak: bool = False
    first_tb_server: int = -1  # who served the tie-break's first point (they receive first in the next set)
    done: bool = False
    history: tuple[tuple[int, int], ...] = field(default=())  # games of the sets played
    flipped: bool = False  # side 0 plays from end 1 (players change ends after odd games, and every 6 tie-break points)

    # ------------------------------------------------------------------ reading
    def key(self) -> tuple:
        return (self.sets, self.games, self.points, self.server, self.tiebreak, self.done, self.flipped)

    def end_of(self, side: int) -> int:
        """The end (0: end A of the court, 1: end B) the side plays from."""
        return side ^ int(self.flipped)

    def points_played(self) -> int:
        return self.points[0] + self.points[1]

    def deuce_court(self) -> bool:
        """The serve comes from the deuce (right) court: an even number of points played in the game; in a
        tie-break the first point is from the right, then two by two from alternate courts... each server's first
        point of their pair is from the left: the court alternates every point, starting right."""
        return self.points_played() % 2 == 0

    def label(self, side: int) -> str:
        """The current game's score of a side as a scoreboard shows it."""
        a, b = self.points[side], self.points[1 - side]
        if self.tiebreak:
            return str(a)
        if a >= 3 and b >= 3:
            if a == b:
                return "40"
            return "AD" if a > b else "40"
        return POINT_NAMES[min(a, 3)]

    def text(self) -> str:
        sets = " ".join(f"{a}-{b}" for a, b in self.history)
        game = f"{self.games[0]}-{self.games[1]}"
        pts = f"{self.points[0]}-{self.points[1]}" if self.tiebreak else f"{self.label(0)}-{self.label(1)}"
        return " ".join(s for s in (sets, game, pts) if s)

    def to_json(self) -> dict:
        return {
            "sets": list(self.sets),
            "games": list(self.games),
            "points": list(self.points),
            "labels": [self.label(0), self.label(1)],
            "server": self.server,
            "tiebreak": self.tiebreak,
            "done": self.done,
            "history": [list(h) for h in self.history],
            "ends": [self.end_of(0), self.end_of(1)],
            "text": self.text(),
        }


def _tiebreak_server(first: int, played: int) -> int:
    """Who serves the tie-break's point number `played` (0-based): first serves 1, then 2 each."""
    return first if ((played + 1) // 2) % 2 == 0 else 1 - first


def win_point(s: Score, winner: int, fmt: Format) -> Score:
    """The score after `winner` wins the point."""
    if s.done:
        return s
    p = list(s.points)
    p[winner] += 1
    a, b = p[winner], p[1 - winner]
    if s.tiebreak:
        deciding = fmt.final_tiebreak and s.sets == (fmt.sets_to_win - 1,) * 2
        target = fmt.final_tiebreak if deciding else fmt.tiebreak_points
        if a >= target and a - b >= 2:
            return _win_game(replace(s, points=(0, 0)), winner, fmt, tiebreak=True)
        nxt = _tiebreak_server(s.first_tb_server, p[0] + p[1])
        flip = s.flipped ^ ((p[0] + p[1]) % 6 == 0)
        return replace(s, points=tuple(p), server=nxt, flipped=flip)
    if fmt.no_ad:
        if a >= 4:
            return _win_game(replace(s, points=(0, 0)), winner, fmt)
    elif a >= 4 and a - b >= 2:
        return _win_game(replace(s, points=(0, 0)), winner, fmt)
    if not fmt.no_ad and a >= 4 and b >= 4:  # keep deuce counts small: AD / deuce only
        p = [3, 3]
        p[winner] = 4 if a > b else 3
    return replace(s, points=tuple(p))


def _win_game(s: Score, winner: int, fmt: Format, tiebreak: bool = False) -> Score:
    g = list(s.games)
    g[winner] += 1
    a, b = g[winner], g[1 - winner]
    # who serves next: the other side; after a tie-break, the side that received its first point
    nxt = (1 - s.first_tb_server) if tiebreak else 1 - s.server
    set_won = tiebreak or (a >= fmt.games and a - b >= 2)
    flip = s.flipped ^ ((g[0] + g[1]) % 2 == 1)  # ends change after the odd games of a set (a tie-break is one game)
    if set_won:
        sets = list(s.sets)
        sets[winner] += 1
        hist = s.history + ((g[0], g[1]),)
        done = sets[winner] >= fmt.sets_to_win
        out = Score(sets=tuple(sets), games=(0, 0), points=(0, 0), server=nxt, history=hist, done=done, flipped=flip)
        if not done and fmt.final_tiebreak and tuple(sets) == (fmt.sets_to_win - 1,) * 2:
            # the deciding "set" is a match tie-break, served in order from the next server
            out = replace(out, tiebreak=True, first_tb_server=nxt)
        return out
    if fmt.tiebreak_at and g[0] == g[1] == fmt.tiebreak_at:
        return replace(s, games=tuple(g), points=(0, 0), server=nxt, tiebreak=True, first_tb_server=nxt, flipped=flip)
    return replace(s, games=tuple(g), points=(0, 0), server=nxt, tiebreak=False, flipped=flip)


def settle(s: Score, fmt: Format) -> Score:
    """A score typed by hand (the score when the video starts) as play would have left it: in a tie-break at
    tiebreak_at games all, or in the match tie-break that replaces the deciding set, with the tie-break's first
    server worked out from who serves now and the points played."""
    deciding = fmt.final_tiebreak and s.sets == (fmt.sets_to_win - 1,) * 2 and s.games == (0, 0)
    at = fmt.tiebreak_at and s.games == (fmt.tiebreak_at, fmt.tiebreak_at)
    if not (deciding or at) or s.tiebreak:
        return s
    played = s.points[0] + s.points[1]
    first = next(f for f in (s.server, 1 - s.server) if _tiebreak_server(f, played) == s.server)
    return replace(s, tiebreak=True, first_tb_server=first)


def replay(winners: list[int], fmt: Format, start: Score | None = None) -> list[Score]:
    """Every score after each point (scores[i] is the score once point i is played)."""
    s = start or Score()
    out = []
    for w in winners:
        s = win_point(s, w, fmt)
        out.append(s)
    return out


# ------------------------------------------------------------------ decoding
@dataclass
class Clue:
    """What one point seen on the video tells, in court ends (what the camera sees) or in sides (who):
    p_end0: probability that the player(s) at end 0 won it; server_end: the end the serve came from;
    deuce: the serve came from the deuce court; p_a / server: the same in sides (from the outfits, or the owner).
    fixed: the owner's correction of the winning side (0 or 1), which the decoding keeps. *_sure: how sure each
    reading is (0.5: no idea, 1: certain)."""

    p_end0: float | None = None
    server_end: int | None = None
    server_sure: float = 0.97
    deuce: bool | None = None
    deuce_sure: float = 0.95
    p_a: float | None = None
    server: int | None = None
    fixed: int | None = None
    swapped: bool | None = None  # the ends are exchanged against the first point seen (who.py)
    swapped_sure: float = 0.9


def _nll(p: float) -> float:
    return -math.log(min(max(p, 1e-4), 1 - 1e-4))


def _seen(s: Score, clue: Clue, flipped0: bool = False) -> float:
    """Cost of what was seen of the serve and of who stands where, given the score before the point."""
    c = 0.0
    if clue.swapped is not None:
        c += _nll(clue.swapped_sure if (s.flipped != flipped0) == clue.swapped else 1 - clue.swapped_sure)
    if clue.server_end is not None:
        c += _nll(clue.server_sure if s.end_of(s.server) == clue.server_end else 1 - clue.server_sure)
    if clue.server is not None:
        c += _nll(clue.server_sure if s.server == clue.server else 1 - clue.server_sure)
    if clue.deuce is not None:
        c += _nll(clue.deuce_sure if s.deuce_court() == clue.deuce else 1 - clue.deuce_sure)
    return c


def _won(s: Score, clue: Clue, w: int) -> float | None:
    """Cost of side w winning the point (None: excluded by the owner)."""
    if clue.fixed is not None:
        return 0.0 if w == clue.fixed else None
    c = 0.0
    if clue.p_end0 is not None:
        p = clue.p_end0 if s.end_of(w) == 0 else 1 - clue.p_end0
        c += _nll(p)
    if clue.p_a is not None:
        c += _nll(clue.p_a if w == 0 else 1 - clue.p_a)
    return c


@dataclass
class Decoded:
    winners: list[int]  # side that won each point seen
    missed: list[int]  # points inserted before each point seen (not on the video, or not found)
    before: list[Score]  # score when each point seen was played
    after: list[Score]
    cost: float


def decode(
    clues: list[Clue],
    fmt: Format,
    start: Score | list[Score] | None = None,
    missed_cost: float = 3.0,
    max_missed: int = 2,
    keep: int = 400,
    margin: float = 30.0,
) -> Decoded:
    """The most likely winners of the points seen, with points possibly missed before each of them.

    Costs: -log of the evidence for the winner, the server's end and the serving court; `missed_cost` per point
    inserted (its winner free). Several starting scores may be given (a video that starts during a match, ends
    not known): the best one wins. A beam keeps the `keep` likeliest scores within `margin` of the best."""
    starts = [Score()] if start is None else start if isinstance(start, list) else [start]
    if len({st.flipped for st in starts}) == 2 and any(c.swapped is not None for c in clues):
        # who stands where is told against the first point: each way of starting is decoded for itself
        got = [
            decode(clues, fmt, [st for st in starts if st.flipped == f], missed_cost, max_missed, keep, margin)
            for f in (starts[0].flipped, not starts[0].flipped)
        ]
        return min(got, key=lambda d: d.cost)
    flipped0 = starts[0].flipped
    beam: dict[tuple, tuple[float, Score]] = {}
    for st in starts:
        beam.setdefault(st.key(), (0.0, st))
    trail: list[dict] = []
    for clue in clues:
        # points missed before this one: up to max_missed, either winner
        before = {k: (c, st, k, 0) for k, (c, st) in beam.items()}
        layer = before
        for m in range(1, max_missed + 1):
            nxt: dict = {}
            for c, st, origin, _m in layer.values():
                if st.done:
                    continue
                for w in (0, 1):
                    s2 = win_point(st, w, fmt)
                    k2 = s2.key()
                    if k2 not in nxt or c + missed_cost < nxt[k2][0]:
                        nxt[k2] = (c + missed_cost, s2, origin, m)
            layer = nxt
            for k, v in nxt.items():
                if k not in before or v[0] < before[k][0]:
                    before[k] = v
        step: dict = {}
        for c, st, origin, m in before.values():
            if st.done:
                continue
            seen = _seen(st, clue, flipped0)
            for w in (0, 1):
                ev = _won(st, clue, w)
                if ev is None:
                    continue
                s2 = win_point(st, w, fmt)
                c2 = c + seen + ev
                k2 = s2.key()
                if k2 not in step or c2 < step[k2][0]:
                    step[k2] = (c2, s2, origin, m, w, st)
        if not step:  # the match was over before this point: it changes nothing
            step = {k: (c, st, k, 0, -1, st) for k, (c, st) in beam.items()}
        # prune: scores far less likely than the best cannot come back
        best = min(v[0] for v in step.values())
        ranked = sorted((v[0], k) for k, v in step.items() if v[0] <= best + margin)[:keep]
        step = {k: step[k] for _c, k in ranked}
        trail.append(step)
        beam = {k: (v[0], v[1]) for k, v in step.items()}
    if not trail:
        return Decoded([], [], [], [], 0.0)
    k = min(trail[-1], key=lambda k: trail[-1][k][0])
    total = trail[-1][k][0]
    out = Decoded([], [], [], [], total)
    for step in reversed(trail):
        _c, after, origin, m, w, bef = step[k]
        out.winners.append(w)
        out.missed.append(m)
        out.before.append(bef)
        out.after.append(after)
        k = origin
    for lst in (out.winners, out.missed, out.before, out.after):
        lst.reverse()
    return out


def starts_for(score: Score | None = None, ends_known: bool = False) -> list[Score]:
    """Starting scores to try: the one given (default 0-0), with both ends unless they are known."""
    s = score or Score()
    if ends_known:
        return [s]
    return [s, replace(s, flipped=not s.flipped)]
